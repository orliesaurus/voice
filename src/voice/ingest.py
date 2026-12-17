"""Turn an X archive, a folder, or a zip of writing into normalized records.

X archive (`data/tweets.js` and `tweets-partN.js`):
  * strip the `window.YTD.tweets... =` prefix and parse the JSON array
  * drop retweets
  * keep full_text (or the longer note_tweet text, when the archive truncated full_text),
    created_at, and in_reply_to_status_id_str
  * copy the parent post text when that post is in the archive

Anything still missing can be filled by a ParentFetcher. The X API fetcher is one
implementation; a JSON file of `{status_id: text}` is the other.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import httpx

from voice.models import Record

TWITTER_DATE = "%a %b %d %H:%M:%S %z %Y"
PROSE_SUFFIXES = {".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".pdf"}
SKIP_DIRS = {"__MACOSX", ".git", ".venv", "node_modules"}

_TYPE_ALIASES = {
    "reply": "reply",
    "x-reply": "reply",
    "x_reply": "reply",
    "post": "post",
    "x-post": "post",
    "x_post": "post",
    "tweet": "post",
    "essay": "essay",
    "other": "other",
}


class ParentFetcher(Protocol):
    def fetch(self, status_ids: list[str]) -> dict[str, str]:
        """Return status id -> parent text. Unknown ids are omitted."""


@dataclass
class IngestResult:
    records: list[Record]
    skipped_retweets: int = 0
    unresolved_parents: int = 0
    files: int = 0
    warnings: list[str] = field(default_factory=list)


class MapFetcher:
    """In-memory or JSON-file parent texts. Useful offline and in tests."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = {str(key): value for key, value in mapping.items()}

    @classmethod
    def from_file(cls, path: Path) -> "MapFetcher":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a JSON object of status id -> text")
        return cls({str(key): str(value) for key, value in data.items()})

    def fetch(self, status_ids: list[str]) -> dict[str, str]:
        found = {}
        for status_id in status_ids:
            text = (self.mapping.get(status_id) or "").strip()
            if text:
                found[status_id] = text
        return found


class XApiParentFetcher:
    """Fetch parent posts from X API v2 (`GET /2/tweets`). Token stays in the environment."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://api.x.com",
        client: httpx.Client | None = None,
    ) -> None:
        if not token:
            raise RuntimeError("X_BEARER_TOKEN is not set; cannot fetch parent posts")
        self.token = token
        self.base_url = base_url.rstrip("/")
        self._client = client

    def fetch(self, status_ids: list[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        if not status_ids:
            return found
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=30.0)
        try:
            for start in range(0, len(status_ids), 100):
                batch = status_ids[start : start + 100]
                response = client.get(
                    f"{self.base_url}/2/tweets",
                    headers={"Authorization": f"Bearer {self.token}"},
                    params={"ids": ",".join(batch), "tweet.fields": "text,note_tweet"},
                )
                response.raise_for_status()
                payload = response.json()
                for tweet in payload.get("data", []):
                    text = _api_tweet_text(tweet)
                    tweet_id = str(tweet.get("id") or "")
                    if tweet_id and text:
                        found[tweet_id] = text
        finally:
            if owns_client:
                client.close()
        return found


def ingest_path(
    path: Path,
    *,
    parent_fetcher: ParentFetcher | None = None,
) -> IngestResult:
    """Ingest a file, directory, or zip. Returns records; does not write them."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            _safe_extract(path, dest)
            return _ingest_files(_walk_files(dest), root=dest, parent_fetcher=parent_fetcher)
    if path.is_file():
        return _ingest_files([path], root=path.parent, parent_fetcher=parent_fetcher)
    return _ingest_files(_walk_files(path), root=path, parent_fetcher=parent_fetcher)


def parse_date(value: str | None) -> str | None:
    """Normalize Twitter, ISO, or YYYY-MM-DD dates to timezone-aware ISO 8601."""
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        parsed = None
    if parsed is None:
        try:
            parsed = datetime.strptime(raw, TWITTER_DATE)
        except ValueError:
            parsed = None
    if parsed is None:
        try:
            parsed = datetime.strptime(raw, "%Y-%m-%d")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.isoformat()


def _ingest_files(
    files: list[Path],
    *,
    root: Path,
    parent_fetcher: ParentFetcher | None,
) -> IngestResult:
    result = IngestResult(records=[])
    archives = [path for path in files if _is_tweet_archive(path)]
    prose = [path for path in files if path.suffix.lower() in PROSE_SUFFIXES]
    result.files = len(archives) + len(prose)
    tweets: list[tuple[dict, str]] = []
    for path in archives:
        source = _relative(path, root)
        try:
            entries = _load_tweets_js(path)
        except ValueError as exc:
            result.warnings.append(str(exc))
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                result.warnings.append(f"{source}: skipped a non-object tweet entry")
                continue
            tweets.append((unwrap_tweet(entry), source))
    result.records.extend(_records_from_tweets(tweets, parent_fetcher, result))
    for path in prose:
        source = _relative(path, root)
        try:
            record = _record_from_prose(path, source)
        except Exception as exc:  # a bad attachment should not abort the rest of the folder
            result.warnings.append(f"{source}: {exc}")
            continue
        if record is None:
            result.warnings.append(f"{source}: empty after extraction, skipped")
            continue
        result.records.append(record)
    result.records = _dedupe(result.records, result.warnings)
    return result


def _records_from_tweets(
    tweets: list[tuple[dict, str]],
    parent_fetcher: ParentFetcher | None,
    result: IngestResult,
) -> list[Record]:
    kept: list[tuple[dict, str]] = []
    by_id: dict[str, str] = {}
    for tweet, source in tweets:
        if is_retweet(tweet):
            result.skipped_retweets += 1
            continue
        text = extract_tweet_text(tweet)
        status_id = str(tweet.get("id_str") or tweet.get("id") or "").strip()
        if not text or not status_id:
            result.warnings.append(f"{source}: tweet missing id or text, skipped")
            continue
        by_id.setdefault(status_id, text)
        kept.append((tweet, source))

    missing: list[str] = []
    for tweet, _source in kept:
        parent_id = str(tweet.get("in_reply_to_status_id_str") or "").strip() or None
        if parent_id and parent_id not in by_id:
            missing.append(parent_id)

    fetched: dict[str, str] = {}
    if parent_fetcher and missing:
        try:
            fetched = parent_fetcher.fetch(sorted(set(missing)))
        except Exception as exc:
            result.warnings.append(f"parent fetch failed: {exc}")
            fetched = {}

    records: list[Record] = []
    seen: set[str] = set()
    for tweet, source in kept:
        status_id = str(tweet.get("id_str") or tweet.get("id")).strip()
        if status_id in seen:
            result.warnings.append(f"duplicate tweet id {status_id}, kept the first")
            continue
        seen.add(status_id)
        text = by_id[status_id]
        parent_id = str(tweet.get("in_reply_to_status_id_str") or "").strip() or None
        parent_text = None
        if parent_id:
            parent_text = by_id.get(parent_id) or fetched.get(parent_id)
            if not parent_text:
                result.unresolved_parents += 1
                parent_text = None
        kind = "reply" if parent_id else "post"
        records.append(
            Record(
                id=f"x:{status_id}",
                type=kind,
                date=parse_date(tweet.get("created_at")),
                length=len(text),
                source=source,
                text=text,
                parent_text=parent_text,
                parent_id=parent_id,
            )
        )
    return records


def unwrap_tweet(entry: dict) -> dict:
    """Archive entries are usually `{"tweet": {...}}`, sometimes nested one level deeper."""
    current = entry
    for _ in range(3):
        if not isinstance(current, dict):
            return {}
        if any(key in current for key in ("full_text", "id_str", "retweeted")):
            return current
        inner = current.get("tweet")
        if isinstance(inner, dict):
            current = inner
            continue
        return current
    return current if isinstance(current, dict) else {}


def is_retweet(tweet: dict) -> bool:
    flag = tweet.get("retweeted")
    if flag is True or (isinstance(flag, str) and flag.lower() == "true"):
        return True
    text = tweet.get("full_text") or tweet.get("text") or ""
    if isinstance(text, str) and text.startswith("RT @"):
        return True
    return "retweeted_status" in tweet


def extract_tweet_text(tweet: dict) -> str:
    """Prefer note_tweet when it is longer. Archive full_text is truncated on long posts."""
    full = tweet.get("full_text") or tweet.get("text") or ""
    full = full.strip() if isinstance(full, str) else ""
    note = _note_text(tweet.get("note_tweet"))
    if note and len(note) > len(full):
        return note
    return full


def _note_text(note: object) -> str:
    if not isinstance(note, dict):
        return ""
    nested = note.get("note_tweet_results")
    if isinstance(nested, dict):
        result = nested.get("result")
        if isinstance(result, dict) and isinstance(result.get("text"), str):
            return result["text"].strip()
    if isinstance(note.get("text"), str):
        return note["text"].strip()
    return ""


def _api_tweet_text(tweet: dict) -> str:
    text = tweet.get("text") or ""
    text = text.strip() if isinstance(text, str) else ""
    note = _note_text(tweet.get("note_tweet"))
    if note and len(note) > len(text):
        return note
    return text


def _load_tweets_js(path: Path) -> list:
    raw = path.read_text(encoding="utf-8-sig")
    start = raw.find("[")
    end = raw.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"{path.name}: no JSON array after the JS prefix")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: not valid JSON after stripping the prefix ({exc})") from exc
    if not isinstance(data, list):
        raise ValueError(f"{path.name}: expected a JSON array of tweets")
    return data


def _is_tweet_archive(path: Path) -> bool:
    if path.suffix.lower() != ".js" or not path.name.startswith("tweets"):
        return False
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        head = handle.read(300)
    return "YTD.tweets" in head or head.lstrip().startswith("[")


def _record_from_prose(path: Path, source: str) -> Record | None:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        raw = path.read_text(encoding="utf-8-sig")
    elif suffix in {".html", ".htm"}:
        raw = _html_to_text(path.read_text(encoding="utf-8-sig", errors="replace"))
    elif suffix == ".docx":
        raw = _docx_to_text(path)
    elif suffix == ".pdf":
        raw = _pdf_to_text(path)
    else:
        return None
    meta, body = _split_frontmatter(raw) if suffix in {".md", ".markdown", ".txt"} else ({}, raw)
    text = body.strip()
    if not text:
        return None
    parent_text = (meta.get("parent_text") or "").strip() or None
    parent_id = (meta.get("parent_id") or "").strip() or None
    kind = _classify(text, meta, has_parent=bool(parent_text or parent_id))
    date = parse_date(meta.get("date"))
    digest = hashlib.sha256(f"{source}\n{text}".encode()).hexdigest()[:16]
    return Record(
        id=f"file:{digest}",
        type=kind,
        date=date,
        length=len(text),
        source=source,
        text=text,
        parent_text=parent_text,
        parent_id=parent_id,
    )


def _classify(text: str, meta: dict[str, str], *, has_parent: bool) -> str:
    raw = (meta.get("type") or "").strip().lower().replace(" ", "")
    if raw:
        if raw not in _TYPE_ALIASES:
            raise ValueError(f"unknown type {raw!r} in frontmatter")
        return _TYPE_ALIASES[raw]
    if has_parent:
        return "reply"
    words = text.split()
    headings = len(re.findall(r"^#{1,6} ", text, re.MULTILINE))
    paragraphs = [part for part in re.split(r"\n\s*\n", text) if part.strip()]
    if headings or len(words) >= 250 or (len(paragraphs) >= 4 and len(words) >= 150):
        return "essay"
    if len(words) <= 80:
        return "post"
    return "other"


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip().lower()] = value.strip().strip('"').strip("'")
    return meta, parts[2]


def _html_to_text(raw: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    if soup.title:
        soup.title.decompose()
    return soup.get_text("\n")


def _docx_to_text(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _pdf_to_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def _walk_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if set(relative.parts) & SKIP_DIRS:
            continue
        if any(part.startswith(".") for part in relative.parts):
            continue
        files.append(path)
    return sorted(files)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _dedupe(records: list[Record], warnings: list[str]) -> list[Record]:
    seen: set[str] = set()
    kept: list[Record] = []
    for record in records:
        if record.id in seen:
            warnings.append(f"duplicate record id {record.id}, kept the first")
            continue
        seen.add(record.id)
        kept.append(record)
    return kept


def _safe_extract(zip_path: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe path in zip: {info.filename}")
        archive.extractall(root)


def fetcher_from_env() -> XApiParentFetcher:
    return XApiParentFetcher(os.environ.get("X_BEARER_TOKEN", ""))
