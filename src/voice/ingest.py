"""Turn an X archive, a tweet CSV, a folder, or a zip of writing into normalized records.

X archive (`data/tweets.js` and `tweets-partN.js`):
  * strip the `window.YTD.tweets... =` prefix and parse the JSON array
  * drop retweets
  * keep full_text (or the longer note_tweet text, when the archive truncated full_text),
    created_at, and in_reply_to_status_id_str
  * copy the parent post text when that post is in the archive

Tweet CSV (header `created_at_utc,id,source,text`):
  * a row is a reply when the text starts with one or more @handles
  * there is no parent id, so parent text stays empty unless `--fetch-parents` looks the reply up

Both paths drop `RT @` retweets, strip leading @handles, strip t.co links, and drop rows
that are empty or only a link afterwards.

Anything still missing can be filled by a ParentFetcher. The X API fetcher is one
implementation; a JSON file of `{status_id: text}` is the other. CSV parent lookups
are cached so a rate limit can be resumed by running the same command again.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import httpx

from voice.models import Record

TWITTER_DATE = "%a %b %d %H:%M:%S %z %Y"
PROSE_SUFFIXES = {".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".pdf"}
SKIP_DIRS = {"__MACOSX", ".git", ".venv", "node_modules"}
CSV_COLUMNS = {"created_at_utc", "id", "source", "text"}
# One or more @handles at the start, the way a reply names who it is answering.
_HANDLE_PREFIX = re.compile(r"^(?:@[A-Za-z0-9_]+)(?:\s+@[A-Za-z0-9_]+)*(?:\s+|$)")
_TCO_LINK = re.compile(r"https?://t\.co/\w+", re.IGNORECASE)
_ONLY_LINK = re.compile(r"^(?:https?://\S+|www\.\S+)$", re.IGNORECASE)
_MAX_RATE_LIMIT_SLEEP = 20 * 60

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


@dataclass(slots=True)
class ParentHit:
    """What a reply tweet pointed at. Both fields empty means we looked and found none."""

    parent_id: str | None
    parent_text: str | None


class RateLimited(RuntimeError):
    """The X API asked us to stop. `resolved` is the lookups finished before the stop."""

    def __init__(self, message: str, resolved: dict[str, ParentHit]) -> None:
        super().__init__(message)
        self.resolved = resolved


@dataclass
class IngestResult:
    records: list[Record]
    skipped_retweets: int = 0
    skipped_empty: int = 0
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
    """Fetch posts from X API v2 (`GET /2/tweets`). Token stays in the environment.

    Requests are batched (100 ids, the API maximum). A 429 waits until the reset
    time when that wait is short, and otherwise raises RateLimited so the caller
    can save what it has and resume later.
    """

    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://api.x.com",
        client: httpx.Client | None = None,
        batch_size: int = 100,
        max_rate_limit_retries: int = 3,
        sleep: Callable[[float], None] | None = None,
        now: Callable[[], float] | None = None,
    ) -> None:
        if not token:
            raise RuntimeError("X_BEARER_TOKEN is not set; cannot fetch parent posts")
        if batch_size < 1 or batch_size > 100:
            raise ValueError("batch_size must be from 1 to 100")
        self.token = token
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.batch_size = batch_size
        self.max_rate_limit_retries = max_rate_limit_retries
        self._sleep = sleep or time.sleep
        self._now = now or time.time
        self._pause_message: str | None = None
        self.notices: list[str] = []

    def fetch(self, status_ids: list[str]) -> dict[str, str]:
        """Return status id -> text for ids whose post text we could read."""
        found: dict[str, str] = {}
        if not status_ids:
            return found
        try:
            for payload in self._batches(status_ids, expansions=False):
                for tweet in payload.get("data", []):
                    text = _api_tweet_text(tweet)
                    tweet_id = str(tweet.get("id") or "")
                    if tweet_id and text:
                        found[tweet_id] = text
        except RateLimited as exc:
            # Archive parent ids can be retried next run; keep the texts we have.
            self.notices.append(str(exc))
            return found
        return found

    def lookup_reply_parents(
        self,
        reply_ids: list[str],
        *,
        on_batch: Callable[[dict[str, ParentHit]], None] | None = None,
    ) -> dict[str, ParentHit]:
        """Resolve replied-to posts from the reply tweet ids themselves.

        A hit with empty parent_id and parent_text means the tweet was read and
        it is not a reply, or the parent is gone. Those ids should not be retried.
        """
        resolved: dict[str, ParentHit] = {}
        if not reply_ids:
            return resolved
        try:
            for payload in self._batches(reply_ids, expansions=True):
                batch = _parse_reply_parents(payload)
                resolved.update(batch)
                if on_batch and batch:
                    on_batch(batch)
        except RateLimited as exc:
            exc.resolved = {**resolved, **exc.resolved}
            raise
        return resolved

    def _batches(self, status_ids: list[str], *, expansions: bool):
        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=30.0)
        ordered = list(status_ids)
        try:
            for start in range(0, len(ordered), self.batch_size):
                batch = ordered[start : start + self.batch_size]
                params = {
                    "ids": ",".join(batch),
                    "tweet.fields": "text,note_tweet,referenced_tweets",
                }
                if expansions:
                    params["expansions"] = "referenced_tweets.id"
                yield self._get_json(client, params)
                if self._pause_message and start + self.batch_size < len(ordered):
                    message = self._pause_message
                    self._pause_message = None
                    raise RateLimited(message, {})
                self._pause_message = None
        finally:
            if owns_client:
                client.close()

    def _get_json(self, client: httpx.Client, params: dict[str, str]) -> dict:
        waits = 0
        while True:
            response = client.get(
                f"{self.base_url}/2/tweets",
                headers={"Authorization": f"Bearer {self.token}"},
                params=params,
            )
            if response.status_code == 429:
                delay = _rate_limit_delay(response, now=self._now)
                if waits >= self.max_rate_limit_retries or delay > _MAX_RATE_LIMIT_SLEEP:
                    raise RateLimited(
                        f"X API rate limit reached (retry in {int(delay)}s)",
                        {},
                    )
                waits += 1
                self._sleep(delay)
                continue
            if response.status_code >= 400:
                detail = response.text[:300]
                raise RuntimeError(f"X API request failed ({response.status_code}): {detail}")
            remaining = response.headers.get("x-rate-limit-remaining")
            payload = response.json()
            if remaining == "0":
                delay = _rate_limit_delay(response, now=self._now)
                if delay <= _MAX_RATE_LIMIT_SLEEP:
                    self._sleep(delay)
                else:
                    self._pause_message = f"X API rate limit reached (retry in {int(delay)}s)"
            return payload


def ingest_path(
    path: Path,
    *,
    parent_fetcher: ParentFetcher | None = None,
    parent_cache: Path | None = None,
) -> IngestResult:
    """Ingest a file, directory, or zip. Returns records; does not write them."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            _safe_extract(path, dest)
            return _ingest_files(
                _walk_files(dest),
                root=dest,
                parent_fetcher=parent_fetcher,
                parent_cache=parent_cache,
            )
    if path.is_file():
        return _ingest_files(
            [path],
            root=path.parent,
            parent_fetcher=parent_fetcher,
            parent_cache=parent_cache,
        )
    return _ingest_files(
        _walk_files(path),
        root=path,
        parent_fetcher=parent_fetcher,
        parent_cache=parent_cache,
    )


def parse_date(value: str | None) -> str | None:
    """Normalize Twitter, ISO, or YYYY-MM-DD dates to UTC ISO 8601.

    Aware timestamps are converted to UTC before they are stored. Retrieval,
    holdout, and export compare these strings, and mixed offsets do not sort
    in chronological order.
    """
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
    else:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.isoformat()


def is_before(stamp: str | None, cutoff: str) -> bool:
    """True when `stamp` is missing or strictly earlier than `cutoff`.

    Both sides are parsed as instants, so `Z` and `+00:00` for the same moment
    compare equal. An unparseable cutoff is rejected.
    """
    if stamp is None:
        return True
    right = parse_date(cutoff)
    if right is None:
        raise ValueError(f"invalid cutoff timestamp {cutoff!r}")
    left = parse_date(stamp)
    if left is None:
        return stamp < right
    return left < right


def _ingest_files(
    files: list[Path],
    *,
    root: Path,
    parent_fetcher: ParentFetcher | None,
    parent_cache: Path | None = None,
) -> IngestResult:
    result = IngestResult(records=[])
    archives = [path for path in files if _is_tweet_archive(path)]
    spreadsheets = [path for path in files if _is_tweet_csv(path)]
    prose = [path for path in files if path.suffix.lower() in PROSE_SUFFIXES]
    result.files = len(archives) + len(spreadsheets) + len(prose)
    for path in files:
        if path.suffix.lower() == ".csv" and path not in spreadsheets:
            result.warnings.append(
                f"{_relative(path, root)}: csv header is not a tweet export, skipped"
            )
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
    for note in getattr(parent_fetcher, "notices", []):
        result.warnings.append(str(note))
    for path in spreadsheets:
        source = _relative(path, root)
        try:
            result.records.extend(_records_from_csv(path, source, result))
        except (OSError, csv.Error, UnicodeError) as exc:
            result.warnings.append(f"{source}: {exc}")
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
    _fill_reply_parents(result, parent_fetcher, parent_cache)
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
        raw = extract_tweet_text(tweet)
        text = normalize_status_text(raw)
        status_id = str(tweet.get("id_str") or tweet.get("id") or "").strip()
        if not status_id:
            result.warnings.append(f"{source}: tweet missing id, skipped")
            continue
        if not text:
            result.skipped_empty += 1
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
        # Archive replies are marked by in_reply_to. A leading @handle is the same
        # signal the CSV export has, so a mention-reply without that field still counts.
        kind = "reply" if parent_id or starts_with_handles(extract_tweet_text(tweet)) else "post"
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


def starts_with_handles(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped.startswith("RT @"):
        return False
    return _HANDLE_PREFIX.match(stripped) is not None


def normalize_status_text(raw: str) -> str | None:
    """Strip leading @handles and t.co links. None when nothing meaningful is left."""
    text = _HANDLE_PREFIX.sub("", html.unescape(raw).strip(), count=1).strip()
    lines: list[str] = []
    for line in text.splitlines():
        line = _TCO_LINK.sub("", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line or _ONLY_LINK.match(line):
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return None
    return cleaned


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


def _records_from_csv(path: Path, source: str, result: IngestResult) -> list[Record]:
    records: list[Record] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = {(name or "").strip() for name in (reader.fieldnames or [])}
        if not CSV_COLUMNS.issubset(names):
            result.warnings.append(f"{source}: csv header is not a tweet export, skipped")
            return []
        for row in reader:
            raw = (row.get("text") or "").strip()
            status_id = (row.get("id") or "").strip()
            if not status_id:
                result.warnings.append(f"{source}: csv row missing id, skipped")
                continue
            if raw.startswith("RT @"):
                result.skipped_retweets += 1
                continue
            is_reply = starts_with_handles(raw)
            text = normalize_status_text(raw)
            if not text:
                result.skipped_empty += 1
                continue
            origin = (row.get("source") or "").strip() or None
            records.append(
                Record(
                    id=f"x:{status_id}",
                    type="reply" if is_reply else "post",
                    date=parse_date(row.get("created_at_utc")),
                    length=len(text),
                    source=source,
                    text=text,
                    origin=origin,
                )
            )
    return records


def _fill_reply_parents(
    result: IngestResult,
    parent_fetcher: ParentFetcher | None,
    parent_cache: Path | None,
) -> None:
    """Look up CSV replies by their own tweet id. Archive replies already have a parent id."""
    pending: list[str] = []
    by_status: dict[str, Record] = {}
    for record in result.records:
        if record.type != "reply" or record.parent_text or record.parent_id:
            continue
        if not record.id.startswith("x:"):
            continue
        status_id = record.id[2:]
        by_status[status_id] = record
        pending.append(status_id)
    if not pending:
        return
    cache = _load_parent_cache(parent_cache) if parent_cache else {}
    still_needed = [status_id for status_id in pending if status_id not in cache]
    lookup = getattr(parent_fetcher, "lookup_reply_parents", None)
    if lookup and still_needed:

        def remember(batch: dict[str, ParentHit]) -> None:
            cache.update(batch)
            if parent_cache:
                _save_parent_cache(parent_cache, cache)

        try:
            found = lookup(still_needed, on_batch=remember)
            cache.update(found)
        except RateLimited as exc:
            cache.update(exc.resolved)
            left = len([status_id for status_id in still_needed if status_id not in cache])
            where = f" Cache: {parent_cache}." if parent_cache else ""
            result.warnings.append(
                f"{exc} {left} reply lookups left; re-run with --fetch-parents to continue.{where}"
            )
        except Exception as exc:
            result.warnings.append(f"parent fetch failed: {exc}")
        if parent_cache:
            _save_parent_cache(parent_cache, cache)
    for status_id, record in by_status.items():
        hit = cache.get(status_id)
        if hit is None:
            result.unresolved_parents += 1
            continue
        record.parent_id = hit.parent_id
        record.parent_text = html.unescape(hit.parent_text) if hit.parent_text else None
        if not hit.parent_text:
            result.unresolved_parents += 1


def _load_parent_cache(path: Path) -> dict[str, ParentHit]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a JSON object of reply id -> parent")
    loaded: dict[str, ParentHit] = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            continue
        parent_id = value.get("parent_id")
        parent_text = value.get("parent_text")
        loaded[str(key)] = ParentHit(
            parent_id=str(parent_id) if parent_id else None,
            parent_text=str(parent_text) if parent_text else None,
        )
    return loaded


def _save_parent_cache(path: Path, cache: dict[str, ParentHit]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: {"parent_id": hit.parent_id, "parent_text": hit.parent_text}
        for key, hit in sorted(cache.items())
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _parse_reply_parents(payload: dict) -> dict[str, ParentHit]:
    included: dict[str, str] = {}
    includes = payload.get("includes") or {}
    for tweet in includes.get("tweets") or []:
        if not isinstance(tweet, dict):
            continue
        tweet_id = str(tweet.get("id") or "")
        text = _api_tweet_text(tweet)
        if tweet_id and text:
            included[tweet_id] = text
    found: dict[str, ParentHit] = {}
    for tweet in payload.get("data") or []:
        if not isinstance(tweet, dict):
            continue
        reply_id = str(tweet.get("id") or "")
        if not reply_id:
            continue
        parent_id = _replied_to_id(tweet)
        parent_text = included.get(parent_id) if parent_id else None
        found[reply_id] = ParentHit(parent_id, parent_text)
    for error in payload.get("errors") or []:
        if not isinstance(error, dict):
            continue
        missing = str(error.get("resource_id") or error.get("value") or "")
        if missing and missing not in found:
            found[missing] = ParentHit(None, None)
    return found


def _replied_to_id(tweet: dict) -> str | None:
    for reference in tweet.get("referenced_tweets") or []:
        if not isinstance(reference, dict):
            continue
        if reference.get("type") == "replied_to" and reference.get("id"):
            return str(reference["id"])
    return None


def _rate_limit_delay(response: httpx.Response, *, now: Callable[[], float]) -> float:
    retry_after = response.headers.get("retry-after")
    if retry_after:
        try:
            return max(1.0, float(retry_after))
        except ValueError:
            pass
    reset = response.headers.get("x-rate-limit-reset")
    if reset:
        try:
            return max(1.0, float(reset) - now() + 1.0)
        except ValueError:
            pass
    return 15.0 * 60


def _is_tweet_csv(path: Path) -> bool:
    if path.suffix.lower() != ".csv":
        return False
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), None)
    except (OSError, UnicodeError, csv.Error):
        return False
    if not header:
        return False
    return CSV_COLUMNS.issubset({cell.strip() for cell in header})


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
