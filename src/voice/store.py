"""One SQLite file: the records, an FTS5 index, and a sqlite-vec index.

Search is hybrid. Each retriever returns a ranked id list, then reciprocal rank
fusion (k = 60) merges them. Both retrievers can be filtered by type and by an
exclusive date cutoff, which is how eval keeps held-out replies out of the prompt.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

from voice.embed import Embedder
from voice.ingest import parse_date
from voice.models import TYPES, Record, read_jsonl

# Standard RRF constant. Rank 1 contributes 1/61, rank 2 contributes 1/62, and so on.
RRF_K = 60
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "you",
    "are",
    "was",
    "but",
    "not",
    "have",
    "has",
    "from",
    "your",
    "just",
    "its",
    "it's",
    "about",
    "what",
    "when",
    "where",
    "who",
    "why",
    "how",
    "any",
    "got",
}


@dataclass(frozen=True, slots=True)
class Scored:
    record: Record
    score: float


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=5000")
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    return connection


def index_corpus(corpus: Path, db_path: Path, embedder: Embedder) -> int:
    """Rebuild `db_path` from a JSONL corpus. The finished file replaces any previous index."""
    records = _dedupe(read_jsonl(corpus))
    temporary = db_path.with_name(db_path.name + ".building")
    if temporary.exists():
        temporary.unlink()
    connection = connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        _build(connection, records, embedder)
        connection.commit()
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    connection.close()
    temporary.replace(db_path)
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(db_path) + suffix)
        sidecar.unlink(missing_ok=True)
    return len(records)


def load_records(connection: sqlite3.Connection) -> list[Record]:
    rows = connection.execute(
        """
        SELECT id, type, date, length, source, text, parent_text, parent_id, origin
        FROM documents
        ORDER BY date IS NULL, date, id
        """
    ).fetchall()
    return [_row_to_record(row) for row in rows]


def search(
    connection: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    kind: str | None = None,
    limit: int = 8,
    before: str | None = None,
    exclude_ids: set[str] | None = None,
    with_parent: bool = False,
) -> list[Scored]:
    """Hybrid search. `before` is an exclusive ISO cutoff. Missing dates stay eligible.

    `with_parent` keeps only replies whose parent text is known, so a new reply can be shown
    how he answered similar parent posts.
    """
    _check_embedder(connection, embedder)
    if before is not None:
        normalized = parse_date(before)
        if normalized is None:
            raise ValueError(f"invalid cutoff timestamp {before!r}")
        before = normalized
    if kind is not None and kind not in TYPES:
        raise ValueError(f"unknown type {kind!r}")
    exclude = exclude_ids or set()
    pool = max(limit * 5, 40) + len(exclude)
    fused = reciprocal_rank_fusion(
        [
            _fts_ids(
                connection, query, kind=kind, before=before, limit=pool, with_parent=with_parent
            ),
            _vec_ids(
                connection,
                embedder,
                query,
                kind=kind,
                before=before,
                limit=pool,
                with_parent=with_parent,
            ),
        ]
    )
    scored: list[Scored] = []
    for doc_id, score in fused:
        if doc_id in exclude:
            continue
        record = get_record(connection, doc_id)
        if record is None:
            continue
        scored.append(Scored(record, score))
        if len(scored) >= limit:
            break
    return scored


def get_record(connection: sqlite3.Connection, doc_id: str) -> Record | None:
    row = connection.execute(
        """
        SELECT id, type, date, length, source, text, parent_text, parent_id, origin
        FROM documents WHERE id = ?
        """,
        (doc_id,),
    ).fetchone()
    if row is None:
        return None
    return _row_to_record(row)


def read_meta(connection: sqlite3.Connection) -> dict[str, str]:
    try:
        rows = connection.execute("SELECT key, value FROM meta").fetchall()
    except sqlite3.OperationalError as exc:
        raise RuntimeError("database has no voice index; run `voice index`") from exc
    meta = {row["key"]: row["value"] for row in rows}
    if "embedder" not in meta:
        raise RuntimeError("database has no voice index; run `voice index`")
    return meta


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def embed_input(record: Record) -> str:
    """Replies are embedded with the parent, because that is what a new reply is queried by."""
    if record.type == "reply" and record.parent_text:
        return f"{record.parent_text}\n{record.text}"
    return record.text


def _build(connection: sqlite3.Connection, records: list[Record], embedder: Embedder) -> None:
    if embedder.dim < 1:
        raise RuntimeError("embedder reported a zero dimension")
    connection.executescript(
        """
        DROP TABLE IF EXISTS documents_fts;
        DROP TABLE IF EXISTS documents_vec;
        DROP TABLE IF EXISTS documents;
        DROP TABLE IF EXISTS meta;
        """
    )
    connection.execute(
        """
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            type TEXT NOT NULL,
            date TEXT,
            length INTEGER NOT NULL,
            source TEXT NOT NULL,
            text TEXT NOT NULL,
            parent_text TEXT,
            parent_id TEXT,
            origin TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE VIRTUAL TABLE documents_fts USING fts5(
            text,
            parent_text,
            id UNINDEXED,
            type UNINDEXED,
            date UNINDEXED,
            tokenize = 'porter unicode61'
        )
        """
    )
    # `date` is '' when unknown so `date < cutoff` keeps undated records ('' sorts first).
    # sqlite-vec metadata filters only allow comparisons, not IS NULL.
    connection.execute(
        f"""
        CREATE VIRTUAL TABLE documents_vec USING vec0(
            document_rowid INTEGER PRIMARY KEY,
            embedding float[{int(embedder.dim)}],
            type TEXT,
            date TEXT
        )
        """
    )
    vectors = embedder.embed_documents([embed_input(record) for record in records])
    if len(vectors) != len(records):
        raise RuntimeError("embedder returned a different number of vectors than records")
    for record, vector in zip(records, vectors, strict=True):
        if len(vector) != embedder.dim:
            raise RuntimeError(
                f"embedding for {record.id} has {len(vector)} dims, expected {embedder.dim}"
            )
        cursor = connection.execute(
            """
            INSERT INTO documents (id, type, date, length, source, text, parent_text, parent_id, origin)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.type,
                record.date,
                record.length,
                record.source,
                record.text,
                record.parent_text,
                record.parent_id,
                record.origin,
            ),
        )
        rowid = cursor.lastrowid
        stored_date = record.date or ""
        connection.execute(
            """
            INSERT INTO documents_fts (text, parent_text, id, type, date)
            VALUES (?, ?, ?, ?, ?)
            """,
            (record.text, record.parent_text or "", record.id, record.type, stored_date),
        )
        connection.execute(
            """
            INSERT INTO documents_vec (document_rowid, embedding, type, date)
            VALUES (?, ?, ?, ?)
            """,
            (rowid, _pack(vector), record.type, stored_date),
        )
    connection.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("embedder", embedder.name),
            ("model", embedder.model_name),
            ("dim", str(embedder.dim)),
        ],
    )


def _fts_ids(
    connection: sqlite3.Connection,
    query: str,
    *,
    kind: str | None,
    before: str | None,
    limit: int,
    with_parent: bool = False,
) -> list[str]:
    match = _fts_query(query)
    if not match:
        return []
    sql = "SELECT id FROM documents_fts WHERE documents_fts MATCH ?"
    params: list[object] = [match]
    if kind is not None:
        sql += " AND type = ?"
        params.append(kind)
    if before is not None:
        sql += " AND date < ?"
        params.append(before)
    if with_parent:
        sql += " AND parent_text != ''"
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)
    try:
        rows = connection.execute(sql, params).fetchall()
    except sqlite3.OperationalError:
        return []
    return [row["id"] for row in rows]


def _vec_ids(
    connection: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    kind: str | None,
    before: str | None,
    limit: int,
    with_parent: bool = False,
) -> list[str]:
    if not query.strip():
        return []
    vector = embedder.embed_query(query)
    if with_parent:
        return _vec_ids_with_parent(connection, vector, kind=kind, before=before, limit=limit)
    sql = """
        SELECT document_rowid, distance
        FROM documents_vec
        WHERE embedding MATCH ?
          AND k = ?
    """
    params: list[object] = [_pack(vector), int(limit)]
    if kind is not None:
        sql += " AND type = ?"
        params.append(kind)
    if before is not None:
        sql += " AND date < ?"
        params.append(before)
    sql += " ORDER BY distance"
    rows = connection.execute(sql, params).fetchall()
    ids: list[str] = []
    for row in rows:
        found = connection.execute(
            "SELECT id FROM documents WHERE rowid = ?",
            (row["document_rowid"],),
        ).fetchone()
        if found is not None:
            ids.append(found["id"])
    return ids


def _vec_ids_with_parent(
    connection: sqlite3.Connection,
    vector: list[float],
    *,
    kind: str | None,
    before: str | None,
    limit: int,
) -> list[str]:
    """Exact scan over replies with parent text. That set is small, so no ANN filter is needed."""
    sql = """
        SELECT d.id
        FROM documents AS d
        JOIN documents_vec AS v ON v.document_rowid = d.rowid
        WHERE d.parent_text IS NOT NULL AND d.parent_text != ''
    """
    params: list[object] = []
    if kind is not None:
        sql += " AND d.type = ?"
        params.append(kind)
    if before is not None:
        sql += " AND COALESCE(d.date, '') < ?"
        params.append(before)
    sql += " ORDER BY vec_distance_cosine(v.embedding, ?) LIMIT ?"
    params.extend([_pack(vector), int(limit)])
    return [row["id"] for row in connection.execute(sql, params).fetchall()]


def _fts_query(text: str) -> str:
    terms: list[str] = []
    seen: set[str] = set()
    for token in re_tokens(text):
        if len(token) < 3 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= 32:
            break
    if not terms:
        return ""
    return " OR ".join(f'"{term}"' for term in terms)


def re_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _check_embedder(connection: sqlite3.Connection, embedder: Embedder) -> None:
    meta = read_meta(connection)
    if meta.get("embedder") != embedder.name or meta.get("model") != embedder.model_name:
        raise RuntimeError(
            "this index was built with "
            f"{meta.get('embedder')}/{meta.get('model')}, not "
            f"{embedder.name}/{embedder.model_name}. Run `voice index` again."
        )
    if meta.get("dim") != str(embedder.dim):
        raise RuntimeError(
            f"this index has {meta.get('dim')}-d vectors; embedder produced {embedder.dim}"
        )


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _row_to_record(row: sqlite3.Row) -> Record:
    return Record(
        id=row["id"],
        type=row["type"],
        date=row["date"] or None,
        length=row["length"],
        source=row["source"],
        text=row["text"],
        parent_text=row["parent_text"] or None,
        parent_id=row["parent_id"] or None,
        origin=row["origin"] or None,
    )


def _dedupe(records: list[Record]) -> list[Record]:
    seen: set[str] = set()
    kept: list[Record] = []
    for record in records:
        if record.id in seen:
            continue
        seen.add(record.id)
        kept.append(record)
    return kept
