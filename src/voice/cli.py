"""Command line: ingest, index, style, write, eval, export-pairs, mcp."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from voice.embed import open_embedder
from voice.evaluate import run_eval
from voice.export import export_pairs
from voice.generate import generate_drafts
from voice.ingest import IngestResult, MapFetcher, XApiParentFetcher, ingest_path
from voice.llm import llm_from_env, load_dotenv
from voice.models import write_jsonl
from voice.store import connect, index_corpus, load_records, read_meta
from voice.style import never_write_items, read_style_guide, write_style_guide


def _add_generation_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=("multiturn", "single"),
        default="multiturn",
        help="reply prompts: chat history of real pairs, or one big prompt",
    )
    parser.add_argument(
        "--prefix",
        type=int,
        default=144,
        help="fixed parent/reply pairs at the start of a multi-turn prompt",
    )
    parser.add_argument(
        "--retrieved",
        type=int,
        default=6,
        help="extra similar parent/reply pairs after the fixed prefix",
    )
    parser.add_argument(
        "--reasoning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="OpenRouter reasoning (default off for DeepSeek v4.1 Flash)",
    )
    parser.add_argument(
        "--depolish",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="clean generated replies (quotes, duplicate lines, dashes, filler lol)",
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError, FileExistsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice",
        description="Draft writing in orlie's voice from a personal corpus.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="normalize an archive, folder, or zip into JSONL")
    ingest.add_argument("path", type=Path, help="file, directory, or zip of writing")
    ingest.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/corpus.jsonl"),
        help="where to write the JSONL corpus",
    )
    ingest.add_argument(
        "--parents",
        type=Path,
        default=None,
        help="JSON object of status id -> parent text for replies whose parent is not in the archive",
    )
    ingest.add_argument(
        "--fetch-parents",
        action="store_true",
        help="fetch missing parents from the X API (needs X_BEARER_TOKEN)",
    )
    ingest.add_argument(
        "--parent-cache",
        type=Path,
        default=None,
        help="parent cache JSON; applied on its own, or used as the resume file for --fetch-parents (default: data/parent_cache.json)",
    )
    ingest.set_defaults(func=cmd_ingest)

    index = sub.add_parser("index", help="build the SQLite FTS + vector index")
    index.add_argument(
        "corpus",
        nargs="?",
        type=Path,
        default=Path("data/corpus.jsonl"),
        help="JSONL from `voice ingest`",
    )
    index.add_argument("--db", type=Path, default=None, help="SQLite file to write")
    index.add_argument(
        "--embedder",
        choices=("fastembed", "hash"),
        default="fastembed",
        help="fastembed is the local bge-small model; hash is a dependency-free stand-in",
    )
    index.set_defaults(func=cmd_index)

    style = sub.add_parser("style", help="sample the corpus and ask the LLM for style_guide.md")
    style.add_argument("--db", type=Path, default=None)
    style.add_argument("--style-guide", type=Path, default=None)
    style.add_argument("--force", action="store_true", help="overwrite an existing style guide")
    style.add_argument("--sample", type=int, default=60, help="how many pieces to show the model")
    style.set_defaults(func=cmd_style)

    write = sub.add_parser("write", help="draft options in the indexed voice")
    write.add_argument("--format", required=True, help="reply, post, or essay")
    write.add_argument("--parent", default=None, help="the post being replied to (format=reply)")
    write.add_argument("--topic", default=None, help="what the post or essay is about")
    write.add_argument("-n", type=int, default=3, help="how many options to return")
    write.add_argument(
        "--examples",
        type=int,
        default=8,
        help="how many similar corpus examples to put in the prompt (5-10)",
    )
    write.add_argument("--temperature", type=float, default=0.8)
    write.add_argument("--db", type=Path, default=None)
    write.add_argument("--style-guide", type=Path, default=None)
    write.add_argument("--verbose", action="store_true", help="print which examples were retrieved")
    _add_generation_flags(write)
    write.set_defaults(func=cmd_write)

    evaluate = sub.add_parser("eval", help="blind side-by-side of recent real replies vs drafts")
    evaluate.add_argument(
        "--holdout", type=int, default=10, help="how many recent replies to hold out"
    )
    evaluate.add_argument("--examples", type=int, default=8)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--temperature", type=float, default=0.7)
    evaluate.add_argument(
        "--out", type=Path, default=Path("eval"), help="directory for the comparison"
    )
    evaluate.add_argument("--db", type=Path, default=None)
    evaluate.add_argument("--style-guide", type=Path, default=None)
    _add_generation_flags(evaluate)
    evaluate.set_defaults(func=cmd_eval)

    export = sub.add_parser("export-pairs", help="write prompt/completion JSONL for a later LoRA")
    export.add_argument("-o", "--output", type=Path, default=Path("data/pairs.jsonl"))
    export.add_argument(
        "--before",
        default=None,
        help="drop replies dated on or after this ISO timestamp (the eval cutoff)",
    )
    export.add_argument("--db", type=Path, default=None)
    export.set_defaults(func=cmd_export)

    server = sub.add_parser("mcp", help="serve the write_like_orlie tool over stdio")
    server.set_defaults(func=cmd_mcp)
    return parser


def cmd_ingest(args: argparse.Namespace) -> int:
    fetcher = None
    if args.fetch_parents and args.parents:
        raise ValueError("pass either --fetch-parents or --parents, not both")
    cache = None
    if args.fetch_parents:
        fetcher = XApiParentFetcher(os.environ.get("X_BEARER_TOKEN", ""))
        cache = args.parent_cache or Path("data/parent_cache.json")
    elif args.parents:
        fetcher = MapFetcher.from_file(args.parents)
    if args.parent_cache and not args.fetch_parents:
        # Apply an existing cache without an X token; no network lookups happen.
        cache = args.parent_cache
    result = ingest_path(args.path, parent_fetcher=fetcher, parent_cache=cache)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if not result.records:
        raise ValueError(f"no writing found in {args.path}")
    write_jsonl(args.output, result.records)
    print(_ingest_summary(result, args.output))
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    db_path = _db(args.db)
    embedder = open_embedder(args.embedder)
    if args.embedder == "fastembed":
        print(
            f"embedding with {embedder.model_name} (first run downloads the model)", file=sys.stderr
        )
    count = index_corpus(args.corpus, db_path, embedder)
    print(f"indexed {count} records into {db_path} ({embedder.name}, {embedder.dim}-d)")
    return 0


def cmd_style(args: argparse.Namespace) -> int:
    connection = _open_db(args.db)
    try:
        records = load_records(connection)
        path = write_style_guide(
            records,
            llm_from_env(),
            _guide(args.style_guide),
            force=args.force,
            sample_size=args.sample,
        )
    finally:
        connection.close()
    print(f"wrote {path}")
    guide = path.read_text(encoding="utf-8")
    if not never_write_items(guide):
        print("warning: style guide has no '## Never write' bullet list", file=sys.stderr)
    print("edit the guide by hand before drafting.")
    return 0


def cmd_write(args: argparse.Namespace) -> int:
    connection = _open_db(args.db)
    try:
        embedder = _embedder_for(connection)
        drafts = generate_drafts(
            connection,
            embedder,
            llm_from_env(),
            style_guide=read_style_guide(_guide(args.style_guide)),
            format=args.format,
            topic=args.topic,
            parent=args.parent,
            n=args.n,
            examples=args.examples,
            temperature=args.temperature,
            mode=args.mode,
            prefix_size=args.prefix,
            retrieved=args.retrieved,
            depolish=args.depolish,
            reasoning=args.reasoning,
        )
    finally:
        connection.close()
    if args.mode == "single" and len(drafts.examples) < args.examples:
        print(
            f"warning: only {len(drafts.examples)} similar examples (wanted {args.examples})",
            file=sys.stderr,
        )
    if args.verbose:
        ids = ", ".join(record.id for record in drafts.examples) or "(none)"
        print(f"examples: {ids}", file=sys.stderr)
    if len(drafts.options) < args.n:
        print(
            f"warning: model returned {len(drafts.options)} options, wanted {args.n}",
            file=sys.stderr,
        )
    print("\n---\n".join(drafts.options))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    connection = _open_db(args.db)
    try:
        embedder = _embedder_for(connection)
        result = run_eval(
            connection,
            embedder,
            llm_from_env(),
            style_guide=read_style_guide(_guide(args.style_guide)),
            out_dir=args.out,
            holdout_n=args.holdout,
            examples=args.examples,
            seed=args.seed,
            temperature=args.temperature,
            mode=args.mode,
            prefix_size=args.prefix,
            retrieved=args.retrieved,
            depolish=args.depolish,
            reasoning=args.reasoning,
        )
    finally:
        connection.close()
    if result["skipped_no_parent"]:
        print(
            f"skipped {result['skipped_no_parent']} replies with no parent text; "
            "eval only compares replies whose parent post is known"
        )
    print(f"held out {result['holdout']} replies dated on or after {result['cutoff']}")
    print(f"comparison: {result['comparison']}")
    print(f"answer key: {result['answer_key']}")
    print("export training pairs with: voice export-pairs --before " + result["cutoff"])
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    connection = _open_db(args.db)
    try:
        counts = export_pairs(connection, args.output, before=args.before)
    finally:
        connection.close()
    print(f"exported {counts['exported']} pairs to {args.output}")
    if counts["skipped_cutoff"]:
        print(f"skipped {counts['skipped_cutoff']} replies dated on or after {args.before}")
    if counts["skipped_no_parent"]:
        print(
            f"skipped {counts['skipped_no_parent']} replies with no parent text; "
            "they stay in the index as style examples and are left out of this export"
        )
    return 0


def cmd_mcp(_args: argparse.Namespace) -> int:
    from voice.mcp_server import main as serve

    serve()
    return 0


def _db(value: Path | None) -> Path:
    if value is not None:
        return value
    return Path(os.environ.get("VOICE_DB", "data/voice.db"))


def _guide(value: Path | None) -> Path:
    if value is not None:
        return value
    return Path(os.environ.get("VOICE_STYLE_GUIDE", "style_guide.md"))


def _open_db(value: Path | None):
    path = _db(value)
    if not path.exists():
        raise FileNotFoundError(f"index not found at {path}. Run `voice index` first.")
    return connect(path)


def _embedder_for(connection):
    meta = read_meta(connection)
    return open_embedder(meta["embedder"], model_name=meta.get("model"))


def _ingest_summary(result: IngestResult, output: Path) -> str:
    counts: dict[str, int] = {}
    for record in result.records:
        counts[record.type] = counts.get(record.type, 0) + 1
    breakdown = ", ".join(f"{counts[kind]} {kind}" for kind in sorted(counts))
    return (
        f"ingested {len(result.records)} records ({breakdown}) from {result.files} files; "
        f"skipped {result.skipped_retweets} retweets; "
        f"skipped {result.skipped_empty} empty or link-only posts; "
        f"{result.unresolved_parents} replies missing parent text "
        f"(kept as style examples); "
        f"wrote {output}"
    )
