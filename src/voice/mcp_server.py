"""stdio MCP server. Exposes one tool, `write_like_orlie`."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from voice.embed import open_embedder
from voice.generate import generate_drafts, normalize_format
from voice.llm import llm_from_env, load_dotenv
from voice.store import connect, read_meta
from voice.style import read_style_guide

mcp = MCPServer(
    "voice",
    instructions=(
        "Draft short writing in orlie's voice. "
        "Uses the local corpus index and the edited style guide."
    ),
)


@mcp.tool()
def write_like_orlie(
    text: str,
    format: str = "reply",
    n: int = 3,
    mode: str = "multiturn",
    depolish: bool = True,
) -> str:
    """Draft text that sounds like orlie (@sunglassesface).

    format is reply, post, or essay.
    For a reply, text is the post being replied to.
    For a post or an essay, text is the topic.
    n is how many drafts to return (1-10). Drafts are separated by a line of ---.
    mode is multiturn (chat history of real replies) or single (one prompt).
    depolish removes quotes, duplicate lines, dashes, and tacked-on lol.
    """
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10:
        raise ToolError("n must be an integer from 1 to 10")
    try:
        kind = normalize_format(format)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    if not text or not text.strip():
        raise ToolError("text is empty")
    db_path = Path(os.environ.get("VOICE_DB", "data/voice.db"))
    guide_path = Path(os.environ.get("VOICE_STYLE_GUIDE", "style_guide.md"))
    if not db_path.exists():
        raise ToolError(f"index not found at {db_path}. Run `voice index` first.")
    try:
        guide = read_style_guide(guide_path)
        connection = connect(db_path)
        try:
            meta = read_meta(connection)
            embedder = open_embedder(meta["embedder"], model_name=meta.get("model"))
            llm = llm_from_env()
            drafts = generate_drafts(
                connection,
                embedder,
                llm,
                style_guide=guide,
                format=kind,
                topic=None if kind == "reply" else text,
                parent=text if kind == "reply" else None,
                n=n,
                mode=mode,
                depolish=depolish,
            )
        finally:
            connection.close()
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(str(exc)) from exc
    return "\n---\n".join(drafts.options)


def main() -> None:
    # `voice mcp` loads .env in the CLI. This entry point is `voice-mcp`.
    load_dotenv()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
