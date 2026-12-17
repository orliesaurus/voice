# voice

Drafts that sound like orlie (@sunglassesface). You give it a topic, or a post to reply to, and a format: an X reply, an X post, or an essay. It pulls similar real writing from a local corpus and writes a few options that follow a style guide you edit by hand.

Nothing here is fine-tuned. Records keep the parent post next to the real reply, and `voice export-pairs` writes those out as prompt → completion pairs for a later LoRA.

## Setup

Python 3.11 or newer, with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Replies default to [OpenRouter](https://openrouter.ai) model `deepseek/deepseek-v4.1-flash-1214`, with reasoning turned off (`"reasoning": {"enabled": false}`), which keeps them fast and cheap. `--reasoning` turns it on. `--no-reasoning` forces it off. Any other OpenAI-compatible `POST /v1/chat/completions` server still works if you change the env vars. A key is required for OpenRouter and `api.openai.com`. A local server such as Ollama can leave the key empty:

```bash
VOICE_LLM_BASE_URL=http://127.0.0.1:11434/v1
VOICE_LLM_MODEL=llama3.1
```

## Use

Put an X archive (the folder or zip that contains `data/tweets.js`), a tweet CSV export, or a folder of notes through the pipeline:

```bash
uv run voice ingest /path/to/archive -o data/corpus.jsonl --fetch-parents
uv run voice index data/corpus.jsonl
uv run voice style
# edit style_guide.md
uv run voice write --format reply --parent "the post you are replying to"
uv run voice write --format post --topic "a small opinion"
uv run voice write --format essay --topic "why that meeting should have been a sentence"
uv run voice eval --holdout 20 --out eval
uv run voice export-pairs --before <cutoff printed by eval> -o data/pairs.jsonl
uv run voice mcp
```

The first `voice index` downloads `BAAI/bge-small-en-v1.5` (a small local model, 384 dimensions). `data/`, `*.db`, `corpus/`, and `eval/` are gitignored. They hold the personal corpus.

`tests/fixtures` is a synthetic stand-in, not real posts. It is enough to see the commands run. `--embedder hash` skips the model download:

```bash
uv run voice ingest tests/fixtures -o data/corpus.jsonl --parents tests/fixtures/parents.json
uv run voice index data/corpus.jsonl --embedder hash
```

You still need an LLM for `style`, `write`, and `eval`.

## Commands

`voice ingest PATH` reads a file, a directory, or a zip and writes JSONL.

- X archive files named `tweets*.js`: strip the `window.YTD.tweets... =` prefix, drop retweets, keep `full_text`, `created_at`, and `in_reply_to_status_id_str`. When the archive includes a longer `note_tweet`, that text is stored instead, because `full_text` is the truncated copy. If the parent tweet is in the archive, its text is stored on the reply. Anything still missing can be filled with `--parents ids.json` (a JSON object of status id → text) or `--fetch-parents` (`X_BEARER_TOKEN`, `GET /2/tweets`).
- A tweet CSV whose header contains `created_at_utc`, `id`, `source`, and `text`, either as a `.csv` file or inside a zip. Quoted fields may contain commas and newlines. A row is a reply when the text starts with one or more `@handles`; those handles are removed. The CSV has no parent id, so `parent_text` stays empty unless you pass `--fetch-parents`. That looks up each reply by its own tweet id (`referenced_tweets` of type `replied_to`, plus the expanded parent). Requests go out 100 ids at a time. A 429 waits out a normal 15-minute window, and a longer freeze stops the command after writing `data/parent_cache.json`. Run the same `voice ingest ... --fetch-parents` again to continue. The `source` column (`Timeline`, or whatever else is there) is stored as `origin`. Replies that never get a parent stay in the index as style examples.
- `.md`, `.txt`, `.html`, `.docx`, and `.pdf` are read too. Docx uses paragraphs and table cells. Optional frontmatter on text files:

```yaml
---
type: reply
date: 2024-01-15
parent_text: the post being answered
---
```

Without frontmatter, a `parent_text` makes a reply, a heading or a long piece makes an essay, and a short piece makes a post.

Tweet text from the archive and the CSV drops a leading `RT @` retweet, strips leading `@handles`, strips `t.co` links, and skips the row when nothing is left or the remainder is only a link.

Every record has `type` (`reply`, `post`, `essay`, `other`), `date`, `length` (characters), `source` (where the file came from), `origin` (the CSV `source` column, when there is one), `text`, and `parent_text`.

`voice index CORPUS` rebuilds one SQLite file (`data/voice.db` by default) with the records, an FTS5 index (porter tokenizer), and a sqlite-vec index. Search merges the two lists with reciprocal rank fusion (k = 60) and can filter by type. Replies are embedded with their parent post, because that is what a new reply is queried by. `--embedder hash` is a token-hashing stand-in for tests. Do not query a hash index with the fastembed model, or the reverse. Re-run `voice index` if you switch.

`voice style` samples the corpus across types and time and asks the model for `style_guide.md`: sentence length, vocabulary, openings and closings, humor, recurring opinions, and a `## Never write` bullet list. Edit that file. The command will not overwrite it unless you pass `--force`.

`voice write` prints N options separated by a line of `---`. A reply needs `--parent`. A post or essay needs `--topic`.

Replies use a multi-turn prompt by default (`--mode multiturn`). The system message is three sentences. After it, a fixed prefix of real parent → reply pairs is sent as alternating user and assistant turns, then a few similar pairs retrieved for this parent, then the parent you are answering. The prefix is the same on every call (so OpenRouter can cache it): up to 144 pairs, stratified into short (4 words or fewer), mid (5–12), and long (more than 12) in the same proportions as the corpus. If fewer paired replies exist, it uses all of them. The retrieved tail defaults to 6 (`--retrieved`) and does not repeat the prefix. `--mode single` is the older one-prompt path: the style guide, the never-write list, and 5–10 nearest examples (`--examples`). Posts and essays always use that single prompt. If a reply has no parent-paired examples at all, generation falls back to single-turn.

Generated replies then pass through a small cleanup (`depolish_regex`) unless you pass `--no-depolish`. It strips wrapping quotes, drops a repeated line, turns em and en dashes into ` - `, removes a trailing `lol` when at least three other words remain (`lmao` stays), and drops a single trailing period on a one-sentence reply. Ellipses and multi-sentence replies keep their periods.

`voice eval` holds out the most recent dated replies that have parent text, leaving at least one older reply in the pool. Replies with no parent text are skipped, and the command says how many. It drafts one reply per parent using only older records, then writes `eval/comparison.md` (parent, then A and B, shuffled) and `eval/answer_key.json` (which letter is the real reply). The style guide on disk is used as-is. It is not regenerated from the train split, so if you built it on the full corpus it can reflect held-out writing. For a stricter check, write the guide from an older export first.

`voice export-pairs` writes JSONL shaped for a later LoRA. Replies with no parent text are skipped and counted; they remain in the index as style examples. `--before` drops replies dated on or after an ISO timestamp (the cutoff `voice eval` prints), so the holdout stays out of a training file. Undated replies are kept.

```json
{"prompt": "the parent post", "completion": "the real reply", "id": "x:1", "date": "2024-01-03T12:00:00+00:00", "source": "data/tweets.js"}
```

`voice mcp` serves one tool, `write_like_orlie`, over stdio, using the official Python MCP SDK (`mcp` 2.x, `MCPServer`). `voice-mcp` is the same entry point.

- `text`: the post being replied to, or the topic of a post or essay
- `format`: `reply`, `post`, or `essay`
- `n`: how many drafts (1–10), separated by `---`

The server reads `VOICE_DB` (default `data/voice.db`) and `VOICE_STYLE_GUIDE` (default `style_guide.md`), and it uses whichever embedder built the index.

```json
{
  "mcpServers": {
    "voice": {
      "command": "uv",
      "args": ["run", "voice", "mcp"],
      "cwd": "/absolute/path/to/voice",
      "env": {
        "VOICE_LLM_BASE_URL": "https://api.openai.com/v1",
        "VOICE_LLM_API_KEY": "set-this-locally",
        "VOICE_LLM_MODEL": "gpt-4o-mini"
      }
    }
  }
}
```

## Tests

```bash
uv run pytest
```

The tests run the fixture corpus through ingest, index, style, write, eval, export, the CLI, and the MCP tool. The LLM is mocked. Indexing uses the hash embedder, so the suite does not download a model or call the network.

## Layout

| Path | Role |
| --- | --- |
| `src/voice/ingest.py` | Archive, files, zip, optional parent fetcher |
| `src/voice/embed.py` | fastembed bge-small, and the hash stand-in |
| `src/voice/store.py` | SQLite, FTS5, sqlite-vec, reciprocal rank fusion |
| `src/voice/style.py` | Style guide and the never-write list |
| `src/voice/generate.py` | Drafts |
| `src/voice/evaluate.py` | Time holdout and the blind comparison |
| `src/voice/export.py` | Prompt/completion pairs |
| `src/voice/cli.py` | The commands above |
| `src/voice/mcp_server.py` | `write_like_orlie` |
| `tests/fixtures` | Synthetic corpus |
