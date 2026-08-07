# Tokenizer Compare

> A web tool that tokenizes one text with any set of Hugging Face tokenizers and ranks them side by side, so model selection is decided by measured token economics instead of marketing copy.

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Transformers](https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![uv](https://img.shields.io/badge/uv-DEFF5B?logo=uv&logoColor=black)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Why this exists

**The problem.** Every billed token and every context-window slot is decided by a tokenizer the user never sees. Different models tokenize the same text into materially different token counts, which means the choice of model silently sets the cost per query and how much context can actually be used. Teams usually discover this after the first invoice, not before.

**The approach.** A single FastAPI service with one endpoint. Give it a text and N Hugging Face model IDs (or local tokenizer folders), and it returns a comparative breakdown per model — token count, chars/token, uniqueness, vocabulary size, average token length, and the actual token/ID list — rendered in a glassmorphism UI that highlights the best and worst value for every metric.

**The outcome.** The comparison table becomes a decision artifact. The metrics map directly to economics: `token_count` is the billed unit, `chars_per_token` is efficiency per character, and `vocab_size` plus `added_tokens` indicate language coverage. Models get chosen on data, before any inference is paid for.

## Optimization & impact

| What | Before | After | How |
|------|--------|-------|-----|
| Model / tokenizer selection | word-of-mouth, gut feel | ranked by measured per-metric values | comparison table with best/worst highlighting, `app.py:567` |
| Cost estimate per query | post-hoc, manual | immediate `token_count` and `chars_per_token` | `POST /tokenize`, `app.py:26` |
| Context-window planning | unclear headroom | exact tokens per model vs. characters | `token_count` / `char_count` per model, `app.py:44-46` |
| Repetitive downloads during evaluation | tokenizer reloaded per request | in-memory `tokenizer_cache`, download once | `app.py:16-23` |
| Multi-model comparison failures | one bad model aborts the run | per-model error cards, failures isolated | `app.py:55-56` |
| Cross-tokenizer comparability | `▁` / `Ġ` prefixes distort length stats | prefixes stripped before `avg_token_len` | `app.py:36` |

## How it works

```
Browser (vanilla JS, glassmorphism UI)
   │  models[] + text  →  POST /tokenize
   ▼
app.py — get_tokenizer(): local folder first, else AutoTokenizer.from_pretrained
   │        (in-memory tokenizer_cache)
   ▼
per model: token_count, chars_per_token, unique_ratio, avg/max token length,
           vocab_size, added_tokens, first 300 token/ID pairs
   │
   ▼
UI — stat pills + normalized bar + token table + comparison table
      (best green, worst dimmed)
```

Key components:

- `app.py` — single-file service (649 lines): FastAPI app plus the embedded HTML/CSS/JS UI. `POST /tokenize` (`app.py:26`) is the only API surface; `get_tokenizer()` (`app.py:16`) resolves a local folder next to `app.py` before falling back to `AutoTokenizer.from_pretrained` on Hugging Face.
- Metrics (`app.py:42`) — each model returns token and character counts, `chars_per_token`, unique token count and ratio, average and maximum token length (normalized for `▁`/`Ġ`), `vocab_size`, `added_tokens`, and up to 300 token/ID rows.
- Caching — tokenizers are downloaded once and reused across requests (`tokenizer_cache`), so repeated comparisons stay fast and don't hit the network.
- Error isolation — a model that fails to load returns its own error card while the rest of the comparison still renders.
- UI — Apple-style glassmorphism (backdrop blur + animated gradient orbs), stat pills per model, a toggleable token table with sticky header, and a comparison table where `token_count` and `avg_token_len` are ranked lower-is-better and the rest higher-is-better.

## Results / metrics

- **One response, full picture.** Each model returns `token_count`, `char_count`, `chars_per_token`, `unique_tokens`, `unique_ratio`, `avg_token_len`, `max_token_len`, `vocab_size`, `added_tokens`, and the first 300 token → ID pairs.
- **Highlighting logic.** Six core metrics are compared; `token_count` and `avg_token_len` are marked lower-is-better, everything else higher-is-better (`app.py:567`). Best and worst values are color-coded in the comparison table.
- **Honest scope.** The tool measures tokenization economics, not inference latency. The two are correlated — fewer tokens means a smaller billed input and a cheaper, faster decode — but throughput is not benchmarked here. Local-folder support means unreleased or custom tokenizers can be benchmarked without publishing them.

## Tech stack

| Category | Technology |
|----------|-----------|
| API | FastAPI + Pydantic |
| Tokenization | `transformers` AutoTokenizer, `tokenizers`, `huggingface-hub` |
| Server | uvicorn, managed via uv (Python >= 3.12) |
| UI | Vanilla JS, glassmorphism CSS (embedded in `app.py`) |

## Quick start

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000

API example:

```bash
curl -X POST http://localhost:8000/tokenize \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["meta-llama/Llama-3.1-8B", "Qwen/Qwen2.5-7B"],
    "text": "your text here"
  }'
```

The response is an array of per-model metric objects; the token/ID list is capped at 300 entries per model.

## Project structure

```
TokenizeCompare/
├── app.py          # FastAPI service + glassmorphism UI (single file, 649 lines)
├── pyproject.toml  # uv-managed dependencies (Python >= 3.12)
├── uv.lock
└── README.md
```

## Acknowledgements

- Tokenization: Hugging Face `transformers` and `tokenizers`, model artifacts served via `huggingface-hub`.

## License

MIT License. See [LICENSE](LICENSE).
