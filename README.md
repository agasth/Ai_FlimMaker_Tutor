# Director Indra

Local RAG chatbot for *The Anatomy of Story*. Director Indra teaches the book and coaches your own story. Everything runs locally with Ollama.

Clone and first-run instructions for macOS, Linux, and Windows are in [docs/setup.md](docs/setup.md).

The book PDF and the extracted book text are not stored in this repository. Put your own copy of the PDF at `book/The_Anatomy_of_Story_-_John_Truby.pdf`, then rebuild the local knowledge base with `python3 -m src.pipeline`.

## Models

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

`qwen3.5:4b` is the chat and page-transcription model. `qwen3-embedding:0.6b` embeds chunks and reranks retrieved parents.

On this M1, `qwen3.5:4b` generated about 13.5 tokens/second with thinking off and an 8k context.

Ollama 0.40 does not expose a rerank endpoint, so the 0.6B embedding model reranks the fused candidates by cosine similarity, with a small lexical and chapter boost.

## Setup

```bash
python3 -m pip install -r requirements.txt
python3 -m src.pipeline
```

The first ingest repairs Calibre `ll` damage, strips watermarks, and transcribes image-only pages with `qwen3.5:4b`. That vision pass is the slow step.

You can also run the stages separately:

```bash
python3 -m src.ingest
python3 -m src.chunk
python3 -m src.index
```

## Chat

```bash
streamlit run app.py
```

Ask a teaching question, or ask Director Indra to apply a technique to your premise, characters, or scenes.

## Eval

```bash
python3 -m eval.run_eval
```

This writes Hit@6 results to `eval/hit_at_6.json`. The current golden set scores 26/26.
