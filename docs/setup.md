# Setup Director Indra after cloning

This guide starts from a fresh clone of:

```text
https://github.com/agasth/Ai_FlimMaker_Tutor
```

The original machine was an Apple M1 MacBook Pro with 16 GB of memory. The same project can run on macOS, Linux, or Windows. Speed changes with the device. The behavior stays the same when the steps below are followed: local Ollama models, the same PDF, a rebuilt book index, and the Streamlit chat.

Everything runs on the device. There is no cloud model and no API key.

---

## 1. What the clone contains

Git stores the program. It does not store the book, the extracted book text, or the local search files.

### Included in the repository

| Path | Role |
| --- | --- |
| `app.py` | Streamlit chat window |
| `src/` | Ingest, cleaning, chunking, indexing, retrieval, and chat |
| `requirements.txt` | Python libraries |
| `eval/golden_questions.json` | 26 retrieval checks |
| `docs/setup.md` | This setup guide |
| `docs/learn.md` | Beginner explanation of how the system works |
| `README.md` | Short project summary |
| `book/.gitkeep` | Empty folder placeholder for the PDF |

### Left out of the repository

These files are ignored by git. A clone will not contain them. Each device creates or supplies them locally.

| Path | Why it is absent | What the new device does |
| --- | --- | --- |
| `book/The_Anatomy_of_Story_-_John_Truby.pdf` | The book is copyrighted and stays with the person who owns a copy | Copy the PDF into `book/` with this exact filename |
| `data/processed/pages.json` | Cleaned full-book text | Created by ingest |
| `data/processed/parents.json` | Parent chunks | Created by chunking |
| `data/processed/children.json` | Child chunks | Created by chunking |
| `data/chroma/` | Vector database | Created by indexing |
| `data/bm25.pkl` | Keyword index and cached parent embeddings | Created by indexing |
| `data/page_images/` | Rendered page images used for vision transcription | Created during ingest |
| `data/models/` | Unused reranker download from development | Not required |
| `eval/hit_at_6.json` | Local eval report | Created by `python3 -m eval.run_eval` |
| `.venv/`, `__pycache__/`, `.DS_Store` | Machine-local files | Created as needed |

The original Mac already has the processed files and the search index. A new clone does not. The new device must place the PDF, then run the pipeline once. After that, day-to-day use is the same as the original machine.

Only use a PDF that you have the right to keep on that device.

---

## 2. What the finished system does

Director Indra is a local RAG chatbot for *The Anatomy of Story* by John Truby.

RAG means the chat model does not memorize the book. On every question the program:

1. searches the rebuilt book index
2. keeps the best passages
3. asks the local chat model to answer from those passages
4. cites chapter, section, and pages

Live models:

| Model | Job | Command | Approximate download |
| --- | --- | --- | --- |
| `qwen3.5:4b` | Writes answers and transcribes image-only pages | `ollama pull qwen3.5:4b` | 4.0 GB |
| `qwen3-embedding:0.6b` | Embeds chunks and reranks retrieved parents | `ollama pull qwen3-embedding:0.6b` | 639 MB |

Ollama 0.40 has no rerank endpoint. Live reranking uses `qwen3-embedding:0.6b` cosine similarity, plus a small word-overlap boost and a chapter boost. The separate reranker models from development are not required.

---

## 3. Device requirements

### Original reference machine

- Apple M1
- 16 GB unified memory
- macOS
- Ollama 0.40.25
- Python 3.12.4
- `qwen3.5:4b` generated about 13.5 tokens per second with thinking off and an 8k context

### Minimum for any device

| Item | Minimum | Recommended |
| --- | --- | --- |
| Memory | 16 GB | 16 GB or more |
| Free disk before setup | 15 GB | 20 GB or more |
| Python | 3.12 | 3.12 |
| Ollama | A current release that can pull the two models | 0.40 or newer |

8 GB machines may start the models and then slow down or fail when chat and embeddings are both loaded. 16 GB is the practical minimum.

Ollama can use Apple Silicon, many NVIDIA or AMD GPUs, or the CPU. A GPU or Apple Silicon is faster. A CPU-only Linux or Windows PC can still run the project, but answers and the first vision ingest will be slower.

The text cleaner looks for a system word list at `/usr/share/dict/words`, then `/usr/share/dict/web2`, then `/usr/dict/words`. macOS normally has the first path. Many Linux installs need the `words` package. Windows often has no system word list. The cleaner still runs, using its built-in story words, but PDF repair is closer to the original Mac when a word list is present.

---

## 4. Clone the repository

Install Git first if the device does not have it.

macOS:

```bash
git --version
```

If Git is missing, install the Xcode Command Line Tools:

```bash
xcode-select --install
```

Linux, Debian or Ubuntu:

```bash
sudo apt update
sudo apt install -y git
```

Windows: install Git from [https://git-scm.com](https://git-scm.com), then open PowerShell or Git Bash.

Clone:

```bash
git clone https://github.com/agasth/Ai_FlimMaker_Tutor.git
cd Ai_FlimMaker_Tutor
```

Stay in this project folder for every later command.

---

## 5. Put the book in place

Create the folder if needed, then copy the PDF to this exact path:

```text
book/The_Anatomy_of_Story_-_John_Truby.pdf
```

macOS or Linux:

```bash
mkdir -p book
cp "/path/to/The_Anatomy_of_Story_-_John_Truby.pdf" "book/The_Anatomy_of_Story_-_John_Truby.pdf"
ls -lh "book/The_Anatomy_of_Story_-_John_Truby.pdf"
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path book
Copy-Item "C:\path\to\The_Anatomy_of_Story_-_John_Truby.pdf" "book\The_Anatomy_of_Story_-_John_Truby.pdf"
Get-Item "book\The_Anatomy_of_Story_-_John_Truby.pdf"
```

The original PDF is about 7.0 MB and 523 pages. The filename is hard-coded in `src/config.py`. A different name will not be found.

---

## 6. Install Python 3.12

### macOS

The original app used:

```text
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12
```

Check the interpreter:

```bash
python3 -V
which python3
```

It must print Python 3.12 or newer. Some Macs still point `python3` at the older system Python 3.9. If that happens, use `python3.12` in every command below.

### Linux

Debian or Ubuntu:

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip
python3.12 -V
```

If the distribution package is named `python3`, confirm it is 3.12 or newer.

Install a word list so PDF repair can match the Mac more closely:

```bash
sudo apt install -y wbritish || sudo apt install -y wamerican || sudo apt install -y words
ls -l /usr/share/dict/words
```

### Windows

Install Python 3.12 from [https://www.python.org/downloads/](https://www.python.org/downloads/). Enable **Add python.exe to PATH**.

In PowerShell:

```powershell
py -3.12 -V
```

On Windows, use `py -3.12` wherever this guide says `python3`.

Create a virtual environment. This keeps the project libraries separate from other Python installs.

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -V
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.12 -V
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

After activation, the prompt usually starts with `(.venv)`.

---

## 7. Install and start Ollama

Install Ollama from [https://ollama.com](https://ollama.com).

- macOS: download the Mac app and open it
- Linux: use the install command on the Ollama download page
- Windows: download and run the Windows installer

Confirm the server:

macOS or Linux:

```bash
ollama --version
curl -sS http://127.0.0.1:11434/api/tags
```

Windows PowerShell:

```powershell
ollama --version
curl.exe -sS http://127.0.0.1:11434/api/tags
```

If the local address does not answer, start the Ollama app. On Linux you can also run:

```bash
ollama serve
```

Leave Ollama running. Ingest, indexing, evaluation, and chat all call `http://127.0.0.1:11434`.

Pull the two live models:

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
ollama list
```

Both names must appear in `ollama list`.

Optional chat check:

```bash
ollama run qwen3.5:4b "Reply with the single word ready."
```

Leave that chat with `/bye`.

---

## 8. Install the Python libraries

From the project root, with the virtual environment active:

macOS or Linux:

```bash
python3 -m pip install -r requirements.txt
python3 -c "import pymupdf, chromadb, streamlit, tiktoken, numpy, ollama, rank_bm25; print('imports ok')"
```

Windows PowerShell:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -c "import pymupdf, chromadb, streamlit, tiktoken, numpy, ollama, rank_bm25; print('imports ok')"
```

| Package | Role |
| --- | --- |
| `pymupdf` | Open the PDF, extract text, render page images |
| `tiktoken` | Count tokens with `cl100k_base` |
| `chromadb` | Store child embeddings in `data/chroma/` |
| `rank-bm25` | Keyword search |
| `ollama` | Talk to the local Ollama server |
| `streamlit` | Chat window |
| `numpy` | Numeric support used by the stack |

The original Mac used `rank-bm25` 0.2.2, `ollama` 0.6.5, `chromadb` 1.5.9, `streamlit` 1.69.0, `tiktoken` 0.8.0, and `numpy` 1.26.4. Newer compatible versions are acceptable if the checks in section 11 pass.

---

## 9. Build the knowledge base on this device

A clone has no book index. Build it once after the PDF, Python libraries, and Ollama models are ready.

macOS or Linux:

```bash
python3 -m src.pipeline
```

Windows PowerShell:

```powershell
py -3.12 -m src.pipeline
```

That command runs three stages:

1. `python3 -m src.ingest`
2. `python3 -m src.chunk`
3. `python3 -m src.index`

### Ingest

Ingest opens the PDF, repairs damaged text, and writes `data/processed/pages.json`.

The Calibre PDF often splits words. The cleaner removes the `oceanofpdf.com` watermark, rejoins hyphenated line breaks, and repairs splits such as `storytel er` back to `storyteller`.

Some pages are images. If a page has no text, or very little text plus images, ingest renders the page and asks `qwen3.5:4b` to transcribe it. The original successful ingest produced:

- 523 pages
- 39 pages taken from vision
- about 134,506 words after cleaning

The original vision pages were:

```text
1, 2, 3, 122, 323,
423, 424, 425, 426, 427,
430 through 443,
453 through 467
```

Page 94 is a blank watermark page. A short result there is expected.

The vision pass is the slow step. Keep the device plugged in, keep Ollama running, and do not close the terminal. Ingest writes `pages.json` as it goes. If the run stops, start `python3 -m src.ingest` again. Finished vision pages are reused.

A new device may transcribe a few image pages with slightly different wording. The page count, chapter map, and later retrieval checks are the practical match to the original machine.

### Chunk and index

Chunking writes:

- `data/processed/parents.json`
- `data/processed/children.json`

The original machine produced 251 parents and 589 children. Parents are the passages the chatbot answers from. Children are the smaller search pieces. Parent size is about 800 to 1400 tokens. Child size is about 400 tokens, with 60 tokens of overlap.

Indexing then:

- embeds every child with `qwen3-embedding:0.6b`
- stores those vectors in `data/chroma/`
- embeds every parent once
- writes the keyword index and parent embeddings to `data/bm25.pkl`

A successful index ends with a line like:

```text
Indexed 589 children and 251 parents
```

If ingest and chunking already finished and only the search files are missing, run:

```bash
python3 -m src.index
```

---

## 10. Start the chat

macOS or Linux:

```bash
streamlit run app.py
```

Windows PowerShell:

```powershell
py -3.12 -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

The page title is Director Indra. Ask a teaching question, or ask it to apply a technique to your own premise, characters, plot, or scenes.

A grounded answer should explain the book idea, cite chapter, section, and pages, and show the retrieved passages in the expander.

A useful first check:

```text
What is a designing principle?
```

The original run answered from Chapter 2 and cited pages 30-31. Then ask:

```text
Give me one example from the book.
```

The follow-up should stay on designing principle. Short follow-ups reuse the previous question during retrieval.

Stop the server with `Ctrl+C`.

The next day, start Ollama if needed, activate the virtual environment, and run the Streamlit command again. Rebuild the pipeline only when the PDF or the processed chunks change.

---

## 11. Prove the new device matches the original behavior

Run these checks from the project root, with Ollama running and the virtual environment active.

### 11.1 File counts

macOS or Linux:

```bash
python3 -c "
import json
pages = json.load(open('data/processed/pages.json'))
parents = json.load(open('data/processed/parents.json'))
children = json.load(open('data/processed/children.json'))
vision = [page['page'] for page in pages if page.get('source') == 'vision']
print('pages', len(pages))
print('vision', len(vision))
print('parents', len(parents))
print('children', len(children))
"
```

Windows PowerShell:

```powershell
py -3.12 -c "import json; pages=json.load(open('data/processed/pages.json')); parents=json.load(open('data/processed/parents.json')); children=json.load(open('data/processed/children.json')); vision=[page['page'] for page in pages if page.get('source')=='vision']; print('pages', len(pages)); print('vision', len(vision)); print('parents', len(parents)); print('children', len(children))"
```

Expected on the original machine:

```text
pages 523
vision 39
parents 251
children 589
```

A fresh ingest on another device should still report 523 pages. Vision count should be near 39. Parent and child counts can move by a small amount if vision wording changes, because chunk boundaries follow the cleaned text.

Confirm the local search files exist.

macOS or Linux:

```bash
ls -lh data/bm25.pkl data/chroma data/processed
```

Windows PowerShell:

```powershell
Get-ChildItem data\bm25.pkl, data\chroma, data\processed
```

### 11.2 Retrieval score

```bash
python3 -m eval.run_eval
```

Windows:

```powershell
py -3.12 -m eval.run_eval
```

This writes `eval/hit_at_6.json`. The original machine scored:

```text
Hit@6 26/26
```

Each printed line should say `HIT`. If the score is lower, the usual causes are a missing index, the wrong embedding model, a missing PDF, or an ingest that skipped the vision pages.

### 11.3 One chat answer

In the Streamlit page, ask the designing-principle question. The answer should cite the book. If it talks about story craft and never names a chapter or page, retrieval is not using the indexed book.

---

## 12. Exact runtime settings

These values are already in the code. Leave them unchanged if the goal is to match the original device.

| Setting | Value | Where |
| --- | --- | --- |
| Chat model | `qwen3.5:4b` | `src/config.py` |
| Embedding model | `qwen3-embedding:0.6b` | `src/config.py` |
| Thinking | off | `src/ollama_client.py` |
| Context window | 8192 | `src/config.py` |
| Chat temperature | 0.3 by default | `src/ollama_client.py` |
| Vision temperature | 0.0 | `src/ollama_client.py` |
| Dense hits | 12 | `src/config.py` |
| BM25 hits | 12 | `src/config.py` |
| Fused candidates | 20 | `src/config.py` |
| Final parents kept | 6 | `src/config.py` |
| Rerank floor | 0.25 | `src/config.py` |
| Context character budget | 12000 | `src/config.py` |
| Chroma collection | `anatomy_of_story` | `src/config.py` |
| PDF path | `book/The_Anatomy_of_Story_-_John_Truby.pdf` | `src/config.py` |

Chapter page ranges:

| Chapter | Title | Pages |
| --- | --- | --- |
| 1 | Story Space / Story Time | 6-20 |
| 2 | Premise | 21-46 |
| 3 | Seven Key Story Structure Steps | 47-68 |
| 4 | Character | 69-131 |
| 5 | Moral Argument | 132-175 |
| 6 | Story World | 176-263 |
| 7 | Symbol Web | 264-307 |
| 8 | Plot | 308-427 |
| 9 | Scene Weave | 428-467 |
| 10 | Scene Construction and Symphonic Dialogue | 468-518 |
| 11 | The Never-Ending Story | 519-523 |

Pages 1-5 are front matter. Retrieval drops chapter 0 so those pages do not crowd out the lessons.

---

## 13. Command summary

### macOS or Linux

```bash
git clone https://github.com/agasth/Ai_FlimMaker_Tutor.git
cd Ai_FlimMaker_Tutor

# Copy the PDF to book/The_Anatomy_of_Story_-_John_Truby.pdf

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b

python3 -m src.pipeline
python3 -m eval.run_eval
streamlit run app.py
```

### Windows PowerShell

```powershell
git clone https://github.com/agasth/Ai_FlimMaker_Tutor.git
cd Ai_FlimMaker_Tutor

# Copy the PDF to book\The_Anatomy_of_Story_-_John_Truby.pdf

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.12 -m pip install -r requirements.txt

ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b

py -3.12 -m src.pipeline
py -3.12 -m eval.run_eval
py -3.12 -m streamlit run app.py
```

---

## 14. Problems and fixes

### The clone has no PDF and no `data/processed` files

That is expected. Git ignores the book, the extracted text, and the local index. Copy the PDF into `book/`, then run the pipeline.

### Ollama is not reachable

Start Ollama, then check `http://127.0.0.1:11434/api/tags` and `ollama list`. Both live models must be listed. Run the project from a normal terminal. Some editor sandboxes block the local Ollama port.

### `python3` is 3.9, or Windows cannot find `python3`

Use Python 3.12. On Windows use `py -3.12`. Install the requirements with that same interpreter.

### The PDF is missing or misnamed

Ingest fails while opening the book. Put the file at exactly:

```text
book/The_Anatomy_of_Story_-_John_Truby.pdf
```

### Vision ingest is slow or stops

Keep Ollama running and `qwen3.5:4b` pulled. Start `python3 -m src.ingest` again. Finished vision pages are reused from `pages.json`.

### Vision fails on a page

The terminal prints `Vision transcription failed on page ...`. Confirm the chat model and the Ollama server, then rerun ingest.

### Chat cannot open the index

Streamlit or eval fails on `data/bm25.pkl` or the Chroma collection. Run:

```bash
python3 -m src.index
```

Do this again after any change to the processed chunk files.

### Eval is below 26/26

Check these in order:

1. `ollama list` shows `qwen3-embedding:0.6b`
2. the PDF is in the expected path
3. ingest wrote 523 pages and transcribed the image-only pages
4. `data/bm25.pkl` and `data/chroma/` were built on this device

### Linux text repair looks weaker than the Mac

Install a system word list and confirm `/usr/share/dict/words` exists, then rerun ingest and the rest of the pipeline.

### Windows has no `/usr/share/dict/words`

The app still runs. PDF repair uses the built-in story word list. If many split words remain, the later answers can be weaker. macOS or Linux with a word list stays closer to the original cleaning result.

### The chat window does not open

Keep the Streamlit terminal open and visit `http://localhost:8501`. If the port is busy, stop the old Streamlit process and start it again.

### Answers are slow

16 GB is the practical minimum. Close other large apps. Keep the 4B chat model. A CPU-only device will be slower than the original M1. Do not switch to a larger local model if the device has 16 GB.

### A model pull fails once

Retry the same `ollama pull` command. Large downloads can stop with a network error and succeed on the next try.

### `chroma` or `pymupdf` fails to install

Use Python 3.12 and an activated virtual environment, then upgrade pip and retry:

macOS or Linux:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Windows:

```powershell
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install -r requirements.txt
```

---

## 15. What not to install for the normal run

Do not add a cloud API key. Version 1 is local only.

Do not install Magnitude. The 4B model already fits in 16 GB.

Do not depend on these models for chat or eval:

```text
dengcao/Qwen3-Reranker-0.6B
dengcao/Qwen3-Reranker-0.6B:Q8_0
qwen3-reranker:0.6b
```

The running system uses embedding cosine scores instead.

Do not commit the PDF, `data/processed/`, `data/chroma/`, or `data/bm25.pkl`. Those files are local to each device.

---

## 16. After setup

Use `docs/learn.md` for the beginner explanation of how the pieces connect.

Day-to-day use is only:

```bash
streamlit run app.py
```

On Windows:

```powershell
py -3.12 -m streamlit run app.py
```

Rebuild the knowledge base when the PDF or the processed chunks change. Pull the two models again only if `ollama list` no longer shows them.
