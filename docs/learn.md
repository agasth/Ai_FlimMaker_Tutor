# How Director Indra Was Built

This document explains the project from scratch.

You do not need an AI background. Every important word is explained the first time it appears. After that, the same word is used again so you can learn the vocabulary of the field.

The short version:

> Director Indra is a local chatbot that reads *The Anatomy of Story* before it answers. It does not memorize the whole book inside the chat model. It searches the book, picks the most useful passages, and then writes an answer from those passages.

That pattern is called **RAG**: Retrieval-Augmented Generation.

- **Retrieval** means "find the right pages."
- **Augmented** means "give those pages to the model as extra evidence."
- **Generation** means "write the answer."

---

## 0. The problem we were solving

A normal chatbot answers from whatever it learned during training. That is dangerous for a teaching book, because:

- the model may invent a Truby term
- the model may mix this book with other screenwriting advice
- the model cannot cite a real page

This Mac also has a hard limit:

- Apple M1
- 16 GB of unified memory
- no cloud model in version 1

So the system had to be small enough to run locally, and careful enough to stay grounded in the PDF.

The book itself created two extra problems:

1. The PDF text is damaged. Words like `storyteller` were extracted as `storytel er`.
2. About 40 pages are images, especially Scene Weave pages around 423-467. A normal text extractor sees almost nothing there.

Everything below exists to solve those problems.

---

## 1. What we used

Think of the system as a small company. Each tool has one job.

### 1.1 The source material

| Thing | What it is | Where it lives |
| --- | --- | --- |
| The book PDF | *The Anatomy of Story* by John Truby, 523 pages | `book/The_Anatomy_of_Story_-_John_Truby.pdf` |
| Golden questions | 26 test questions covering all 11 chapters | `eval/golden_questions.json` |

The PDF is the only knowledge source. Director Indra is not allowed to treat the internet as the book.

### 1.2 The local AI runtime

| Thing | Role | Where we got it |
| --- | --- | --- |
| **Ollama** | A local model server. It downloads models, keeps them in memory, and answers Python requests. | Already installed on this Mac. Models come from the Ollama library. |
| **`qwen3.5:4b`** | The "brain" that writes answers. It can also look at page images and transcribe them. | Pulled with `ollama pull qwen3.5:4b`. About 4.0 GB. |
| **`qwen3-embedding:0.6b`** | Turns text into a list of numbers so similar meanings can be compared. Also used to rerank results. | Pulled with `ollama pull qwen3-embedding:0.6b`. About 639 MB. |
| **`qwen3-reranker:0.6b`** | A specialist ranking model we downloaded and installed. | Official GGUF from Hugging Face (`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`), then `ollama create`. |
| **`dengcao/Qwen3-Reranker-0.6B:Q8_0`** | A community copy of the same 0.6B reranker. | Pulled from the Ollama library after the untagged name failed. |

A **model** is a trained neural network. A 4B model has about 4 billion parameters. Bigger models are usually smarter and slower. On this 16 GB Mac, 4B was the practical size.

An **embedding** is not an answer. It is a fingerprint of meaning. "What is a premise?" and "A premise is your story in one sentence" should get similar fingerprints, even if the words are not identical.

### 1.3 Python libraries

These are listed in `requirements.txt`.

| Library | Role | Where we got it |
| --- | --- | --- |
| **PyMuPDF** (`pymupdf`) | Opens the PDF, extracts text blocks, and renders page images. | Installed with pip. |
| **tiktoken** | Counts tokens, which are the small pieces a model reads. | Installed with pip. We use the `cl100k_base` encoding as a stable length meter. |
| **ChromaDB** | A local vector database. It stores embeddings and finds nearest neighbors. | Installed with pip. Data lives in `data/chroma/`. |
| **rank-bm25** | Keyword search. Good at exact names like `Godfather` or `fake-ally`. | Installed with pip. |
| **ollama** Python client | Lets our code talk to the local Ollama server. | Installed with pip. |
| **Streamlit** | Turns the chat logic into a web page. | Installed with pip. |
| **NumPy** | Numeric helper used by the stack. | Installed with pip. |

We deliberately did **not** build on the old LangChain 0.0.249 already on this machine. That version is outdated, and a thin custom pipeline is easier to understand and debug.

### 1.4 Our own code

| File | Job |
| --- | --- |
| `src/config.py` | Paths, model names, chunk sizes, chapter page ranges. |
| `src/clean.py` | Repairs damaged PDF text. |
| `src/ingest.py` | Reads the PDF, cleans pages, transcribes image pages. |
| `src/chunk.py` | Cuts the book into parent and child chunks. |
| `src/index.py` | Embeds chunks and saves Chroma + BM25. |
| `src/rewrite.py` | Rewrites vague questions into Truby vocabulary and guesses the likely chapter. |
| `src/retrieve.py` | Hybrid search, fusion, rerank, parent expansion. |
| `src/chat.py` | Tutor/coach routing, prompt, citations, memory. |
| `src/ollama_client.py` | The only file that talks to Ollama. |
| `src/pipeline.py` | Runs ingest, then chunk, then index. |
| `app.py` | Streamlit chat window. |
| `eval/run_eval.py` | Measures whether retrieval found the right chapter and keywords. |

### 1.5 Techniques and methods

These are ideas, not products.

| Method | Plain meaning |
| --- | --- |
| **Layout-aware extraction** | Read the PDF by visual blocks, not as one smashed string. |
| **Text repair** | Fix known extraction damage before any model sees the text. |
| **Vision transcription** | If a page is an image, ask a multimodal model to type out the words. |
| **Structure detection** | Notice chapters, ALL-CAPS headings, exercises, and film titles. |
| **Parent/child chunking** | Search small pieces, but give the answer model a larger teaching unit. |
| **Dense retrieval** | Search by meaning, using embeddings. |
| **Sparse / BM25 retrieval** | Search by exact words. |
| **Hybrid retrieval** | Use both searches, because each one misses things the other catches. |
| **Reciprocal Rank Fusion (RRF)** | Merge two ranked lists without trusting either score scale. |
| **Reranking** | Re-score the shortlist so the best passage rises to the top. |
| **Query rewrite** | Turn "villain" into Truby's word, "opponent". |
| **Chapter hints** | If the question is about scene weave, gently prefer Chapter 9. |
| **Grounded generation** | The chat model must answer from retrieved passages and cite them. |
| **Session memory** | Remember the last few turns so "give me an example" still means the previous topic. |
| **Hit@6 evaluation** | A retrieval test: did the right evidence appear in the top 6 results? |

---

## 2. What each piece is for

This section is the "why does this exist?" map.

### Ollama

Ollama is the power station. Python does not run the neural networks itself. It sends a request:

- "embed this text"
- "answer this chat"
- "look at this page image"

Ollama loads the model into memory, runs it, and returns the result.

Without Ollama, every other model name in this project is just a label.

### `qwen3.5:4b`

This model has two jobs:

1. **Ingest time:** look at a page image and transcribe it.
2. **Chat time:** write Director Indra's answer.

It is multimodal, which means it can read images as well as text. That mattered because Scene Weave pages are pictures of scene lists, not selectable text.

We keep chat context at **8,192 tokens**, not the model's huge maximum. A bigger context uses more memory and gets slower. RAG works because we send only the useful passages, not the whole book.

We also turn **thinking off**. Qwen 3.5 can spend tokens on hidden reasoning. For this tutor, we want a direct cited answer, and we measured about **13.5 tokens/second** on this M1 with thinking off.

### `qwen3-embedding:0.6b`

This small model does not write prose. It converts text into a vector.

A vector is just a long list of numbers. In this project, each embedding is a point in meaning-space.

- If two texts mean similar things, their points are close.
- If they mean different things, their points are far apart.

We use those vectors twice:

1. Store child chunks in Chroma.
2. Compare the user's question with candidate parent passages during rerank.

### Vector database: Chroma

Chroma is the library catalog for meaning search.

When you ask a question, Chroma does not read English the way you do. It receives the question embedding and returns the child chunks whose embeddings are closest.

That is **dense retrieval**.

### BM25

BM25 is old-fashioned keyword search, and that is a compliment.

Embeddings are good at paraphrase:

- question: "Who is the bad guy?"
- book: "The opponent wants the same goal as the hero."

BM25 is good at exact labels:

- `The Godfather`
- `fake-ally`
- `twenty-two`
- `Scene Weave`

A teaching book is full of proper names and coined terms. Keyword search protects those.

### Hybrid search + RRF

If we used only embeddings, exact film titles could get lost.
If we used only BM25, a paraphrased question could miss the right section.

So we run both, then merge them with **Reciprocal Rank Fusion**.

RRF does not care that Chroma scores and BM25 scores are on different scales. It only cares about rank:

- a chunk ranked 1st by dense search gets a high fused score
- a chunk ranked 1st by BM25 also gets a high fused score
- a chunk that appears high in both lists wins

### Parent/child chunks

This is one of the most important design choices.

A **child chunk** is a small search unit, about 400 tokens, with about 60 tokens of overlap. Small chunks are easier to match precisely.

A **parent chunk** is a larger teaching unit, up to about 1,400 tokens. The answer model reads parents, not tiny fragments.

Why both?

- If we search only large chunks, a precise question can match a blob that is mostly irrelevant.
- If we answer from only tiny chunks, the model sees a technique without the example, or a step without the surrounding explanation.

So retrieval finds children, then expands each hit to its parent. The model reads the parent.

### Query rewrite and chapter hints

Users do not talk like the book.

- User: "villain"
- Book: "opponent"

`src/rewrite.py` adds Truby vocabulary to the search query. It also looks for chapter clues. "What is a scene weave?" should prefer Chapter 9, even if Chapter 8 also talks about scenes.

### Rerank

The first search is a cheap shortlist. Rerank is a second, more careful look.

The original plan wanted a dedicated 0.6B cross-encoder reranker. A **cross-encoder** reads the question and the passage together and says how relevant the passage is.

On this machine, Ollama 0.40 has no rerank endpoint. The community reranker also failed to return usable yes/no scores. So the live system reranks with the embedding model:

1. embed the question
2. compare it with each candidate parent embedding
3. add a small bonus if the passage shares words with the question
4. add a chapter bonus if the question clearly belongs to one chapter

That is still a rerank step. It just uses the tool that actually worked locally.

### Chat prompt and citations

Retrieval finds evidence. The chat model writes the lesson.

`src/chat.py` tells the model:

- you are Director Indra
- use only the retrieved passages for craft claims
- cite chapter, section, and pages
- if the user asks for coaching, explain the book method first, then apply it
- if the user only asks a teaching question, do not invent a coaching exercise

If retrieval finds nothing useful, the system says the book does not clearly cover the question. That is better than a confident hallucination.

### Streamlit

Streamlit is the face of the system. It shows:

- the conversation
- the answer
- an expander with the retrieved passages and scores

It also keeps session memory, so a follow-up can refer to the previous question.

### Evaluation

`eval/run_eval.py` is the quality check for retrieval, not for pretty prose.

For each golden question it asks:

- did any of the top 6 passages come from the expected chapter?
- did those passages contain at least one expected keyword?

That metric is **Hit@6**. After tuning, this project scored **26/26**.

---

## 3. Where everything came from

This is the supply chain.

```text
The book PDF
  -> already in this project: book/The_Anatomy_of_Story_-_John_Truby.pdf

Ollama app
  -> already installed on the Mac

qwen3.5:4b
  -> ollama pull qwen3.5:4b

qwen3-embedding:0.6b
  -> ollama pull qwen3-embedding:0.6b

Reranker experiments
  -> ollama pull dengcao/Qwen3-Reranker-0.6B          failed: manifest missing
  -> ollama pull dengcao/Qwen3-Reranker-0.6B:Q8_0      succeeded after a retry
  -> Hugging Face GGUF download                        succeeded
  -> ollama create qwen3-reranker:0.6b                 installed, but Ollama could not rerank with it

Python packages
  -> pip install -r requirements.txt

macOS word list
  -> /usr/share/dict/words
  -> used by src/clean.py to decide whether a repaired word is real

Our pipeline outputs
  -> data/processed/pages.json
  -> data/processed/parents.json
  -> data/processed/children.json
  -> data/chroma/
  -> data/bm25.pkl
```

Two kinds of "getting" matter:

1. **Download once:** models and Python packages.
2. **Build from the book:** cleaned pages, chunks, embeddings, indexes.

If you change chunking or cleaning, you must rebuild the index. The chat model does not automatically know the new chunks.

---

## 4. How the pieces connect

Nothing in this system works alone. Here is the wiring.

```mermaid
flowchart TD
  pdf[Book PDF] --> extract[PyMuPDF layout extraction]
  extract --> clean[Text cleaner]
  extract --> images[Page images]
  images --> vision[qwen3.5:4b transcription]
  clean --> pages[pages.json]
  vision --> pages
  pages --> chunk[Parent and child chunker]
  chunk --> parents[parents.json]
  chunk --> children[children.json]
  children --> embed[qwen3-embedding:0.6b]
  children --> bm25[BM25 index]
  embed --> chroma[Chroma]
  parents --> parentEmbed[Cached parent embeddings]
  question[User question] --> ui[Streamlit]
  ui --> chatpy[chat.py]
  chatpy --> rewrite[Query rewrite and chapter hints]
  rewrite --> dense[Dense search in Chroma]
  rewrite --> sparse[BM25 search]
  chroma --> dense
  bm25 --> sparse
  dense --> rrf[RRF fusion]
  sparse --> rrf
  rrf --> rerank[Embedding rerank plus boosts]
  parentEmbed --> rerank
  rerank --> expand[Expand children to parents]
  expand --> prompt[Grounded prompt]
  prompt --> llm[qwen3.5:4b]
  llm --> answer[Cited answer]
```

Read that diagram as two clocks.

**Offline clock, run once or when the book pipeline changes:**

PDF -> clean/transcribe -> chunk -> embed -> save indexes

**Online clock, run every time you ask a question:**

question -> rewrite -> search -> rerank -> pack passages -> generate answer

The connection rules are simple:

- PyMuPDF feeds the cleaner.
- The cleaner and the vision model both feed `pages.json`.
- The chunker reads pages and writes parents/children.
- The indexer reads children and writes Chroma + BM25.
- Retrieval reads those indexes.
- Chat reads retrieval results and calls the 4B model.
- Streamlit only calls chat. It does not search the book itself.

That separation is useful. If answers are wrong, you can ask: did retrieval fail, or did generation fail?

---

## 5. End-to-end workflow

### 5.1 One-time build

Run:

```bash
python3 -m src.pipeline
```

That does three jobs in order.

#### Step A. Ingest

File: `src/ingest.py`

For each of the 523 pages:

1. Open the page with PyMuPDF.
2. Extract text blocks and sort them top-to-bottom, left-to-right.
3. Clean the text.
4. Decide the chapter from the page number. Example: pages 21-46 are Chapter 2, Premise.
5. If the page has almost no text, render it to a PNG and ask `qwen3.5:4b` to transcribe it.
6. Save page number, chapter, cleaned text, and whether the text came from PDF or vision.

Output: `data/processed/pages.json`

In the successful ingest, 39 pages came from vision. That is why Scene Weave questions can work at all.

#### Step B. Chunk

File: `src/chunk.py`

The chunker walks the cleaned pages and starts a new section when it sees a heading, such as:

- `WHAT IS THE PREMISE?`
- `CONSTRUCTING THE SCENE`
- `The Empire Strikes Back`
- a writing exercise

Then it builds:

- **parents:** teaching units, max about 1,400 tokens
- **children:** search units, about 400 tokens, 60-token overlap, never crossing a parent boundary

Each chunk stores metadata:

- chapter
- section
- page start and page end
- chunk type: concept, technique, key point, example, exercise, or step list
- optional film/novel title
- parent id

The live index has **251 parents** and **589 children**.

#### Step C. Index

File: `src/index.py`

1. Embed every child with `qwen3-embedding:0.6b`.
2. Store those vectors in Chroma.
3. Build a BM25 keyword index over the same children.
4. Embed every parent once and cache those vectors.
5. Save the BM25 object, children, parents, and parent embeddings to `data/bm25.pkl`.

After this, the book is searchable.

### 5.2 Asking a question

Suppose you type:

> What is a designing principle?

Here is what happens.

1. **Streamlit** receives the question and calls `answer_question()`.
2. **Mode classification** sees "what is" and marks the turn as tutor, not coach.
3. **Session memory** checks whether this is a short follow-up. If you later say "give me one example," the system prepends the previous question so retrieval still knows the topic.
4. **Chapter hints** notice "designing principle" and prefer Chapter 2.
5. **Query rewrite** may add extra Truby terms if the question used everyday words.
6. **Dense search** embeds the query and asks Chroma for 12 nearest children.
7. **BM25 search** asks the keyword index for 12 children.
8. **RRF** merges those lists into 20 candidates.
9. **Parent expansion** replaces each child with its parent section, dropping duplicates and front matter.
10. **Rerank** scores each parent against the question, adds word-overlap and chapter boosts, and keeps up to 6 parents.
11. **Prompt packing** puts those parents, with citations, into the chat prompt. The packed context is capped so it fits the 8k window.
12. **`qwen3.5:4b`** writes the answer, with thinking off and temperature 0.3.
13. **Streamlit** shows the answer and the retrieved passages.

A coach question follows the same retrieval path. The only extra rule is behavioral: explain the book method first, then apply it to the user's story.

### 5.3 What the model is allowed to see

The chat model never receives all 523 pages.

It receives:

- the system instructions
- a short slice of conversation history
- the current question
- up to 6 parent passages

That is why RAG can run on a 16 GB Mac. The expensive model sees a small, relevant packet, not the whole library.

---

## 6. Problems we faced, and how we fixed them

This is the part most tutorials skip. The finished system is the result of several failed attempts.

### Problem 1. The Mac is small

**What happened:**  
A larger chat model would be nicer, but this machine has 16 GB of unified memory. We also needed an embedding model resident at query time.

**Fix:**  
Use `qwen3.5:4b` for chat and vision, and `qwen3-embedding:0.6b` for search. Keep context at 8k. Do not add a second heavy engine.

Magnitude was considered earlier and then dropped. Qwen 3.5 4B already fits in memory, so SSD streaming would add complexity without helping this design.

### Problem 2. The PDF text is damaged

**What happened:**  
The Calibre-made PDF broke many `ll` words:

- `storyteller` became `storytel er`
- `challenge` became `chal enge`
- `all` became `al`
- `will` became `wil`

If we embedded that text, search would learn the broken spellings.

**Fix:**  
`src/clean.py` repairs the text before chunking:

- strip `OceanofPDF` watermarks
- rejoin hyphenated line breaks when the joined word is real
- rejoin split `ll` words
- restore missing letters when the repaired form is in the dictionary
- collapse drop-cap openings such as `T OOTS IE` into `TOOTSIE`

We also had to be careful. A naive join treated `central chal` as one broken word, because `central` ends in `l`. The cleaner now joins tokens only when the result is a real word and the join is actually repairing damage.

After repair, `storyteller` appears correctly, and leftover splits like `chal enge` went to zero.

### Problem 3. Some pages have no extractable text

**What happened:**  
Scene Weave pages, and a few others, are images. PyMuPDF returned empty text. If we skipped them, Chapter 9 would be almost invisible to search.

**Fix:**  
If a page has zero words, or very few words plus images, render it and ask `qwen3.5:4b` to transcribe it. The successful ingest transcribed 39 pages.

The first ingest attempt failed here because that process could not connect to Ollama. A later ingest, run with access to the local Ollama server, completed the vision pass.

### Problem 4. Naive chunks would split a lesson from its example

**What happened:**  
A teaching book is not a pile of independent paragraphs. A technique, a KEY POINT, a film example, and an exercise belong together.

**Fix:**  
Use structure-aware parent/child chunks. Search children. Answer from parents. Keep metadata so citations can name chapter, section, and pages.

### Problem 5. The first reranker could not be downloaded

**What happened:**  
`ollama pull dengcao/Qwen3-Reranker-0.6B` failed with `pull model manifest: file does not exist`.

**Fix:**  
Pull the tagged model `dengcao/Qwen3-Reranker-0.6B:Q8_0`. The first tagged pull died with `unexpected EOF`. A retry succeeded.

### Problem 6. The downloaded reranker still could not rerank

**What happened:**  
The community model generated junk instead of yes/no relevance scores. We then installed the official GGUF as `qwen3-reranker:0.6b`. Ollama refused chat and generate for that model and said to use a `/rerank` endpoint. Ollama 0.40 does not provide that endpoint.

**Fix:**  
Keep the 0.6B embedding model as the practical reranker. Compare question and parent by cosine similarity, then add lexical overlap and chapter boosts. This stayed inside Ollama and was fast enough for chat.

### Problem 7. Duplicate chunk IDs broke indexing

**What happened:**  
Parent IDs were built from chapter + page + local index. Two sections could start on the same page and receive the same ID. Chroma refused the duplicate.

**Fix:**  
Give every parent a globally unique ID, rebuild chunks, and rebuild the index.

### Problem 8. Retrieval found the right chapter, but not always first

**What happened:**  
Hit@6 reached 26/26, which means the right evidence was somewhere in the top 6. Top-1 accuracy was weaker. For example, a designing-principle question could rank a Chapter 6 story-world passage above the Chapter 2 definition.

**Fix:**  
Add chapter hints, drop front-matter chunks, and boost passages that share words with the question. After that, top-1 chapter accuracy also reached 26/26.

### Problem 9. Answers sometimes forgot citations

**What happened:**  
The first UI answer explained designing principle well, but did not cite chapter and pages. A teaching RAG system has to show its evidence.

**Fix:**  
Tighten the prompt: every craft claim must cite Chapter, section, and pages. The later UI answer included citations such as Chapter 2, pages 30-31.

### Problem 10. Follow-up questions are short and vague

**What happened:**  
A user may ask "What is a designing principle?" and then "Give me one example from the book." The second question alone is too vague.

**Fix:**  
If the new question is short, `chat.py` prepends the previous user question before retrieval. The follow-up then still searches designing-principle passages.

### Problem 11. Indexing and chat were slow when parent texts were re-embedded every query

**What happened:**  
Early retrieval re-embedded candidate parents on every question. That made evaluation slow.

**Fix:**  
Embed parents once during indexing and cache the vectors in `data/bm25.pkl`. After that, a full golden-set retrieval pass took only a few seconds.

---

## 7. A beginner glossary

| Word | Meaning in this project |
| --- | --- |
| LLM | Large language model. Here, `qwen3.5:4b`. |
| Token | A small text piece. Models read tokens, not pages. |
| Context window | How much text the model can look at in one request. We use 8,192 tokens. |
| Embedding | A numeric fingerprint of meaning. |
| Vector database | A store that finds nearby embeddings. Here, Chroma. |
| BM25 | Keyword ranking. |
| Hybrid search | Meaning search plus keyword search. |
| Chunk | A slice of the book stored for search or answering. |
| Metadata | Labels attached to a chunk: chapter, section, pages, type. |
| Rerank | Reorder a shortlist so the best evidence comes first. |
| Prompt | The full instruction packet sent to the chat model. |
| Hallucination | A fluent answer that is not supported by the source. |
| Grounding | Forcing the answer to stay tied to retrieved evidence. |
| Hit@6 | Did the right evidence appear in the top 6 retrieved passages? |
| Multimodal | A model that can read more than text. Here, text + page images. |
| Local inference | Running the model on this Mac, not in the cloud. |

---

## 8. How to study this codebase

If you want to learn the system by reading code, use this order:

1. `src/config.py`  
   See the model names, chunk sizes, and chapter page ranges.
2. `src/ingest.py` and `src/clean.py`  
   See how a damaged PDF becomes clean page text.
3. `src/chunk.py`  
   See how pages become parents and children.
4. `src/index.py`  
   See how children enter Chroma and BM25.
5. `src/retrieve.py`  
   See the live search path.
6. `src/chat.py` and `app.py`  
   See how evidence becomes a conversation.
7. `eval/run_eval.py`  
   See how we checked retrieval instead of guessing.

When something looks wrong in the UI, debug in this order:

1. Was the page ingested?
2. Was it chunked with the right chapter and pages?
3. Did retrieval return the right parent?
4. Did the model follow the citation prompt?

That order matches the pipeline. Most RAG failures are retrieval failures wearing a generation costume.

---

## 9. The whole idea in one paragraph

We turned a damaged 523-page teaching PDF into clean, chapter-aware text, including image pages that ordinary extraction could not read. We stored small search chunks and larger teaching chunks. When you ask a question, the system rewrites it into the book's vocabulary, searches by meaning and by keyword, fuses those results, reranks them, and hands the best parent passages to a local 4B model. The model is instructed to teach or coach from those passages and to cite them. That is how Director Indra stays local, small enough for this Mac, and grounded in *The Anatomy of Story*.
