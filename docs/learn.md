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

---

# Part 2: How Director Indra Grew Up

Everything above this line describes the first working version of Director Indra. It has been kept exactly as it was, so you can still see how the foundation was built.

This part picks up where that version stopped. It covers what was added afterwards:

1. sharing the project through Git and GitHub, with setup instructions for other devices
2. a progress bar that shows what the chatbot is doing
3. controlled generation, so book answers follow a fixed shape and are checked before you see them
4. a casual mode, so Indra can simply talk with you

The same rule applies here: every important word is explained the first time it appears. We start from first principles, meaning the simplest facts that everything else is built on.

The short version:

> The first version taught Director Indra how to find the right pages. This second version teaches him how to present an answer, how to check that answer, and when to stop teaching and just talk.

---

## 10. The new problems we were solving

Once retrieval worked, the weaknesses moved to the parts the user actually touches.

### 10.1 The project only lived on one Mac

The code sat in a folder on one laptop. Another device could not easily get it, and the folder also held the copyrighted book and large generated files that should not be shared publicly.

### 10.2 Waiting felt like nothing was happening

A book answer can take around half a minute to a minute on this Mac. The screen only showed a spinner saying "Director Indra is reading the book..." The user had no idea whether the system was working or stuck.

### 10.3 The answer had no fixed shape

The model received instructions and then wrote free prose. Sometimes it wrote a long essay. Sometimes it chose its own headings. Sometimes it forgot citations or cited pages it had not been given. The instructions were requests, and nothing checked whether they were followed.

### 10.4 Every message was treated as a lesson

If a message did not look like coaching, the system assumed it was a teaching question. Typing "hi" searched the book and produced a lesson with citations.

Each of the updates below solves one of these problems.

---

## 11. First principles behind the new updates

Before looking at files, it helps to understand a few basic ideas. Almost everything in this part is built from them.

### 11.1 A language model predicts the next token

`qwen3.5:4b` writes one token at a time. For each next token, it estimates how likely every possible token is and picks one.

This has two consequences:

- The model is **probabilistic**. The same question can produce different wording on different runs.
- The model follows patterns. If the prompt shows a clear pattern, the model tends to continue that pattern.

That is why prompts, examples, and checks all matter.

### 11.2 Temperature controls how adventurous the choice is

**Temperature** changes how the next token is picked.

- A low temperature usually picks the most likely token. Output is steadier.
- A higher temperature gives less likely tokens more chance. Output is more varied.

Director Indra now uses three temperatures for three jobs:

| Job | Temperature | Why |
| --- | --- | --- |
| Deciding whether a message is casual or about the book | 0.0 | We want the most consistent decision. |
| Writing a structured book answer | 0.2 | We want accurate, stable answers. |
| Casual conversation | 0.6 | We want natural, varied wording. |

### 11.3 Code is deterministic, models are not

**Deterministic** means the same input always gives the same output. Ordinary Python code behaves this way.

A good AI system lets the model do what it is good at, which is understanding language and writing, and lets code do what code is good at, which is enforcing rules. Controlled generation is exactly that split.

### 11.4 Structure makes text checkable

It is hard for a program to inspect a free-form paragraph. It is easy to inspect a form with labeled boxes. If an answer has a box called `citations`, the program can open that box and check every citation.

### 11.5 Different questions need different paths

Not every message should go through the same expensive pipeline. A greeting needs a friendly sentence. A question about premise needs the book. Choosing the right path first is called **routing**.

---

## 12. What we used

### 12.1 Tools and libraries

| Thing | Role | Where we got it |
| --- | --- | --- |
| **Git** | Records versions of the project. | Already installed on this Mac. |
| **GitHub** | Hosts the repository online so other devices can clone it. | The repository `agasth/Ai_FlimMaker_Tutor`. |
| **`.gitignore`** | Lists files Git should leave out. | Written for this project. |
| **Streamlit progress bar** | Shows the current stage of an answer. | Built into Streamlit, which was already installed. |
| **Pydantic** | Defines the answer form and validates the model's reply. | Installed with pip and added to `requirements.txt`. |
| **Ollama structured output** | Makes the model reply in a given JSON shape. | Built into Ollama and the `ollama` Python client. |
| **JSON** | A plain-text format for labeled data. | A standard data format, read with Python's built-in `json` module. |
| **Regular expressions** | Find text patterns such as greetings and follow-ups. | Python's built-in `re` module. |
| **Markdown** | Simple text formatting for bold headings and paragraphs. | Rendered by Streamlit. |

No new AI model was downloaded. The same `qwen3.5:4b` now does three jobs: routing, casual chat, and structured book answers.

### 12.2 Our own code

| File | Status | Job |
| --- | --- | --- |
| `docs/setup.md` | New | Explains how to run the project on macOS, Linux, or Windows. |
| `.gitignore` | Updated | Keeps the book, generated data, and eval reports out of Git. |
| `src/config.py` | Updated | Looks for a word list in a few common locations. |
| `app.py` | Updated | Shows the progress bar and displays answers as Markdown. |
| `src/retrieve.py` | Updated | Reports each search stage through a callback. |
| `src/schema.py` | New | Defines the answer form, parses JSON, and renders readable text. |
| `src/guardrails.py` | New | Checks a parsed answer against the retrieved passages. |
| `src/ollama_client.py` | Updated | Can send an optional JSON schema with a chat request. |
| `src/casual.py` | New | Routes casual messages and writes Indra's casual replies. |
| `src/chat.py` | Updated | Coordinates routing, structured generation, checking, repair, and fallback. |
| `eval/run_answer_eval.py` | New | Scores the finished answers. |
| `requirements.txt` | Updated | Now includes `pydantic`. |

### 12.3 Techniques and methods

| Method | Plain meaning |
| --- | --- |
| **Version control** | Saving snapshots of the code so changes can be tracked and shared. |
| **Callback** | Giving one function another function to call when something happens. |
| **Controlled generation** | Deciding the answer's shape and rules in advance, then verifying the result. |
| **Structured output** | Asking the model to fill named fields instead of writing free prose. |
| **Constrained decoding** | Limiting which tokens the model may produce so the output stays valid. |
| **Schema validation** | Checking that returned data has the right fields and types. |
| **Few-shot prompting** | Showing the model a few good examples of the desired output. |
| **Guardrails** | Automatic checks that reject answers that break the rules. |
| **Repair pass** | Sending a failed answer back once with the reasons it failed. |
| **Fallback** | A safe reply used when generation cannot be trusted. |
| **Rendering** | Turning structured data into text a person can read. |
| **Intent routing** | Working out what the user wants and choosing the matching path. |
| **Hybrid routing** | Using cheap rules first and a model only for unclear cases. |
| **Persona prompting** | Giving the model a consistent identity, voice, and behavior. |
| **Answer evaluation** | Testing the final answer, not only the search results. |

---

## 13. What each new piece is for

### Git, GitHub, and `.gitignore`

**Git** is a version control system. A **commit** is a saved snapshot of the project with a short message. A **repository** is the project plus its history of commits.

**GitHub** stores that repository online. **Pushing** uploads local commits. **Cloning** downloads a copy to another device.

`.gitignore` decides what stays local:

| Ignored path | Reason |
| --- | --- |
| `book/*.pdf` | The book is copyrighted. |
| `data/processed/` | This is the extracted text of the book. |
| `data/chroma/` and `data/bm25.pkl` | Generated search indexes that each device rebuilds. |
| `data/page_images/` | Rendered images of book pages. |
| `data/models/` | A large unused model file from earlier experiments. |
| `eval/hit_at_6.json` and `eval/answer_quality.json` | Reports generated on each device. |
| `.venv/`, `__pycache__/`, `.streamlit/` | Files that belong to one machine. |

`book/.gitkeep` is an empty placeholder. Git does not store empty folders, so this file keeps the `book/` folder present in a clone.

### `docs/setup.md`

Because a clone contains only the program, a new device needs instructions to rebuild the rest. `docs/setup.md` covers installing Python 3.12 and Ollama, placing the PDF, pulling the two models, running the pipeline, and checking the result on macOS, Linux, and Windows.

### The progress bar and callbacks

A **callback** is a function you hand to another function so it can report back to you. Think of giving a delivery driver your phone number so they can call when they arrive.

`app.py` creates a progress bar and defines `on_progress(message, value)`. It passes that function into `answer_question()`. Whenever the pipeline reaches a new stage, it calls `on_progress`, and the bar updates.

`answer_question()` also passes the same callback into `retrieve()`. This keeps the search code independent of Streamlit. `retrieve()` only reports a message and a number. It does not know a web page exists.

The callback is optional. `eval/run_eval.py` calls `retrieve()` without one, and nothing breaks.

The stages on the book path are:

| Progress | Stage |
| --- | --- |
| 6% | Reading the question |
| 12% | Preparing the follow-up |
| 18% | Opening the book index |
| 26% | Rewriting the search query |
| 36% | Embedding the question |
| 48% | Retrieving passages from the book |
| 58% | Combining dense and keyword results |
| 70% | Reranking the best passages |
| 82% | Selecting the passages for the answer |
| 90% | Writing the answer |
| 95% | Checking the answer |
| 97% and 98% | Repairing the answer, then checking again, only if needed |
| 100% | Answer ready |

These numbers are fixed milestones. They tell you which stage is running, not how many seconds remain. Most of the waiting happens at "Writing the answer," because generating text is the slowest step.

On the casual path there are only three stages: "Reading the question," "Writing the answer" at 50%, and "Answer ready."

`app.py` wraps the call in `try` and `finally`, so the bar is removed whether the answer succeeds or an error occurs.

### JSON

**JSON** stands for JavaScript Object Notation. It stores data as names and values:

```json
{
  "chapter": 2,
  "section": "Step 4: Find the Designing Principle",
  "page_start": 30,
  "page_end": 31
}
```

A program can read `page_start` directly. With free prose, the program would have to guess where the page number is.

### Schema and Pydantic

A **schema** describes what valid data looks like. It is like a printed form that says which boxes exist and what may go in each one.

**Pydantic** is a Python library for writing schemas as Python classes. `src/schema.py` defines two:

`Citation`

| Field | Type | Rule |
| --- | --- | --- |
| `chapter` | whole number | Between 1 and 11 |
| `section` | text | Required |
| `page_start` | whole number | At least 1 |
| `page_end` | whole number | At least 1 |

`DirectorAnswer`

| Field | Meaning |
| --- | --- |
| `mode` | `teach`, `coach`, or `mixed` |
| `short_answer` | The short answer in teach mode, or what the user's story is doing in coach mode |
| `book_meaning` | What Truby means, or the book rule |
| `example` | An example from the book |
| `coaching_step` | One next step for the user's story |
| `citations` | A list of `Citation` entries |

Pydantic is used in two directions:

1. `answer_schema()` exports the class as a **JSON schema**, a machine-readable description that Ollama can use.
2. `parse_answer()` reads the model's reply and checks that it fits the class. If a value has the wrong type or is out of range, parsing fails.

### Ollama structured output and constrained decoding

`chat()` in `src/ollama_client.py` now accepts an optional `schema`. When one is given, it is passed to Ollama as `format`.

The idea behind this is **constrained decoding**. As the model picks each token, the runtime blocks tokens that would break the schema. If the next value must be a number, the model cannot write a word there.

This makes valid JSON much more likely. It does not make the content true. A model can still put a wrong page number inside a perfectly valid box. That is why guardrails come next.

When no schema is given, `chat()` behaves as before. Page transcription during ingestion and casual replies use this plain mode.

### Fixed answer templates

`render_answer()` turns the fields into fixed headings.

**Teach**

1. Short answer
2. What Truby means
3. Book example
4. Citations

**Coach**

1. Book rule
2. What your story is doing
3. One next step
4. Citations

**Mixed**

1. Short answer
2. What Truby means
3. Book example
4. One next step
5. Citations

`classify_mode()` still returns `tutor` for teaching questions. `answer_mode()` renames that to `teach` for the new schema.

### Few-shot prompting

**Few-shot prompting** means including a small number of examples in the prompt. Because a language model continues patterns, an example often guides it better than a rule alone.

`src/chat.py` includes two examples:

- `TEACH_EXAMPLE`, a teaching answer about the designing principle
- `COACH_EXAMPLE`, a coaching answer about the character web

`src/casual.py` uses the same technique with four short sample exchanges that show Indra's casual voice.

### Guardrails

A **guardrail** is a check that stops an answer from breaking a rule. `check_answer()` in `src/guardrails.py` returns a list of problems. An empty list means the answer passed.

It checks:

1. **Mode.** The answer's mode must match the mode that was requested.
2. **Required sections.** Each mode must fill its required fields.
3. **No unwanted coaching.** A teaching answer must leave `coaching_step` empty.
4. **At least one citation.**
5. **Valid page order.** `page_end` cannot come before `page_start`.
6. **Retrieved chapter.** The cited chapter must be one of the retrieved chapters.
7. **Retrieved pages.** The cited page range must overlap a retrieved passage from that chapter.
8. **Watched terms.** If the answer uses a watched Truby term, that term must appear in the retrieved passages.

The watched terms include designing principle, moral argument, character web, fake-ally, story world, symbol web, scene weave, symphonic dialogue, self-revelation, psychological need, moral need, twenty-two, and premise.

These checks are simple and fast. They catch missing structure and unsupported citations. They cannot prove that every sentence is a perfect reading of the book.

### Repair pass and fallback

If parsing or the guardrails fail, `answer_question()` tries once more. The repair prompt includes the list of failures and the allowed citation ranges.

If the second attempt also fails, the system returns the fallback:

> I found relevant pages, but I could not produce a fully cited answer.

The retrieved passages are still returned, so the user can read the evidence directly. Raw JSON and unchecked answers are never shown.

### Intent routing

An **intent** is what the user is trying to do with a message. **Intent routing** sends each message down the path that fits that intent.

`is_casual()` in `src/casual.py` is a **hybrid router**. It tries cheap, fast rules first and uses the model only when the rules cannot decide.

1. **Normalize the text.** Lowercase it and remove most punctuation.
2. **Strong story terms.** Words such as "premise," "plot," "Truby," "chapter," or "my story" send the message to the book path. This list also includes specific terms from `CHAPTER_HINTS` and film titles from `WORK_TITLES`.
3. **Clear casual phrases.** Greetings, thanks, goodbyes, and questions about Indra himself go to the casual path.
4. **Soft story terms.** Broader words such as "story," "movie," or "character" stop a message from being treated as automatically casual.
5. **Follow-ups.** Phrases such as "why?" or "give me an example" depend on what came before.
6. **Model decision.** Anything left goes to `qwen3.5:4b`, which returns only `book` or `casual`.

The model decision uses structured output too. `ROUTER_SCHEMA` allows only those two values. If that call fails, the router chooses `book`, so a story question is not accidentally treated as small talk.

Terms are matched as whole words. "plot" matches "the plot" but not a longer word that merely contains those letters.

### Regular expressions

A **regular expression**, or **regex**, is a pattern for matching text. For example, `hi+` matches "hi," "hii," and "hiii."

`CASUAL_PATTERNS` and `FOLLOW_UP_PATTERNS` in `src/casual.py` are lists of these patterns. They run instantly and cost no model time.

### Persona prompting

A **persona** is the identity and voice given to the model. `CASUAL_PROMPT` describes Director Indra as a warm, easygoing film director who:

- knows his name and role
- teaches from *The Anatomy of Story* and coaches the user's story
- is happy to simply chat
- replies in one to four short sentences
- avoids headings, bullet points, JSON, and citations
- introduces himself on a first greeting or when asked who he is
- says honestly that he is an AI story companion if asked whether he is human

When we say Indra is "self-aware," we mean the prompt gives him a consistent description of himself. The model is following that description.

### Answer evaluation

`eval/run_answer_eval.py` runs `answer_question()` on each golden question and checks:

- the answer was parsed and passed the guardrails
- the expected headings are present
- a citation is present
- the mode is correct
- coaching answers have a next step, and teaching answers do not

The report is written to `eval/answer_quality.json`.

Retrieval evaluation asks, "Did we find the right pages?" Answer evaluation asks, "Did we turn those pages into a properly shaped, cited answer?"

---

## 14. Where the new pieces came from

```text
Git
  -> already installed on this Mac

GitHub repository
  -> https://github.com/agasth/Ai_FlimMaker_Tutor

Pydantic
  -> Python package installed with pip
  -> listed in requirements.txt as pydantic>=2.0

Structured output
  -> built into the Ollama server and the ollama Python client
  -> used through the format argument of ollama.chat

Progress bar
  -> built into Streamlit as st.progress

JSON and regex
  -> Python standard library: json and re

Story vocabulary for routing and guardrails
  -> src/rewrite.py CHAPTER_HINTS
  -> src/config.py WORK_TITLES
  -> terms taken from The Anatomy of Story

New project files
  -> docs/setup.md
  -> src/schema.py
  -> src/guardrails.py
  -> src/casual.py
  -> eval/run_answer_eval.py

New generated output
  -> eval/answer_quality.json
```

The important point is that this update added behavior, not new models. The same local 4B model is reused with different prompts, schemas, and temperatures.

---

## 15. How the new pieces connect

```mermaid
flowchart TD
  user[User message] --> ui[app.py Streamlit]
  ui --> chatpy[chat.py answer_question]
  chatpy --> router[casual.py is_casual]
  router -->|casual| casualReply[casual.py casual_reply]
  casualReply --> plain[ollama_client.py chat]
  plain --> shown[Displayed reply]
  router -->|book| mode[classify_mode]
  mode --> retrieve[retrieve.py]
  retrieve --> prompt[build_messages]
  prompt --> structured[ollama_client.py chat with schema]
  schema[schema.py answer_schema] --> structured
  structured --> parse[schema.py parse_answer]
  parse --> guard[guardrails.py check_answer]
  guard -->|pass| render[schema.py render_answer]
  guard -->|fail| repair[One repair pass]
  repair -->|pass| render
  repair -->|fail| fallback[Safe fallback]
  render --> shown
  fallback --> shown
  retrieve -.->|on_progress| ui
  chatpy -.->|on_progress| ui
```

The connection rules are:

- `app.py` still talks only to `answer_question()`.
- `src/chat.py` is the coordinator. It decides the order of steps.
- `src/casual.py` handles routing and casual replies.
- `src/schema.py` owns the shape of a book answer.
- `src/guardrails.py` owns the checks on that answer.
- `src/ollama_client.py` remains the only file that talks to Ollama.
- `eval/run_answer_eval.py` uses the same `answer_question()` that the chat window uses.

`answer_question()` returns a dictionary with four keys:

| Key | Contents |
| --- | --- |
| `mode` | `casual`, `teach`, `coach`, or `mixed` |
| `answer` | The readable text shown in the chat |
| `passages` | The retrieved passages, or an empty list for casual replies |
| `sections` | The structured fields, or nothing when there is no checked structured answer |

Because casual replies return no passages, `app.py` naturally hides the retrieved-passages box for them.

---

## 16. The updated end-to-end workflow

### 16.1 Setting up on another device

1. Clone the repository from GitHub.
2. Place the PDF at `book/The_Anatomy_of_Story_-_John_Truby.pdf`.
3. Create a Python 3.12 environment and install `requirements.txt`.
4. Install Ollama and pull `qwen3.5:4b` and `qwen3-embedding:0.6b`.
5. Run `python3 -m src.pipeline` to rebuild the book index.
6. Run `streamlit run app.py`.

### 16.2 Sending any message

1. The user types a message in Streamlit.
2. `app.py` creates the progress bar and calls `answer_question()` with the conversation history and the `on_progress` callback.
3. The bar shows "Reading the question."
4. `is_casual()` decides which path to take.

### 16.3 The casual path

Suppose you type:

> Hi

1. The router matches a greeting pattern.
2. `casual_reply()` builds a prompt from Indra's persona, up to six recent turns, and your message.
3. Long earlier answers are shortened to about 600 characters so the prompt stays small.
4. `qwen3.5:4b` replies at temperature 0.6.
5. `_clean_reply()` removes a stray "Director Indra:" label or surrounding quotes if the model added them.
6. Streamlit shows the reply.

There is no book search, so casual replies usually arrive in a few seconds.

### 16.4 The book path

Suppose you type:

> What is a designing principle?

1. The router sees "designing principle" and chooses the book path.
2. `classify_mode()` and `answer_mode()` choose `teach`.
3. `contextualize()` adds the most recent book question if this message is short.
4. Retrieval runs as described in section 5.2 and reports each stage.
5. If no passages are found, the system returns the existing no-passage message.
6. `build_messages()` packs the rules, history, question, required fields, allowed citation ranges, examples, and passages.
7. `qwen3.5:4b` fills the JSON form at temperature 0.2.
8. `parse_answer()` reads the JSON into a `DirectorAnswer`.
9. `check_answer()` runs the guardrails.
10. If anything failed, one repair pass runs and is checked again.
11. A passing answer is rendered by `render_answer()`. A second failure produces the fallback.
12. Streamlit removes the progress bar and shows the answer and the retrieved passages.

A coaching question follows the same path with the coach fields and headings.

### 16.5 Moving between casual chat and the book

Conversation history stores only the role and text of each turn. To know whether an earlier turn was about the book, `is_book_reply()` looks for signs of a book answer: the `**Citations**` heading, the fallback message, or the no-passage message.

`last_book_question()` walks backward through history to find the most recent user message that received a book answer.

For example:

1. You ask "What is a designing principle?"
2. You say "thanks," and Indra replies casually.
3. You ask "Give me one example."

The router sees that an earlier book question exists and asks the model to decide with that context. Retrieval then uses the designing-principle question as the follow-up topic.

### 16.6 What the model is allowed to see now

| Call | What the model receives |
| --- | --- |
| Routing | The routing instruction, a short slice of recent conversation, and the latest message |
| Casual reply | Indra's persona, up to six recent turns, and the latest message |
| Book answer | The system rules, up to six recent turns, the question, required fields, allowed citations, two examples, and up to 6 passages |
| Repair | The same book prompt plus the list of failures |

The model still never receives the whole book.

---

## 17. New problems we faced, and how we fixed them

### Problem 12. The book could not be shared publicly

**What happened:**  
The GitHub repository is public. Uploading the PDF or the extracted text would publish a copyrighted book.

**Fix:**  
Ignore the PDF and `data/processed/` in `.gitignore`, keep an empty `book/` folder with `.gitkeep`, and document in `docs/setup.md` how each device supplies its own PDF and rebuilds the index.

### Problem 13. The GitHub repository already had a README

**What happened:**  
GitHub had created an initial commit containing its own `README.md`. That conflicted with the project's README.

**Fix:**  
Merge the existing GitHub history and keep the project's README.

### Problem 14. The word list path was specific to one system

**What happened:**  
The text cleaner only looked for `/usr/share/dict/words`. Other systems may store a word list elsewhere or not have one.

**Fix:**  
`src/config.py` now checks a few common locations. `docs/setup.md` explains how to install a word list on Linux and notes that Windows usually has none.

### Problem 15. The progress label appeared twice

**What happened:**  
The stage name was shown on the progress bar and again in a caption underneath.

**Fix:**  
Remove the caption and keep the label on the bar.

### Problem 16. The model cited pages it had not been given

**What happened:**  
The first answer evaluation passed 25 of 26 questions. For "What is a character web?", the model cited Chapter 4, pages 75-81. Those pages were not among the retrieved passages, so the guardrails rejected the answer twice and the fallback was used.

**Fix:**  
`allowed_citations()` now lists the exact chapter and page ranges of the retrieved passages in the prompt and again in the repair request. That question passed on a retest.

This also showed that the guardrails were doing their job. An unsupported citation was stopped before reaching the user.

### Problem 17. Headings ran into the paragraph text

**What happened:**  
In Markdown, a single line break does not start a new paragraph. Each bold heading appeared on the same line as the text below it.

**Fix:**  
Put a blank line after every heading and between citations.

### Problem 18. Every message was treated as a book question

**What happened:**  
`classify_mode()` defaulted to teaching. A greeting triggered a full book search and a structured lesson.

**Fix:**  
Add `src/casual.py` with a router and a separate casual reply path. `classify_mode()` was left unchanged, so existing teaching and coaching behavior stayed the same.

### Problem 19. Broad words could misroute messages

**What happened:**  
Words like "character," "theme," or "story" appear in everyday conversation as well as in story craft. Treating them all as definite book signals would pull casual chat into lessons.

**Fix:**  
Split the vocabulary into strong terms, which go straight to the book, and soft terms, which are left for the model router to judge.

### Problem 20. Casual messages could confuse follow-ups

**What happened:**  
`contextualize()` always reused the previous user message. After "hi," a short book question would have been searched together with "hi."

**Fix:**  
Use `last_book_question()` so follow-ups attach only to the most recent book question.

### Problem 21. Indra copied the sample replies word for word

**What happened:**  
In early tests, casual replies repeated the examples from the prompt exactly.

**Fix:**  
Tell the model that the examples show its voice and that it should use fresh wording, and remind it not to ask the same question twice.

---

## 18. New glossary words

| Word | Meaning in this project |
| --- | --- |
| Git | A tool that records versions of the code. |
| Commit | One saved snapshot of changes. |
| Repository | The project and its history. |
| Clone | A downloaded copy of a repository. |
| Callback | A function passed to another function so it can report back. |
| JSON | A text format for labeled data. |
| Schema | The rules describing valid data. |
| Pydantic | The library used to define and validate the answer schema. |
| Structured output | A model reply that follows a fixed shape. |
| Constrained decoding | Blocking tokens that would break the required shape. |
| Controlled generation | Planning the answer's shape and checking it before display. |
| Few-shot prompting | Guiding the model with a few examples. |
| Guardrail | A check that rejects an answer that breaks a rule. |
| Repair pass | One more attempt that includes the reasons for failure. |
| Fallback | The safe reply used when generation cannot be trusted. |
| Rendering | Turning structured data into readable text. |
| Intent | What the user is trying to do with a message. |
| Router | The part that chooses which path a message takes. |
| Regex | A pattern used to match text. |
| Persona | The identity and voice given to the model. |
| Temperature | How varied the model's word choices are. |
| Deterministic | Always producing the same output for the same input. |
| Markdown | Simple text formatting used to display answers. |

---

## 19. How to study the new code

Read these after the files listed in section 8:

1. `src/casual.py`  
   See how a message is routed and how Indra's casual voice is built.
2. `src/schema.py`  
   See the answer form, JSON parsing, and rendering.
3. `src/guardrails.py`  
   See each rule an answer must pass.
4. `src/ollama_client.py`  
   See how an optional schema is sent to Ollama.
5. `src/chat.py`  
   See how routing, generation, checking, repair, and fallback fit together.
6. `app.py`  
   See the progress bar and how answers are displayed.
7. `eval/run_answer_eval.py`  
   See how finished answers are scored.

When something looks wrong in the updated chat, continue the earlier debugging order:

1. Was the page ingested?
2. Was it chunked with the right chapter and pages?
3. Did retrieval return the right parent?
4. Did the router choose the right path?
5. Did the model produce valid JSON?
6. Which guardrail failed?
7. Did rendering display the fields correctly?

---

## 20. The updated idea in one paragraph

Director Indra still finds evidence the same way: the book is cleaned, chunked, indexed, and searched by meaning and keywords. What changed is everything around the answer. A router first decides whether the user wants to chat or work on story craft. Casual messages get a quick, friendly reply in Indra's own voice. Book questions go through retrieval, and the model fills a fixed answer form that is validated, checked against the retrieved passages, repaired once if needed, and then rendered with consistent headings. A progress bar shows each stage, and the code can be cloned and rebuilt on another device. The result is a local assistant that can teach, coach, and talk, while keeping its story-craft answers tied to *The Anatomy of Story*.
