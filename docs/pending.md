# Pending tasks

This file keeps work that is planned, but not started yet.

Other updates can happen first. This file is here so the later agentic work is not forgotten.

---

## Task 1: Turn Director Indra into an agentic AI project

**Status:** Pending

**Goal:** Keep Director Indra as a local story teacher and coach, and change the answer path so the model can pursue a goal through a reasoning loop.

This task is for learning **agentic AI** and the **reasoning loop**. The loop is often taught as **ReAct**: reason, act, check the result, and repeat.

### Why this is pending

The current project is already useful as a RAG chatbot. Before changing it, the existing pieces should stay stable: local Ollama models, retrieval, controlled generation, casual chat, and file attachments.

Agentic work will touch search, citations, prompts, and the chat flow. It should be done as its own later task, after the current behavior is safe to keep.

### What the project is today

Director Indra is an **AI application**, not an agent.

- `qwen3.5:4b` is a general local model.
- The application gives it a role with prompts.
- Python decides every step in `src/chat.py`.
- The model writes text inside a step. It does not choose the next step.

The current book path is fixed:

1. Decide whether the message is casual or about the book.
2. Choose teach, coach, or mixed.
3. Search *The Anatomy of Story*.
4. Ask the model for a structured answer.
5. Check the answer, and repair it once if the checks fail.
6. Return the reply.

Some steps already call the model more than once, such as routing an unclear message or repairing a bad answer. Those calls are still chosen by the code in advance. That is not an agent loop.

The index is also built for one book. `src/index.py` uses one Chroma collection, `anatomy_of_story`. Citations in `src/schema.py` only allow chapters 1 to 11, with no book name.

### What agentic means for this project

**Agentic AI** is AI that pursues a goal through a reasoning loop. It can choose an action, use a tool, look at the result, and continue.

One agent is enough. A group of agents is a multi-agent system, and that is not required for this task.

The loop for Director Indra should be:

1. Read the user's goal.
2. Reason about the next useful action.
3. Call one tool.
4. Read the tool result.
5. Repeat, with a hard step limit.
6. Write the final answer.

The model should return one JSON action at a time. Python should run the tool. The model should not open files or search the index by itself.

Example action:

```json
{"action": "search_book", "book": "anatomy_of_story", "query": "designing principle"}
```

### What should stay the same

- The machine limit stays: Apple M1, 16 GB, local Ollama only.
- The chat model stays `qwen3.5:4b`.
- The embedding model stays `qwen3-embedding:0.6b`.
- Teach, coach, mixed, and casual modes stay.
- Book answers stay grounded and cited.
- Guardrails stay in Python, outside the model.
- Casual chat can skip the agent loop, so greetings stay fast.
- Copyrighted book PDFs stay out of the public repository.

### Feature 1: Add two or three more books

This is the main reason to add a loop. With only *The Anatomy of Story*, the agent has little to decide.

Each extra book needs:

- a local PDF supplied by the user
- its own chapter or page map
- a `book_id` on every chunk
- its own search collection, or one collection with a `book` field
- citations that name the book, chapter, and pages

*The Anatomy of Story* should remain the main source, so Indra stays a Truby coach. The other books should be optional support. The agent can open them when the question needs a comparison or when the first search is weak.

Good companions are other storytelling craft books the user owns. The exact titles can be chosen when this task starts.

### Feature 2: Give the model tools

The tools should be small and named clearly.

| Tool | Purpose |
| --- | --- |
| `list_books` | Show which books are available |
| `search_book` | Search one chosen book |
| `search_all_books` | Search every book when the right source is unclear |
| `read_pages` | Open a chapter or page range after a search |
| `read_attachment` | Use a file or image the user attached |
| `ask_user` | Ask one missing question, such as the hero's goal |
| `finish` | Return the final cited answer |

A coaching question could then run like this:

1. The user says: "Coach this scene I attached."
2. The agent reads the attachment.
3. It searches *The Anatomy of Story* for scene construction.
4. The passages look thin, so it searches a second book.
5. It checks that the citations match the retrieved pages.
6. It writes the coaching answer.

### Feature 3: Search again when the first result is weak

If the best passage score is low, or the passages do not answer the question, the agent should be able to rewrite the query or try another book.

This replaces the current habit of searching once and then answering from whatever came back.

### Feature 4: Remember the user's story

Store a short memory of the user's story, such as the premise, hero, opponent, and the last coaching note.

Before a follow-up, the agent should read that memory. This lets later coaching stay about the same story.

### Feature 5: Ask before coaching

If the user says "coach my story" and gives no details, the agent should ask one question instead of guessing.

`ask_user` should stop the loop and wait for the next message.

### Feature 6: Plan a larger task

A request such as "Help me build a premise, a character web, and an opening scene" should become separate steps, with a check after each step.

The agent should not try to finish a long coaching plan in one reply.

### Feature 7: Keep the guardrails

The agent may choose tools. It must not skip the answer checks.

Python should still reject an answer when:

- the mode is wrong
- a required field is empty
- a citation was not in the retrieved passages
- a watched Truby term appears without support from the retrieved passages or the user's attachment

A 4B model will sometimes choose a poor action or return invalid JSON. The limits have to stay in code.

### Limits so the project stays fast

Each loop step is another model call. On this Mac, a question that needs three searches will be slower than today's single search.

Keep these limits:

- at most 4 tool calls per question
- one tool at a time
- short tool results, because the context window is 8,192 tokens
- a timeout, and a fallback answer if the action JSON is invalid
- no second model loaded just to plan

### Suggested build order

Do this task in small steps, and test each step before the next one.

1. Add `book_id` and one extra book, while the code still chooses the search.
2. Add the tool list and the JSON action format.
3. Add the loop, with a maximum of 4 steps.
4. Let the agent choose which book to search.
5. Add story memory and `ask_user`.
6. Consider more than one agent only after the single agent works.

### Done when

Task 1 is complete when all of the following are true:

- A question can cause more than one search when the first result is weak.
- The agent can choose a book, and citations name that book.
- Attachments can be read as a tool, not only as a fixed first step.
- The agent can ask one missing question before coaching.
- The step limit, invalid-action fallback, and citation guardrails all work.
- Casual chat still works without entering the loop.
- The project still runs locally on this Mac with Ollama.

### Not part of this task

- Training or fine-tuning a new model
- Cloud models or API keys
- A team of several agents in the first version
- Putting copyrighted book text or PDFs into the public repository
