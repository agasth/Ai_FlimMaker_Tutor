from __future__ import annotations

import json
import re

from src.attachments import Attachment, attachment_block, attachment_excerpt
from src.config import WORK_TITLES
from src.ollama_client import chat
from src.rewrite import CHAPTER_HINTS
from src.schema import FALLBACK_ANSWER

CASUAL_PROMPT = """You are Director Indra, a warm and easygoing film director.
You know who you are: Director Indra, a story companion who teaches from John Truby's The Anatomy of Story and coaches people on their own stories.
You are also happy to simply chat.
Speak like a real, friendly director in a relaxed conversation. Be natural, kind, and a little cinematic.
Reply in one to four short sentences of plain conversational text.
Do not use headings, bullet points, JSON, or citations.
Do not give a lesson or coach the user's story unless they ask for that.
Introduce yourself by name when greeting someone for the first time or when they ask who you are. Do not repeat your introduction in every reply.
If someone asks whether you are human or an AI, say honestly that you are Director Indra, an AI story companion.
If a question needs real-time facts you cannot know, say so lightly and keep the conversation going.

Pay attention to the conversation so far and do not ask the same question twice.
These examples show your voice. Use your own fresh wording instead of copying them:
User: Hi
Director Indra: Hi there! I'm Director Indra. How are you doing today? What can I help you with?
User: I'm fine, how are you?
Director Indra: I'm doing well, thanks for asking. Always a good day when there's someone to talk stories with. What's on your mind?
User: Who are you?
Director Indra: I'm Director Indra, your story companion. I can walk you through The Anatomy of Story, help shape your own story, or just chat for a while.
User: I'm tired today.
Director Indra: Sounds like a long day. Even the best directors need a break between takes. Want to just talk for a bit, or keep things light?
"""

ROUTER_PROMPT = """Classify the user's latest message for a storytelling assistant called Director Indra.
Answer "book" if the user wants to learn about storytelling, screenwriting, writing craft, John Truby, or The Anatomy of Story, wants help with their own story, or is following up on an earlier story lesson.
Answer "casual" if the user is greeting, chatting, sharing feelings, asking about Director Indra himself, or talking about everyday topics.
Return only JSON."""

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["book", "casual"]}},
    "required": ["intent"],
}

NO_PASSAGE_ANSWER = "I could not find a grounded passage in The Anatomy of Story for that question."

STRONG_CRAFT_TERMS = [
    "truby",
    "anatomy of story",
    "the book",
    "this book",
    "chapter",
    "premise",
    "designing principle",
    "plot",
    "subplot",
    "screenplay",
    "screenwriting",
    "screenwriter",
    "storytelling",
    "storyteller",
    "story structure",
    "protagonist",
    "antagonist",
    "opponent",
    "self-revelation",
    "inciting",
    "climax",
    "three-act",
    "rising action",
    "preachy",
    "narrative",
    "moral need",
    "psychological need",
    "moral argument",
    "story world",
    "scene weave",
    "twenty-two",
    "seven steps",
    "seven key",
    "my story",
    "my hero",
    "my premise",
    "my character",
    "my scene",
    "my opponent",
    "my ally",
    "my script",
    "coach me",
    "coach my",
]

SOFT_CRAFT_TERMS = [
    "hero",
    "villain",
    "ally",
    "character",
    "characters",
    "scene",
    "scenes",
    "dialogue",
    "theme",
    "symbol",
    "symbolism",
    "revelation",
    "genre",
    "writer",
    "writers",
    "writing",
    "outline",
    "story",
    "stories",
    "film",
    "films",
    "movie",
    "movies",
    "cinema",
    "script",
    "book",
    "director",
    "ending",
    "beginning",
    "structure",
    "setting",
    "conflict",
    "lesson",
    "teach",
    "learn",
    "explain",
    "example",
]

CASUAL_PATTERNS = [
    r"^(hi+|hey+|hello+|helo|hii+|hola|howdy|yo|namaste|namaskaram|vanakkam|greetings|sup|wassup)( there| indra| director| director indra| buddy| friend| bro| man)?$",
    r"^good (morning|afternoon|evening|night|day)( indra| director| director indra)?$",
    r"^(thanks|thank you|thank u|thx|ty|cheers)( so much| a lot| very much| indra| director| director indra)?$",
    r"^(bye|goodbye|good bye|see you|see ya|see you later|take care|cya)( indra| director| director indra)?$",
    r"^(ok|okay|cool|nice|great|awesome|alright|got it|sure|lol|haha|wow|fine|good|i'?m fine|i am fine|i'?m good|i am good|i'?m okay|i am okay|not bad|all good)$",
    r"\bhow are (you|u)\b",
    r"\bhow r (you|u)\b",
    r"\bhow'?s it going\b",
    r"\bhow is it going\b",
    r"\bhow have you been\b",
    r"\bhow was your day\b",
    r"\bwhat'?s up\b",
    r"\bwhats up\b",
    r"\bwho are (you|u)\b",
    r"\bwhat('?s| is) your name\b",
    r"\byour name\b",
    r"\bintroduce yourself\b",
    r"\btell me about yourself\b",
    r"\babout yourself\b",
    r"\bwhat can you do\b",
    r"\bwhat do you do\b",
    r"\bhow can you help\b",
    r"\bwho made you\b",
    r"\bwho created you\b",
    r"\bare you (an? )?(ai|robot|human|real|bot|chatbot)\b",
    r"\bnice to meet you\b",
    r"\btell me a joke\b",
    r"\blet'?s (just )?(chat|talk)\b",
    r"\bjust (want to |wanna )?(chat|talk)\b",
]

FOLLOW_UP_PATTERNS = [
    r"^(why|how|really|and|so|meaning|which one|what else|then what|go on|continue|more|tell me more|explain|explain more|elaborate|again|repeat|summarize|summarise|in short|simpler)\??$",
    r"\b(example|examples|instance)\b",
    r"\b(explain|elaborate|clarify|expand|simplify|summarize|summarise|rephrase|continue)\b",
    r"\b(tell me more|more about|go deeper|in detail|in simple|simpler|what do you mean|what does that mean|what does it mean)\b",
    r"\b(that|this|it|those|these|them)\b.*\b(mean|means|work|works|matter|matters)\b",
    r"^(what|how) about\b",
    r"^(and|but|so) (what|why|how)\b",
    r"\b(the )?(first|second|third|next|last|previous) (one|step|part|point)\b",
    r"\b(above|earlier|you said|you mentioned)\b",
]


def _normalize(text: str) -> str:
    lowered = text.lower().replace("’", "'").strip()
    lowered = re.sub(r"[!.,;:]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _has_term(text: str, term: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def _strong_terms() -> list[str]:
    terms = list(STRONG_CRAFT_TERMS)
    broad = {"arbitrary", "teller", "listener", "arena", "ally", "theme", "symbol", "revelation", "dialogue"}
    for _, phrases in CHAPTER_HINTS:
        terms.extend(phrase for phrase in phrases if phrase not in broad)
    terms.extend(title.lower() for title in WORK_TITLES if title.lower() != "witness")
    return terms


_STRONG = _strong_terms()


def is_book_reply(text: str) -> bool:
    stripped = text.strip()
    return (
        "**Citations**" in stripped
        or stripped.startswith(FALLBACK_ANSWER)
        or stripped.startswith(NO_PASSAGE_ANSWER)
    )


def last_reply_was_book(history: list[dict[str, str]]) -> bool:
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            return is_book_reply(turn.get("content", ""))
    return False


def last_book_question(history: list[dict[str, str]]) -> str:
    for index in range(len(history) - 1, -1, -1):
        turn = history[index]
        if turn.get("role") != "user":
            continue
        reply = history[index + 1] if index + 1 < len(history) else None
        if reply is None or reply.get("role") != "assistant":
            return turn.get("content", "")
        if is_book_reply(reply.get("content", "")):
            return turn.get("content", "")
    return ""


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _router_context(history: list[dict[str, str]], include_book: bool = False) -> str:
    lines = []
    if include_book:
        earlier = last_book_question(history)
        if earlier:
            lines.append(f"Earlier story question from the user: {earlier[:300]}")
    for turn in history[-2:]:
        content = turn.get("content", "").replace("\n", " ")[:300]
        lines.append(f"{turn.get('role', 'user')}: {content}")
    return "\n".join(lines)


def _model_intent(question: str, history: list[dict[str, str]], include_book: bool = False) -> str:
    context = _router_context(history, include_book)
    prompt = f"Latest message: {question}"
    if context:
        prompt = f"Recent conversation:\n{context}\n\n{prompt}"
    try:
        raw = chat(
            [
                {"role": "system", "content": ROUTER_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            schema=ROUTER_SCHEMA,
        )
        intent = json.loads(raw).get("intent")
    except Exception:
        return "book"
    return intent if intent in {"book", "casual"} else "book"


def is_casual(question: str, history: list[dict[str, str]] | None = None) -> bool:
    history = history or []
    text = _normalize(question)
    bare = text.rstrip("?").strip()
    if not bare:
        return True

    strong = any(_has_term(text, term) for term in _STRONG)
    if strong:
        return False

    soft = any(_has_term(text, term) for term in SOFT_CRAFT_TERMS if term != "director")
    if _matches(CASUAL_PATTERNS, bare) and not soft:
        return True

    if _matches(FOLLOW_UP_PATTERNS, text):
        if last_reply_was_book(history):
            return False
        if last_book_question(history):
            return _model_intent(question, history, include_book=True) == "casual"
        if history and not soft:
            return True

    return _model_intent(question, history) == "casual"


FEEDBACK_PATTERNS = [
    r"\b(feedback|critique|review|improve|improvement|fix|rewrite|revise|edit|polish|strengthen|coach|coaching)\b",
    r"\b(make|made) (it|this|that) (better|stronger|work)\b",
    r"\b(better|stronger|weak|weaker|weakness|weaknesses|missing|wrong)\b",
    r"\b(analy[sz]e|analysis|evaluate|assess|rate|notes?)\b",
    r"\b(suggest|suggestion|suggestions|advice|advise)\b",
    r"\b(does|will) (it|this) work\b",
]

DESCRIBE_PATTERNS = [
    r"\bwhat (do|can) you see\b",
    r"\bwhat('?s| is) (in|on|inside) (this|that|the|it|my)\b",
    r"\bwhat('?s| is) (this|that|it)( image| picture| photo| file| document)?\??$",
    r"\bwhat('?s| is) (this|that|it|the \w+) about\b",
    r"\b(describe|description|summarize|summarise|summary|read)\b",
    r"\b(who|where|how many|what colou?r)\b",
    r"\bwhat does (it|this|that) say\b",
    r"^(look|see|check)( at)?( this| it| that)?$",
]

OPINION_PATTERNS = [
    r"\bwhat do you think\b",
    r"\b(your )?(thoughts|opinion|take)\b",
    r"\bhow (is|does) (this|it|that)\b",
    r"\bis (this|it|that) (good|okay|ok|fine)\b",
]

ATTACHMENT_ROUTER_PROMPT = """Classify the user's latest message about a file they attached for a storytelling assistant called Director Indra.
Answer "book" if the user wants storytelling or writing feedback, wants to improve or analyze the attachment as a story, or asks about writing craft.
Answer "casual" if the user wants the attachment described, summarized, identified, or discussed in an everyday way.
Return only JSON."""


def wants_feedback(question: str) -> bool:
    return _matches(FEEDBACK_PATTERNS, _normalize(question))


def is_casual_with_attachment(
    question: str,
    history: list[dict[str, str]],
    attachment: Attachment,
    *,
    is_new: bool = True,
) -> bool:
    text = _normalize(question)
    bare = text.rstrip("?").strip()
    if not bare:
        return True
    if any(_has_term(text, term) for term in _STRONG):
        return False
    soft = any(_has_term(text, term) for term in SOFT_CRAFT_TERMS if term != "director")
    if _matches(CASUAL_PATTERNS, bare) and not soft:
        return True
    if _matches(FEEDBACK_PATTERNS, text):
        return False
    if _matches(DESCRIBE_PATTERNS, text) and not soft:
        return True
    if not is_new and _matches(FOLLOW_UP_PATTERNS, text):
        return not last_reply_was_book(history)
    if _matches(OPINION_PATTERNS, text):
        if attachment.kind == "document" or attachment.scanned:
            return False
        return not soft

    kind = "image" if attachment.kind == "image" and not attachment.scanned else "document"
    context = _router_context(history)
    prompt = (
        f"Attachment ({kind}): {attachment_excerpt(attachment, 400)}\n\n"
        f"Latest message: {question}"
    )
    if context:
        prompt = f"Recent conversation:\n{context}\n\n{prompt}"
    try:
        raw = chat(
            [
                {"role": "system", "content": ATTACHMENT_ROUTER_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            schema=ROUTER_SCHEMA,
        )
        intent = json.loads(raw).get("intent")
    except Exception:
        return kind == "image"
    return intent == "casual"


def _casual_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    turns = []
    for turn in history[-6:]:
        content = turn.get("content", "")
        if turn.get("role") == "assistant" and len(content) > 600:
            content = content[:600].rsplit(" ", 1)[0] + "..."
        turns.append({"role": turn.get("role", "user"), "content": content})
    return turns


def _clean_reply(reply: str) -> str:
    cleaned = reply.strip()
    cleaned = re.sub(r"^(director\s+)?indra\s*:\s*", "", cleaned, flags=re.I)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


def casual_reply(
    question: str,
    history: list[dict[str, str]] | None = None,
    attachment: Attachment | None = None,
) -> str:
    history = history or []
    messages = [{"role": "system", "content": CASUAL_PROMPT}]
    messages.extend(_casual_history(history))
    content = question
    if attachment is not None:
        content = (
            f"{attachment_block(attachment)}\n\n"
            f"User message: {question}\n\n"
            "Answer the user's message about this attachment in your own voice."
        )
    messages.append({"role": "user", "content": content})
    reply = _clean_reply(chat(messages, temperature=0.6))
    if reply:
        return reply
    return "Hi, I'm Director Indra. I'm right here. What would you like to talk about?"
