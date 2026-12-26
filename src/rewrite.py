from __future__ import annotations

CHAPTER_HINTS = [
    (1, ["teller", "listener", "three-act", "rising action", "define a story", "what story is"]),
    (2, ["premise", "designing principle", "high-concept", "high concept"]),
    (3, ["seven key", "seven steps", "psychological need", "moral need", "weakness and need"]),
    (4, ["character web", "fake-ally", "fake ally", "opponent", "ally"]),
    (5, ["moral argument", "preachy", "theme"]),
    (6, ["story world", "arena"]),
    (7, ["symbol web", "symbol"]),
    (8, ["twenty-two", "22 steps", "revelation", "plot"]),
    (9, ["scene weave", "scene list", "twenty-two-step", "empire strikes back"]),
    (10, ["symphonic", "dialogue", "well-constructed scene", "opening scene", "scene construction"]),
    (11, ["never-ending", "arbitrary ending", "arbitrary"]),
]


REWRITE_MAP = {
    "hero": "hero main character",
    "villain": "opponent",
    "bad guy": "opponent",
    "theme": "moral argument theme",
    "setting": "story world arena",
    "world": "story world",
    "outline": "seven steps twenty-two steps plot",
    "structure": "seven key story structure steps",
    "ending": "new equilibrium self-revelation",
    "beginning": "weakness need inciting event",
    "symbolism": "symbol web",
    "dialogue": "symphonic dialogue scene",
    "scene list": "scene weave scene list twenty-two-step tags",
}


def hinted_chapters(question: str) -> list[int]:
    lowered = question.lower()
    hits: list[int] = []
    for chapter, phrases in CHAPTER_HINTS:
        if any(phrase in lowered for phrase in phrases):
            hits.append(chapter)
    # More specific later chapters win when several hints fire.
    return hits


def rewrite_query(question: str) -> str:
    lowered = question.lower()
    extras: list[str] = []
    for source, target in REWRITE_MAP.items():
        if source in lowered and target not in lowered:
            extras.append(target)
    if extras:
        return f"{question} {' '.join(extras)}"
    return question
