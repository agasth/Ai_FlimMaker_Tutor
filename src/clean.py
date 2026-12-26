from __future__ import annotations

import re
from functools import lru_cache

from src.config import WORDS_PATH

WATERMARK_RE = re.compile(r"oceanofpdf(?:\s*\.?\s*com)?", re.I)
HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
SPACE_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
SMALL_CAPS_RE = re.compile(r"\b(?:[A-Z]\s+){2,}[A-Z]{1,}\b")

EXTRA_WORDS = {
    "storyteller",
    "storytellers",
    "storytelling",
    "fake-ally",
    "designing",
    "truby",
    "godfather",
    "tootsie",
    "casablanca",
    "chinatown",
    "screenplay",
    "voiceover",
    "voice-over",
    "sollozzo",
    "skills",
    "falls",
    "tells",
    "killed",
    "we'll",
    "i'll",
    "you'll",
    "they'll",
    "he'll",
    "she'll",
    "it'll",
    "that'll",
    "who's",
    "what's",
    "that's",
    "there's",
    "here's",
    "let's",
}

@lru_cache(maxsize=1)
def load_dictionary() -> set[str]:
    words: set[str] = set()
    if WORDS_PATH.exists():
        for line in WORDS_PATH.read_text(errors="ignore").splitlines():
            word = line.strip().lower()
            if word:
                words.add(word)
    words.update(EXTRA_WORDS)
    inflected: set[str] = set()
    for word in list(words):
        if not word.isalpha() or len(word) < 3:
            continue
        inflected.add(word + "s")
        inflected.add(word + "ed")
        inflected.add(word + "ing")
        if word.endswith("e"):
            inflected.add(word + "d")
            inflected.add(word[:-1] + "ing")
        if word.endswith("y") and len(word) > 3:
            inflected.add(word[:-1] + "ies")
            inflected.add(word[:-1] + "ied")
    words.update(inflected)
    return words


def _known(word: str, dictionary: set[str] | None = None) -> bool:
    dictionary = dictionary or load_dictionary()
    cleaned = re.sub(r"[^a-z'-]", "", word.lower())
    if not cleaned:
        return True
    if cleaned in dictionary:
        return True
    if cleaned.endswith("'s") and cleaned[:-2] in dictionary:
        return True
    if cleaned.endswith("s") and cleaned[:-1] in dictionary:
        return True
    if cleaned.endswith("es") and cleaned[:-2] in dictionary:
        return True
    if cleaned.endswith("ies") and (cleaned[:-3] + "y") in dictionary:
        return True
    return False


def _preserve_case(original: str, repaired: str) -> str:
    if original.isupper():
        return repaired.upper()
    if original[0].isupper():
        return repaired[0].upper() + repaired[1:]
    return repaired


def _collapse_small_caps(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        return match.group(0).replace(" ", "")

    text = SMALL_CAPS_RE.sub(repl, text)
    lines = text.splitlines()
    if lines:
        tokens = lines[0].split()
        if tokens and len(tokens[0]) == 1 and tokens[0].isupper():
            acc = tokens[0]
            consumed = 1
            for idx, token in enumerate(tokens[1:], start=1):
                if not token.isupper():
                    break
                candidate = acc + token
                acc = candidate
                consumed = idx + 1
                if acc.lower() in load_dictionary():
                    break
            if consumed > 1 and (acc.lower() in load_dictionary() or len(acc) > 3):
                lines[0] = " ".join([acc] + tokens[consumed:])
    return "\n".join(lines)


def repair_ll_damage(text: str) -> str:
    dictionary = load_dictionary()

    def try_join(left: str, right: str) -> str | None:
        left_core = re.sub(r"[^A-Za-z']", "", left)
        right_core = re.sub(r"[^A-Za-z']", "", right)
        if not left_core or not right_core or not right_core.islower():
            return None
        if not (left_core.lower().endswith("l") or right_core.lower() == "s"):
            return None
        left_known = left_core.lower() in dictionary
        suffix_like = right_core.lower() in {"s", "es", "ed", "ing", "er", "ers", "y", "ly"}
        for candidate in (f"{left_core}{right_core}", f"{left_core}l{right_core}"):
            if candidate.lower() not in dictionary and not _known(candidate, dictionary):
                continue
            inserted_ll = candidate.lower() == f"{left_core.lower()}l{right_core.lower()}"
            if left_known and not suffix_like and not inserted_ll:
                continue
            return left.replace(left_core, candidate, 1) if left.endswith(left_core) else candidate
        return None

    rebuilt_lines: list[str] = []
    for line in text.splitlines():
        tokens = line.split(" ")
        joined_tokens: list[str] = []
        idx = 0
        while idx < len(tokens):
            if idx + 1 < len(tokens):
                joined = try_join(tokens[idx], tokens[idx + 1])
                if joined:
                    joined_tokens.append(joined)
                    idx += 2
                    continue
            joined_tokens.append(tokens[idx])
            idx += 1
        rebuilt_lines.append(" ".join(joined_tokens))
    text = "\n".join(rebuilt_lines)

    def restore_token(match: re.Match[str]) -> str:
        token = match.group(0)
        lower = token.lower()
        candidates: list[str] = []
        if lower.endswith("l") and not lower.endswith("ll"):
            candidates.append(lower + "l")
        if not _known(lower, dictionary):
            if "l" in lower:
                for idx, char in enumerate(lower):
                    if char == "l":
                        candidates.append(lower[: idx + 1] + "l" + lower[idx + 1 :])
            candidates.append(lower + "l")
            if lower.endswith("'l"):
                candidates.append(lower + "l")
        for candidate in candidates:
            if _known(candidate, dictionary):
                return _preserve_case(token, candidate)
        return token

    return TOKEN_RE.sub(restore_token, text)


def clean_page_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = WATERMARK_RE.sub(" ", text)

    def rejoin_hyphen(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        joined = f"{left}{right}"
        if _known(joined):
            return joined
        return f"{left}-{right}"

    text = HYPHEN_BREAK_RE.sub(rejoin_hyphen, text)
    text = text.replace("\u00ad", "")

    def rejoin_linebreak(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        for candidate in (f"{left}{right}", f"{left}l{right}"):
            if _known(candidate):
                return candidate
        return match.group(0)

    text = re.sub(r"\b([A-Za-z]{3,})\n([a-z]{2,})\b", rejoin_linebreak, text)
    text = _collapse_small_caps(text)
    text = SPACE_RE.sub(" ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    text = repair_ll_damage(text)

    def repair_hyphen_token(match: re.Match[str]) -> str:
        joined = f"{match.group(1)}{match.group(2)}"
        if _known(joined):
            return joined
        return match.group(0)

    text = re.sub(r"\b([A-Za-z]+)-([A-Za-z]+)\b", repair_hyphen_token, text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()
