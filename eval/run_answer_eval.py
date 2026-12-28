from __future__ import annotations

import json
from pathlib import Path

from src.chat import answer_mode, answer_question, classify_mode
from src.guardrails import check_answer
from src.schema import DirectorAnswer

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_questions.json"
REPORT = ROOT / "eval" / "answer_quality.json"

TEACH_HEADINGS = ["Short answer", "What Truby means", "Book example", "Citations"]
COACH_HEADINGS = ["Book rule", "What your story is doing", "One next step", "Citations"]


def expected_headings(mode: str) -> list[str]:
    if mode == "coach":
        return COACH_HEADINGS
    if mode == "mixed":
        return TEACH_HEADINGS + ["One next step"]
    return TEACH_HEADINGS


def score_answer(question: dict, result: dict) -> dict:
    mode = answer_mode(classify_mode(question["question"]))
    answer = result.get("answer") or ""
    sections = result.get("sections")
    passages = result.get("passages") or []
    headings_ok = all(heading in answer for heading in expected_headings(mode))
    citation_ok = "Citations" in answer and "Chapter" in answer
    parsed_ok = sections is not None
    grounded_ok = False
    mode_ok = result.get("mode") == mode
    next_step_ok = True
    failures: list[str] = []

    if parsed_ok:
        parsed = DirectorAnswer.model_validate(sections)
        failures = check_answer(parsed, passages, mode)
        grounded_ok = not failures
        if mode in {"coach", "mixed"}:
            next_step_ok = bool(parsed.coaching_step.strip())
        if mode == "teach":
            next_step_ok = not parsed.coaching_step.strip()
    else:
        failures = ["The checked answer was not available, so the fallback reply was used."]

    passed = all(
        [
            parsed_ok,
            headings_ok,
            citation_ok,
            grounded_ok,
            mode_ok,
            next_step_ok,
            bool(passages),
        ]
    )
    return {
        "id": question["id"],
        "passed": passed,
        "mode": mode,
        "parsed": parsed_ok,
        "headings": headings_ok,
        "citation": citation_ok,
        "grounded": grounded_ok,
        "next_step": next_step_ok,
        "failures": failures,
        "question": question["question"],
    }


def main() -> None:
    questions = json.loads(GOLDEN.read_text())
    rows = []
    passed = 0
    for question in questions:
        result = answer_question(question["question"], [])
        row = score_answer(question, result)
        passed += int(row["passed"])
        rows.append(row)
        status = "PASS" if row["passed"] else "FAIL"
        print(f"{row['id']}: {status} mode={row['mode']} failures={row['failures']}")
    report = {
        "passed": passed,
        "total": len(questions),
        "score": passed / max(len(questions), 1),
        "rows": rows,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"Answer quality = {report['score']:.2%} ({passed}/{len(questions)})")


if __name__ == "__main__":
    main()
