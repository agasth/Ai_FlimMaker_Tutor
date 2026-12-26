from __future__ import annotations

import json
from pathlib import Path

from src.retrieve import retrieve

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_questions.json"
REPORT = ROOT / "eval" / "hit_at_6.json"


def hit(question: dict, passages: list[dict]) -> bool:
    blob = " ".join(
        f"{item['chapter']} {item['chapter_title']} {item['section']} {item['text']}"
        for item in passages
    ).lower()
    chapter_ok = any(item["chapter"] == question["chapter"] for item in passages)
    keyword_ok = any(keyword.lower() in blob for keyword in question["must_include_any"])
    return chapter_ok and keyword_ok


def main() -> None:
    questions = json.loads(GOLDEN.read_text())
    rows = []
    hits = 0
    for question in questions:
        passages = retrieve(question["question"], use_rerank=True)
        ok = hit(question, passages)
        hits += int(ok)
        rows.append(
            {
                "id": question["id"],
                "hit": ok,
                "chapters": [item["chapter"] for item in passages],
                "question": question["question"],
            }
        )
        print(f"{question['id']}: {'HIT' if ok else 'MISS'} chapters={[item['chapter'] for item in passages]}")
    report = {
        "hit_at_6": hits / max(len(questions), 1),
        "hits": hits,
        "total": len(questions),
        "rows": rows,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"Hit@6 = {report['hit_at_6']:.2%} ({hits}/{len(questions)})")


if __name__ == "__main__":
    main()
