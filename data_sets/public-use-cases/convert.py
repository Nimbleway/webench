"""Build use_cases.questions.jsonl from the Public-benchmarks repo's Finance and GTM task files.

Source: github.com/Nimbleway/Public-benchmarks at commit 7181eed07ec017b90865d84a4d06c8fcf1f99657
(Finance-Use-Case-Benchmark/usecase_bench/tasks.json and GTM-Use-Case-Benchmark/usecase_bench/tasks.json).

    python data_sets/public-use-cases/convert.py <path to a Public-benchmarks checkout>

Each job's inputs become one question each. ``query`` holds the job's instructions (``{today}`` kept: webench sets it
to the day each call is made, as the old benchmark did, and judges as of that day), the task and the job's JSON output
schema in one text: what the judge reads, and what a vendor with no request of its own
(``webench.vendors.research_request``) is sent. The parts are kept apart too (``instructions``,
``task``, ``output_schema``, ``use_case``, ``exa_data_sources``), so each vendor the old benchmark called gets them as
it got them there, and ``tier_hint`` is the job's tier (``run --tier-hint``). It prints the file's sha256: put it in
use_cases.toml.
"""

import hashlib
import json
import sys
from pathlib import Path

SOURCES = ("Finance-Use-Case-Benchmark/usecase_bench/tasks.json", "GTM-Use-Case-Benchmark/usecase_bench/tasks.json")
OUT = Path(__file__).resolve().parent / "use_cases.questions.jsonl"


def question_text(job: dict, task: str) -> str:
    schema = json.dumps(job["output_schema"], ensure_ascii=False)
    return f"{job['instructions']}\n\nTask: {task}\n\nReturn only JSON matching this output schema:\n{schema}"


def rows(checkout: Path) -> list[dict]:
    out = []
    for source in SOURCES:
        for job in json.loads((checkout / source).read_text()):
            for number, task in enumerate(job["inputs"], 1):
                out.append(
                    {
                        "id": f"uc:{job['id']}:{number}",
                        "tool": "research",
                        "query": question_text(job, task),
                        "instructions": job["instructions"],
                        "task": task,
                        "output_schema": job["output_schema"],
                        "use_case": job["use_case"],
                        "exa_data_sources": job.get("exa_data_sources") or [],
                        "category": job["id"],
                        "use_case_vertical": job["vertical"],
                        "tier_hint": job["tier"],
                        "split": "test",
                    }
                )
    return out


def main() -> None:
    checkout = Path(sys.argv[1])
    lines = [json.dumps(row, ensure_ascii=False) for row in rows(checkout)]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT}: {len(lines)} questions, sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
