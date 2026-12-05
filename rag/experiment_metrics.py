import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .corpus import read_json, write_json_atomic

MODES = ("baseline", "agent")
TOOL_METHODS = {
    "search_docs": "vector",
    "search_fulltext": "fulltext",
    "grep_corpus": "grep",
    "list_dir": "navigation",
    "read_file": "navigation",
}
REVIEW_FIELDS = (
    "mode", "id", "type", "question", "answer", "reference_answer", "model_status",
    "expected_facts", "expected_sources", "missing", "disqualifying_errors", "sources", "error",
    "verdict", "confirmed_fact_ids", "has_factual_claims", "all_claims_supported", "notes",
)


def read_journal(path: Path, mode: str, expected_ids: set[str]) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if not line.endswith(b"\n"):
                    break
                raise ValueError(f"{path.name}, строка {number}: повреждённый JSON.") from error
            if row.get("mode") != mode or row.get("id") not in expected_ids or row["id"] in rows:
                raise ValueError(f"{path.name}, строка {number}: неверный режим или ID вопроса.")
            rows[row["id"]] = row
    return rows


def covered_fact_ids(facts: list[dict], ids: list[str], chunks: dict[str, dict]) -> list[str]:
    lines = defaultdict(set)
    for chunk_id in ids:
        chunk = chunks[chunk_id]
        lines[chunk["path"]].update(range(chunk["start_line"], chunk["end_line"] + 1))
    return [
        fact["id"]
        for fact in facts
        if all(
            lines[span["path"]].issuperset(range(span["start_line"], span["end_line"] + 1))
            for span in fact["evidence"]
        )
    ]


def model_status(row: dict) -> str:
    response = row.get("response")
    return response["status"] if response else ""


def tool_routes(steps: list[dict]) -> list[tuple[str, str]]:
    successful = [
        step for step in steps
        if step["action"] == "tool" and step["result"]["status"] == "ok"
    ]
    return [(left["tool"], right["tool"]) for left, right in zip(successful, successful[1:])]


def automatic_metrics(entries: list[dict], missing: list[str]) -> dict:
    completed = [
        entry["row"]["elapsed_seconds"] for entry in entries
        if entry["row"]["response"] and not entry["row"]["error"]
    ]
    answerable = [entry for entry in entries if entry["item"]["expected_facts"]]
    routes = [
        (entry["item"]["id"], previous, following)
        for entry in entries
        for previous, following in tool_routes(entry["row"].get("steps", []))
    ]
    llm_timeouts = sum(
        event["error_type"] in {"APITimeoutError", "TimeoutError"}
        for entry in entries for event in entry["row"].get("llm_events", [])
    )
    tool_timeouts = sum(
        step["action"] == "tool" and step["result"].get("error_code") == "timeout"
        for entry in entries for step in entry["row"].get("steps", [])
    )
    return {
        "recorded": len(entries),
        "missing_question_ids": missing,
        "model_statuses": dict(Counter(model_status(entry["row"]) for entry in entries if model_status(entry["row"]))),
        "errors": dict(Counter(entry["row"]["error"] for entry in entries if entry["row"]["error"])),
        "stop_reasons": dict(Counter(entry["row"]["stop_reason"] for entry in entries if entry["row"].get("stop_reason"))),
        "median_seconds": median(completed) if completed else None,
        "latency_samples": len(completed),
        "timeouts": llm_timeouts + tool_timeouts,
        "llm_timeouts": llm_timeouts,
        "tool_timeouts": tool_timeouts,
        "llm_calls": sum(entry["row"]["llm_calls"] for entry in entries),
        "tool_calls": {
            tool: sum(entry["row"]["tool_calls"].get(tool, 0) for entry in entries)
            for tool in TOOL_METHODS
        },
        "fact_coverage": {
            "expected_facts": sum(len(entry["item"]["expected_facts"]) for entry in answerable),
            "answerable_questions": len(answerable),
            "retrieved_facts": sum(len(entry["retrieved_facts"]) for entry in answerable),
            "context_facts": sum(len(entry["context_facts"]) for entry in answerable),
            "full_retrieval_questions": sum(
                len(entry["retrieved_facts"]) == len(entry["item"]["expected_facts"])
                for entry in answerable
            ),
            "full_context_questions": sum(
                len(entry["context_facts"]) == len(entry["item"]["expected_facts"])
                for entry in answerable
            ),
        },
        "search_switches": [
            {"id": question_id, "from": previous, "to": following}
            for question_id, previous, following in routes
            if TOOL_METHODS[previous] != TOOL_METHODS[following]
        ],
        "navigation_route_questions": sorted({
            question_id for question_id, previous, following in routes
            if (previous, following) == ("list_dir", "read_file")
        }),
    }


def write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def review_row(item: dict, row: dict, mode: str) -> dict:
    return {
        "mode": mode,
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "answer": (row["response"] or {}).get("answer", ""),
        "reference_answer": item["reference_answer"],
        "model_status": model_status(row),
        "expected_facts": "\n".join(f"{fact['id']}  {fact['fact']}" for fact in item["expected_facts"]),
        "expected_sources": "\n".join(
            f"{fact['id']}  {url}" for fact in item["expected_facts"] for url in fact["sources"]
        ),
        "missing": item.get("missing", ""),
        "disqualifying_errors": "\n".join(item.get("disqualifying_errors", [])),
        "sources": "\n".join(
            f"{source['id']}  {source['path']}:{source['start_line']}–{source['end_line']}  {source['url']}"
            for source in row["sources"]
        ),
        "error": row["error"] or "",
        "verdict": "failed" if row["error"] else "",
    }


def manual_metrics(entries: list[dict], reviews: dict[str, dict]) -> dict:
    answerable = Counter()
    unanswerable = Counter()
    checked_claims = supported_claims = pending_claims = confirmed_facts = 0
    for entry in entries:
        item, row = entry["item"], entry["row"]
        review = reviews.get(item["id"], {})
        facts = item["expected_facts"]
        verdict = "failed" if row["error"] else (review.get("verdict") or "").strip().lower()
        allowed = {"full", "partial", "incorrect"} if facts else {"correct_refusal", "incorrect"}
        if verdict and verdict not in allowed and not row["error"]:
            raise ValueError(f"review.csv: неверный verdict для {row['mode']}/{item['id']}.")
        (answerable if facts else unanswerable).update([verdict or "pending"])

        fact_ids = set((review.get("confirmed_fact_ids") or "").replace(",", " ").split())
        if not fact_ids.issubset({fact["id"] for fact in facts}):
            raise ValueError(f"review.csv: неизвестный ID факта для {row['mode']}/{item['id']}.")
        confirmed_facts += len(fact_ids)
        has_claims = (review.get("has_factual_claims") or "").strip().lower()
        supported = (review.get("all_claims_supported") or "").strip().lower()
        if {has_claims, supported} - {"", "yes", "no"} or (supported and has_claims != "yes"):
            raise ValueError(f"review.csv: проверьте поля для ссылок у {row['mode']}/{item['id']}.")
        if has_claims == "yes":
            checked_claims += bool(supported)
            supported_claims += supported == "yes"
            pending_claims += not supported
    return {
        "answerable": {
            "full": answerable["full"], "partial": answerable["partial"],
            "incorrect": answerable["incorrect"] + answerable["failed"],
            "failed": answerable["failed"], "pending": answerable["pending"],
        },
        "unanswerable": {
            "correct_refusal": unanswerable["correct_refusal"],
            "incorrect": unanswerable["incorrect"] + unanswerable["failed"],
            "failed": unanswerable["failed"], "pending": unanswerable["pending"],
        },
        "confirmed_facts": confirmed_facts,
        "citations": {"fully_supported": supported_claims, "checked": checked_claims, "pending": pending_claims},
    }


def summarize_run(directory: Path) -> dict:
    manifest = read_json(directory / "manifest.json")
    questions = read_json(directory / "questions.json")
    chunks = {chunk["id"]: chunk for chunk in read_json(directory / "chunks.json")}
    expected_ids = {item["id"] for item in questions}
    journals = {
        mode: read_journal(directory / f"{mode}.jsonl", mode, expected_ids) for mode in MODES
    }
    review_path = directory / "review.csv"
    if not review_path.exists():
        write_csv(review_path, REVIEW_FIELDS, (
            review_row(item, journals[mode][item["id"]], mode)
            for item in questions for mode in MODES if item["id"] in journals[mode]
        ))
    reviews = {mode: {} for mode in MODES}
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        for review in csv.DictReader(stream):
            mode, question_id = review["mode"], review["id"]
            if mode not in reviews or question_id not in journals[mode] or question_id in reviews[mode]:
                raise ValueError(f"review.csv: неверный режим или ID {mode}/{question_id}.")
            reviews[mode][question_id] = review

    metrics = {"run_status": manifest["status"], "expected_per_mode": len(questions), "modes": {}}
    entries = {}
    for mode, rows in journals.items():
        entries[mode] = {}
        for item in questions:
            question_id = item["id"]
            if question_id not in rows:
                continue
            row = rows[question_id]
            entries[mode][question_id] = {
                "item": item,
                "row": row,
                "retrieved_facts": covered_fact_ids(item["expected_facts"], row["retrieved_ids"], chunks),
                "context_facts": covered_fact_ids(item["expected_facts"], row["context_ids"], chunks),
            }
        mode_entries = list(entries[mode].values())
        missing = [item["id"] for item in questions if item["id"] not in rows]
        metrics["modes"][mode] = automatic_metrics(mode_entries, missing)
        metrics["modes"][mode]["manual"] = manual_metrics(mode_entries, reviews[mode])

    comparison = []
    for item in questions:
        question_id = item["id"]
        pair = {"id": question_id, "type": item["type"], "question": item["question"]}
        for mode in MODES:
            entry = entries[mode].get(question_id, {})
            row = entry.get("row", {})
            values = {
                "status": model_status(row),
                "error": row.get("error"),
                "seconds": row.get("elapsed_seconds"),
                "llm_calls": row.get("llm_calls"),
                "retrieved_facts": " ".join(entry.get("retrieved_facts", [])),
                "context_facts": " ".join(entry.get("context_facts", [])),
                "verdict": reviews[mode].get(question_id, {}).get("verdict", ""),
                **{f"{name}_calls": row["tool_calls"].get(name, 0) if row else None for name in TOOL_METHODS},
            }
            pair.update({f"{mode}_{key}": value for key, value in values.items()})
        baseline_time, agent_time = pair["baseline_seconds"], pair["agent_seconds"]
        pair["agent_minus_baseline_seconds"] = (
            round(agent_time - baseline_time, 6) if baseline_time is not None and agent_time is not None else None
        )
        comparison.append(pair)
    write_csv(directory / "comparison.csv", tuple(comparison[0]), comparison)
    write_json_atomic(directory / "metrics.json", metrics)
    return metrics
