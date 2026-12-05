import json
from pathlib import Path

from .corpus import read_json
from .pipeline import run_question


def evaluate(
    questions_path: Path, output: Path, search_docs, answer_chain, *, agent_runner=None
) -> tuple[int, int]:
    questions = read_json(questions_path)
    if not questions:
        raise ValueError("Файл контрольных вопросов пуст.")
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with output.open("w", encoding="utf-8") as journal:
        for item in questions:
            question = item["question"]
            if agent_runner is None:
                result = run_question(question, search_docs, answer_chain)
            else:
                result = agent_runner(question)
            row = {
                "id": item["id"],
                "type": item["type"],
                "question": question,
                "mode": "baseline" if agent_runner is None else "agent",
                "retrieved_ids": result.retrieved_ids,
                "context_ids": result.context_ids,
                "context_chars": result.context_chars,
                "response": result.answer.model_dump() if result.answer else None,
                "sources": [
                    {
                        "id": chunk.id,
                        "url": chunk.url,
                        "path": chunk.path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                    }
                    for chunk in result.sources
                ],
                "validation": result.validation,
                "error": result.error,
                "detail": result.detail,
                "raw_response": result.raw_response,
                "elapsed_seconds": round(result.elapsed_seconds, 6),
                "vector_search_calls": result.tool_calls.get("search_docs", 0),
                "tool_calls": result.tool_calls,
                "llm_calls": result.llm_calls,
            }
            if agent_runner is not None:
                row.update(steps=result.steps, stop_reason=result.stop_reason)
            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            journal.flush()
            errors += result.error is not None
            status = result.answer.status if result.answer else result.error
            print(f'{item["id"]}  {status}  {result.elapsed_seconds:.2f} с', flush=True)
    return len(questions), errors
