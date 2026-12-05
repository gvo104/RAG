import json
from pathlib import Path

from .corpus import read_json
from .pipeline import run_question


def evaluate(questions_path: Path, output: Path, search_docs, answer_chain) -> tuple[int, int]:
    questions = read_json(questions_path)
    if not questions:
        raise ValueError("Файл контрольных вопросов пуст.")
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with output.open("w", encoding="utf-8") as journal:
        for item in questions:
            result = run_question(item["question"], search_docs, answer_chain)
            row = {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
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
                "vector_search_calls": 1,
                "llm_calls": result.llm_calls,
            }
            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            journal.flush()
            errors += result.error is not None
            status = result.answer.status if result.answer else result.error
            print(f'{item["id"]}  {status}  {result.elapsed_seconds:.2f} с', flush=True)
    return len(questions), errors
