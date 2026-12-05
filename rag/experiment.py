import hashlib
import json
import platform
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from . import config
from .agent import AgentRunner, build_planner_chain
from .corpus import read_json, write_json_atomic
from .evaluate import evaluate_questions, journal_row, write_journal_row
from .experiment_metrics import summarize_run
from .index import load_selected_index_with_directory
from .pipeline import build_answer_chain, create_chat_model, run_question
from .tools import GREP_TIMEOUT_SECONDS, MAX_CHUNKS, MAX_DIRECTORY_ENTRIES, MAX_GREP_LINES, MAX_READ_LINES

WARMUP = {
    "id": "warmup",
    "type": "warmup",
    "question": "Как называется команда PostgreSQL 17 для просмотра плана запроса?",
}


def new_run_directory(output_dir: Path | None, started: datetime) -> Path:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir
    runs = config.REPORT_DIR / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=started.strftime("%Y%m%d-%H%M%SZ-"), dir=runs))


def git_details() -> dict:
    def output(*arguments):
        return subprocess.check_output(
            ["git", *arguments], cwd=config.ROOT, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()

    try:
        return {"commit": output("rev-parse", "HEAD"), "dirty": bool(output("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def experiment_manifest(
    index: dict, index_dir: Path, questions_data: bytes, chunks_data: bytes, rg_version: str
) -> dict:
    return {
        "status": "running",
        "git": git_details(),
        "python": platform.python_version(),
        "rg": rg_version,
        "requirements_sha256": sha256((config.ROOT / "requirements.txt").read_bytes()),
        "package_versions": {
            package: version(package)
            for package in (
                "langchain-core", "langchain-openai", "numpy", "openai", "pydantic",
                "python-dotenv", "sentence-transformers", "torch", "transformers",
            )
        },
        "questions_sha256": sha256(questions_data),
        "index": {
            **index,
            "chunks_sha256": sha256(chunks_data),
            "vectors_sha256": sha256((index_dir / "vectors.npy").read_bytes()),
            "bm25_sha256": sha256((index_dir / "bm25.json").read_bytes()),
            "chunk_tokens": config.CHUNK_TOKENS,
            "overlap_tokens": config.OVERLAP_TOKENS,
            "top_k": config.TOP_K,
            "bm25_k1": config.BM25_K1,
            "bm25_b": config.BM25_B,
        },
        "model": {
            "name": config.LLM_MODEL,
            "reasoning_effort": config.LLM_REASONING_EFFORT,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": config.LLM_MAX_TOKENS,
            "timeout_seconds": config.LLM_TIMEOUT_SECONDS,
            "max_retries": 0,
            "context_chars": config.CONTEXT_CHARS,
        },
        "agent": {
            "max_steps": config.AGENT_MAX_STEPS,
            "max_tool_calls": config.AGENT_MAX_TOOL_CALLS,
            "grep_timeout_seconds": GREP_TIMEOUT_SECONDS,
            "grep_max_lines": MAX_GREP_LINES,
            "read_max_lines": MAX_READ_LINES,
            "list_max_entries": MAX_DIRECTORY_ENTRIES,
            "max_file_tool_chunks": MAX_CHUNKS,
        },
    }


def run_warmup(directory: Path, runners: dict) -> str | None:
    with (directory / "warmup.jsonl").open("x", encoding="utf-8") as journal:
        for mode, runner in runners.items():
            print(f"Прогрев {mode}…", flush=True)
            result = runner(WARMUP["question"])
            write_journal_row(journal, journal_row(WARMUP, result, mode))
            if result.error or result.stop_reason == "planner_error":
                return mode
    return None


def validate_questions(questions: list[dict]) -> None:
    if (
        not isinstance(questions, list)
        or any(not isinstance(item, dict) for item in questions)
        or Counter(item.get("type") for item in questions)
        != {"direct": 3, "paraphrased": 3, "multi_source": 3, "unanswerable": 3}
        or len({item.get("id") for item in questions}) != 12
    ):
        raise ValueError("Для сравнения нужен golden set из 12 уникальных вопросов, по 3 каждого типа.")
    for item in questions:
        if any(not item.get(key) for key in ("id", "question", "reference_answer")):
            raise ValueError("В golden set каждому вопросу нужны ID, текст и эталонный ответ.")
        facts = item.get("expected_facts")
        expects_facts = item["type"] != "unanswerable"
        if not isinstance(facts, list) or bool(facts) != expects_facts:
            raise ValueError(f"В golden set проверьте список фактов для {item['id']}.")
        if not expects_facts and not item.get("missing"):
            raise ValueError(f"В golden set опишите недостающие данные для {item['id']}.")
        for fact in facts:
            if not all(fact.get(key) for key in ("id", "fact", "sources", "evidence")):
                raise ValueError(f"В golden set для {item['id']} нужны факты с источниками и строками.")
            for span in fact["evidence"]:
                start, end = span.get("start_line"), span.get("end_line")
                if (
                    not span.get("path") or type(start) is not int or type(end) is not int
                    or not 1 <= start <= end
                ):
                    raise ValueError(f"В golden set проверьте диапазоны строк для {item['id']}.")


def run_experiment(output_dir: Path | None = None) -> int:
    questions_data = config.QUESTIONS_FILE.read_bytes()
    questions = json.loads(questions_data)
    validate_questions(questions)
    index_manifest = read_json(config.INDEX_DIR / "current.json")
    if index_manifest["selected"] != "fixed":
        raise ValueError("Для сравнения активируйте fixed: python -m rag index --strategy fixed.")
    if shutil.which("rg") is None:
        raise ValueError("Установите ripgrep (rg) для файловых инструментов агента.")
    try:
        rg_version = subprocess.check_output(["rg", "--version"], text=True, timeout=5).splitlines()[0]
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Не удалось проверить версию ripgrep (rg).") from error
    index, index_dir = load_selected_index_with_directory()
    if (index_dir.parent.name, index_dir.name) != (index_manifest["build"], index_manifest["selected"]):
        raise ValueError("Сборка индекса сменилась во время подготовки. Повторите запуск compare.")
    chunks_data = (index_dir / "chunks.json").read_bytes()
    manifest = experiment_manifest(index_manifest, index_dir, questions_data, chunks_data, rg_version)

    model = create_chat_model()
    answer_chain = build_answer_chain(model)
    agent = AgentRunner(index, index_dir, build_planner_chain(model), answer_chain)
    runners = {
        "baseline": partial(run_question, search_docs=index.search_docs, chain=answer_chain),
        "agent": agent.run_question,
    }
    started = datetime.now(timezone.utc)
    directory = new_run_directory(output_dir, started)
    (directory / "questions.json").write_bytes(questions_data)
    (directory / "chunks.json").write_bytes(chunks_data)
    manifest.update(started_at=started.isoformat(), expected_per_mode=len(questions))
    manifest_path = directory / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(f"Каталог прогона: {directory}", flush=True)

    status = "failed"
    exit_code = 1
    try:
        failed_warmup = run_warmup(directory, runners)
        if failed_warmup:
            status = "warmup_failed"
            print(f"Ошибка прогрева {failed_warmup}. Подробности в warmup.jsonl.")
        else:
            errors = 0
            for mode, runner in runners.items():
                print(f"Контрольный прогон {mode}…", flush=True)
                _, mode_errors = evaluate_questions(questions, directory / f"{mode}.jsonl", runner, mode)
                errors += mode_errors
            status = "completed_with_errors" if errors else "completed"
            exit_code = int(bool(errors))
    except KeyboardInterrupt:
        status = "interrupted"
        exit_code = 130
        print("\nПрогон прерван. Записанные ответы сохранены.")
    finally:
        manifest.update(status=status, finished_at=datetime.now(timezone.utc).isoformat())
        write_json_atomic(manifest_path, manifest)
    summarize_run(directory)
    print(f"Метрики: {directory / 'metrics.json'}. Ручная оценка: {directory / 'review.csv'}.")
    return exit_code
