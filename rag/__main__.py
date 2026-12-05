import argparse
import sys
from pathlib import Path

from . import config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag", description="Базовый RAG по документации PostgreSQL 17"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Загрузить HTML и собрать Markdown-корпус")
    index_command = commands.add_parser("index", help="Построить индексы и сравнить разбиения")
    index_command.add_argument(
        "--strategy",
        choices=config.CHUNK_STRATEGIES,
        help="Использовать указанное разбиение вместо автоматического выбора по пробным вопросам",
    )
    ask = commands.add_parser("ask", help="Ответить на один вопрос")
    ask.add_argument("question")
    evaluate_command = commands.add_parser("evaluate", help="Прогнать контрольные вопросы")
    evaluate_command.add_argument("--questions", type=Path, default=config.QUESTIONS_FILE)
    evaluate_command.add_argument(
        "--output", type=Path, default=config.REPORT_DIR / "baseline.jsonl"
    )
    args = parser.parse_args(argv)
    if args.command == "ask" and not args.question.strip():
        parser.error("Вопрос не может быть пустым.")

    try:
        if args.command == "fetch":
            from .corpus import fetch_corpus

            print(f"Загружено страниц: {len(fetch_corpus())}.")
            return 0
        if args.command == "index":
            from .index import build_indexes

            print("Построение индексов и проверка поиска на пробных вопросах…", flush=True)
            comparison = build_indexes(args.strategy)
            for name, stats in comparison["strategies"].items():
                print(
                    f'{name}: {stats["facts_found"]}/{stats["facts_total"]} '
                    f'фактов в top-{comparison["k"]}.'
                )
            print(f'Выбранное разбиение: {comparison["selected"]}.')
            return 0

        from .index import load_selected_index
        from .pipeline import build_answer_chain, create_chat_model, run_question

        chain = build_answer_chain(create_chat_model())
        index = load_selected_index()
        if args.command == "evaluate":
            from .evaluate import evaluate

            total, errors = evaluate(args.questions, args.output, index.search_docs, chain)
            print(f"Результаты: {args.output}. Вопросов: {total}. Ошибок: {errors}.")
            return int(errors > 0)

        result = run_question(args.question, index.search_docs, chain)
        if result.answer is None:
            print(f"Ошибка ({result.error}): {result.detail}", file=sys.stderr)
            return 1
        print(f"[{result.answer.status}] {result.answer.answer}")
        if result.sources:
            print("\nИсточники")
            for chunk in result.sources:
                print(f"- {chunk.heading} ({chunk.path}:{chunk.start_line}–{chunk.end_line})")
                print(f"  {chunk.url}")
        return 0
    except FileNotFoundError as error:
        print(f"Ошибка: {error}. Проверьте файлы корпуса и выполните fetch и index.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
