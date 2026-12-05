import argparse
import sys
from pathlib import Path

from . import config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag", description="Базовый и агентский RAG по документации PostgreSQL 17"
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
    evaluate_command.add_argument("--output", type=Path)
    for command in (ask, evaluate_command):
        command.add_argument("--mode", choices=("baseline", "agent"), default="baseline")
    compare = commands.add_parser("compare", help="Сравнить оба режима на общем наборе вопросов")
    compare_options = compare.add_mutually_exclusive_group()
    compare_options.add_argument("--output-dir", type=Path, help="Сохранить новый прогон в этом каталоге")
    compare_options.add_argument("--summarize", type=Path, help="Пересчитать сводку из сохранённых журналов")
    args = parser.parse_args(argv)
    if args.command == "ask" and not args.question.strip():
        parser.error("Вопрос не может быть пустым.")

    try:
        if args.command == "compare":
            if args.summarize is not None:
                from .experiment_metrics import summarize_run

                summarize_run(args.summarize)
                print(f"Сводка пересчитана: {args.summarize / 'metrics.json'}.")
                return 0

            from .experiment import run_experiment

            return run_experiment(args.output_dir)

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

        from .inference import create_runners, print_result

        runner = create_runners((args.mode,))[args.mode]
        if args.command == "evaluate":
            from .corpus import read_json
            from .evaluate import evaluate_questions

            output = args.output or config.REPORT_DIR / f"{args.mode}.jsonl"
            total, errors = evaluate_questions(read_json(args.questions), output, runner, args.mode)
            print(f"Результаты: {output}. Вопросов: {total}. Ошибок: {errors}.")
            return int(errors > 0)

        return print_result(runner(args.question))
    except FileNotFoundError as error:
        if args.command == "compare" and args.summarize is not None:
            print(f"Ошибка чтения сохранённого прогона: {error}.", file=sys.stderr)
        else:
            print(f"Ошибка: {error}. Проверьте файлы корпуса и выполните fetch и index.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
