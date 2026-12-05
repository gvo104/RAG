import argparse
import sys

from rag import config


def interactive_questions(examples: dict[str, str]):
    print("Контрольные вопросы")
    for question_id, question in examples.items():
        print(f"{question_id}  {question}")
    while True:
        try:
            text = input("\nНомер примера или свой вопрос (Enter для выхода)> ").strip()
        except EOFError:
            return
        if not text:
            return
        number = text.lower().removeprefix("q")
        if number.isascii() and number.isdecimal():
            question_id = f"q{number.zfill(2)}"
            if question_id not in examples:
                print(f"Пример {question_id} отсутствует в контрольном наборе.")
                continue
            yield examples[question_id]
        else:
            yield text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Запустить RAG по документации PostgreSQL 17",
        epilog="Без вопроса и --example открывается интерактивный выбор.",
    )
    parser.add_argument("question", nargs="?", help="Вопрос в свободной форме")
    parser.add_argument("--example", metavar="ID", help="Контрольный вопрос, например q08")
    parser.add_argument(
        "--mode", choices=("baseline", "agent", "both"), default="baseline",
        help="Режим ответа, по умолчанию baseline",
    )
    args = parser.parse_args(argv)
    if args.question is not None and args.example is not None:
        parser.error("Укажи либо свой вопрос, либо --example.")
    if args.question is not None and not args.question.strip():
        parser.error("Вопрос не может быть пустым.")

    try:
        if args.question is not None:
            questions = (args.question,)
        else:
            from rag.corpus import read_json

            examples = {item["id"]: item["question"] for item in read_json(config.QUESTIONS_FILE)}
            if args.example is not None:
                example_id = args.example.lower()
                if example_id not in examples:
                    parser.error(f"Пример {args.example} отсутствует в контрольном наборе.")
                questions = (examples[example_id],)
            else:
                questions = interactive_questions(examples)

        from rag.inference import create_runners, print_result

        modes = ("baseline", "agent") if args.mode == "both" else (args.mode,)
        runners = None
        exit_code = 0
        for question in questions:
            if runners is None:
                runners = create_runners(modes)
            print(f"\nВопрос: {question}")
            for mode, runner in runners.items():
                print(f"\n{mode}", flush=True)
                exit_code = max(exit_code, print_result(runner(question)))
        return exit_code
    except KeyboardInterrupt:
        print("\nОстановлено.", file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
