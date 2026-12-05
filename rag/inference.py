import sys
from functools import partial

from . import index, pipeline


def create_runners(modes: tuple[str, ...]):
    model = pipeline.create_chat_model()
    answer_chain = pipeline.build_answer_chain(model)
    if "agent" in modes:
        selected, directory = index.load_selected_index_with_directory()
    else:
        selected = index.load_selected_index()

    runners = {}
    if "baseline" in modes:
        runners["baseline"] = partial(
            pipeline.run_question, search_docs=selected.search_docs, chain=answer_chain
        )
    if "agent" in modes:
        from .agent import AgentRunner, build_planner_chain

        agent = AgentRunner(selected, directory, build_planner_chain(model), answer_chain)
        runners["agent"] = agent.run_question
    return runners


def print_result(result: pipeline.QuestionResult) -> int:
    if result.steps:
        print("Маршрут агента")
        for step in result.steps:
            name = step["tool"] or step["action"]
            observation = step["result"]
            status = observation["status"] if observation else "finish"
            goal = step["goal"] or ""
            print(f'- {step["step"]}. {name} [{status}] {goal}'.rstrip())
        print(f"Остановка: {result.stop_reason}.\n")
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
