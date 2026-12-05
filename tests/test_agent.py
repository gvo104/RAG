import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.language_models import FakeListChatModel
from openai import OpenAIError

from rag import config
from rag.__main__ import main
from rag.agent import AgentRunner, build_planner_chain
from rag.corpus import write_json
from rag.index import Chunk, Hit, VectorIndex, bm25_postings
from rag.pipeline import build_answer_chain, build_context
from rag.tools import CorpusTools

INDEX_DOC = "indexes/combining-indexes.md"
PLAN_DOC = "query-plans/using-explain.md"
FINISH = '{"action":"finish","goal":"Подтверждения получены"}'


def tool_action(name, goal, **arguments):
    return json.dumps(
        {"action": "tool", "tool": name, "goal": goal, "arguments": arguments},
        ensure_ascii=False,
    )


def answer_with(*ids):
    return json.dumps({"answer": "Ответ по документации.", "status": "answered", "source_ids": ids})


class AgentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name)
        root = self.temp / "docs"
        self.index_dir = self.temp / "selected"
        self.chunks = [
            Chunk(
                "c1", "Two indexes can be combined into a bitmap.", "documentation",
                INDEX_DOC, 1, 1, "https://www.postgresql.org/docs/17/indexes-bitmap-scans.html",
                "Combining Multiple Indexes",
            ),
            Chunk(
                "c2", "   -> BitmapAnd\n         -> Bitmap Index Scan", "documentation",
                PLAN_DOC, 2, 3, "https://www.postgresql.org/docs/17/using-explain.html",
                "Using EXPLAIN",
            ),
        ]
        (root / "indexes").mkdir(parents=True)
        (root / "query-plans").mkdir()
        (root / INDEX_DOC).write_text(self.chunks[0].text + "\n", encoding="utf-8")
        (root / PLAN_DOC).write_text(
            "QUERY PLAN\n" + self.chunks[1].text + "\n", encoding="utf-8"
        )
        sources = self.temp / "sources.json"
        write_json(sources, [{"path": INDEX_DOC}, {"path": PLAN_DOC}])
        encoder = Mock()
        encoder.encode.return_value = np.array([1.0, 0.0])
        self.index = VectorIndex(self.chunks, np.eye(2), encoder)
        write_json(self.index_dir / "bm25.json", bm25_postings(self.chunks))
        write_json(self.index_dir / "chunks.json", [vars(chunk) for chunk in self.chunks])
        self.files = CorpusTools(self.index, corpus_dir=root, sources_file=sources)

    def make_runner(self, *actions, answer=None, budget=config.CONTEXT_CHARS):
        planner = Mock(wraps=build_planner_chain(FakeListChatModel(responses=list(actions))))
        final = Mock(wraps=build_answer_chain(FakeListChatModel(responses=[answer or answer_with("c1")])))
        return (
            AgentRunner(
                self.index, self.index_dir, planner, final, corpus_tools=self.files, budget=budget
            ),
            planner,
            final,
        )

    def test_agent_changes_search_method_using_previous_results(self):
        runner, planner, _ = self.make_runner(
            tool_action("search_docs", "Найти способ объединения", query="индексы"),
            tool_action("search_fulltext", "Проверить найденный узел BitmapAnd", query="BitmapAnd"),
            tool_action("grep_corpus", "Найти строку узла в плане", pattern="BitmapAnd"),
            FINISH,
            answer=answer_with("c1", "c2"),
        )
        result = runner.run_question("Как объединить два индекса?")
        self.assertIn("BitmapAnd", planner.invoke.call_args_list[1].args[0]["history"])
        self.assertEqual([step["tool"] for step in result.steps], [
            "search_docs", "search_fulltext", "grep_corpus", None,
        ])
        self.assertEqual(result.steps[1]["result"]["chunk_ids"], ["c2"])
        self.assertEqual(result.steps[2]["result"]["items"][0]["line"], 2)
        self.assertEqual(result.retrieved_ids, ["c1", "c2"])
        self.assertEqual(result.context_ids, ["c1", "c2"])
        self.assertEqual(result.sources, self.chunks)
        self.assertEqual(result.llm_calls, 5)
        self.assertEqual(result.stop_reason, "finish")

    def test_directory_navigation_provides_evidence_only_after_read(self):
        runner, planner, _ = self.make_runner(
            tool_action("list_dir", "Найти раздел с планами", path="query-plans"),
            tool_action("read_file", "Проверить нужный узел", path=PLAN_DOC, start_line=2),
            FINISH,
            answer=answer_with("c2"),
        )
        result = runner.run_question("Какой узел появился в плане?")
        self.assertIn(PLAN_DOC, planner.invoke.call_args_list[1].args[0]["history"])
        self.assertEqual(result.steps[0]["result"]["chunk_ids"], [])
        self.assertEqual(result.steps[1]["result"]["chunk_ids"], ["c2"])
        self.assertEqual(result.context_ids, ["c2"])
        self.assertEqual(result.llm_calls, 4)

    def test_invalid_actions_and_empty_search_are_feedback(self):
        runner, planner, final = self.make_runner(
            '{"action":',
            tool_action("search_docs", "Попытка сменить k", query="термин", k=1),
            tool_action("read_file", "Неверный тип строки", path=PLAN_DOC, start_line="2"),
            tool_action("grep_corpus", "Найти отсутствующий термин", pattern="no_such_term"),
            '{"action":"finish"}',
        )
        result = runner.run_question("Что известно?")
        self.assertEqual([step["action"] for step in result.steps], [
            "invalid", "invalid", "invalid", "tool", "finish",
        ])
        self.assertEqual(result.tool_calls["search_docs"], 0)
        self.assertEqual(result.tool_calls["read_file"], 0)
        self.assertEqual(result.tool_calls["grep_corpus"], 1)
        self.assertEqual(result.steps[3]["result"]["status"], "empty")
        self.assertIn('"status": "error"', planner.invoke.call_args_list[1].args[0]["history"])
        self.assertIn('"status": "empty"', planner.invoke.call_args_list[4].args[0]["history"])
        self.assertEqual(result.answer.status, "insufficient_context")
        self.assertEqual(result.llm_calls, 5)
        final.invoke.assert_not_called()

    def test_recovers_each_single_action_with_minor_json_formatting_errors(self):
        long_goal = "Проверить источники по индексам. " * 20
        search = tool_action("search_docs", long_goal, query="индексы") + "}"
        finish = "```json\n" + FINISH + "\n```\nПоиск завершён."
        runner, _, final = self.make_runner(search, finish)

        result = runner.run_question("Вопрос")

        self.assertEqual([step["action"] for step in result.steps], ["tool", "finish"])
        self.assertEqual(len(result.steps[0]["goal"]), 240)
        self.assertEqual(result.tool_calls["search_docs"], 1)
        self.assertEqual(result.llm_calls, 3)
        final.invoke.assert_called_once()

    def test_rejects_multiple_actions_even_within_one_markdown_response(self):
        search = tool_action("search_docs", "Найти источник", query="индексы")
        ambiguous = "```json\n" + search + "\n```\n" + FINISH
        runner, _, final = self.make_runner(ambiguous, FINISH)

        result = runner.run_question("Вопрос")

        self.assertEqual([step["action"] for step in result.steps], ["invalid", "finish"])
        self.assertEqual(result.tool_calls["search_docs"], 0)
        self.assertEqual(result.answer.status, "insufficient_context")
        final.invoke.assert_not_called()

    def test_uses_missing_information_on_finish_without_evidence(self):
        missing = "Нужен фактический вывод EXPLAIN с сервера пользователя."
        finish = json.dumps({"action": "finish", "missing_information": missing}, ensure_ascii=False)
        runner, _, final = self.make_runner(finish)

        result = runner.run_question("Какой план выбран на моём сервере?")

        self.assertEqual(result.answer.status, "insufficient_context")
        self.assertIn(missing, result.answer.answer)
        self.assertEqual(result.answer.source_ids, [])
        self.assertEqual(result.steps[0]["missing_information"], missing)
        self.assertEqual(result.llm_calls, 1)
        final.invoke.assert_not_called()

    def test_failed_tool_is_counted_and_sent_back_to_planner(self):
        runner, planner, final = self.make_runner(
            tool_action("grep_corpus", "Проверить regex", pattern="(", regex=True),
            tool_action("read_file", "Попытка прочитать путь вне корпуса", path="../lab02_rag.md"),
            FINISH,
        )
        result = runner.run_question("Вопрос")
        self.assertEqual(result.tool_calls["grep_corpus"], 1)
        self.assertEqual(result.tool_calls["read_file"], 1)
        self.assertEqual([step["result"]["status"] for step in result.steps[:2]], ["error", "error"])
        self.assertIn('"status": "error"', planner.invoke.call_args_list[2].args[0]["history"])
        self.assertEqual(result.answer.status, "insufficient_context")
        final.invoke.assert_not_called()

    def test_planner_failure_can_use_already_retrieved_evidence(self):
        planner = Mock()
        final = build_answer_chain(FakeListChatModel(responses=[answer_with("c1")]))
        runner = AgentRunner(self.index, self.index_dir, planner, final, corpus_tools=self.files)
        planner.invoke.side_effect = [
            tool_action("search_docs", "Найти подтверждение", query="индексы"),
            OpenAIError("offline"),
        ]
        recovered = runner.run_question("Вопрос")
        self.assertEqual(recovered.stop_reason, "planner_error")
        self.assertEqual(recovered.answer.status, "answered")
        self.assertEqual(recovered.llm_calls, 3)

        planner.invoke.side_effect = OpenAIError("offline")
        failed = runner.run_question("Вопрос")
        self.assertEqual(failed.stop_reason, "planner_error")
        self.assertIsNone(failed.answer)
        self.assertEqual(failed.error, "llm_error")
        self.assertEqual(failed.llm_calls, 1)

    def test_tool_limit_takes_precedence_and_caps_total_calls_at_nine(self):
        runner, planner, final = self.make_runner(
            tool_action("search_docs", "Переформулировать запрос", query="индексы")
        )
        result = runner.run_question("Вопрос")
        self.assertEqual(result.stop_reason, "tool_limit")
        self.assertEqual(result.tool_calls["search_docs"], 8)
        self.assertEqual(result.retrieved_ids, ["c1", "c2"])
        self.assertEqual(planner.invoke.call_count, 8)
        final.invoke.assert_called_once()
        self.assertEqual(result.llm_calls, 9)

    def test_step_limit_is_reached_even_if_no_tool_is_invoked(self):
        runner, planner, final = self.make_runner("bad JSON")
        result = runner.run_question("Вопрос")
        self.assertEqual(result.stop_reason, "step_limit")
        self.assertEqual(sum(result.tool_calls.values()), 0)
        self.assertEqual(planner.invoke.call_count, 8)
        self.assertEqual(result.llm_calls, 8)
        self.assertEqual(result.answer.status, "insufficient_context")
        final.invoke.assert_not_called()

    def test_rejects_citation_to_evidence_excluded_by_context_budget(self):
        context, _ = build_context([Hit(self.chunks[0], 1.0)], config.CONTEXT_CHARS)
        runner, _, _ = self.make_runner(
            tool_action("search_docs", "Найти контекст", query="индексы"),
            FINISH,
            answer=answer_with("c2"),
            budget=len(context),
        )
        result = runner.run_question("Вопрос")
        self.assertEqual(result.retrieved_ids, ["c1", "c2"])
        self.assertEqual(result.context_ids, ["c1"])
        self.assertEqual(result.error, "validation_error")
        self.assertIn("c2", result.detail)

    def test_cli_writes_both_modes_and_prints_agent_route(self):
        questions = self.temp / "questions.json"
        write_json(questions, [{"id": "q1", "type": "multi_source", "question": "Что видно в плане?"}])
        agent_responses = [
            tool_action("list_dir", "Найти документ", path="query-plans"),
            tool_action("read_file", "Прочитать план", path=PLAN_DOC, start_line=2),
            FINISH,
            answer_with("c2"),
        ]
        models = [
            FakeListChatModel(responses=[answer_with("c1")]),
            FakeListChatModel(responses=agent_responses),
            FakeListChatModel(responses=agent_responses),
        ]
        output = io.StringIO()
        with (
            patch("rag.pipeline.create_chat_model", side_effect=models),
            patch("rag.index.load_selected_index", return_value=self.index),
            patch("rag.index.load_selected_index_with_directory", return_value=(self.index, self.index_dir)),
            patch("rag.agent.CorpusTools", return_value=self.files),
            patch.object(config, "REPORT_DIR", self.temp),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["evaluate", "--questions", str(questions)]), 0)
            self.assertEqual(main(["evaluate", "--questions", str(questions), "--mode", "agent"]), 0)
            self.assertEqual(main(["ask", "--mode", "agent", "Что видно в плане?"]), 0)
        baseline = json.loads((self.temp / "baseline.jsonl").read_text(encoding="utf-8"))
        agent = json.loads((self.temp / "agent.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(baseline["mode"], "baseline")
        self.assertEqual(baseline["tool_calls"], {"search_docs": 1})
        self.assertEqual(baseline["llm_calls"], 1)
        self.assertEqual(agent["mode"], "agent")
        self.assertEqual(agent["vector_search_calls"], 0)
        self.assertEqual(agent["tool_calls"]["list_dir"], 1)
        self.assertEqual(agent["tool_calls"]["read_file"], 1)
        self.assertEqual(agent["llm_calls"], 4)
        self.assertEqual(agent["stop_reason"], "finish")
        self.assertIn("list_dir", output.getvalue())
        self.assertIn(self.chunks[1].url, output.getvalue())
