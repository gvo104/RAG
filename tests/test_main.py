import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, call, patch

from main import main
from rag import config
from rag.corpus import read_json
from rag.index import Chunk
from rag.pipeline import Answer, QuestionResult


class MainTests(unittest.TestCase):
    def setUp(self):
        examples = read_json(config.QUESTIONS_FILE)
        self.questions = {example["id"]: example["question"] for example in examples}
        self.source = Chunk(
            id="c1",
            text="BitmapAnd",
            source_type="documentation",
            path="query-plans/using-explain.md",
            start_line=231,
            end_line=237,
            url="https://www.postgresql.org/docs/17/using-explain.html#USING-EXPLAIN-BASICS",
            heading="EXPLAIN Basics",
        )
        self.result = QuestionResult(
            retrieved_ids=["c1"],
            context_ids=["c1"],
            context_chars=10,
            answer=Answer(answer="Ответ по корпусу.", source_ids=["c1"], status="answered"),
            sources=[self.source],
        )

    def test_example_runs_same_question_in_both_modes_and_prints_sources(self):
        baseline = Mock(return_value=self.result)
        agent = Mock(return_value=self.result)
        output = io.StringIO()
        with (
            patch("rag.inference.create_runners", return_value={"baseline": baseline, "agent": agent}) as create,
            redirect_stdout(output),
        ):
            self.assertEqual(main(["--example", "q08", "--mode", "both"]), 0)
        create.assert_called_once_with(("baseline", "agent"))
        baseline.assert_called_once_with(self.questions["q08"])
        agent.assert_called_once_with(self.questions["q08"])
        self.assertEqual(output.getvalue().count(self.source.url), 2)

    def test_interactive_session_reuses_runners_for_example_and_free_form(self):
        baseline = Mock(return_value=self.result)
        with (
            patch("builtins.input", side_effect=["2", "Что видно в выводе EXPLAIN?", ""]),
            patch("rag.inference.create_runners", return_value={"baseline": baseline}) as create,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main([]), 0)
        create.assert_called_once_with(("baseline",))
        self.assertEqual(baseline.call_args_list, [
            call(self.questions["q02"]),
            call("Что видно в выводе EXPLAIN?"),
        ])
