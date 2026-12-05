import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain_core.language_models import FakeListChatModel

from rag import config
from rag.evaluate import evaluate
from rag.index import Chunk, Hit, make_chunks
from rag.pipeline import build_answer_chain, build_context, create_chat_model, run_question


def hit(chunk_id: str, text: str = "B-tree is the default type.") -> Hit:
    return Hit(
        Chunk(
            id=chunk_id,
            text=text,
            source_type="documentation",
            path="indexes/index-types.md",
            start_line=3,
            end_line=3,
            url="https://www.postgresql.org/docs/17/indexes-types.html#INDEXES-TYPES",
            heading="Index Types",
        ),
        0.9,
    )


def fake_chain(*responses):
    return build_answer_chain(FakeListChatModel(responses=list(responses)))


class BaselineTests(unittest.TestCase):
    def test_reasoning_effort_controls_thinking(self):
        env = {"OPENAI_BASE_URL": "http://localhost:8000/v1", "OPENAI_API_KEY": "test-key"}
        with patch.dict(os.environ, env), patch("rag.pipeline.load_dotenv"):
            for effort in ("none", "low", "medium", "high"):
                with self.subTest(effort=effort), patch.object(config, "LLM_REASONING_EFFORT", effort):
                    model = create_chat_model()
                    self.assertEqual(model.reasoning_effort, effort)
                    self.assertEqual(
                        model.extra_body["chat_template_kwargs"]["enable_thinking"],
                        effort != "none",
                    )

    def test_paragraph_chunks_preserve_code_and_source_lines(self):
        lines = [
            '<a id="ROOT"></a>', "", "## Root", "",
            "First paragraph.", "Continuation.", "", "Second paragraph.", "",
            "```sql", "SELECT 1;", "", "SELECT 2;", "```", "",
            '<a id="INNER"></a>', "", "### Inner", "", "Inner paragraph.",
        ]
        url = "https://www.postgresql.org/docs/17/using-explain.html"
        source = {"path": "query-plans/using-explain.md", "url": url}
        chunks = make_chunks(source, lines, "paragraph", lambda text: len(text.split()))
        self.assertEqual(
            [(chunk.start_line, chunk.end_line) for chunk in chunks],
            [(1, 6), (8, 8), (10, 14), (16, 20)],
        )
        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["\n".join(lines[chunk.start_line - 1:chunk.end_line]) for chunk in chunks],
        )
        self.assertEqual([chunk.url for chunk in chunks], [f"{url}#ROOT"] * 3 + [f"{url}#INNER"])

    def test_one_search_one_generation_and_local_citation(self):
        chain = Mock(wraps=fake_chain(
            '{"answer":"По умолчанию используется B-tree.","status":"answered","source_ids":["c1"]}'
        ))
        search = Mock(return_value=[hit("c1")])
        result = run_question("Какой индекс создаётся по умолчанию?", search, chain)

        search.assert_called_once_with("Какой индекс создаётся по умолчанию?")
        chain.invoke.assert_called_once()
        self.assertIn("[c1]", chain.invoke.call_args.args[0]["context"])
        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(result.validation, "valid")
        self.assertEqual(result.sources, [hit("c1").chunk])

    def test_empty_retrieval_never_invokes_model(self):
        chain = Mock()
        result = run_question("Вопрос", lambda question: [], chain)
        chain.invoke.assert_not_called()
        self.assertEqual(result.answer.status, "insufficient_context")
        self.assertEqual(result.validation, "not_run")
        self.assertEqual(result.llm_calls, 0)

    def test_budget_and_validation_use_the_exact_same_context(self):
        hits = [hit("c1"), hit("c2", "Д" * 100)]
        first_block, _ = build_context(hits[:1], 1000)
        budget = len(first_block)
        chain = fake_chain('{"answer":"Ответ","status":"partial","source_ids":["c2"]}')

        result = run_question("Вопрос", lambda question: hits, chain, budget=budget)

        self.assertEqual(result.retrieved_ids, ["c1", "c2"])
        self.assertEqual(result.context_ids, ["c1"])
        self.assertEqual(result.context_chars, budget)
        self.assertEqual(result.error, "validation_error")
        self.assertIn("c2", result.detail)

    def test_model_cannot_return_answered_without_sources(self):
        chain = fake_chain('{"answer":"Ответ","status":"answered","source_ids":[]}')
        result = run_question("Вопрос", lambda question: [hit("c1")], chain)
        self.assertEqual(result.validation, "failed")
        self.assertIsNone(result.answer)

    def test_evaluation_continues_after_malformed_response(self):
        chain = fake_chain(
            '{"answer":"Оборванный ответ",',
            '{"answer":"Нужны данные о нагрузке.","status":"insufficient_context","source_ids":[]}',
        )
        questions = [
            {"id": "q1", "type": "direct", "question": "Вопрос"},
            {"id": "q2", "type": "unanswerable", "question": "Другой вопрос"},
        ]
        with TemporaryDirectory() as temporary:
            input_path = Path(temporary) / "questions.json"
            journal_path = Path(temporary) / "result.jsonl"
            input_path.write_text(json.dumps(questions), encoding="utf-8")
            total, errors = evaluate(input_path, journal_path, lambda question: [hit("c1")], chain)
            rows = [
                json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual((total, errors), (2, 1))
        self.assertEqual(rows[0]["error"], "validation_error")
        self.assertEqual(rows[1]["response"]["status"], "insufficient_context")
        self.assertEqual(rows[1]["llm_calls"], 1)
