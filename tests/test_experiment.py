import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.language_models import FakeListChatModel
from openai import APITimeoutError

from rag import config
from rag.__main__ import main
from rag.corpus import read_json, write_json
from rag.evaluate import evaluate_questions
from rag.experiment import new_run_directory
from rag.experiment_metrics import REVIEW_FIELDS, covered_fact_ids, read_journal, write_csv
from rag.index import Chunk, VectorIndex, bm25_postings

ANSWER = '{"answer":"Ответ по корпусу.","status":"answered","source_ids":["c1"]}'
SEARCH = '{"action":"tool","tool":"search_docs","arguments":{"query":"индекс"},"goal":"Найти источник"}'
FINISH = '{"action":"finish"}'


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name)
        self.indexes = self.temp / "indexes"
        self.index_dir = self.indexes / "build-test" / "fixed"
        self.run_dir = self.temp / "run"
        chunk = Chunk(
            id="c1",
            text="By default, the CREATE INDEX command creates B-tree indexes.",
            source_type="documentation",
            path="indexes/index-types.md",
            start_line=8,
            end_line=10,
            url="https://www.postgresql.org/docs/17/indexes-types.html#INDEXES-TYPES",
            heading="Index Types",
        )
        encoder = Mock()
        encoder.encode.return_value = np.array([1.0], dtype=np.float32)
        self.index = VectorIndex([chunk], np.ones((1, 1), dtype=np.float32), encoder)
        write_json(self.index_dir / "chunks.json", [vars(chunk)])
        write_json(self.index_dir / "bm25.json", bm25_postings([chunk]))
        np.save(self.index_dir / "vectors.npy", self.index.vectors, allow_pickle=False)
        write_json(self.indexes / "current.json", {
            "build": "build-test",
            "selected": "fixed",
            "corpus_checksum": "fixture",
            "encoder": config.ENCODER_NAME,
            "encoder_revision": config.ENCODER_REVISION,
        })

    def run_compare(self, model):
        with (
            patch.object(config, "INDEX_DIR", self.indexes),
            patch("rag.experiment.load_selected_index_with_directory", return_value=(self.index, self.index_dir)),
            patch("rag.experiment.create_chat_model", return_value=model),
            redirect_stdout(io.StringIO()),
        ):
            return main(["compare", "--output-dir", str(self.run_dir)])

    def test_runs_both_modes_logs_calls_and_recalculates_review_offline(self):
        responses = [ANSWER, SEARCH, FINISH, ANSWER] + [ANSWER] * 12 + [SEARCH, FINISH, ANSWER] * 12
        responses[6] = "invalid json"  # A baseline failure after the warmup.
        with patch.dict("os.environ", {"OPENAI_API_KEY": "secret-do-not-save"}):
            self.assertEqual(self.run_compare(FakeListChatModel(responses=responses)), 1)

        manifest_path = self.run_dir / "manifest.json"
        self.assertNotIn("secret-do-not-save", manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(read_json(manifest_path)["status"], "completed_with_errors")
        for mode, calls in (("baseline", 1), ("agent", 3)):
            journal = (self.run_dir / f"{mode}.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(journal), 12)
            row = json.loads(journal[0])
            self.assertEqual(row["llm_calls"], calls)
            self.assertEqual(len(row["llm_events"]), calls)
            self.assertEqual(row["llm_events"][-1]["phase"], "answer")
        self.assertEqual(len((self.run_dir / "warmup.jsonl").read_text(encoding="utf-8").splitlines()), 2)

        metrics = read_json(self.run_dir / "metrics.json")
        baseline = metrics["modes"]["baseline"]
        agent = metrics["modes"]["agent"]
        self.assertEqual(baseline["errors"], {"validation_error": 1})
        self.assertEqual(baseline["latency_samples"], 11)
        self.assertEqual(baseline["llm_calls"], 12)
        self.assertEqual(agent["fact_coverage"]["context_facts"], 1)
        self.assertEqual(agent["llm_calls"], 36)
        self.assertEqual(agent["tool_calls"]["search_docs"], 12)
        self.assertEqual(agent["manual"]["answerable"]["pending"], 9)

        path = self.run_dir / "review.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reviews = list(csv.DictReader(stream))
        self.assertEqual(len(reviews), 24)
        reviews[0].update(
            verdict="full", confirmed_fact_ids="q01.f1",
            has_factual_claims="yes", all_claims_supported="yes", notes="Проверено",
        )
        write_csv(path, REVIEW_FIELDS, reviews)
        reviewed_bytes = path.read_bytes()
        with patch("rag.experiment.create_chat_model", side_effect=AssertionError("offline")):
            self.assertEqual(main(["compare", "--summarize", str(self.run_dir)]), 0)
        self.assertEqual(path.read_bytes(), reviewed_bytes)
        manual = read_json(self.run_dir / "metrics.json")["modes"]["baseline"]["manual"]
        self.assertEqual(manual["answerable"]["full"], 1)
        self.assertEqual(manual["answerable"]["failed"], 1)
        self.assertEqual(manual["confirmed_facts"], 1)
        self.assertEqual(manual["citations"], {"fully_supported": 1, "checked": 1, "pending": 0})

        with (self.run_dir / "comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(pairs[0]["baseline_verdict"], "full")
        self.assertEqual(pairs[0]["agent_context_facts"], "q01.f1")

    def test_interrupt_preserves_completed_rows_and_reports_missing_questions(self):
        model = FakeListChatModel(responses=[ANSWER, SEARCH, FINISH, ANSWER, ANSWER])

        def interrupt_after_one(questions, output, runner, mode):
            evaluate_questions(questions[:1], output, runner, mode)
            raise KeyboardInterrupt

        with patch("rag.experiment.evaluate_questions", side_effect=interrupt_after_one):
            self.assertEqual(self.run_compare(model), 130)
        self.assertEqual(read_json(self.run_dir / "manifest.json")["status"], "interrupted")
        metrics = read_json(self.run_dir / "metrics.json")["modes"]
        self.assertEqual(metrics["baseline"]["recorded"], 1)
        self.assertEqual(len(metrics["baseline"]["missing_question_ids"]), 11)
        self.assertEqual(metrics["agent"]["recorded"], 0)

    def test_warmup_failure_does_not_start_control_run(self):
        model = FakeListChatModel(responses=["invalid json"])
        self.assertEqual(self.run_compare(model), 1)
        self.assertEqual(read_json(self.run_dir / "manifest.json")["status"], "warmup_failed")
        self.assertFalse((self.run_dir / "baseline.jsonl").exists())
        warmup = json.loads((self.run_dir / "warmup.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(warmup["error"], "validation_error")

    def test_bad_evidence_is_rejected_before_the_model_is_created(self):
        questions = read_json(config.QUESTIONS_FILE)
        questions[0]["expected_facts"][0]["evidence"][0]["end_line"] = 0
        path = self.temp / "invalid.json"
        write_json(path, questions)
        error = io.StringIO()
        with (
            patch.object(config, "QUESTIONS_FILE", path),
            patch("rag.experiment.create_chat_model", side_effect=AssertionError("preflight")),
            redirect_stderr(error),
        ):
            self.assertEqual(main(["compare", "--output-dir", str(self.run_dir)]), 1)
        self.assertIn("диапазоны строк", error.getvalue())
        self.assertFalse(self.run_dir.exists())

    def test_existing_directory_is_preserved_and_default_paths_are_unique(self):
        started = datetime(2026, 12, 5, tzinfo=timezone.utc)
        with patch.object(config, "REPORT_DIR", self.temp):
            first = new_run_directory(None, started)
            second = new_run_directory(None, started)
        self.assertNotEqual(first, second)
        sentinel = first / "review.csv"
        sentinel.write_text("ручная разметка", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            new_run_directory(first, started)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "ручная разметка")

    def test_timeout_is_counted_by_call_and_excluded_from_latency(self):
        class TimeoutModel(FakeListChatModel):
            def _call(self, messages, stop=None, run_manager=None, **kwargs):
                if self.i == 4:
                    self.i += 1
                    raise APITimeoutError(request=Mock(headers={}))
                return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)

        model = TimeoutModel(responses=[ANSWER, SEARCH, FINISH, ANSWER] + [ANSWER] * 12 + [SEARCH, FINISH, ANSWER] * 12)
        self.assertEqual(self.run_compare(model), 1)
        baseline = read_json(self.run_dir / "metrics.json")["modes"]["baseline"]
        self.assertEqual(baseline["llm_timeouts"], 1)
        self.assertEqual(baseline["llm_calls"], 12)
        self.assertEqual(baseline["latency_samples"], 11)


class CoverageTests(unittest.TestCase):
    def test_fact_requires_union_of_all_annotated_spans_without_gaps(self):
        chunks = {
            "a": {"path": "docs", "start_line": 1, "end_line": 2},
            "b": {"path": "docs", "start_line": 3, "end_line": 4},
            "c": {"path": "other", "start_line": 1, "end_line": 1},
        }
        facts = [{"id": "f1", "evidence": [
            {"path": "docs", "start_line": 2, "end_line": 3},
            {"path": "other", "start_line": 1, "end_line": 1},
        ]}]
        self.assertEqual(covered_fact_ids(facts, ["a", "c"], chunks), [])
        self.assertEqual(covered_fact_ids(facts, ["a", "b"], chunks), [])
        self.assertEqual(covered_fact_ids(facts, ["a", "b", "c"], chunks), ["f1"])

    def test_partial_jsonl_retains_only_complete_rows(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "baseline.jsonl"
            complete = '{"id":"q1","mode":"baseline","text":"строка\u2028до конца"}\n'
            path.write_bytes(complete.encode("utf-8") + b'{"id":"\xd0')
            rows = read_journal(path, "baseline", {"q1", "q2"})
        self.assertEqual(list(rows), ["q1"])
