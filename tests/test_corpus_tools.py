import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rag.index import Chunk, VectorIndex
from rag.tools import CorpusTools

PLAN = "query-plans/using-explain.md"
INDEX_DOC = "indexes/intro.md"


class CorpusToolsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "docs"
        self.sources_file = self.root.parent / "sources.json"
        self._write_source(PLAN, ["EXPLAIN ANALYZE", "   ->  BitmapAnd", "Текст [abc]"] + [
            f"repeat {line}" for line in range(4, 101)
        ])
        self._write_source(INDEX_DOC, ["EXPLAIN ANALYZE"])
        self._write_source("lab02-plan.md", ["EXPLAIN ANALYZE"])
        self._write_source("lab02-progress.md", ["EXPLAIN ANALYZE"])
        self._write_registry([PLAN, INDEX_DOC])

        ranges = [(1, 12), (1, 20), (11, 20), (21, 30), (31, 40), (41, 50), (51, 80), (81, 100)]
        chunks = [
            Chunk(
                id=f"p{number}",
                path=PLAN,
                start_line=start,
                end_line=end,
                text="",
                source_type="documentation",
                url="https://www.postgresql.org/docs/17/using-explain.html#USING-EXPLAIN",
                heading="Using EXPLAIN",
            )
            for number, (start, end) in enumerate(ranges, 1)
        ]
        self.index = VectorIndex(chunks, np.empty((len(chunks), 1)), encoder=None)
        self.tools = self._tools()

    def _write_source(self, path: str, lines: list[str]):
        destination = self.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_registry(self, paths: list[str]):
        self.sources_file.write_text(json.dumps([{"path": path} for path in paths]), encoding="utf-8")

    def _tools(self):
        return CorpusTools(self.index, corpus_dir=self.root, sources_file=self.sources_file)

    def test_navigation_only_lists_registered_sources_then_reads_numbered_lines(self):
        root = self.tools.list_dir()
        self.assertEqual(root["items"], [
            {"path": "indexes", "type": "directory"},
            {"path": "query-plans", "type": "directory"},
        ])
        self.assertEqual(root["chunk_ids"], [])
        directory = self.tools.list_dir("query-plans")
        self.assertEqual(directory["items"], [{"path": PLAN, "type": "file"}])

        result = self.tools.read_file(directory["items"][0]["path"], 2, 3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["items"], [
            {"path": PLAN, "line": 2, "text": "   ->  BitmapAnd"},
            {"path": PLAN, "line": 3, "text": "Текст [abc]"},
        ])
        self.assertEqual(result["chunk_ids"], ["p1", "p2"])
        json.dumps(result)

    def test_grep_literal_regex_and_directory_scope(self):
        literal = self.tools.grep_corpus("EXPLAIN ANALYZE")
        self.assertEqual([item["path"] for item in literal["items"]], [INDEX_DOC, PLAN])
        self.assertEqual(literal["chunk_ids"], ["p1", "p2"])

        regex = self.tools.grep_corpus(r"^\s*->\s+BitmapAnd", "query-plans", regex=True)
        self.assertEqual(regex["status"], "ok")
        self.assertEqual(regex["items"], [{"path": PLAN, "line": 2, "text": "   ->  BitmapAnd"}])
        self.assertEqual(regex["chunk_ids"], ["p1", "p2"])
        self.assertEqual(self.tools.grep_corpus("[abc]")["items"][0]["line"], 3)
        self.assertEqual(self.tools.grep_corpus("BitmapAnd", "indexes")["status"], "empty")

    def test_read_and_grep_apply_item_and_evidence_limits(self):
        read = self.tools.read_file(PLAN)
        self.assertEqual(len(read["items"]), 80)
        self.assertEqual(read["items"][-1]["line"], 80)
        self.assertEqual(read["chunk_ids"], ["p1", "p2", "p3", "p4", "p5"])
        self.assertTrue(read["truncated"])

        grep = self.tools.grep_corpus("repeat")
        self.assertEqual([item["line"] for item in grep["items"]], list(range(4, 14)))
        self.assertEqual(grep["chunk_ids"], ["p1", "p2", "p3"])
        self.assertTrue(grep["truncated"])

    def test_directory_limit(self):
        paths = [f"many/page-{number:02}.md" for number in range(32)]
        for path in paths:
            self._write_source(path, ["Текст"])
        self._write_registry(paths)
        result = self._tools().list_dir("many")
        self.assertEqual([item["path"] for item in result["items"]], paths[:30])
        self.assertTrue(result["truncated"])

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(self.tools.read_file(PLAN, 101)["status"], "empty")
        self.assertEqual(self.tools.read_file(PLAN, 0)["status"], "error")
        self.assertEqual(self.tools.read_file(PLAN, 3, 2)["status"], "error")
        self.assertEqual(self.tools.grep_corpus("missing term")["status"], "empty")
        self.assertEqual(self.tools.grep_corpus("(", regex=True)["status"], "error")
        self.assertEqual(self.tools.grep_corpus("term", "absent")["status"], "error")
        self.assertEqual(self.tools.read_file("missing.md")["status"], "error")
        (self.root / PLAN).unlink()
        self.assertEqual(self.tools.read_file(PLAN)["status"], "error")

    def test_rejects_non_corpus_paths_and_symlink_aliases(self):
        for path in ("lab02-plan.md", "lab02-progress.md", f"../docs/{PLAN}", str(self.root / PLAN)):
            with self.subTest(path=path):
                self.assertEqual(self.tools.read_file(path)["status"], "error")
        self.assertEqual(self.tools.list_dir("..")["status"], "error")
        self.assertEqual(self.tools.grep_corpus("EXPLAIN", "..")["status"], "error")
        source = self.root / PLAN
        source.unlink()
        source.symlink_to(self.root / INDEX_DOC)
        self.assertEqual(self.tools.read_file(PLAN)["status"], "error")
        self.assertEqual(self.tools.list_dir("query-plans")["status"], "empty")
        self.assertEqual(self.tools.grep_corpus("EXPLAIN", "query-plans")["status"], "error")

    def test_grep_timeout_is_an_error_result(self):
        timeout = subprocess.TimeoutExpired(cmd=["rg"], timeout=2)
        with patch("rag.tools.subprocess.run", side_effect=timeout):
            result = self.tools.grep_corpus("EXPLAIN")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_code"], "timeout")
        self.assertIn("2 с", result["error"])
        self.assertEqual(result["chunk_ids"], [])
