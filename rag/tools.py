import json
import subprocess
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Literal, NotRequired, TypedDict

from . import config
from .corpus import read_json
from .index import VectorIndex

MAX_DIRECTORY_ENTRIES = 30
MAX_READ_LINES = 80
MAX_GREP_LINES = 10
MAX_CHUNKS = 5
GREP_TIMEOUT_SECONDS = 2


class DirectoryEntry(TypedDict):
    path: str
    type: Literal["file", "directory"]


class SourceLine(TypedDict):
    path: str
    line: int
    text: str


class ToolResult(TypedDict):
    status: Literal["ok", "empty", "error"]
    items: list[DirectoryEntry] | list[SourceLine]
    chunk_ids: list[str]
    truncated: bool
    error: str | None
    error_code: NotRequired[str]


def _result(
    items: list[DirectoryEntry] | list[SourceLine] | None = None,
    *,
    chunk_ids: Iterable[str] = (),
    truncated: bool = False,
    error: str | None = None,
    error_code: str | None = None,
) -> ToolResult:
    ids = list(dict.fromkeys(chunk_ids))
    status: Literal["ok", "empty", "error"] = "ok" if items else "empty"
    if error is not None:
        status = "error"
    result: ToolResult = {
        "status": status,
        "items": items or [],
        "chunk_ids": ids[:MAX_CHUNKS],
        "truncated": truncated or len(ids) > MAX_CHUNKS,
        "error": error,
    }
    if error_code is not None:
        result["error_code"] = error_code
    return result


class CorpusTools:
    def __init__(
        self,
        index: VectorIndex,
        *,
        corpus_dir: Path = config.CORPUS_DIR,
        sources_file: Path = config.SOURCES_FILE,
    ):
        self._index = index
        self._root = corpus_dir.resolve()
        self._files = {PurePosixPath(source["path"]) for source in read_json(sources_file)}
        self._directories = {PurePosixPath(".")}
        for path in self._files:
            self._directories.update(path.parents)

    def _checked_path(self, value: str, *, directory: bool) -> PurePosixPath:
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError("Укажите относительный путь в корпусе.")
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Путь должен оставаться внутри корпуса.")
        registered = self._directories if directory else self._files
        if relative not in registered:
            raise ValueError(f"Путь отсутствует в реестре корпуса: {value}.")
        path = self._root / relative
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise ValueError(f"Путь недоступен: {value}.") from error
        if resolved != path:
            raise ValueError(f"Символьная ссылка меняет зарегистрированный путь: {value}.")
        exists = path.is_dir() if directory else path.is_file()
        if not exists:
            raise ValueError(f"Путь имеет неверный тип: {value}.")
        return relative

    def list_dir(self, path: str = ".") -> ToolResult:
        try:
            directory = self._checked_path(path, directory=True)
        except ValueError as error:
            return _result(error=str(error))

        children = sorted(
            child
            for child in self._directories | self._files
            if child != directory and child.parent == directory
        )
        entries: list[DirectoryEntry] = []
        for child in children:
            is_directory = child in self._directories
            try:
                self._checked_path(child.as_posix(), directory=is_directory)
            except ValueError:
                continue
            entries.append({
                "path": child.as_posix(),
                "type": "directory" if is_directory else "file",
            })
        return _result(
            entries[:MAX_DIRECTORY_ENTRIES], truncated=len(entries) > MAX_DIRECTORY_ENTRIES
        )

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None
    ) -> ToolResult:
        if type(start_line) is not int or start_line < 1:
            return _result(error="Номер начальной строки должен быть положительным целым числом.")
        if end_line is not None and (type(end_line) is not int or end_line < start_line):
            return _result(error="Конечная строка должна быть целым числом не меньше начальной.")
        try:
            relative = self._checked_path(path, directory=False)
            lines = (self._root / relative).read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError) as error:
            return _result(error=str(error))
        if start_line > len(lines):
            return _result()

        requested_end = len(lines) if end_line is None else min(end_line, len(lines))
        last_line = min(requested_end, start_line + MAX_READ_LINES - 1)
        filename = relative.as_posix()
        items: list[SourceLine] = [
            {"path": filename, "line": line, "text": lines[line - 1]}
            for line in range(start_line, last_line + 1)
        ]
        return _result(
            items,
            chunk_ids=self._index.chunk_ids_for_lines(filename, start_line, last_line),
            truncated=last_line < requested_end,
        )

    def grep_corpus(
        self, pattern: str, directory: str = ".", regex: bool = False
    ) -> ToolResult:
        if not isinstance(pattern, str) or not pattern or any(c in pattern for c in "\0\r\n"):
            return _result(error="Задайте непустой однострочный шаблон поиска.")
        if type(regex) is not bool:
            return _result(error="Режим regex должен быть логическим значением.")
        try:
            relative = self._checked_path(directory, directory=True)
            files = [
                self._checked_path(path.as_posix(), directory=False).as_posix()
                for path in sorted(self._files)
                if path.is_relative_to(relative)
            ]
        except ValueError as error:
            return _result(error=str(error))
        if not files:
            return _result()

        command = ["rg", "--no-config", "--json", "--max-count", str(MAX_GREP_LINES + 1)]
        if not regex:
            command.append("--fixed-strings")
        command.extend(["-e", pattern, "--", *files])
        try:
            completed = subprocess.run(
                command,
                cwd=self._root,
                capture_output=True,
                encoding="utf-8",
                timeout=GREP_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _result(error=f"Поиск не завершился за {GREP_TIMEOUT_SECONDS} с.", error_code="timeout")
        except (OSError, UnicodeError) as error:
            return _result(error=f"Не удалось выполнить поиск через rg: {error}.")
        if completed.returncode == 1:
            return _result()
        if completed.returncode != 0:
            return _result(error=completed.stderr.strip() or "Ошибка поиска через rg.")

        matches: list[SourceLine] = []
        for row in completed.stdout.split("\n"):
            if not row:
                continue
            try:
                event = json.loads(row)
            except json.JSONDecodeError:
                return _result(error="Не удалось разобрать результат поиска rg.")
            if event["type"] == "match":
                match = event["data"]
                text = match["lines"].get("text")
                if text is None:
                    return _result(error="Совпадение в корпусе содержит текст вне UTF-8.")
                matches.append({
                    "path": match["path"]["text"],
                    "line": match["line_number"],
                    "text": text.rstrip("\r\n"),
                })
        matches.sort(key=lambda hit: (hit["path"], hit["line"]))
        items = matches[:MAX_GREP_LINES]
        return _result(
            items,
            chunk_ids=(
                chunk_id
                for hit in items
                for chunk_id in self._index.chunk_ids_for_lines(hit["path"], hit["line"], hit["line"])
            ),
            truncated=len(matches) > MAX_GREP_LINES,
        )
