import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import config
from .corpus import read_json, write_json, write_json_atomic

ANCHOR = re.compile(r'<a id="([^"]+)"></a>')


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source_type: str
    path: str
    start_line: int
    end_line: int
    url: str
    heading: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Section:
    start: int
    end: int
    anchor: str
    heading: str


def load_encoder(*, local_files_only: bool):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        config.ENCODER_NAME,
        revision=config.ENCODER_REVISION,
        device="cpu",
        local_files_only=local_files_only,
    )


def sections_from_lines(lines: list[str]) -> list[Section]:
    # Ignore anchor-looking lines in fenced SQL and query plans.
    anchors = []
    in_code = False
    for number, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and (anchor := ANCHOR.fullmatch(line)):
            heading = next((line for line in lines[number + 1:] if line.strip()), "")
            anchors.append((number, anchor[1], heading.lstrip("# ").strip()))
    if not anchors or anchors[0][0] != 0:
        raise ValueError("Ожидался якорь раздела в начале Markdown-файла.")
    ends = [number for number, _, _ in anchors[1:]] + [len(lines)]
    return [
        Section(start, end, anchor, heading)
        for (start, anchor, heading), end in zip(anchors, ends, strict=True)
    ]


def block_ends(lines: list[str], start: int, end: int) -> list[int]:
    boundaries = []
    in_code = False
    for number in range(start, end):
        line = lines[number].lstrip()
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and (not line.strip() or line == "```"):
            boundaries.append(number + 1)
    return boundaries


def chunk_ranges(lines, start, end, token_count, *, boundaries=(), overlap=0):
    while start < end:
        limit = start
        while limit < end:
            if token_count("\n".join(lines[start:limit + 1])) > config.CHUNK_TOKENS:
                break
            limit += 1
        if limit == start:
            raise ValueError(f"Строка {start + 1} превышает лимит токенов фрагмента.")
        if limit < end and boundaries:
            limit = max((point for point in boundaries if start < point <= limit), default=limit)
        if any(line.strip() for line in lines[start:limit]):
            yield start, limit
        if limit == end:
            break
        next_start = limit
        if overlap:
            while next_start > start + 1:
                suffix = "\n".join(lines[next_start - 1:limit])
                if token_count(suffix) > overlap:
                    break
                next_start -= 1
        start = next_start


def paragraph_ranges(lines: list[str], section: Section, token_count):
    content_lines = (
        number for number in range(section.start + 1, section.end) if lines[number].strip()
    )
    next(content_lines, None)  # Keep the section heading with its first paragraph.
    body_start = next(content_lines, section.end)
    start = section.start
    for boundary in [*block_ends(lines, body_start, section.end), section.end]:
        end = boundary
        while start < end and not lines[start].strip():
            start += 1
        while start < end and not lines[end - 1].strip():
            end -= 1
        yield from chunk_ranges(lines, start, end, token_count)
        start = boundary


def make_chunks(source: dict, lines: list[str], strategy: str, token_count) -> list[Chunk]:
    sections = sections_from_lines(lines)
    if strategy == "fixed":
        ranges = chunk_ranges(
            lines, 0, len(lines), token_count, overlap=config.OVERLAP_TOKENS
        )
    elif strategy == "paragraph":
        ranges = (
            bounds for section in sections for bounds in paragraph_ranges(lines, section, token_count)
        )
    else:
        ranges = (
            bounds
            for section in sections
            for bounds in chunk_ranges(
                lines,
                section.start,
                section.end,
                token_count,
                boundaries=block_ends(lines, section.start, section.end),
            )
        )
    chunks = []
    for start, end in ranges:
        section = next(
            (section for section in sections if section.start <= start and end <= section.end),
            sections[0],
        )
        text = "\n".join(lines[start:end])
        identity = f'{source["path"]}\n{start + 1}:{end}\n{text}'
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        chunks.append(
            Chunk(
                id=f"{strategy}-{digest}",
                text=text,
                source_type="documentation",
                path=source["path"],
                start_line=start + 1,
                end_line=end,
                url=f'{source["url"]}#{section.anchor}',
                heading=section.heading,
            )
        )
    return chunks


def passage(chunk: Chunk) -> str:
    body = "\n".join(line for line in chunk.text.splitlines() if not ANCHOR.fullmatch(line))
    return f"passage: {chunk.heading}\n{body}"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def bm25_postings(chunks: list[Chunk]) -> dict[str, dict[str, float]]:
    documents = [Counter(tokenize(chunk.text)) for chunk in chunks]
    lengths = [document.total() for document in documents]
    average_length = sum(lengths) / len(lengths)
    postings = defaultdict(dict)
    for chunk, document, length in zip(chunks, documents, lengths, strict=True):
        length_factor = config.BM25_K1 * (
            1 - config.BM25_B + config.BM25_B * length / average_length
        )
        for term, frequency in document.items():
            postings[term][chunk.id] = frequency * (1 + config.BM25_K1) / (
                frequency + length_factor
            )
    for scores in postings.values():
        document_frequency = len(scores)
        idf = math.log1p(
            (len(chunks) - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        for chunk_id in scores:
            scores[chunk_id] *= idf
    return dict(postings)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, encoder):
        if vectors.ndim != 2 or len(vectors) != len(chunks):
            raise ValueError("Векторный индекс и метаданные фрагментов не совпадают.")
        self.chunks = chunks
        self.vectors = vectors
        self.encoder = encoder

    def search_docs(self, question: str, k: int = config.TOP_K) -> list[Hit]:
        if k <= 0 or not self.chunks or not question.strip():
            return []
        query = self.encoder.encode(f"query: {question}", normalize_embeddings=True)
        scores = self.vectors @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[row], float(scores[row])) for row in order]

    def chunk_ids_for_lines(self, path: str, start_line: int, end_line: int) -> list[str]:
        return [
            chunk.id
            for chunk in self.chunks
            if chunk.path == path and chunk.start_line <= end_line and start_line <= chunk.end_line
        ]


def search_fulltext(index_dir: Path, query: str, k: int = config.TOP_K) -> list[Hit]:
    postings = read_json(index_dir / "bm25.json")
    chunks = [Chunk(**row) for row in read_json(index_dir / "chunks.json")]
    scores = defaultdict(float)
    for term in sorted(set(tokenize(query))):
        for chunk_id, score in postings.get(term, {}).items():
            scores[chunk_id] += score
    hits = [Hit(chunk, scores[chunk.id]) for chunk in chunks if chunk.id in scores]
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.id))[:max(0, k)]


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def compare_retrieval(index: VectorIndex, probes: list[dict]) -> dict:
    results = []
    for probe in probes:
        hits = index.search_docs(probe["question"])
        evidence = []
        for fact in probe["evidence"]:
            snippet = normalize(fact["snippet"])
            matches = [
                hit.chunk.id
                for hit in hits
                if hit.chunk.url.split("#")[0] == fact["url"].split("#")[0]
                and snippet in normalize(hit.chunk.text)
            ]
            evidence.append({**fact, "matching_ids": matches})
        results.append(
            {
                "id": probe["id"],
                "question": probe["question"],
                "hits": [
                    {"id": hit.chunk.id, "url": hit.chunk.url, "score": hit.score}
                    for hit in hits
                ],
                "evidence": evidence,
            }
        )
    return {
        "facts_found": sum(bool(fact["matching_ids"]) for row in results for fact in row["evidence"]),
        "facts_total": sum(len(row["evidence"]) for row in results),
        "results": results,
    }


def corpus_snapshot() -> tuple[list[tuple[dict, list[str]]], str]:
    sources = read_json(config.SOURCES_FILE)
    if not sources:
        raise ValueError("Корпус пуст. Сначала выполните команду fetch.")
    pages = []
    checksum = hashlib.sha256()
    for source in sources:
        text = (config.CORPUS_DIR / source["path"]).read_text(encoding="utf-8")
        for value in (source["path"], source["url"], text):
            checksum.update(value.encode("utf-8") + b"\0")
        pages.append((source, text.splitlines()))
    return pages, checksum.hexdigest()


def build_indexes(preferred_strategy: str | None = None) -> dict:
    if preferred_strategy is not None and preferred_strategy not in config.CHUNK_STRATEGIES:
        raise ValueError(f"Неизвестная стратегия разбиения: {preferred_strategy}.")
    pages, corpus_checksum = corpus_snapshot()
    probes = read_json(config.PROBES_FILE)
    encoder = load_encoder(local_files_only=False)

    def token_count(text):
        return len(encoder.tokenizer.encode(text, add_special_tokens=False))

    indexes = {}
    comparisons = {}
    for strategy in config.CHUNK_STRATEGIES:
        chunks = [
            chunk
            for source, lines in pages
            for chunk in make_chunks(source, lines, strategy, token_count)
        ]
        if not chunks:
            raise ValueError(f"Разбиение {strategy} не дало фрагментов.")
        passages = [passage(chunk) for chunk in chunks]
        if any(token_count(text) + 2 > encoder.max_seq_length for text in passages):
            raise ValueError("Фрагмент с заголовком превышает лимит энкодера.")
        vectors = encoder.encode(passages, normalize_embeddings=True, show_progress_bar=False)
        index = VectorIndex(chunks, vectors, encoder)
        indexes[strategy] = index
        comparisons[strategy] = {"chunks": len(chunks), **compare_retrieval(index, probes)}

    selected = preferred_strategy or max(
        config.CHUNK_STRATEGIES,
        key=lambda strategy: (comparisons[strategy]["facts_found"], strategy == "structured"),
    )
    comparison = {"k": config.TOP_K, "selected": selected, "strategies": comparisons}
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    # Prepare the whole snapshot before publishing it to the assistant.
    with TemporaryDirectory(dir=config.INDEX_DIR) as temporary:
        staging = Path(temporary)
        for strategy, index in indexes.items():
            directory = staging / strategy
            write_json(directory / "chunks.json", [asdict(chunk) for chunk in index.chunks])
            np.save(directory / "vectors.npy", index.vectors, allow_pickle=False)
        write_json(staging / selected / "bm25.json", bm25_postings(indexes[selected].chunks))
        write_json(staging / "retrieval.json", comparison)
        build_dir = config.INDEX_DIR / f"build-{staging.name}"
        staging.rename(build_dir)

    manifest = {
        "build": build_dir.name,
        "selected": selected,
        "corpus_checksum": corpus_checksum,
        "encoder": config.ENCODER_NAME,
        "encoder_revision": config.ENCODER_REVISION,
    }
    write_json_atomic(config.INDEX_DIR / "current.json", manifest)
    return comparison


def load_selected_index() -> VectorIndex:
    index, _ = load_selected_index_with_directory()
    return index


def load_selected_index_with_directory() -> tuple[VectorIndex, Path]:
    manifest = read_json(config.INDEX_DIR / "current.json")
    _, corpus_checksum = corpus_snapshot()
    if manifest["corpus_checksum"] != corpus_checksum:
        raise ValueError("Корпус изменился. Повторно выполните команду index.")
    if (manifest["encoder"], manifest["encoder_revision"]) != (
        config.ENCODER_NAME, config.ENCODER_REVISION
    ):
        raise ValueError("Энкодер изменился. Повторно выполните команду index.")
    directory = config.INDEX_DIR / manifest["build"] / manifest["selected"]
    chunks = [Chunk(**row) for row in read_json(directory / "chunks.json")]
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    return VectorIndex(chunks, vectors, load_encoder(local_files_only=True)), directory
