import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

from . import config

DOCS_URL = "https://www.postgresql.org/docs/17/"
PAGES = {
    "indexes/introduction.md": "indexes-intro",
    "indexes/index-types.md": "indexes-types",
    "indexes/multicolumn-indexes.md": "indexes-multicolumn",
    "indexes/indexes-and-order-by.md": "indexes-ordering",
    "indexes/combining-indexes.md": "indexes-bitmap-scans",
    "indexes/unique-indexes.md": "indexes-unique",
    "indexes/indexes-on-expressions.md": "indexes-expressional",
    "indexes/partial-indexes.md": "indexes-partial",
    "indexes/index-only-scans.md": "indexes-index-only-scans",
    "indexes/operator-classes.md": "indexes-opclass",
    "indexes/indexes-and-collations.md": "indexes-collations",
    "indexes/examining-index-usage.md": "indexes-examine",
    "query-plans/using-explain.md": "using-explain",
}


class CorpusConverter(MarkdownConverter):
    def convert_pre(self, el, text, parent_tags):
        language = "sql" if "programlisting" in el.get("class", []) else ""
        code = el.get_text().strip("\n")
        return f"\n\n```{language}\n{code}\n```\n\n"


def to_markdown(html: bytes, url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    content = soup.select_one(".sect1[id]")
    if content is None:
        raise ValueError(f"В HTML не найден раздел документации: {url}")

    for element in content.select(".toc, a.id_link"):
        element.decompose()
    for link in content.select("a[href]"):
        link["href"] = urljoin(url, link["href"])

    sections = [content, *content.select(".sect2[id], .sect3[id], .sect4[id]")]
    for number, section in enumerate(sections):
        marker = soup.new_tag("p")
        marker.string = f"PGSECTIONMARKER{number}END"
        section.insert(0, marker)

    converter = CorpusConverter(heading_style="ATX", wrap=True, wrap_width=100)
    markdown = converter.convert_soup(content)
    for number, section in enumerate(sections):
        markdown = markdown.replace(
            f"PGSECTIONMARKER{number}END", f'<a id="{section["id"]}"></a>'
        )
    return markdown.strip() + "\n"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write_json(temporary, data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_corpus() -> list[dict]:
    pages = []
    for path, slug in PAGES.items():
        url = f"{DOCS_URL}{slug}.html"
        with urlopen(url, timeout=30) as response:
            html = response.read()
        source = {
            "path": path,
            "url": url,
            "downloaded_at": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(timespec="seconds"),
            "html_path": f"data/raw/{slug}.html",
        }
        pages.append((source, html, to_markdown(html, url)))

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for source, html, markdown in pages:
        (config.ROOT / source["html_path"]).write_bytes(html)
        destination = config.CORPUS_DIR / source["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")

    sources = [source for source, _, _ in pages]
    write_json(config.SOURCES_FILE, sources)
    return sources
