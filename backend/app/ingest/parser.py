"""Parse a code exported from pravo.gov.ru into articles and their parts.

The export is an MHTML file (a web page packed like an e-mail) with one HTML document inside.
Markup used by the portal:
- <p class="T">: part of the code ("ЧАСТЬ ПЕРВАЯ") and section ("Раздел I. ...");
- <p class="H">: chapter ("Глава 19. ...") and article ("Статья 127. ...") headings;
- <p> without class: a paragraph of article text;
- <span class="mark">: official amendment notes "(В редакции ...)", not the law itself;
- <span class="W9">: superscript in numbers, "181<W9>1</W9>" is article 181¹, cited as 181.1.

No database access here: the parser returns plain data, so it is easy to test.
"""

import email
import re
from dataclasses import dataclass
from email import policy
from email.message import EmailMessage
from pathlib import Path

from bs4 import BeautifulSoup, Tag


class ParseError(ValueError):
    """The document does not look like we expect; better to stop than to load wrong data."""


@dataclass(frozen=True)
class Part:
    """A part of an article (часть статьи): one or more paragraphs, numbered from 1."""

    number: int
    text: str  # paragraphs joined with "\n"; empty if the part was repealed
    repealed: bool = False


@dataclass(frozen=True)
class Article:
    number: str  # "127", "181.1", "341.1-1"
    title: str  # empty for a repealed article
    code_part: str | None  # "Часть первая"
    section: str | None  # "Раздел I. Общие положения"
    chapter: str | None  # "Глава 1. Основные начала трудового законодательства"
    repealed: bool
    parts: tuple[Part, ...]

    @property
    def sort_key(self) -> tuple[int, ...]:
        return tuple(int(n) for n in re.split(r"[.-]", self.number))

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.text)


ARTICLE_RE = re.compile(r"^Статья (\d+(?:\.\d+)?(?:-\d+)?)\.?\s*(.*)$")
CHAPTER_RE = re.compile(r"^глава (\d+(?:\.\d+)?)\.?\s*(.*)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^раздел ([IVXLC]+)\.?\s*(.*)$", re.IGNORECASE)
CODE_PART_RE = re.compile(r"^часть [а-яё]+$", re.IGNORECASE)
LIST_ITEM_RE = re.compile(r"^(\d+(?:\.\d+)*|[а-яё])\)")  # "1)", "7.1)", "а)"
END_MARKER = "Президент Российской Федерации"


def read_mhtml(data: bytes) -> str:
    """Return the HTML document stored inside an MHTML export, decoded to str."""
    message = email.message_from_bytes(data, policy=policy.default)
    for part in message.walk():
        if part.get_content_type() == "text/html" and isinstance(part, EmailMessage):
            content = part.get_content()
            if isinstance(content, str):
                return content
    raise ParseError("no text/html part in the MHTML file")


def parse_file(path: Path) -> list[Article]:
    return parse_html(read_mhtml(path.read_bytes()))


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def sentence_case(title: str) -> str:
    """Headings are often in capitals: "ОСНОВНЫЕ НАЧАЛА" -> "Основные начала"."""
    return title[:1] + title[1:].lower() if title.isupper() else title


@dataclass
class _Paragraph:
    cls: str  # "" for plain text paragraphs
    text: str  # without amendment notes
    notes: list[str]  # texts of amendment notes


def _read_paragraph(p: Tag) -> _Paragraph:
    classes = p.get("class")
    cls = classes[0] if isinstance(classes, list) and classes else ""
    notes = []
    for mark in p.find_all("span", class_=["mark", "markx"]):
        notes.append(normalise(mark.get_text()))
        mark.decompose()
    for sup in p.find_all("span", class_="W9"):
        sup.replace_with("." + sup.get_text())
    return _Paragraph(cls=str(cls), text=normalise(p.get_text()), notes=notes)


@dataclass
class _ArticleDraft:
    number: str
    title: str
    code_part: str | None
    section: str | None
    chapter: str | None
    paragraphs: list[list[str]]  # parts as lists of paragraphs; [] marks a repealed part
    repeal_noted: bool = False
    last_text: str = ""  # last text paragraph, decides whether the next one continues the part

    def add_text(self, text: str) -> None:
        continues = (
            bool(self.paragraphs)
            and self.paragraphs[-1] != []
            and (
                self.last_text.endswith((":", ";"))
                or bool(LIST_ITEM_RE.match(text))
                or text[:1].islower()
            )
        )
        if continues:
            self.paragraphs[-1].append(text)
        else:
            self.paragraphs.append([text])
        self.last_text = text

    def add_repealed_part(self) -> None:
        self.paragraphs.append([])
        self.last_text = ""

    def build(self) -> Article:
        parts = tuple(
            Part(number=i, text="\n".join(paras), repealed=not paras)
            for i, paras in enumerate(self.paragraphs, start=1)
        )
        has_text = any(p.text for p in parts)
        if not has_text and not self.repeal_noted:
            raise ParseError(f"Статья {self.number} has no text and no repeal note")
        return Article(
            number=self.number,
            title=self.title,
            code_part=self.code_part,
            section=self.section,
            chapter=self.chapter,
            repealed=not has_text,
            parts=parts if has_text else (),
        )


def parse_html(html: str) -> list[Article]:
    soup = BeautifulSoup(html, "html.parser")
    code_part: str | None = None
    section: str | None = None
    chapter: str | None = None
    current: _ArticleDraft | None = None
    articles: list[Article] = []

    def finish() -> None:
        if current is not None:
            articles.append(current.build())

    for tag in soup.find_all("p"):
        para = _read_paragraph(tag)
        text = para.text

        if para.cls == "I" and text.startswith(END_MARKER) and current is not None:
            break  # signature after the last article

        if para.cls == "T" and CODE_PART_RE.match(text):
            code_part = sentence_case(text)
            continue
        if para.cls == "T" and (m := SECTION_RE.match(text)):
            section = f"Раздел {m.group(1)}. {sentence_case(m.group(2))}"
            continue
        if para.cls == "H" and (m := CHAPTER_RE.match(text)):
            chapter = f"Глава {m.group(1)}. {sentence_case(m.group(2))}"
            continue
        if para.cls == "H" and (m := ARTICLE_RE.match(text)):
            finish()
            current = _ArticleDraft(
                number=m.group(1),
                title=m.group(2),
                code_part=code_part,
                section=section,
                chapter=chapter,
                paragraphs=[],
            )
            continue

        if current is None:
            continue  # title page before the first article
        if any("утратила силу" in n.lower() for n in para.notes if n.startswith("(Статья")):
            current.repeal_noted = True
        if para.cls != "":
            continue  # other classes hold only amendment notes inside articles

        if not text:
            if any(n.startswith("Часть.") for n in para.notes):
                current.add_repealed_part()  # keeps the legal numbering of later parts
            continue  # blank line, note "(Статья в редакции ...)", repealed "абзац"
        if LIST_ITEM_RE.fullmatch(text) and para.notes:
            continue  # "12) (Пункт утратил силу ...)"
        current.add_text(text)

    finish()
    _check_unique(articles)
    return articles


def _check_unique(articles: list[Article]) -> None:
    seen: set[str] = set()
    for article in articles:
        if article.number in seen:
            raise ParseError(f"duplicate article number: {article.number}")
        seen.add(article.number)
