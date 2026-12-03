"""Cut parsed articles into chunks: the pieces of text that retrieval will find and pass to the LLM.

Three strategies, compared later by evals (docs/specs/01-ingestion.md):
- fixed-<size>-<overlap>: a window over the whole code as plain text, ignoring its structure;
- article-<max>: one article per chunk, long articles split by parts, long parts by sentences;
- article_header-<max>: same, with "Глава ... Статья ..." prepended to the text.

The strategy id holds its parameters, so several variants can be stored side by side.
No database access here.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from app.ingest.parser import Article


@dataclass(frozen=True)
class FixedSize:
    size: int
    overlap: int

    def __post_init__(self) -> None:
        if not (self.size > 0 and 0 <= self.overlap < self.size):
            raise ValueError(f"bad fixed strategy: size={self.size}, overlap={self.overlap}")

    @property
    def id(self) -> str:
        return f"fixed-{self.size}-{self.overlap}"


@dataclass(frozen=True)
class ByArticle:
    max_chars: int  # limit for the article text; the optional header is not counted
    with_header: bool = False

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError(f"bad article strategy: max_chars={self.max_chars}")

    @property
    def id(self) -> str:
        name = "article_header" if self.with_header else "article"
        return f"{name}-{self.max_chars}"


Strategy = FixedSize | ByArticle


@dataclass(frozen=True)
class Chunk:
    strategy: str
    ordinal: int  # position in the document, from 0
    text: str
    article_numbers: tuple[str, ...]  # several only for fixed windows that cross article borders
    part_from: int | None  # None when the chunk holds the whole article (or for fixed windows)
    part_to: int | None
    code_part: str | None  # structure of the (first) article in the chunk
    section: str | None
    chapter: str | None

    @property
    def char_count(self) -> int:
        return len(self.text)


_FIXED_ID = re.compile(r"^fixed-(\d+)-(\d+)$")
_ARTICLE_ID = re.compile(r"^(article|article_header)-(\d+)$")


def parse_strategy(strategy_id: str) -> Strategy:
    """ "fixed-1000-200" -> FixedSize(1000, 200); used to read strategies from the config."""
    try:
        if m := _FIXED_ID.match(strategy_id):
            return FixedSize(size=int(m.group(1)), overlap=int(m.group(2)))
        if m := _ARTICLE_ID.match(strategy_id):
            return ByArticle(max_chars=int(m.group(2)), with_header=m.group(1) == "article_header")
    except ValueError as e:
        raise ValueError(f"bad chunking strategy {strategy_id!r}: {e}") from e
    raise ValueError(f"unknown chunking strategy {strategy_id!r}")


def chunk_articles(articles: Sequence[Article], strategy: Strategy) -> list[Chunk]:
    if isinstance(strategy, FixedSize):
        chunks = list(_fixed(articles, strategy))
    else:
        chunks = [c for a in articles if not a.repealed for c in _by_article(a, strategy)]
    return [replace(c, ordinal=i) for i, c in enumerate(chunks)]


# --- fixed size -----------------------------------------------------------------------------


def _fixed(articles: Sequence[Article], strategy: FixedSize) -> Iterator[Chunk]:
    # The code as one plain text: "Статья N. Title" + text for every article in force.
    spans: list[tuple[int, int, Article]] = []
    pieces: list[str] = []
    pos = 0
    for a in articles:
        if a.repealed:
            continue
        piece = f"Статья {a.number}. {a.title}\n{a.text}"
        spans.append((pos, pos + len(piece), a))
        pieces.append(piece)
        pos += len(piece) + 2
    text = "\n\n".join(pieces)

    for start, end in _windows(text, strategy.size, strategy.overlap):
        covered = [a for s, e, a in spans if s < end and e > start]
        first = covered[0]
        yield Chunk(
            strategy=strategy.id,
            ordinal=0,
            text=text[start:end],
            article_numbers=tuple(a.number for a in covered),
            part_from=None,
            part_to=None,
            code_part=first.code_part,
            section=first.section,
            chapter=first.chapter,
        )


def _windows(text: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Windows of at most `size` chars, borders moved to whitespace so words are not cut.

    The next window starts `overlap` chars before the end of the previous one (or a little later,
    at the next word start), so neighbours share at most `overlap` chars.
    """
    n = len(text)
    start = _skip_space(text, 0)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind(" ", start + 1, end + 1), text.rfind("\n", start + 1, end + 1))
            if cut > start:
                end = cut
        chunk_end = end
        while chunk_end > start and text[chunk_end - 1].isspace():
            chunk_end -= 1
        yield start, chunk_end
        if end >= n:
            return
        nxt = max(end - overlap, start + 1)
        if not text[nxt - 1].isspace():  # mid-word: move to the start of the next word
            nxt = min(_next_space(text, nxt, end), end)
        start = _skip_space(text, nxt)


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _next_space(text: str, i: int, limit: int) -> int:
    while i < limit and not text[i].isspace():
        i += 1
    return i


# --- by article -----------------------------------------------------------------------------

# A sentence (or list item) ends with . ! ? ; : followed by whitespace, or at a line break.
_SENTENCE_BORDER = re.compile(r"(?<=[.!?;:])\s+|\n")


def _by_article(article: Article, strategy: ByArticle) -> Iterator[Chunk]:
    header = ""
    if strategy.with_header:
        prefix = f"{article.chapter}. " if article.chapter else ""
        header = f"{prefix}Статья {article.number}. {article.title}\n"

    def make(body: str, part_from: int | None, part_to: int | None) -> Chunk:
        return Chunk(
            strategy=strategy.id,
            ordinal=0,
            text=header + body,
            article_numbers=(article.number,),
            part_from=part_from,
            part_to=part_to,
            code_part=article.code_part,
            section=article.section,
            chapter=article.chapter,
        )

    limit = strategy.max_chars
    if len(article.text) <= limit:
        yield make(article.text, None, None)
        return

    group: list[tuple[int, str]] = []  # consecutive parts that fit together

    def flush() -> Iterator[Chunk]:
        if group:
            yield make("\n".join(t for _, t in group), group[0][0], group[-1][0])
            group.clear()

    for part in article.parts:
        if part.repealed:
            continue
        if len(part.text) > limit:
            yield from flush()
            for piece in _split_long(part.text, limit):
                yield make(piece, part.number, part.number)
            continue
        if group and len("\n".join(t for _, t in group)) + 1 + len(part.text) > limit:
            yield from flush()
        group.append((part.number, part.text))
    yield from flush()


def _split_long(text: str, limit: int) -> Iterator[str]:
    """Split one long part into pieces up to `limit` chars at sentence borders.

    Pieces are exact slices of the text, so newlines inside a piece are kept.
    A single sentence longer than the limit is cut at whitespace.
    """
    sentences: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_BORDER.finditer(text):
        sentences.append((pos, m.start()))
        pos = m.end()
    sentences.append((pos, len(text)))

    piece_start: int | None = None
    piece_end = 0
    for s, e in sentences:
        if e - s > limit:
            if piece_start is not None:
                yield text[piece_start:piece_end]
                piece_start = None
            for ws, we in _windows(text[s:e], limit, 0):
                yield text[s + ws : s + we]
            continue
        if piece_start is not None and e - piece_start > limit:
            yield text[piece_start:piece_end]
            piece_start = None
        if piece_start is None:
            piece_start = s
        piece_end = e
    if piece_start is not None:
        yield text[piece_start:piece_end]
