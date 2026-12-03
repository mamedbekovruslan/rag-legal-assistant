"""Load source documents into the database.

    docker compose run --rm backend python -m app.ingest
    docker compose run --rm backend python -m app.ingest --document tk_rf --strategy article-2000

Without options: every document folder in DATA_DIR and every strategy in CHUNKING_STRATEGIES.
Running it again does not create duplicates (see app/ingest/loader.py).
"""

import argparse
import asyncio
import sys
from pathlib import Path

from app.config import get_settings
from app.db import make_engine
from app.ingest.chunking import Strategy, parse_strategy
from app.ingest.loader import IngestError, format_summary, read_source, run, summarize


def main() -> int:
    settings = get_settings()
    args = argparse.ArgumentParser(prog="python -m app.ingest", description=__doc__.splitlines()[0])
    args.add_argument("--document", action="append", help="document code (folder name), repeatable")
    args.add_argument("--strategy", action="append", help="chunking strategy id, repeatable")
    opts = args.parse_args()

    try:
        strategies = [parse_strategy(s) for s in opts.strategy or settings.chunking_strategies]
        folders = _folders(settings.data_dir, opts.document)
    except (IngestError, ValueError) as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 2
    return asyncio.run(_load(folders, strategies))


def _folders(data_dir: Path, codes: list[str] | None) -> list[Path]:
    if codes:
        folders = [data_dir / code for code in codes]
        missing = [f.name for f in folders if not f.is_dir()]
        if missing:
            raise IngestError(f"no such document folder in {data_dir}: {', '.join(missing)}")
        return folders
    folders = sorted(p.parent for p in data_dir.glob("*/manifest.json"))
    if not folders:
        raise IngestError(f"no documents found in {data_dir}")
    return folders


async def _load(folders: list[Path], strategies: list[Strategy]) -> int:
    engine = make_engine(get_settings())
    try:
        for folder in folders:
            try:
                source = read_source(folder)
                result = await run(engine, source, strategies)
            except IngestError as e:
                print(f"ошибка: {e}", file=sys.stderr)
                return 1
            print(format_summary(await summarize(engine, source.code), result))
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
