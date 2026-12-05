"""Index chunks or run a vector search with local BGE-M3."""

import argparse
import asyncio
import json
from dataclasses import asdict

from app.config import get_settings
from app.db import make_engine
from app.ingest.chunking import parse_strategy
from app.retrieval.bge import BgeM3
from app.retrieval.index import index_chunks
from app.retrieval.search import search_chunks


async def run(args: argparse.Namespace) -> None:
    strategy = parse_strategy(args.strategy).id
    model = BgeM3(args.device)
    engine = make_engine(get_settings())
    try:
        if args.command == "index":
            count = await index_chunks(engine, strategy, model.model_id, model.embed)
            print(f"Stored {count} new vectors.")
        else:
            [vector] = await model.embed([args.question])
            hits = await search_chunks(engine, strategy, model.model_id, vector, limit=args.limit)
            print(json.dumps([asdict(hit) for hit in hits], ensure_ascii=False, indent=2))
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default="fixed-1000-200")
    parser.add_argument("--device", default="cpu", help="PyTorch device, for example cpu or cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("search")
    query.add_argument("question")
    query.add_argument("--limit", type=int, default=10)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
