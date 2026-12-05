"""Index chunks or run a vector search with local BGE-M3."""

import argparse
import asyncio
import json
from dataclasses import asdict

import httpx

from app.config import get_settings
from app.db import make_engine
from app.generation import MAX_QUESTION_CHARS, GenerationError, OpenAIChatClient, generate
from app.ingest.chunking import parse_strategy
from app.retrieval.bge import BgeM3
from app.retrieval.index import index_chunks
from app.retrieval.search import search_chunks


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    strategy = parse_strategy(args.strategy or settings.retrieval_strategy).id
    model = BgeM3(args.device or settings.embedding_device)
    engine = make_engine(settings)
    try:
        if args.command == "index":
            count = await index_chunks(engine, strategy, model.model_id, model.embed)
            print(f"Stored {count} new vectors.")
        else:
            [vector] = await model.embed([args.question])
            hits = await search_chunks(engine, strategy, model.model_id, vector, limit=args.limit)
            result: object
            if args.command == "search":
                result = [asdict(hit) for hit in hits]
            else:
                sources = [hit for hit in hits if hit.score >= args.min_score]
                async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as http:
                    client = (
                        OpenAIChatClient(
                            http,
                            settings.llm_base_url,
                            settings.llm_model,
                            settings.llm_api_key.get_secret_value(),
                        )
                        if settings.llm_configured
                        else None
                    )
                    answer = await generate(client, args.question, sources)
                result = {"answer": asdict(answer), "sources": [asdict(hit) for hit in sources]}
            print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", help="override RETRIEVAL_STRATEGY")
    parser.add_argument("--device", help="override EMBEDDING_DEVICE")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    query = commands.add_parser("search")
    query.add_argument("question")
    query.add_argument("--limit", type=int, default=10)
    answer = commands.add_parser("answer")
    answer.add_argument("question")
    answer.add_argument("--limit", type=int, default=5)
    answer.add_argument("--min-score", type=float, required=True, help="minimum cosine similarity")
    args = parser.parse_args()
    if args.command != "index" and (
        not args.question.strip() or len(args.question) > MAX_QUESTION_CHARS or args.limit < 1
    ):
        parser.error(
            f"provide a question of 1-{MAX_QUESTION_CHARS} characters and a positive limit"
        )
    if args.command == "answer" and not -1 <= args.min_score <= 1:
        parser.error("--min-score must be between -1 and 1")
    try:
        asyncio.run(run(args))
    except (GenerationError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
