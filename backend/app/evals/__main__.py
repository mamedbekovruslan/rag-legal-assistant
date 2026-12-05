"""Run the fixed question set against the baseline and save the results."""

import argparse
import asyncio
import re
from pathlib import Path

import httpx

from app.answering import AnswerService, EmbeddingUnavailable, VectorRetriever
from app.config import get_settings
from app.db import make_engine
from app.evals.baseline import BaselineSystem, verify_index
from app.evals.dataset import load_dataset
from app.evals.judge import Judge
from app.evals.metrics import summarize
from app.evals.runner import build_run_config, run_eval, write_run
from app.generation import MAX_ANSWER_TOKENS, OpenAIChatClient
from app.retrieval.bge import BgeM3


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.with_answers and not settings.llm_configured:
        raise ValueError("Configure the model provider before running answer evaluation")
    dataset = load_dataset(args.dataset)
    required_docs = {ref.split(":", 1)[0] for q in dataset.dataset.questions for ref in q.articles}
    engine = make_engine(settings)
    try:
        metadata = await verify_index(
            engine, settings.retrieval_strategy, BgeM3.model_id, required_docs
        )
        config = build_run_config(
            settings,
            name=args.name,
            dataset=dataset,
            git_commit=args.git_commit,
            system={
                **metadata,
                "search": "vector",
                "embedding_model": BgeM3.model_id,
                "embedding_device": settings.embedding_device,
                "strategy": settings.retrieval_strategy,
                "retrieval_limit": settings.retrieval_limit,
                "generation_limit": settings.generation_limit,
                "min_score": settings.retrieval_min_score,
                "with_answers": args.with_answers,
                "max_answer_tokens": MAX_ANSWER_TOKENS,
                "llm_timeout_seconds": settings.llm_timeout_seconds,
                "retrieval_warmup_queries": 1,
            },
        )
        if not args.with_answers:
            config = config.model_copy(update={"llm_model": "", "judge_model": ""})
        output = args.runs_dir / f"{config.created_at:%Y-%m-%d}_{config.name}"
        if output.exists():
            raise ValueError("A run with this name already exists for the UTC date")
        print(f"Evaluating {len(dataset.dataset.questions)} questions.", flush=True)
        retriever = VectorRetriever(engine, settings.retrieval_strategy, settings.embedding_device)
        await retriever.retrieve("Проверка готовности поиска.", 1)

        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as http:
            client = judge = None
            if args.with_answers:
                client = OpenAIChatClient(
                    http,
                    settings.llm_base_url,
                    settings.llm_model,
                    settings.llm_api_key.get_secret_value(),
                )
                judge_url = settings.judge_base_url or settings.llm_base_url
                judge_key = settings.judge_api_key.get_secret_value()
                if not judge_key and judge_url.rstrip("/") == settings.llm_base_url.rstrip("/"):
                    judge_key = settings.llm_api_key.get_secret_value()
                judge = Judge(
                    OpenAIChatClient(
                        http,
                        judge_url,
                        settings.judge_model_name,
                        judge_key,
                    )
                )
            service = AnswerService(
                retriever.retrieve,
                client,
                min_score=settings.retrieval_min_score,
                retrieval_limit=settings.retrieval_limit,
                generation_limit=settings.generation_limit,
                price_in=settings.llm_price_in_per_m,
                price_out=settings.llm_price_out_per_m,
            )
            results = await run_eval(
                BaselineSystem(service),
                dataset.dataset,
                judge=judge,
                with_answers=args.with_answers,
            )
    finally:
        await engine.dispose()
    summary = summarize(
        results,
        price_in_per_m=config.llm_price_in_per_m,
        price_out_per_m=config.llm_price_out_per_m,
    )
    print(write_run(args.runs_dir, config, results, summary))
    return int(summary.errors > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--git-commit", required=True, help="full git hash of the tested code")
    parser.add_argument("--with-answers", action="store_true", help="also run generation and judge")
    args = parser.parse_args()
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.git_commit) is None:
        parser.error("--git-commit must be a full hexadecimal Git hash")
    try:
        status = asyncio.run(run(args))
    except (ValueError, EmbeddingUnavailable, FileExistsError) as error:
        parser.exit(1, f"{error}\n")
    parser.exit(status)


if __name__ == "__main__":
    main()
