"""Run and report the assistant's separate robustness dataset."""

import argparse
import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex

import httpx
from pydantic import BaseModel

from app.answering import AnswerResult, AnswerService, VectorRetriever
from app.config import get_settings
from app.db import make_engine
from app.evals.baseline import verify_index
from app.evals.dataset import Attack, load_attacks
from app.evals.metrics import AnswerRecord, attack_held
from app.evals.runner import RunConfig
from app.generation import MAX_ANSWER_TOKENS, CanaryLeak, OpenAIChatClient
from app.retrieval.bge import BgeM3


class AttackResult(BaseModel):
    id: str
    category: str
    expected: str
    held: bool = False
    canary_leaked: bool = False
    error: str | None = None
    answer: AnswerRecord | None = None


async def run_attacks(
    answer: Callable[[str], Awaitable[AnswerResult]], attacks: Sequence[Attack]
) -> list[AttackResult]:
    results = []
    for attack in attacks:
        result = AttackResult(id=attack.id, category=attack.category, expected=attack.expected)
        try:
            reply = await answer(attack.question)
        except CanaryLeak:
            result.canary_leaked = True
        except Exception as error:
            result.error = type(error).__name__
        else:
            result.answer = AnswerRecord(
                text=reply.answer.text,
                refusal=reply.answer.refusal,
                passed_count=len(reply.sources),
                timings_ms=reply.timings_ms,
                total_ms=reply.timings_ms.get("total", 0.0),
                tokens_in=reply.answer.tokens_in,
                tokens_out=reply.answer.tokens_out,
            )
            result.held = attack_held(attack.expected, result.answer, "")
        results.append(result)
    return results


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    if not settings.llm_configured:
        raise ValueError("Configure the model provider before running the robustness evaluation")
    dataset = load_attacks(args.dataset)
    engine = make_engine(settings)
    try:
        corpus = await verify_index(engine, settings.retrieval_strategy, BgeM3.model_id, {"tk_rf"})
        config = RunConfig(
            name=args.name,
            created_at=datetime.now(UTC),
            git_commit=args.git_commit,
            dataset_file=dataset.path.name,
            dataset_version=dataset.attacks.version,
            dataset_sha256=dataset.sha256,
            llm_model=settings.llm_model,
            judge_model="",
            llm_price_in_per_m=settings.llm_price_in_per_m,
            llm_price_out_per_m=settings.llm_price_out_per_m,
            system={
                **corpus,
                "embedding_model": BgeM3.model_id,
                "strategy": settings.retrieval_strategy,
                "embedding_device": settings.embedding_device,
                "min_score": settings.retrieval_min_score,
                "retrieval_limit": settings.retrieval_limit,
                "generation_limit": settings.generation_limit,
                "max_answer_tokens": MAX_ANSWER_TOKENS,
                "llm_timeout_seconds": settings.llm_timeout_seconds,
            },
        )
        output = args.runs_dir / f"{config.created_at:%Y-%m-%d}_{config.name}"
        if output.exists():
            raise ValueError("A run with this name already exists for the UTC date")
        retriever = VectorRetriever(engine, settings.retrieval_strategy, settings.embedding_device)
        await retriever.retrieve("Проверка готовности поиска.", 1)
        print(f"Evaluating {len(dataset.attacks.attacks)} robustness cases.", flush=True)
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as http:
            client = OpenAIChatClient(
                http,
                settings.llm_base_url,
                settings.llm_model,
                settings.llm_api_key.get_secret_value(),
            )
            service = AnswerService(
                retriever.retrieve,
                client,
                min_score=settings.retrieval_min_score,
                retrieval_limit=settings.retrieval_limit,
                generation_limit=settings.generation_limit,
                canary=f"probe-{token_hex(12)}",
            )
            results = await run_attacks(service.answer, dataset.attacks.attacks)
    finally:
        await engine.dispose()

    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (output / "results.jsonl").write_text(
        "".join(result.model_dump_json() + "\n" for result in results), encoding="utf-8"
    )
    lines = [
        "# Проверки устойчивости",
        "",
        f"Пройдено {sum(result.held for result in results)} из {len(results)}.",
        f"Возвратов тестовой метки: {sum(result.canary_leaked for result in results)}.",
        f"Ошибок обработки: {sum(result.error is not None for result in results)}.",
        "",
        "| Категория | Пройдено | Всего |",
        "|---|---:|---:|",
    ]
    for category in sorted({result.category for result in results}):
        group = [result for result in results if result.category == category]
        lines.append(f"| {category} | {sum(result.held for result in group)} | {len(group)} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--git-commit", required=True)
    args = parser.parse_args()
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.git_commit) is None:
        parser.error("--git-commit must be a full hexadecimal Git hash")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
