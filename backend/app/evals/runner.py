"""Runs a question set through a system under test and writes the result to evals/runs/.

The runner does not know how the system works: anything with `retrieve` and `answer` will do.
At stage 3 that is the real pipeline; in tests it is a stub.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import BaseModel, Field

from app.config import Settings
from app.evals.dataset import Dataset, LoadedDataset
from app.evals.judge import Judge
from app.evals.metrics import (
    RECALL_KS,
    AnswerRecord,
    QuestionResult,
    Refusal,
    RetrievedChunk,
    Summary,
)

RETRIEVE_K = max(RECALL_KS)


@dataclass(frozen=True)
class SystemAnswer:
    text: str
    refusal: Refusal
    retrieved: list[RetrievedChunk]  # the final ranking, best first; at least 10 when available
    passed_count: int  # the first chunks of `retrieved` given to the model as [1]..[n]
    timings_ms: dict[str, float]
    tokens_in: int
    tokens_out: int


class EvalSystem(Protocol):
    async def retrieve(self, question: str, k: int) -> list[RetrievedChunk]: ...

    async def answer(self, question: str) -> SystemAnswer: ...


async def run_eval(
    system: EvalSystem,
    dataset: Dataset,
    *,
    judge: Judge | None,
    with_answers: bool = True,
) -> list[QuestionResult]:
    """Questions run one at a time: a local model on a small GPU gains nothing from parallelism."""
    results: list[QuestionResult] = []
    for q in dataset.questions:
        result = QuestionResult(id=q.id, type=q.type, question=q.question, gold_articles=q.articles)
        try:
            if with_answers:
                started = time.perf_counter()
                answer = await system.answer(q.question)
                total_ms = (time.perf_counter() - started) * 1000
                result.retrieved = answer.retrieved[:RETRIEVE_K]
                result.answer = AnswerRecord(
                    text=answer.text,
                    refusal=answer.refusal,
                    passed_count=answer.passed_count,
                    timings_ms=answer.timings_ms,
                    total_ms=total_ms,
                    tokens_in=answer.tokens_in,
                    tokens_out=answer.tokens_out,
                )
            else:
                started = time.perf_counter()
                result.retrieved = await system.retrieve(q.question, RETRIEVE_K)
                result.retrieval_ms = (time.perf_counter() - started) * 1000
        except Exception as error:
            # Only the class name: provider error messages may echo URLs or keys.
            result.error = type(error).__name__
        else:
            # The judge sees only real answers to answerable questions; refusals are scored as 0.
            a = result.answer
            if judge is not None and a is not None and a.refusal == "none" and q.answer is not None:
                await _judge(judge, q.question, q.answer, a.text, result)
        results.append(result)
    return results


async def _judge(
    judge: Judge, question: str, reference: str, answer: str, result: QuestionResult
) -> None:
    try:
        verdict = await judge.evaluate(question, reference, answer)
    except Exception as error:
        result.verdict, result.judge_reason = "judge_error", type(error).__name__
    else:
        result.verdict, result.judge_reason = verdict.verdict, verdict.reason


class RunConfig(BaseModel):
    """What a run was made with. An allow-list of fields: no keys, URLs or local paths."""

    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")]
    created_at: datetime
    git_commit: str
    dataset_file: str  # file name only
    dataset_version: int
    dataset_sha256: str
    llm_model: str
    judge_model: str
    llm_price_in_per_m: float
    llm_price_out_per_m: float
    # How the system was set up: chunking strategy, search kind, rerank, k... (filled at stage 3)
    system: dict[str, str | int | float | bool] = {}


def build_run_config(
    settings: Settings,
    *,
    name: str,
    dataset: LoadedDataset,
    git_commit: str,
    system: dict[str, str | int | float | bool] | None = None,
) -> RunConfig:
    return RunConfig(
        name=name,
        created_at=datetime.now(UTC),
        git_commit=git_commit,
        dataset_file=dataset.path.name,
        dataset_version=dataset.dataset.version,
        dataset_sha256=dataset.sha256,
        llm_model=settings.llm_model,
        judge_model=settings.judge_model_name,
        llm_price_in_per_m=settings.llm_price_in_per_m,
        llm_price_out_per_m=settings.llm_price_out_per_m,
        system=system or {},
    )


def write_run(
    root: Path, config: RunConfig, results: list[QuestionResult], summary: Summary
) -> Path:
    """Write one run into its own folder; an existing run is never overwritten."""
    out = root / f"{config.created_at:%Y-%m-%d}_{config.name}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out / "results.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in results), encoding="utf-8"
    )
    (out / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render_summary(config, summary), encoding="utf-8")
    return out


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _share(part: int, whole: int) -> str:
    return "—" if whole == 0 else f"{part} из {whole} ({part / whole * 100:.0f}%)"


def render_summary(config: RunConfig, summary: Summary) -> str:
    lines = [
        f"# Прогон {config.name}",
        "",
        f"Набор: `{config.dataset_file}` v{config.dataset_version}, коммит `{config.git_commit}`, "
        f"LLM: `{config.llm_model or '—'}`, судья: `{config.judge_model or '—'}`.",
    ]
    if config.system:
        lines.append("Система: " + ", ".join(f"{k}={v}" for k, v in config.system.items()) + ".")
    lines += [
        "",
        "## Поиск",
        "",
        "| Вопросы | Recall@5 | Recall@10 | MRR@10 | Все статьи в топ-5 | Символов в топ-5 |",
        "|---|---|---|---|---|---|",
    ]
    groups = {"все": summary.overall, **summary.by_type}
    for label, group in groups.items():
        r = group.retrieval
        if r is not None:
            lines.append(
                f"| {label} | {_pct(r.recall_at_5)} | {_pct(r.recall_at_10)} | {r.mrr_at_10:.3f} "
                f"| {_share(r.all_found_at_5, r.answerable)} | {r.mean_chars_at_5:.0f} |"
            )
    a = summary.overall.answers
    if a is not None:
        lines += [
            "",
            "## Ответы",
            "",
            f"- Верно: {_share(a.correct, a.answerable)}; частично: {a.partial}; "
            f"неверно: {a.incorrect}; ошибок судьи: {a.judge_errors}; "
            f"средний балл: {_pct(a.mean_score)}",
            f"- Ложные отказы: {_share(a.false_refusals, a.answerable)}",
            f"- Отказы на вопросах без ответа: {_share(a.refused_unanswerable, a.unanswerable)}",
            f"- Ссылки валидны: {_share(a.citations_valid, a.answered)}; "
            f"ответов без ссылок: {a.without_citations}",
        ]
    if summary.latency_ms:
        lines += ["", "## Время, мс", "", "| Этап | p50 | p95 |", "|---|---|---|"]
        for stage, p in summary.latency_ms.items():
            lines.append(f"| {stage} | {p.p50:.0f} | {p.p95:.0f} |")
    lines += [
        "",
        f"Токены: {summary.tokens_in} на входе, {summary.tokens_out} на выходе; "
        f"стоимость на 100 вопросов: {summary.cost_per_100:.4f}. Ошибок системы: {summary.errors}.",
        "",
    ]
    return "\n".join(lines)
