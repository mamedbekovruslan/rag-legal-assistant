import argparse
import asyncio
import json
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import Settings
from app.evals import __main__ as cli
from app.retrieval.search import SearchHit


def test_retrieval_cli_writes_measurements_without_model_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = Path(__file__).resolve().parents[2] / "evals" / "datasets" / "tk_rf_v1.yaml"
    settings = Settings(llm_base_url="", llm_model="")

    async def verify(
        engine: AsyncEngine, strategy: str, model: str, codes: set[str]
    ) -> dict[str, str | int]:
        assert strategy == "fixed-1000-200"
        assert codes == {"tk_rf"}
        return {"corpus_tk_rf_chunks": 1052}

    class Retriever:
        def __init__(self, engine: AsyncEngine, strategy: str, device: str) -> None:
            self.calls = 0

        async def retrieve(self, question: str, limit: int) -> list[SearchHit]:
            self.calls += 1
            assert limit == (1 if self.calls == 1 else 10)
            return [SearchHit(42, "tk_rf", ["115"], "source text", 0.73)]

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "verify_index", verify)
    monkeypatch.setattr(cli, "VectorRetriever", Retriever)
    status = asyncio.run(
        cli.run(
            argparse.Namespace(
                dataset=dataset,
                runs_dir=tmp_path,
                name="baseline",
                git_commit="a" * 40,
                with_answers=False,
            )
        )
    )
    assert status == 0
    [output] = tmp_path.iterdir()
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["llm_model"] == ""
    assert config["system"]["corpus_tk_rf_chunks"] == 1052
    assert config["system"]["retrieval_warmup_queries"] == 1
    results = (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(results) == 80
    assert json.loads(results[0])["retrieved"][0]["article_numbers"] == ["115"]
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["latency_ms"]["retrieval"]["p95"] >= 0
    assert summary["overall"]["answers"] is None
