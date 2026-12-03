import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "POSTGRES_PASSWORD",
        "CHUNKING_STRATEGIES",
    ):
        monkeypatch.delenv(name, raising=False)


def test_starts_without_llm_settings() -> None:
    assert Settings().llm_configured is False


def test_llm_configured_without_key_for_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")

    assert Settings().llm_configured is True


def test_secrets_are_masked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-very-secret")
    monkeypatch.setenv("POSTGRES_PASSWORD", "db-very-secret")

    text = repr(Settings())

    assert "sk-very-secret" not in text
    assert "db-very-secret" not in text


def test_chunking_strategies_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNKING_STRATEGIES", '["article-1500"]')
    assert Settings().chunking_strategies == ["article-1500"]


def test_unknown_chunking_strategy_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNKING_STRATEGIES", '["artcle-2000"]')
    with pytest.raises(ValueError, match="artcle-2000"):
        Settings()
