# Этап 0. Каркас проекта

Статус: согласована

## Цель
Пустой, но рабочий проект: запускается одной командой, проверяется в CI, секреты защищены с первого коммита.
Логики RAG на этом этапе нет.

## Что входит

### Репозиторий
- `git init`, ветка `main`, автор коммитов — GitHub noreply-email (угроза 2 в `docs/security.md`).
- `.gitignore`, `.dockerignore`: `.env`, `.venv/`, кэши, `node_modules/`, веса моделей.
- `.env.example` со всеми переменными и закомментированными примерами провайдеров LLM (Ollama, бесплатные API).

### Структура
```
backend/
  app/
    main.py          # FastAPI-приложение
    config.py        # настройки из переменных окружения (pydantic-settings)
    db.py            # async-движок SQLAlchemy
    api/health.py    # GET /health
  migrations/        # Alembic
  tests/
  pyproject.toml     # зависимости и настройки ruff/mypy/pytest (uv)
  uv.lock
  Dockerfile
docker-compose.yml
.env.example
.pre-commit-config.yaml
.github/workflows/ci.yml
```
`frontend/` появится на этапе 5.

### Backend
- FastAPI, конфиг через `pydantic-settings`: все параметры из `.env`, значения по умолчанию безопасные.
- `GET /health` → `{"status": "ok", "db": "ok"}`; если БД недоступна — HTTP 503 и `"db": "unavailable"`
  без подробностей ошибки.
- Ответы на ошибки без stack trace (угроза 7).
- Alembic настроен, первая миграция: `CREATE EXTENSION IF NOT EXISTS vector`.

### Docker
- `docker-compose.yml`: сервисы `db` (образ `pgvector/pgvector` с закреплённой версией) и `backend`.
- Порт БД наружу не публикуется; backend доступен на `localhost:8000`.
- Backend-контейнер работает от non-root пользователя, многоэтапная сборка через uv.
- Миграции применяются при старте backend.
- Backend видит Ollama на хосте через `host.docker.internal:11434`.

### Качество кода и CI
- ruff (линтер и форматтер), mypy (strict), pytest + pytest-asyncio.
- pre-commit: ruff, gitleaks.
- GitHub Actions на каждый push и PR: ruff, mypy, pytest, gitleaks по всей истории, pip-audit.
- Dependabot для pip, GitHub Actions и Docker-образов.

### Тесты
- `/health` отвечает 200, когда БД доступна, и 503 без деталей, когда нет (БД подменяется в тесте).
- Конфиг: приложение стартует без ключа LLM.

## Критерии готовности
1. `cp .env.example .env && docker compose up` на чистой машине → `curl localhost:8000/health` возвращает
   `{"status":"ok","db":"ok"}`.
2. В БД установлено расширение `vector` (`\dx` в psql).
3. `docker compose ps`: у `db` нет опубликованных портов; `whoami` в backend-контейнере — не root.
4. Локально проходят `ruff check`, `ruff format --check`, `mypy`, `pytest`.
5. CI зелёный; gitleaks не находит секретов; `git log --format='%ae'` показывает только noreply-email.
6. В `docs/security.md` статусы угроз 1, 2, 7 и частично 8 обновлены.

## Не входит
Таблицы документов и фрагментов, модели эмбеддингов, LLM-клиент, frontend — следующие этапы.
