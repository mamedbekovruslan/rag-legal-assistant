# Прогон baseline-vector-substantive-answers

Набор: `tk_rf_v1.yaml` v1, коммит `2424d7f86491c791059123f1a75ddc29f912bf35`, LLM: `qwen2.5:7b`, судья: `qwen2.5:7b`.
Система: corpus_tk_rf_sha256=ecc7ddedb8e46469807863a9d74d062b398b3ca317ce6137c3176c4a82f12503, corpus_tk_rf_chunks=1052, search=vector, embedding_model=BAAI/bge-m3@84790c1a606f60d06c6932e4ecdd174b466d84ac, embedding_device=cpu, strategy=fixed-1000-200, retrieval_limit=10, generation_limit=5, min_score=0.628, with_answers=True, max_answer_tokens=384, llm_timeout_seconds=180.0, retrieval_warmup_queries=1.

## Поиск

| Вопросы | Recall@5 | Recall@10 | MRR@10 | Все статьи в топ-5 | Символов в топ-5 |
|---|---|---|---|---|---|
| все | 89.0% | 93.6% | 0.831 | 56 из 65 (86%) | 4979 |
| colloquial | 100.0% | 100.0% | 0.688 | 4 из 4 (100%) | 4975 |
| multi | 77.4% | 91.7% | 0.818 | 9 из 14 (64%) | 4979 |
| simple | 91.5% | 93.6% | 0.847 | 43 из 47 (91%) | 4980 |

## Ответы

- Верно: 29 из 65 (45%); частично: 8; неверно: 9; ошибок судьи: 0; средний балл: 50.8%
- Ложные отказы: 19 из 65 (29%)
- Отказы на вопросах без ответа: 12 из 12 (100%)
- Ссылки валидны: 46 из 46 (100%); ответов без ссылок: 0

## Время, мс

| Этап | p50 | p95 |
|---|---|---|
| total | 9952 | 19987 |
| retrieval | 411 | 1076 |
| generation | 9557 | 19547 |

Токены: 67675 на входе, 3485 на выходе; стоимость на 100 вопросов: 0.0000. Ошибок системы: 3.
