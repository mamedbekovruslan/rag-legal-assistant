# Прогон baseline-vector-answers

Набор: `tk_rf_v1.yaml` v1, коммит `4d1a7a467aa8b6674402485f6f6518ef32fe3a04`, LLM: `qwen2.5:7b`, судья: `qwen2.5:7b`.
Система: corpus_tk_rf_sha256=ecc7ddedb8e46469807863a9d74d062b398b3ca317ce6137c3176c4a82f12503, corpus_tk_rf_chunks=1052, search=vector, embedding_model=BAAI/bge-m3@84790c1a606f60d06c6932e4ecdd174b466d84ac, embedding_device=cpu, strategy=fixed-1000-200, retrieval_limit=10, generation_limit=5, min_score=0.628, with_answers=True, max_answer_tokens=384, llm_timeout_seconds=180.0, retrieval_warmup_queries=1.

## Поиск

| Вопросы | Recall@5 | Recall@10 | MRR@10 | Все статьи в топ-5 | Символов в топ-5 |
|---|---|---|---|---|---|
| все | 87.8% | 93.4% | 0.826 | 53 из 63 (84%) | 4979 |
| colloquial | 100.0% | 100.0% | 0.583 | 3 из 3 (100%) | 4976 |
| multi | 77.1% | 92.7% | 0.841 | 10 из 16 (62%) | 4979 |
| simple | 90.9% | 93.2% | 0.837 | 40 из 44 (91%) | 4979 |

## Ответы

- Верно: 10 из 63 (16%); частично: 1; неверно: 34; ошибок судьи: 0; средний балл: 16.7%
- Ложные отказы: 18 из 63 (29%)
- Отказы на вопросах без ответа: 11 из 12 (92%)
- Ссылки валидны: 46 из 46 (100%); ответов без ссылок: 0

## Время, мс

| Этап | p50 | p95 |
|---|---|---|
| total | 7014 | 14190 |
| retrieval | 467 | 1305 |
| generation | 6579 | 12991 |

Токены: 65292 на входе, 558 на выходе; стоимость на 100 вопросов: 0.0000. Ошибок системы: 5.
