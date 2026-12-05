# Прогон baseline-vector-retrieval

Набор: `tk_rf_v1.yaml` v1, коммит `5aea1225c407cddc35342eedd54908f36ed41417`, LLM: `—`, судья: `—`.
Система: corpus_tk_rf_sha256=ecc7ddedb8e46469807863a9d74d062b398b3ca317ce6137c3176c4a82f12503, corpus_tk_rf_chunks=1052, search=vector, embedding_model=BAAI/bge-m3@84790c1a606f60d06c6932e4ecdd174b466d84ac, embedding_device=cpu, strategy=fixed-1000-200, retrieval_limit=10, generation_limit=5, min_score=0.5, with_answers=False, max_answer_tokens=384, llm_timeout_seconds=180.0, retrieval_warmup_queries=1.

## Поиск

| Вопросы | Recall@5 | Recall@10 | MRR@10 | Все статьи в топ-5 | Символов в топ-5 |
|---|---|---|---|---|---|
| все | 88.7% | 93.9% | 0.839 | 58 из 68 (85%) | 4979 |
| colloquial | 100.0% | 100.0% | 0.688 | 4 из 4 (100%) | 4975 |
| multi | 77.1% | 92.7% | 0.841 | 10 из 16 (62%) | 4979 |
| simple | 91.7% | 93.8% | 0.851 | 44 из 48 (92%) | 4980 |

## Время, мс

| Этап | p50 | p95 |
|---|---|---|
| retrieval | 370 | 549 |

Токены: 0 на входе, 0 на выходе; стоимость на 100 вопросов: 0.0000. Ошибок системы: 0.
