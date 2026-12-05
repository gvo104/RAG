# Базовый и агентский RAG по PostgreSQL 17

CLI отвечает на вопросы на русском по 13 страницам официальной документации. URL и даты загрузки находятся в [реестре источников](data/sources.json). Разбиения, выбор индекса и результаты парного прогона разобраны в [отчёте лабораторной](reports/lab02-report.md).

## Установка и подготовка корпуса

```bash
conda create -n rag-lab02 python=3.11 pip
conda activate rag-lab02
python -m pip install -r requirements.txt
python -m rag fetch
python -m rag index --strategy fixed
```

Для первого построения индексов нужен доступ к Hugging Face для загрузки зафиксированной ревизии энкодера. Для файлового поиска агента нужен `ripgrep` (`rg`). Исходный HTML находится в `data/raw/`, Markdown — в `docs/`. Команда `index` сохраняет три векторных индекса, BM25 для выбранного разбиения и результаты сравнения в `data/indexes/`. Файл `current.json` указывает на активную сборку. После изменения корпуса перестрой индекс.

## Один вопрос и контрольный прогон

Заполни `OPENAI_BASE_URL` и `OPENAI_API_KEY` в локальном `.env`. В новой копии репозитория создай его из `.env.example`. Переменные окружения имеют приоритет. По умолчанию используется учебная модель `qwen3.8-27b` из лабораторной № 1.

```bash
python -m rag ask --mode baseline "Как PostgreSQL объединяет два индекса?"
python -m rag ask --mode agent "Как PostgreSQL объединяет два индекса?"
python -m rag compare --output-dir reports/runs/repro01
```

Без `--mode` работает baseline. Команда `evaluate` запускает один выбранный режим. Команда `compare` прогоняет оба режима на [12 контрольных вопросах](data/questions.json) с одной конфигурацией. Она сохраняет параметры запуска, журналы, `metrics.json`, парную таблицу `comparison.csv` и таблицу для ручной проверки `review.csv`. Для каждого нового прогона укажи новый каталог или используй `compare` без `--output-dir` для автоматического имени.

Заполни ручную оценку в `review.csv`. Используй `full`, `partial` и `incorrect` для ответимых вопросов, `correct_refusal` или `incorrect` при нехватке сведений. В `confirmed_fact_ids` перечисли подтверждённые ID, в полях `has_factual_claims` и `all_claims_supported` укажи `yes` или `no`. Второе поле проверяй только при наличии предметных утверждений. Пересчёт работает по сохранённым данным.

```bash
python -m rag compare --summarize reports/runs/repro01
```

Для показа файлового поиска и навигации запусти [отдельные демонстрационные вопросы](data/demo_questions.json). Журнал демонстраций сохраняется отдельно от контрольной таблицы.

```bash
python -m rag evaluate --mode agent --questions data/demo_questions.json --output reports/runs/repro01/demos.jsonl
```

Каталог `reports/runs/` исключён из Git. Для сдачи приложи каталог выбранного прогона с журналами, разметкой и метриками.

## Где редактировать

| Файл | Назначение |
|---|---|
| [config.py](rag/config.py) | Модели, пути, параметры разбиения, k и бюджет контекста |
| [corpus.py](rag/corpus.py) | Загрузка страниц и HTML → Markdown |
| [index.py](rag/index.py) | Разбиение, векторный и полнотекстовый поиск, связь со строками |
| [pipeline.py](rag/pipeline.py) | Промпт, сборка контекста, вызов LLM и валидация |
| [evaluate.py](rag/evaluate.py) | Контрольный прогон и журнал |
| [agent.py](rag/agent.py) и [tools.py](rag/tools.py) | Цикл выбора действия и доступ к файлам корпуса |
| [experiment.py](rag/experiment.py) и [experiment_metrics.py](rag/experiment_metrics.py) | Парный прогон и подсчёт метрик |

Проверки с подставной моделью выполняются локально.

```bash
python -m unittest discover -s tests -v
```
