# Базовый и агентский RAG по PostgreSQL 17

Ассистент отвечает на русскоязычные вопросы по 13 страницам официальной документации PostgreSQL 17. Базовый режим один раз ищет по исходному вопросу. Агент может уточнять запрос и переключаться между векторным поиском, BM25, grep и чтением файлов. Ответы содержат URL источников и диапазоны строк в локальных Markdown-файлах.

В итоговом прогоне на 12 вопросах базовый режим дал 7 из 9 полных ответов, агентский — 9 из 9. Оба режима корректно сообщили о нехватке сведений в трёх остальных случаях. Медианное время составило 6,07 с и 9,80 с соответственно. В отчёте приведены метрики, разбор ошибок и фрагменты журналов. [Задание](lab02_rag.md) · [Итоговый отчёт](reports/lab02-report.md) · [Контрольные вопросы](data/questions.json)

## Установка и подготовка

Из корня репозитория создай окружение Conda и установи зависимости. Для файлового поиска агента установи `ripgrep` (`rg`).

```bash
conda create -n rag-lab02 python=3.11 pip
conda activate rag-lab02
python -m pip install -r requirements.txt
```

Если локального `.env` ещё нет, скопируй шаблон и заполни `OPENAI_BASE_URL` и `OPENAI_API_KEY`. Установленные переменные окружения имеют приоритет. Модель `qwen3.8-27b` и уровень reasoning `low` заданы в конфиге. [Шаблон .env](.env.example) · [Настройки](rag/config.py)

```bash
test -f .env || cp .env.example .env
```

Markdown-корпус и исходный HTML уже входят в репозиторий. Для первого запуска достаточно построить индексы. При первой сборке нужен доступ к Hugging Face для загрузки зафиксированной ревизии энкодера.

```bash
python -m rag index --strategy fixed
```

Команда сравнивает разбиения `fixed`, `structured` и `paragraph`, сохраняет три векторных индекса, BM25 для активного разбиения и результаты поиска в `retrieval.json`. Сборка находится в `data/indexes/`, её выбирает файл `current.json`. Чтобы обновить локальные копии с сайта PostgreSQL, выполни `python -m rag fetch` и перестрой индексы. [Реестр страниц и дат загрузки](data/sources.json)

## Запуск ассистента

```bash
python main.py
python main.py --example q08 --mode both
python main.py --mode agent "Как PostgreSQL объединяет два индекса?"
python main.py --example q12 --mode both
```

Без аргументов `main.py` показывает список контрольных вопросов. Можно ввести номер, например `8` или `q08`, либо задать свой вопрос. Пустая строка завершает сессию. По умолчанию работает `baseline`. Режим `both` показывает ответы обоих режимов на один вопрос. На `q12` можно проверить, как система объясняет нехватку сведений. В агентском режиме выводятся также шаги поиска и причина остановки. [Точка входа](main.py)

Для одиночного запуска без меню доступна команда `python -m rag ask --mode agent "Вопрос"`. Список служебных команд выводит `python -m rag --help`.

## Повторение эксперимента

```bash
python -m rag compare --output-dir reports/runs/repro01
```

Команда прогоняет оба режима на одном наборе вопросов с одинаковой моделью и бюджетом контекста. Для сравнения требуется активный индекс `fixed`. Для каждого нового прогона укажи новый каталог или опусти `--output-dir` для автоматического имени.

| Файлы прогона | Что в них |
|---|---|
| `manifest.json`, `questions.json`, `chunks.json` | Конфигурация, снимок контрольного набора и метаданные фрагментов |
| `baseline.jsonl`, `agent.jsonl`, `warmup.jsonl` | Ответы, источники, вызовы, время и отдельный журнал прогрева |
| `review.csv` | Ручная оценка полноты ответа, эталонных фактов и ссылок |
| `metrics.json`, `comparison.csv` | Сводные метрики и построчное сравнение режимов |

Заполни `review.csv`. Для ответимых вопросов используй `full`, `partial` или `incorrect`. При нехватке сведений используй `correct_refusal` или `incorrect`. Укажи ID подтверждённых фактов в `confirmed_fact_ids`. Заполни `has_factual_claims` значением `yes` или `no` и проверь `all_claims_supported`, если в ответе есть предметные утверждения. Пересчёт сводки читает сохранённые результаты.

```bash
python -m rag compare --summarize reports/runs/repro01
```

Для отдельной демонстрации grep и маршрута `list_dir` → `read_file` запусти агентский режим на демонстрационном наборе. [Демонстрационные вопросы](data/demo_questions.json)

```bash
python -m rag evaluate --mode agent --questions data/demo_questions.json --output reports/runs/repro01/demos.jsonl
```

Результаты итогового прогона сохранены в `reports/runs/run02/`. Каталог `reports/runs/` исключён из Git. Журналы обоих прогонов и итоговый отчёт входят в архив для сдачи `lab02-submission.zip`.

## Где редактировать

| Файл | Назначение |
|---|---|
| [rag/config.py](rag/config.py) | Модели, reasoning, параметры разбиения, поиска и контекста |
| [rag/corpus.py](rag/corpus.py) · [rag/index.py](rag/index.py) | Сборка корпуса, разбиение, индексы и метаданные |
| [rag/pipeline.py](rag/pipeline.py) · [rag/inference.py](rag/inference.py) | Базовая цепочка, проверка источников и вывод ответа |
| [rag/agent.py](rag/agent.py) · [rag/tools.py](rag/tools.py) | Цикл агента и инструменты поиска |
| [rag/evaluate.py](rag/evaluate.py) · [rag/experiment.py](rag/experiment.py) · [rag/experiment_metrics.py](rag/experiment_metrics.py) | Журналы, сравнение режимов и подсчёт метрик |

Локальные тесты используют подставную модель.

```bash
python -m unittest discover -s tests -v
```
