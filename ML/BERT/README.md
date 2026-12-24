# Классификация англоязычных текстов с помощью BERT

Модель `bert-base-uncased` дообучена на [Combined Data.csv](https://www.kaggle.com/datasets/sharmisthac/combined-data-csv). Для каждого текста она выбирает одну из семи меток датасета.

| Метка | Категория текста |
|---|---|
| `Anxiety` | Тревога |
| `Bipolar` | Биполярное расстройство |
| `Depression` | Депрессия |
| `Normal` | Нейтральная категория датасета |
| `Personality disorder` | Расстройство личности |
| `Stress` | Стресс |
| `Suicidal` | Суицидальная тематика |

Метки описывают разметку текстов. По результату классификации нельзя установить диагноз или определить срочность помощи. Качество на русскоязычных сообщениях не оценивалось в приведённом эксперименте.

## Результаты

Метрики на тестовой выборке из `training_config.json` сохранённой модели. Лучшая эпоха — третья, `seed` равен 42.

| Accuracy | Macro F1 | Weighted F1 | Loss |
|---:|---:|---:|---:|
| 0.8337 | 0.8111 | 0.8341 | 0.5994 |

Macro F1 учитывает все классы с одинаковым весом. В Weighted F1 вклад класса зависит от числа его примеров.

## Запуск обученной модели

Из корня репозитория выполните команды в PowerShell.

```powershell
git lfs pull
py -3.13 scripts/prepare.py .\bert_mental_health_model.zip
docker compose up --build -d
```

В `artifacts/bert_mental_health_model/` появятся веса `model.safetensors`, параметры `config.json` и `training_config.json`, карта меток `label_map.json` и файлы токенизатора `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`. Для запуска достаточно этого экспорта. Промежуточный каталог `best_bert_checkpoint` не требуется.

При запуске API загружает модель с диска и переводит её в режим `eval()`. Токенизатор обрезает вход до 256 токенов, включая специальные токены. Порядок классов задаёт `id2label` в `config.json`. API применяет softmax к выходу модели и сортирует оценки по убыванию.

[Запуск API и пример запроса](../../README.md#запуск-fastapi-с-обученным-bert)