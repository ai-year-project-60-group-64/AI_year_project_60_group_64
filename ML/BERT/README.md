# BERT text classifier

1. Откройте `mental_health_bert_classifier.ipynb` в Kaggle (GPU + Internet).
2. Добавьте [Combined Data.csv](https://www.kaggle.com/datasets/sharmisthac/combined-data-csv).
3. Выполните Run All. Для пробного запуска есть `FAST_DEV_RUN`, для итоговой модели выключите его.
4. Скачайте папку `bert_mental_health_model` из outputs. Она содержит `model.safetensors`, `config.json`, файлы токенизатора, `label_map.json` и `training_config.json`.
5. Поместите папку в корень репозитория по пути `artifacts/bert_mental_health_model/`.

Веса и CSV не коммитятся. Все 7 классов сохранены, порядок меток берётся из `config.json`. Это классификация англоязычных текстов, а не диагностика или оценка срочности медицинской помощи.
