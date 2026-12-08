# Демонстрационные комплекты

binary содержит CSV и бинарную модель, multiclass — Parquet и модель трёх классов. В каждом комплекте 1000 синтетических наблюдений с 10 числовыми признаками. Генератор обучает линейную модель методом наименьших квадратов и классификатор ближайшего центроида на отдельных 500 синтетических наблюдениях. Обученное центрирование встроено в ONNX. Правильные классы задаются порогами суммы двух признаков. Источник и параметры генерации находятся в generate.py и паспортах.

Выберите пять файлов из одной папки в форме «Новое исследование». Генерацию можно повторить командой из корня:

```sh
docker run --rm --network none -v "$PWD/examples:/examples" blindspot-controller:0.1.0 python /examples/generate.py
```

В обоих исходных комплектах `paid=false` и `language=null`. Для поиска с моделями Yandex AI Studio создайте вариант C1 командой ниже. Подставьте каталог, точное значение `modelVersion` для этого URI, действующие тарифы за 1000 входных и выходных токенов и предел расходов на исследование в рублях.

```sh
python3 scripts/configure_model.py \
  --model-uri "gpt://${YC_FOLDER_ID}/yandexgpt-5.1" --model-version "$MODEL_VERSION" \
  --input-rub-per-1k "$INPUT_RATE" --output-rub-per-1k "$OUTPUT_RATE" \
  --money-limit "$STUDY_BUDGET" --max-calls 20 --max-tokens 768 \
  --policy-template examples/binary/policy.json --policy-output tmp/binary-policy.json
```

Команда сохраняет настройки оператора в `models/yandex.json` и формирует `tmp/binary-policy.json` для загрузки с остальными четырьмя файлами комплекта binary. Для multiclass выберите его шаблон C1. На ВМ задайте путь к файлу оператора через `BLINDSPOT_MODEL_CONFIG`. Действующие URI и размеры контекста публикуются в [каталоге моделей](https://aistudio.yandex.ru/ru/docs/ai-studio/concepts/generation/models), цены на синхронную генерацию — в [тарифах AI Studio](https://aistudio.yandex.ru/ru/docs/ai-studio/pricing).

Для первоначальной настройки владелец ВМ может получить `modelVersion` методом Tokenizer.TokenizeCompletion на нейтральной тестовой фразе с тем же URI. При смене версии создайте новый регламент исследования. [Метод токенизации](https://aistudio.yandex.ru/ru/docs/ai-studio/text-generation/api-ref/Tokenizer/tokenizeCompletion)
