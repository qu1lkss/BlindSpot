# Модульные тесты

Проверяются валидация входных файлов, разбиение данных, решения агентов, лимиты поиска, отбор срезов, расчёт метрик и статистические критерии. Для запуска из корня проекта подготовьте [виртуальную среду](../../docs/evidence/24-review-ui/README.md). Достаточно Python с пакетами из `requirements.lock`.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" BLINDSPOT_ACCESS_MODE=local
.venv/bin/python -B -m unittest discover -s tests/unit
```

[Отчёт по модулям](../../docs/evidence/24-review-ui/tests.txt) · [Интеграционные тесты](../integration/README.md)
