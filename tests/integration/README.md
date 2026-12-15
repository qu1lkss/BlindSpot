# Интеграционные тесты

Проверяются хранение версий и результатов, очередь заданий, публикация экспериментов, ограничения бюджета и доступ к HTTP API. Тестам нужны временная папка и возможность открыть локальный порт на `127.0.0.1`.

Выполните команды из корня проекта после установки [зависимостей Python](../../docs/evidence/24-review-ui/README.md).

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts" BLINDSPOT_ACCESS_MODE=local
.venv/bin/python -B -m unittest discover -s tests/integration
```

[Отчёт о тестах](../../docs/evidence/24-review-ui/tests.txt) · [Сквозные проверки](../e2e/README.md)
