# Сквозные проверки

[Сценарий в браузере](../../docs/evidence/24-review-ui/README.md) проводит исследование на учебном комплекте от загрузки до HTML-заключения. Приведённые команды используют имитатор решений языковой модели.

После установки Python, Node.js, Playwright и Chrome запустите из корня проекта

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts"
.venv/bin/python -B docs/evidence/24-review-ui/demo.py --check
```

Для сравнения двух версий планировщика на синтетических данных достаточно зависимостей Python.

```sh
.venv/bin/python -B tests/e2e/compare_guided_search.py --families joint --seeds 62510
```

Для проверки доступности уже запущенного [контроллера](../../docs/development.md) выполните `python3 tests/e2e/check_http.py http://127.0.0.1:8765`. Остальные команды для Docker и их порядок приведены в [сценарии GitHub Actions](../../.github/workflows/check.yml).
