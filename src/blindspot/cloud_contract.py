"""Параметры синхронного REST TextGeneration.Completion для ВМ и контроллера."""

# У этих версионных URI документировано контекстное окно 32 768 токенов.
# Это верхняя граница для резерва, включая форматирование на стороне сервиса.
MODEL_URI_PATTERN = r"^gpt://[a-z0-9][a-z0-9-]{0,62}/(yandexgpt-5\.1|yandexgpt-5-pro)$"
MODEL_VERSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}$"
UNKNOWN_VERSIONS = {"unknown", "latest", "rc", "unspecified", "none", "null", "deprecated"}
CONTEXT_TOKENS = 32768
