"""Создать регламент диспетчера и C1 по параметрам оператора Yandex AI Studio."""
import argparse
import json
from pathlib import Path

from model_api import CONTEXT_TOKENS, check_language


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-uri', required=True)
    parser.add_argument('--model-version', required=True, help='Точное поле modelVersion, полученное от сервиса')
    parser.add_argument('--input-rub-per-1k', required=True, type=float)
    parser.add_argument('--output-rub-per-1k', required=True, type=float)
    parser.add_argument('--money-limit', required=True, type=float, help='Денежный предел одного исследования, ₽')
    parser.add_argument('--max-calls', type=int, default=40)
    parser.add_argument('--max-tokens', type=int, default=768)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--call-seconds', type=int, default=120)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--output', type=Path, default=Path('models/yandex.json'))
    parser.add_argument('--policy-template', type=Path, help='Полный регламент C1 без облачных параметров')
    parser.add_argument('--policy-output', type=Path, help='Путь к готовому C1 для загрузки')
    args = parser.parse_args()
    if bool(args.policy_template) != bool(args.policy_output):
        parser.error('Укажите --policy-template и --policy-output вместе.')
    if args.policy_output and args.policy_output.resolve() == args.output.resolve():
        parser.error('Конфигурации ВМ и C1 должны иметь разные пути.')
    if not 0 < args.money_limit <= 1_000_000_000:
        parser.error('Укажите положительный конечный предел в рублях до 1 млрд.')
    language = {'transport': 'yandex_ai_studio', 'prompt_version': '3', 'context_tokens': CONTEXT_TOKENS,
                **{key: getattr(args, key) for key in ('model_uri', 'model_version', 'max_calls', 'max_tokens',
                   'retries', 'call_seconds', 'temperature', 'input_rub_per_1k', 'output_rub_per_1k')}}
    try:
        check_language(language)
        settings = {'paid': True, 'money_limit': args.money_limit, 'language': language}
        if args.policy_template:
            template = json.loads(args.policy_template.read_text(encoding='utf-8'))
            write_json(args.policy_output, {**template, **settings})
        write_json(args.output, settings)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
