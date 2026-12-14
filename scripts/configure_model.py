"""Создать регламент диспетчера и C1 по параметрам оператора Yandex AI Studio."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blindspot.cloud_contract import CONTEXT_TOKENS, check_language


def write_json(path, value, *, profile=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data.encode('utf-8'))
        # Профили в каталоге монтируются в контроллер только для чтения.
        if profile and path.parent.name.endswith('.d'):
            staging.chmod(0o644)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-uri', required=True)
    parser.add_argument('--api', choices=['chat', 'text_generation'], default='text_generation')
    parser.add_argument('--model-version', help='Поле modelVersion для TextGeneration')
    parser.add_argument('--context-tokens', type=int, help='Полное контекстное окно из карточки модели')
    parser.add_argument('--response-format', choices=['json_schema', 'json_object', 'prompt'], default='json_schema')
    parser.add_argument('--input-rub-per-1k', required=True, type=float)
    parser.add_argument('--output-rub-per-1k', required=True, type=float)
    parser.add_argument('--money-limit', required=True, type=float, help='Денежный предел одного исследования, ₽')
    parser.add_argument('--max-calls', type=int, default=40)
    parser.add_argument('--max-tokens', type=int, default=768)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--call-seconds', type=int, default=120)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--output', type=Path, help='Путь к профилю. Для chat по умолчанию в models/yandex.d/')
    parser.add_argument('--policy-template', type=Path, help='Полный регламент C1 без облачных параметров')
    parser.add_argument('--policy-output', type=Path, help='Путь к готовому C1 для загрузки')
    args = parser.parse_args()
    if bool(args.policy_template) != bool(args.policy_output):
        parser.error('Укажите --policy-template и --policy-output вместе.')
    if not 0 < args.money_limit <= 1_000_000_000:
        parser.error('Укажите положительный конечный предел в рублях до 1 млрд.')
    if args.api == 'chat':
        if args.context_tokens is None:
            parser.error('Укажите --context-tokens из карточки модели в AI Studio.')
        if args.model_version is None:
            args.model_version = args.model_uri.rsplit('/', 1)[-1]
    elif args.model_version is None:
        parser.error('Для TextGeneration укажите --model-version.')
    language = {'transport': 'yandex_ai_studio', 'prompt_version': '3',
                'context_tokens': CONTEXT_TOKENS if args.context_tokens is None else args.context_tokens,
                **{key: getattr(args, key) for key in ('model_uri', 'model_version', 'max_calls', 'max_tokens',
                   'retries', 'call_seconds', 'temperature', 'input_rub_per_1k', 'output_rub_per_1k')}}
    if args.api == 'chat':
        language['api'] = 'chat'
    if args.response_format != 'json_schema':
        language['response_format'] = args.response_format
    try:
        check_language(language)
        if args.output is None:
            args.output = Path('models/yandex.json')
            if args.api == 'chat':
                slug = args.model_uri.split('/')[3]
                suffix = hashlib.sha256(args.model_uri.encode()).hexdigest()[:12]
                args.output = args.output.with_suffix('.d') / f'{slug}-{suffix}.json'
        if args.policy_output and args.policy_output.resolve() == args.output.resolve():
            parser.error('Конфигурации ВМ и C1 должны иметь разные пути.')
        settings = {'paid': True, 'money_limit': args.money_limit, 'language': language}
        if args.policy_template:
            template = json.loads(args.policy_template.read_text(encoding='utf-8'))
            write_json(args.policy_output, {**template, **settings})
        write_json(args.output, settings, profile=True)
        print(f'Профиль сохранён в {args.output}')
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
