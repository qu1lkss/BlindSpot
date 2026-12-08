"""Настоящие ответы обеих ролей в контейнере без сети."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from study_client import Client
from check_context import saved_baseline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url', default='http://127.0.0.1:18767')
parser.add_argument('--project', default='blindspot-qa67')
parser.add_argument('--user', help='Учётная запись исследования для HTTPS')
parser.add_argument('--password-file', type=Path, help='Локальный файл пароля этой учётной записи')
parser.add_argument('--output', type=Path, default=Path('tmp/language-evidence.json'))
parser.add_argument('--allow-paid', action='store_true', help='Разрешить обращения к AI Studio за счёт указанного бюджета')
args = parser.parse_args()
if not args.allow_paid:
    parser.error('Облачная приёмка требует явного --allow-paid.')
folder = Path('examples/binary')
policy = json.loads((folder / 'policy.json').read_text())
config = json.loads(Path(os.environ.get('BLINDSPOT_MODEL_CONFIG', 'models/yandex.json')).read_text())
language = config['language']
policy.update(paid=True, money_limit=config['money_limit'],
              language={**language, 'max_calls': min(8, language['max_calls'])})
client = Client(args.url, username=args.user, password_file=args.password_file)
status, study = client.upload(folder, {'policy': json.dumps(policy).encode()})
assert status == 201, study
status, study = client.command(study, 'validate')
assert status == 200 and study['valid'], study
status, study = client.command(study, 'prepare')
assert status == 200, study
saved_baseline(client, study, args.project)
def launch(*arguments):
    return json.loads(subprocess.check_output([sys.executable, *arguments], text=True))
isolation = launch('scripts/search_worker.py', study['id'], '--project', args.project)
assert isolation['network_interfaces'] == ['lo'] and not isolation['f2_visible'], isolation
result = launch('scripts/search_agents.py', study['id'], '--project', args.project, '--method', 'segment')
assert result['status'] == 'completed', result
assert result['proposal']['feature'] in json.loads((folder / 'passport.json').read_text())['features']
assert result['experiment_id'] and result['result']['rows'] == 600, result
assert result['proposal']['sources'] and result['critique']['decision'] in ('accept','refine','reject')
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({'study': study['id'], 'isolation': isolation, 'result': result}, ensure_ascii=False, indent=2))
print(json.dumps({'study': study['id'], 'calls': result['calls_used'], 'decision': result['critique']['decision']}))
