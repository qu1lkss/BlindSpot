"""Проверить уточнение по ранее сохранённому опыту с реальной моделью."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from study_client import Client


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url', default='http://127.0.0.1:18767')
parser.add_argument('--project', default='blindspot-qa67')
parser.add_argument('--first', type=Path, default=Path('tmp/language-evidence.json'))
parser.add_argument('--output', type=Path, default=Path('tmp/adaptive-evidence.json'))
args = parser.parse_args()
evidence = json.loads(args.first.read_text())
study, first = evidence['study'], evidence['result']
assert first['status'] == 'completed'
assert evidence['isolation']['network_interfaces'] == ['lo']
assert not evidence['isolation']['f2_visible']

second, = json.loads(subprocess.check_output([
    sys.executable, 'scripts/adaptive_search.py', study, '--project', args.project,
    '--parent', first['decision_id'],
], text=True))
args.output.write_text(json.dumps({'study': study, 'first': first, 'second': second},
                                  ensure_ascii=False, indent=2))

reference = 'experiment:' + first['experiment_id']
assert second.get('proposal', {}).get('parent') == first['decision_id'], second.get('reason')
assert second['proposal']['feature'] == first['proposal']['feature']
status, journal = Client(args.url).request(f'/studies/{study}/exports/o2')
assert status == 200
review = next(call for call in journal['model_calls'] if call['id'] == second['proposal']['critic_message'])
assert review['role'] == 'result_critic' and review['response']['decision'] == 'refine'
assert review['prompt']['task']['parent'] == first['decision_id']
assert reference in second['proposal']['sources']
assert any(f['id'] == reference and f['selection'] == 'refinement_parent'
           for f in second['context']['fragments'])
assert second['proposal']['rule'] != first['proposal']['rule']
assert second['status'] == 'completed', second.get('reason')
print(json.dumps({'study': study, 'first': first['experiment_id'], 'second': second['experiment_id']}))
