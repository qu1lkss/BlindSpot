"""Сравнение очередей на трёх моделях, без сети и повторного раскрытия F2."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests/unit')]
from test_automatic_search import AutomaticSearchTest
from blindspot import search_queue
from blindspot.segment_search import STRATEGY, single_choices

PREVIOUS = 'ace8a4bc52b350497910b45fd6bbfa0552ec13c618fb69d425b3086be9ae80fe'


def previous_planner(path):
    if sha256(path.read_bytes()).hexdigest() != PREVIOUS:
        raise ValueError('Для контроля нужна версия очереди до добавления пересечений.')
    spec = importlib.util.spec_from_file_location('blindspot.previous_queue', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    return previous.next_round


def balanced_responder(test, minimum):
    """В старом режиме выбираем наиболее сбалансированную группу, в v3 — первый доступный вариант."""
    descriptors = json.loads((test.folder / 'passport.json').read_text())['columns']
    columns = {c['name']: c for c in descriptors if c['role'] == 'feature'}
    with pq.ParquetFile(test.folder / 'f1.parquet') as source:
        data = source.read(columns=list(columns))
    original = test.generate

    def respond(request, deadline):
        reply = original(request, deadline)
        if request['role'] != 'researcher':
            return reply
        task = request['prompt']['task']
        if task.get('links') or task.get('strategy') in ('segments-v3', 'segments-v4', 'segments-v5', STRATEGY):
            return reply
        feature = request['prompt']['context']['feature']
        rule = single_choices(data[feature], columns[feature], minimum)[0]['rule']
        if 'choices' in task:
            test.assertEqual(rule, task['choices'][0]['rule'])
        else:
            reply['content'] = json.dumps({**json.loads(reply['content']), 'rule': rule})
        return reply

    return respond


def check(project, planner, version):
    source = ROOT / 'data/portfolio' / project / 'blindspot'
    test = AutomaticSearchTest()
    with tempfile.TemporaryDirectory() as temp:
        replica = Path(temp) / 'inputs'
        shutil.copytree(source, replica)
        policy = json.loads((replica / 'policy.json').read_text())
        policy.update(search_experiments=26, max_experiments=31, max_candidates=5, confirmation_experiments=5)
        (replica / 'policy.json').write_text(json.dumps(policy))
        test.fixture = replica
        try:
            test.prepare(calls=50, money=150, experiments=26)
            with patch.object(search_queue, 'next_round', planner), \
                    patch.object(test, 'generate', balanced_responder(test, policy['min_group'])):
                detail = test.cycle()
            test.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
            test.assertLessEqual(len(test.calls), 50)
            records = detail['search']
            pairs = []
            singles = []
            published = {}
            for item in records:
                test.assertEqual(item['status'], 'completed')
                rule = item['parameters']['rule']
                stats = item['result']
                test.assertGreaterEqual(min(stats['selected'], stats['reference']), policy['min_group'])
                if rule['op'] == 'and':
                    pairs.append(rule)
                    parents = [published[s] for s in item['proposal']['sources'] if s.startswith('experiment:')]
                    test.assertCountEqual(rule['args'], [r['parameters']['rule'] for r in parents])
                    test.assertLess(stats['selected'], min(r['result']['selected'] for r in parents))
                else:
                    singles.append(rule['feature'])
                published['experiment:' + item['experiment_id']] = item
            test.assertEqual(bool(pairs), version != 'previous')
            test.assertLessEqual(len(pairs), 6)
            test.assertEqual(len(singles), len(set(singles)))
            return dict(project=project, version=version, calls=len(test.calls),
                        roles=dict(Counter(r for r, _ in test.calls)), features=singles,
                        pairs=len(pairs), measured=len(records))
        finally:
            test.doCleanups()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-queue', type=Path, help='Путь к сохранённой исходной search_queue.py')
    args = parser.parse_args()
    versions = [(STRATEGY, search_queue.next_round)]
    if args.previous_queue:
        versions.insert(0, ('previous', previous_planner(args.previous_queue)))
    for name in ('credit-default', 'shopper-intent', 'letter-recognition'):
        for label, planner in versions:
            print(json.dumps(check(name, planner, label), ensure_ascii=False), flush=True)
