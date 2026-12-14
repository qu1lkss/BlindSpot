"""Сравнение по O3 после однократного подтверждения. Без сетевых вызовов."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PIN = '90d331521ae21d3e872ad59621503a6210b84f8504ad3d36f74737a2ce6ca066'
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from blindspot.adapters.base import open_model, predict
from blindspot.candidates import ranked
from blindspot.confirmation import decision
from blindspot.datasets import split_rows
from blindspot.f2_statistics import METHOD
from blindspot.input_table import read_table
from blindspot.knowledge import _json
from blindspot.segment_search import _mask


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected(groups, errors):
    left, total = 100, Fraction()
    seen = np.zeros_like(errors)
    for mask in groups:
        new = mask & ~seen
        n = int(new.sum())
        if n:
            take = min(n, left)
            total += Fraction(take * int(errors[new].sum()), n)
            seen |= new
            left -= take
        if not left:
            break
    return total


def measure(group, errors):
    n, k = int(group.sum()), int((~group).sum())
    a = 1 - int(errors[group].sum()) / n if n else None
    b = 1 - int(errors[~group].sum()) / k if k else None
    return dict(selected=n, reference=k, effect=b-a if n and k else None, reference_accuracy=b,
                measurements=[dict(metric='accuracy', value=a)])


def same_measurements(saved, actual):
    def same(x, y):
        return x == y or (None not in (x, y) and abs(x - y) < 1e-12)
    require(all(same(saved[k], actual[k]) for k in ('selected', 'reference', 'effect', 'reference_accuracy')),
            'Расхождение с результатом сайта')


def score(data, errors, rules, plan, official=None):
    groups = [_mask(data, rule).to_numpy(zero_copy_only=False) for rule in rules]
    union = np.zeros_like(errors)
    statuses = Counter()
    for index, group in enumerate(groups):
        metrics = measure(group, errors)
        status = decision(dict(plan, m=len(groups)), 'segment', metrics, 'independent')['status']
        if official is not None:
            result = official[index]
            require(status == result['status'], 'Расхождение статуса F2')
            same_measurements(result['measurements'], metrics)
        statuses[status] += 1
        if status == 'подтверждено':
            union |= group
    return dict(checks=len(groups), statuses=dict(statuses), confirmed_rows=int(union.sum()),
                confirmed_errors=int(errors[union].sum()), first_group_rows=int(groups[0].sum()) if groups else 0,
                expected_errors_100=round(float(expected(groups, errors)), 6)), union


def agent_log(calls):
    menus = changes = 0
    critics = Counter()
    for c in calls:
        response = c.get('response') or {}
        if c['role'] == 'researcher':
            options = c['prompt']['task']['choices']
            menus += len(options) > 1
            if response.get('rule') is not None:
                require(response['rule'] in [x['rule'] for x in options], 'Выбор вне списка')
                changes += response['rule'] != options[0]['rule']
        elif response.get('decision'):
            critics[c['role'] + '.' + response['decision']] += 1
    return dict(calls=len(calls), menus_with_choices=menus, other_choices=changes, reviews=dict(critics),
                rub=sum(c['accounted_microrub'] for c in calls if c['billing']=='usage') / 1_000_000,
                unknown_cost_calls=sum(c['billing']=='upper_bound' for c in calls))


def load_run(path, control, f1):
    with ZipFile(path) as z:
        manifest = json.loads(z.read('manifest.json'))
        files = manifest['files']
        require(len(z.namelist()) == len(files) + 1 and
                set(z.namelist()) == set(files) | {'manifest.json'}, 'Состав O3 изменился')
        require(files['prepared/search/model.onnx'] == control['hashes']['model.onnx'], 'Другая модель')
        for name, digest in files.items():
            require(sha256(z.read(name)).hexdigest() == digest, 'Изменился файл ' + name)
        table = pq.ParquetFile(io.BytesIO(z.read('prepared/search/f1.parquet'))).read()
        require(table.equals(f1), 'Другое разбиение или данные')
        book = json.loads(z.read('o2.json'))
    conf = book.get('confirmation') or {}
    require(manifest['study'] == book['study'] and not book.get('repeat_of')
            and conf.get('opened') and conf.get('results'), 'Нужен O3 нового исследования после F2')
    plan, results = conf['plan'], conf['results']
    require(sha256(_json(plan).encode()).hexdigest() == conf['sha256'], 'План изменился')
    require(not plan.get('mode') and plan['method'] == METHOD and plan['metric'] == 'accuracy'
            and (plan['threshold'], plan['min_group'], plan['alpha']) == (.05, 50, .05),
            'Критерий F2 изменился')
    # F2 issues its own experiment ID and deadline for each frozen F1 candidate.
    def condition(spec):
        return {k: v for k, v in spec.items() if k not in ('experiment_id', 'deadline')}

    require(len(results) == plan['m'] == len(plan['candidates']) and all(
        r.get('measurements') and r['candidate_id'] == c['id'] and condition(r['spec']) == condition(c['spec'])
        for r,c in zip(results,plan['candidates'])), 'Неполная проверка F2')
    calls = book['model_calls']
    profile = control['profile']
    require(0 < len(calls) <= profile['calls'] and all(
        c['model_uri'].endswith('/qwen3.6-35b-a3b') and c['max_output_tokens'] == profile['max_tokens']
        and (c['role'] != 'researcher' or c['prompt']['task']['strategy'] == control['strategy'])
        for c in calls) and book['model_budget']['accounted_microrub'] <= profile['money_limit']*1_000_000,
        'Другая версия поиска, модель или бюджет')
    return book


def run(root, package, pin):
    folder = root/'blindspot'
    raw = (root/'control.json').read_bytes()
    require(sha256(raw).hexdigest() == pin, 'Изменился контроль')
    control = json.loads(raw)
    require(sha256((root/'protocol.snapshot').read_bytes()).hexdigest() == control['protocol_sha256']
            and all(sha256((folder/name).read_bytes()).hexdigest() == value
                    for name, value in control['hashes'].items()), 'Изменился протокол или данные')
    passport = json.loads((folder/'passport.json').read_bytes())
    data = read_table(folder, passport)
    a, b = split_rows(data, passport, control['seed'])
    f1 = data.take(a)
    book = load_run(package, control, f1)
    log = agent_log(book['model_calls'])
    conf = book['confirmation']
    plan = conf['plan']
    records = [r for r in book['published'] if r['status']=='completed']
    require(0 < len(records) <= 25 and all(r['parameters']['kind']=='segment' for r in records),
            'Неожиданные опыты F1')
    session = open_model(folder/'model.onnx', passport)
    target = next(c['name'] for c in passport['columns'] if c['role']=='target')

    def wrong(table):
        return np.array(predict(session, passport, table.to_pylist())) != table[target].to_numpy()

    errors = wrong(f1)
    masks = {}
    for r in records:
        group = _mask(f1, r['parameters']['rule']).to_numpy(zero_copy_only=False)
        same_measurements(r['result'], measure(group,errors))
        masks[r['experiment_id']] = int.from_bytes(np.packbits(group & errors).tobytes(),'big')

    def finalists(n):
        ranked_rows = ranked(records[:n], control['profile']['f2'], error_masks=masks, threshold=plan['threshold'])
        return [dict(id=r['experiment_id'], spec=r['parameters']) for r in ranked_rows]

    def fixed(n):
        return [control['f1'][i-1]['rule'] for i in control['plans_by_f1_count'][str(n)]]

    require(finalists(len(records)) == plan['candidates'], 'План сайта не воспроизводится по F1')
    n = min(len(records), len(control['f1']))
    full = fixed(len(control['f1'])), [c['spec']['rule'] for c in plan['candidates']]
    matched = fixed(n), [c['spec']['rule'] for c in finalists(n)]

    # После проверки O3 и воспроизведения отбора на F1 можно вычислить ошибки F2.
    f2 = data.take(b)
    errors = wrong(f2)

    def compare(pair, results=None):
        left, right = pair
        ctrl, a = score(f2, errors, left, plan)
        agents, b = score(f2, errors, right, plan, results)
        return dict(control=ctrl, agents=agents, same_rules_in_order=left==right,
                    difference_100=round(agents['expected_errors_100'] - ctrl['expected_errors_100'], 6),
                    confirmed_errors_only_agents=int((b & ~a & errors).sum()),
                    confirmed_errors_only_control=int((a & ~b & errors).sum()))

    return dict(study=book['study'], control_sha256=pin, plan_sha256=conf['sha256'],
                agent_log=log, control_f1=len(control['f1']), agents_f1=len(records), matched_f1=n,
                full=compare(full,conf['results']), matched=compare(matched))


if __name__ == '__main__':
    print(json.dumps(run(HERE, Path(sys.argv[1]), PIN), ensure_ascii=False, indent=2))
