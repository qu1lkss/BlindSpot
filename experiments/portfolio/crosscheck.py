"""Независимый пересчёт обеих веток из весов ONNX, индексов F1, журнала и планов.

Запускать после подтверждения всех трёх исследований. Код не импортирует BlindSpot.
"""
from collections import Counter
from decimal import Decimal, ROUND_CEILING
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from scipy.stats import beta, hypergeom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def selected(rule, row):
    if rule["op"] == "and":
        return all(selected(arg, row) for arg in rule["args"])
    x, v = row[rule["feature"]], rule["value"]
    return {"le": x <= v, "ge": x >= v, "eq": x == v}[rule["op"]]


def classify(a, n, b, k, count):
    if min(n, k) < 50:
        return "недостаточно данных", None, None
    tail = 0.05 / (2 * count)
    lo = 0 if a == 0 else beta.ppf(tail, a, n-a+1)
    hi = 1 if b == k else beta.ppf(1-tail, b+1, k-b)
    p = min(1., count * hypergeom.sf(a-1, n+k, a+b, n))
    status = "не подтверждено"
    if lo-hi > 0.05:
        status = "подтверждено"
    elif (a*k-b*n)/(n*k) > 0.05 and p <= 0.05:
        status = "обнаружен сигнал"
    return status, lo-hi, p


def check_arm(rows, mistakes, rules, reported):
    all_ids = set(range(len(rows)))
    used, confirmed = set(), set()
    remaining, expected = 100, 0.
    counts = Counter()
    for rule, info in zip(rules, reported["groups"], strict=True):
        group = {i for i, row in enumerate(rows) if selected(rule, row)}
        added = group-used
        a, n = len(group & mistakes), len(group)
        status, lower, p = classify(a, n, len(mistakes)-a, len(all_ids-group), len(rules))
        assert (n, a, status) == (info["rows"], info["errors"], info["status"])
        assert (len(added), len(added & mistakes)) == (info["new_rows"], info["new_errors"])
        for found, published in [(lower, info["lower"]), (p, info["adjusted_p"])]:
            assert found == published or isclose(found, published, abs_tol=1e-10)
        if status == "подтверждено":
            confirmed |= group
        counts[status] += 1
        if added:
            take = min(remaining, len(added))
            expected += take * len(added & mistakes) / len(added)
            remaining -= take
        used |= group
    assert dict(counts) == reported["statuses"]
    assert len(confirmed) == reported["confirmed_rows"]
    assert len(confirmed & mistakes) == reported["confirmed_errors"]
    assert isclose(expected, reported["expected_errors_100"], abs_tol=0.000001)
    return expected, confirmed & mistakes


def charges(calls):
    total = 0
    for call in calls:
        if call['billing'] != 'usage':
            continue
        amount = sum(Decimal(str(call['rates'][k+'_rub_per_1k'])) * call[k+'_tokens']
                     for k in ('input', 'output')) * 1000
        value = int(amount.to_integral_value(rounding=ROUND_CEILING))
        assert value == call['accounted_microrub']
        total += value
    return total


def verify(name, result, bundle, archive, control_file):
    with ZipFile(archive) as z:
        history = json.loads(z.read('o2.json'))
        search = pq.ParquetFile(BytesIO(z.read('prepared/search/f1.parquet'))).read(columns=['row_id'])
    control = json.loads(control_file.read_bytes())
    check_ids = set(search['row_id'].to_pylist())
    full = pq.read_table(bundle/'data.parquet').to_pylist()
    rows = [r for r in full if r['row_id'] not in check_ids]
    assert (len(check_ids), len(rows)) == (result['f1_rows'], result['f2_rows'])
    assert len(full) == len(check_ids) + len(rows) == len({r['row_id'] for r in full})
    passport = json.loads((bundle/'passport.json').read_bytes())
    matrix = np.asarray([[r[k] for k in passport['features']] for r in rows], dtype=np.float32)
    session = ort.InferenceSession(str(bundle/'model.onnx'), providers=['CPUExecutionProvider'])
    y, = session.run([passport['output']], {session.get_inputs()[0].name:matrix})
    mistakes = {i for i, (pred, row) in enumerate(zip(y,rows,strict=True)) if pred != row['target']}
    assert len(mistakes) == result['f2_errors']
    agent_rules = [x['spec']['rule'] for x in history['confirmation']['plan']['candidates']]
    score, hits = check_arm(rows, mistakes, agent_rules, result['agents'])
    for variant, n in [('matched',result['agents_f1']),('full',result['control_f1'])]:
        plan = control['plans_by_f1_count'][str(n)]
        rules = [control['f1'][i-1]['rule'] for i in plan]
        comparison = result[variant]
        ref, other = check_arm(rows, mistakes, rules, comparison['control'])
        assert len(hits-other) == comparison['confirmed_only_agents']
        assert len(other-hits) == comparison['confirmed_only_control']
        assert len(other & hits) == comparison['shared_confirmed_errors']
        assert isclose(score-ref, comparison['difference_100'], abs_tol=0.000002)
    total = charges(history['model_calls'])
    assert total == result['agent_log']['microrub']
    print(name, 'F2', len(rows), 'agents', round(score, 4), 'control', round(ref, 4), 'rub', total/1e6)
    return [score, ref, total/1e6]


if __name__ == '__main__':
    report = json.loads((HERE/'results/results.json').read_bytes())
    values = np.asarray([verify(name, data, ROOT/'data/portfolio/BlindSpot'/name,
                                ROOT/'exports/portfolio'/name/'blindspot-o3.zip', HERE/'controls'/f'{name}.json')
                         for name, data in report['datasets'].items()])
    assert values.shape == (3,3)
    assert isclose(values[:,2].sum(), report['summary']['rub'], abs_tol=1e-9)
    for col, key in enumerate(('macro_agents_100','macro_control_100')):
        assert isclose(values[:,col].mean(), report['summary'][key], abs_tol=0.000002)
    print('OK')
