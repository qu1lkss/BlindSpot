"""Offline checks on the frozen BlindSpot portfolio, emitting only aggregate results."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO = ROOT / 'experiments' / 'portfolio'
PROJECTS = ROOT / 'data' / 'portfolio'
BUNDLES = PROJECTS / 'BlindSpot'
NAMES = ('credit-default', 'letter-recognition', 'shopper-intent')
FEATURE = 'ProductRelated_Duration'
LABEL_CONDITION = ('Искажается только запись длительности после завершения визита. '
                   'Факт покупки, сам визит и его идентификатор сохранены.')
# Two fixed scenarios on the original F1 only. Neither is selected by its result.
SCENARIOS = [('noise', 'amplitude', 60.0, 271832), ('missing', 'fraction', 0.1, 271833)]


def read(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(name):
    folder = BUNDLES / name
    record = read(PORTFOLIO / 'records' / name / 'training.json')
    for item, expected in record['bundle_sha256'].items():
        require(digest(folder / item) == expected, f'Изменён комплект {name}/{item}')
    return folder, record


def versions(*packages):
    return {'python': platform.python_version(), **{p: version(p) for p in packages}}


def history(name):
    """Run in the training environment of the corresponding project."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    project = PROJECTS / name
    sys.path[:0] = [str(project), str(PORTFOLIO)]
    import retrain
    import dataset
    import train
    folder, record = bundle(name)
    require(digest(project / 'raw/source.zip') == record['source_sha256'], 'Архив UCI изменён')
    for filename, expected in record['code'].items():
        path = (PORTFOLIO if filename == 'retrain.py' else project) / filename
        require(digest(path) == expected, f'Изменён файл {filename}')
    frame = dataset.load_data()
    fit, val, test, info = retrain.split(project, frame, dataset)
    for key in ('ids_sha256', 'previous', 'rows', 'estimator_seed', 'split_seed', 'blindspot_seed'):
        require(record[key] == info[key], f'Не совпал параметр {key}')
    require(pd.read_parquet(folder / 'data.parquet').set_index('row_id').equals(test),
            'Изменены тестовые данные')

    def overlap(parts):
        require(pd.concat(parts).sort_index().equals(frame.sort_index()), 'Иное разбиение')
        return {k: len(test.index.intersection(p.index))
                for k, p in zip(('train', 'validation', 'test'), parts, strict=True)}

    # 40/15/45 and 60/15/25 splits in the two source repository revisions.
    first, rest = train_test_split(frame, train_size=.4, stratify=frame.target, random_state=42)
    check, initial = train_test_split(rest, train_size=.25, stratify=rest.target, random_state=42)
    second = dataset.split(frame)
    for revision, part in zip(retrain.HISTORY[name], (initial, second[-1]), strict=True):
        old = pd.read_parquet(io.BytesIO(retrain.archived(project, revision, 'data.parquet')))
        require(old.set_index('row_id').sort_index().equals(part.sort_index()), 'Иной старый тест')

    # Reconstruct the archive validation by its seed, then verify all three ID sets.
    archived = read(PORTFOLIO.parent / 'archive' / 'records' / name / 'training.json')
    prev = pd.read_parquet(PROJECTS / 'Архив' / name / 'data.parquet').set_index('row_id')
    repeated = frame[list(dataset.FIELDS)].astype('float32').duplicated(keep=False)
    pool = frame[~repeated].drop(index=prev.index)
    _, validate = train_test_split(pool, test_size=archived['rows']['validation'],
                                   random_state=314160, stratify=pool.target)
    previous_fit = frame.drop(index=prev.index.union(validate.index))
    previous = (previous_fit, validate, prev)
    for k, part in zip(('train', 'validation', 'test'), previous, strict=True):
        require(retrain.id_hash(part.index) == archived['ids_sha256'][k], f'Не совпала часть {k}')
    pipeline = train.forest('balanced') if name == 'shopper-intent' else train.build_model()
    return {
        'dataset': name, 'versions': versions('numpy', 'scipy', 'pandas', 'pyarrow', 'scikit-learn',
                                             'skl2onnx', 'onnx', 'onnxruntime'),
        'source_sha256': dataset.SHA256, 'test_ids_sha256': info['ids_sha256']['test'],
        'seeds': dict(test=271828, validation=271829, shuffle=271830, estimator=42, blindspot=271831),
        'test_intersections': {
            retrain.HISTORY[name][0]: overlap((first, check, initial)),
            retrain.HISTORY[name][1]: overlap(second),
            'archive_314159': overlap(previous), 'current_271828': overlap((fit, val, test)),
        },
        'estimator': type(pipeline[-1]).__name__, 'parameters': pipeline[-1].get_params(),
        'categorical_one_hot': dataset.CATEGORIES,
        'other_features': [k for k in dataset.FIELDS if k not in dataset.CATEGORIES],
        'standardize_other_features': name != 'shopper-intent',
        'epochs': record.get('epochs'), 'duplicates_in_training': int(repeated.sum()),
    }


def partition(name, part):
    """Recreate the original stratified split without any new random partition."""
    from blindspot.datasets import split_rows
    from blindspot.input_table import read_table
    folder, record = bundle(name)
    passport = read(folder / 'passport.json')
    table = read_table(folder, passport)
    a, b = split_rows(table, passport, record['blindspot_seed'])
    require(len(set(a) | set(b)) == len(a) + len(b) == len(table), 'Неверное разбиение')
    return folder, passport, table.take({'f1': a, 'f2': b}[part])


def rates(truth, predicted):
    tn, fp, fn, tp = [sum(t == i and p == j for t, p in zip(truth, predicted, strict=True))
                      for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    require(tn + fp + fn + tp == len(truth), 'Ожидались классы 0 и 1')
    return dict(n=len(truth), tn=tn, fp=fp, fn=fn, tp=tp, precision=tp/(tp+fp),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), accuracy=(tp+tn)/len(truth),
                fpr=fp/(tn+fp), fnr=fn/(fn+tp))


def stratified_p(total, group):
    """Right tail of the sum under conditional exchangeability within each class."""
    import numpy as np
    from scipy.stats import hypergeom
    combined = np.array([1.])
    for correct, incorrect in (('tn', 'fp'), ('tp', 'fn')):
        n = total[correct] + total[incorrect]
        bad = total[incorrect]
        k = group[correct] + group[incorrect]
        pmf = hypergeom.pmf(np.arange(min(k, bad)+1), n, bad, k)
        combined = np.convolve(combined, pmf)
    observed = group['fp'] + group['fn']
    p = float(combined[observed:].sum())

    # Independent integer calculation. Sum the product of the two combinatorial
    # counts in the tail and divide only once, after summing.
    def ways(ok, err):
        n_ok, n_err = total[ok], total[err]
        k = group[ok] + group[err]
        counts = [math.comb(n_err, i) * math.comb(n_ok, k-i)
                  for i in range(min(n_err, k)+1)]
        return counts, math.comb(n_err+n_ok, k)
    x, nx = ways('tn', 'fp')
    y, ny = ways('tp', 'fn')
    numerator = sum(v*sum(y[max(0, observed-i):]) for i, v in enumerate(x))
    exact = numerator/(nx*ny)
    require(math.isclose(p, exact, rel_tol=1e-10), 'Расхождение при свёртке')
    return exact


def credit():
    from blindspot.adapters.base import open_model, predict
    from blindspot.experiment_compute import matches
    folder, passport, table = partition('credit-default', 'f2')
    rows = table.to_pylist()
    predictions = predict(open_model(folder / 'model.onnx', passport), passport, rows)
    total = rates(table['target'].to_pylist(), predictions)
    with (PORTFOLIO / 'results' / 'groups.csv').open(encoding='utf-8-sig') as f:
        plan = [r for r in csv.DictReader(f) if r['dataset'] == 'credit-default'
                and r['arm'] == 'agents' and r['f1'] == '25']
    require(len(plan) == 10, 'Ожидались 10 групп')
    results = []
    for rank, r in enumerate(plan, 1):
        rules = []
        for expression in r['rule'].split(' & '):
            feature, operator, value = expression.split()
            rules.append(dict(feature=feature, op={'=': 'eq', '≤': 'le', '≥': 'ge'}[operator],
                              value=float(value)))
        mask = [all(matches(rule, row) for rule in rules) for row in rows]
        def subset(flag):
            ids = [i for i, yes in enumerate(mask) if yes == flag]
            return rates([rows[i]['target'] for i in ids], [predictions[i] for i in ids])
        g, b = subset(True), subset(False)
        require((rank, g['n'], g['fp']+g['fn']) == tuple(int(r[k]) for k in ('rank','rows','errors'))
                and math.isclose(b['accuracy']-g['accuracy'], float(r['effect']), abs_tol=1e-12),
                'Результаты исходной таблицы не воспроизведены')
        p = stratified_p(total, g)
        results.append(dict(rank=rank, rule=r['rule'], group=g, complement=b,
                            fpr_diff=g['fpr']-b['fpr'], fnr_diff=g['fnr']-b['fnr'],
                            stratified_p=p, bonferroni_p=min(1., len(plan)*p)))
    return dict(f2=total, family_size=len(results), groups=results)


def paired():
    """Paired perturbations on the previously used shop F1. No selection or F2 scoring."""
    import pyarrow.parquet as pq
    from blindspot.adapters.base import open_model, predict
    from blindspot.admission import check
    from blindspot.confirmation import decision
    from blindspot.experiment_compute import compute_experiment, transform
    from blindspot.f2_statistics import METHOD
    from blindspot.input_schema import Catalog, Passport, check_catalog, check_passport

    folder, passport, table = partition('shopper-intent', 'f1')
    rows = table.to_pylist()
    reference = predict(open_model(folder / 'model.onnx', passport), passport, rows)
    col = next(c for c in passport['columns'] if c['name'] == FEATURE)
    require(not col['mutable'] and not col['nullable'], 'Ожидался исходный неизменяемый признак')
    # Use an isolated, explicit new contract. Do not modify the original experiment.
    col.update(mutable=True, nullable=True, label_condition=LABEL_CONDITION,
               mutation=dict(noise_abs_max=60.0, missing_probability_max=.1))
    methods = {'methods': [dict(id=kind, version='1', kind=kind, parameters={key: value},
                                ranges={key: [value, value]}, prerequisites=LABEL_CONDITION,
                                impact_limits=f'{FEATURE}, {key} = {value}',
                                evaluation='Изменение точности на тех же визитах.')
                           for kind, key, value, _ in SCENARIOS]}
    created = datetime.now(timezone.utc).isoformat(timespec='seconds')
    for name, body in (('passport', passport['columns']), ('methods', methods)):
        stamp = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        passport['provenance'][name].update(source='scripts/review_robustness.py', version=stamp,
                                            received_at=created)
    check_passport(Passport.model_validate(passport))
    check_catalog(Catalog.model_validate(methods))
    plan = dict(m=len(SCENARIOS), alpha=.05, min_group=50, threshold=.05, mode='exploratory', method=METHOD)
    summary = []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        shutil.copyfile(folder / 'model.onnx', path / 'model.onnx')
        (path / 'passport.json').write_text(json.dumps(passport))
        pq.write_table(table, path / 'f1.parquet')
        expected = read(PORTFOLIO / 'controls' / 'shopper-intent.json')['f1_sha256']
        require(digest(path / 'f1.parquet') == expected, 'Не совпала F1')
        for kind, key, value, seed in SCENARIOS:
            sources = ['passport:' + FEATURE, 'method:' + kind]
            proposal = dict(method=kind, kind=kind, feature=FEATURE, rule={}, parameters={key: value},
                            sources=sources, reason='Проверка качества записи длительности визита.',
                            label_condition=LABEL_CONDITION, parent=None, critic_message=None)
            critique = dict(decision='accept', sources=sources, reason=LABEL_CONDITION,
                            feedback='Проверить сохранение метки и идентификатора.')
            context = dict(query_id=kind, fragments=[{'id': source} for source in sources])
            spec, _ = check(proposal, critique, context, passport, methods)
            spec.update(seed=seed, experiment_id=kind, deadline=time.time()+120)
            measured = compute_experiment(path, path, spec, data_path=path / 'f1.parquet')
            pairs = pq.read_table(path / measured['file']).to_pylist()
            transformed = transform(rows, col, spec)
            after = predict(open_model(path / 'model.onnx', passport), passport, transformed)
            changed = lost = gained = correct = 0
            for orig, alt, pair, pred, final in zip(rows, transformed, pairs, reference, after, strict=True):
                require({**alt, FEATURE: orig[FEATURE]} == orig, 'Изменились посторонние поля')
                require((pair['row_id'], pair['truth'], pair['baseline'], pair['prediction'])
                        == (orig['row_id'], orig['target'], pred, final), 'Искажены пары')
                x, y = orig[FEATURE], alt[FEATURE]
                if kind == 'noise':
                    require(abs(x-y) <= value and col['min'] <= y <= col['max'], 'Нарушены границы')
                else:
                    require(y is None or y == x, 'Искажено сохранённое значение')
                changed += x != y
                correct += pred == orig['target']
                lost += pred == orig['target'] and final != orig['target']
                gained += pred != orig['target'] and final == orig['target']
            require((lost, gained) == (measured['lost'], measured['gained']), 'Расхождение счётчиков')
            stats = decision(plan, kind, measured, passport['dependence'])
            summary.append(dict(kind=kind, parameters={key: value}, seed=seed, n=len(rows),
                                changed=changed, changed_labels=0, changed_ids=0,
                                before_correct=correct, after_correct=correct-lost+gained,
                                before_accuracy=correct/len(rows), after_accuracy=(correct-lost+gained)/len(rows),
                                lost=lost, gained=gained, drop=(lost-gained)/len(rows),
                                pairs_sha256=measured['sha256'], **stats))
    return dict(feature=FEATURE, label_condition=LABEL_CONDITION, part='f1', f1_sha256=expected,
                plan=plan, scenarios=summary)


def generation():
    """Report shared model settings and call totals, without prompts or endpoint IDs."""
    settings = None
    runs = {}
    for name in NAMES:
        folder = ROOT / 'exports' / 'portfolio' / name
        calls = read(folder / 'o2.json')['model_calls']
        require(calls, 'Пустой журнал вызовов')
        for call in calls:
            require(call['model_version'] == call['expected_model_version'], 'Версия не совпала')
            current = {k: call[k] for k in ('model_version', 'api', 'prompt_version',
                                             'response_format', 'generation', 'max_input_tokens')}
            if settings is None:
                settings = current
            require(settings == current, 'Не все вызовы имеют общий профиль')
            require(call['billing'] == 'usage', 'Расход рассчитан по верхней границе')
        runs[name] = {'calls': len(calls), 'sum_elapsed_s': sum(x['elapsed'] for x in calls),
                      'input_tokens': sum(x['input_tokens'] for x in calls),
                      'output_tokens': sum(x['output_tokens'] for x in calls),
                      'accounted_microrub': sum(x['accounted_microrub'] for x in calls)}
    return dict(settings=settings, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--history', choices=NAMES, help='Audit ID overlaps in the model training environment')
    mode.add_argument('--generation', action='store_true', help='Summarize archived generation settings')
    args = parser.parse_args()
    if args.history:
        result = history(args.history)
    elif args.generation:
        result = generation()
    else:
        result = dict(versions=versions('numpy', 'scipy', 'pyarrow', 'onnx', 'onnxruntime'),
                      paired=paired(), credit=credit())
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
