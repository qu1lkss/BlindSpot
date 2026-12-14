"""Воспроизвести поиск и сравнить с алгоритмами без платных вызовов."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
from uuid import UUID
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import compare_credit as cc
from blindspot.admission import canonical_rule
from blindspot.knowledge import _json
from blindspot.segment_search import next_segment, pair_choices, planning_minimum, single_choices

SLOTS, GUIDED_DRAWS = 25, 100


@dataclass(frozen=True)
class Run:
    study: str
    bundle: str
    evidence: str
    budget: int
    f1_rows: int
    f2_rows: int
    plan: dict
    check_proposals: bool = False

    @property
    def minimum(self):
        return planning_minimum(self.plan['min_group'], .6, self.f1_rows)


def study_run(name, study_id=None):
    prefix = {'credit': '14-credit', 'letter': '15-letter'}[name]
    study = str(study_id) if study_id else ''
    if study:
        evidence = f'{prefix}-{study[:8]}'
    else:
        # Старый локальный анализ использует только имя каталога из шаблона.
        paths = list((cc.ROOT / 'docs/evidence').glob(f'{prefix}-????????'))
        evidence = paths[0].name if len(paths) == 1 else prefix
    if name == 'credit':
        return Run(study, 'credit-default', evidence, 22, 4500, 3000, dict(cc.PLAN, m=10))
    return Run(study, 'letter-recognition', evidence, 16, 2800, 1867,
               {k: v for k, v in cc.PLAN.items() if k != 'mode'}, True)


CREDIT = study_run('credit')
LETTERS = study_run('letter')


def load_search(archive, bundle, run):
    cc.require(run.study, 'Укажите ожидаемый идентификатор исследования')
    manifest = json.loads(archive.read('manifest.json'))
    cc.require(manifest['study'] == run.study, 'Архив другого исследования')
    hashes = manifest['files']

    def read(name):
        data = archive.read(name)
        cc.require(sha256(data).hexdigest() == hashes[name], f'Не совпадает SHA-256 {name}')
        return data

    passport = json.loads(read('prepared/search/passport.json'))
    cc.require(passport['dependence'] == 'independent', 'Другая схема зависимости')
    for file in ('model.onnx', 'methods.json'):
        cc.require(read('prepared/search/' + file) == (bundle/file).read_bytes(), f'Другой {file}')
    f1 = pq.ParquetFile(BytesIO(read('prepared/search/f1.parquet'))).read()
    cc.require(len(f1) == run.f1_rows and f1['target'].null_count == 0, 'Неожиданная выборка')
    records = json.loads(read('experiments.json'))
    cc.require(len(records) == run.budget and all(r['status'] == 'completed'
               and r['parameters']['kind'] == 'segment' and r['parameters']['seed'] == cc.SEED
               for r in records), f'Ожидалось измерений F1: {run.budget}')
    return f1, passport, records, hashes


def validate_rules(keys, scores, run):
    unique = {_json(cc.as_rule(k)) for k in keys}
    cc.require(len(keys) == len(unique) == run.budget, 'Проверьте повторы и лимит условий')
    for key in keys:
        s = scores[key]
        cc.require(min(s['selected'], s['reference']) >= run.minimum, 'Недостаточный размер на F1')


def guided_search(features, columns, errors, score, run, rng=None):
    """Версия 3 в том же режиме, но без облачных предложений и вето Критика."""
    records, keys = [], []
    sources = {'passport:' + name for name in columns}
    for i in range(run.budget):
        step = next_segment(features, columns, records, set(), run.minimum, SLOTS, errors=errors)
        cc.require(step is not None, 'Не хватило новых условий')
        name = step['feature']
        if step['segment_ids']:
            rules = [records[j]['parameters']['rule'] for j in step['segment_ids']]
            choices = pair_choices(features, rules, run.minimum)
        else:
            choices = single_choices(features[name], columns[name], run.minimum)
            if step.get('focus'):
                choices = [choices[j] for j in step['focus']]
            elif len(choices) > 16:
                choices = [choices[round(j*(len(choices)-1)/15)] for j in range(16)]
        option = choices[0] if rng is None else rng.choice(choices)
        rule = canonical_rule(option['rule'], columns, sources)
        key = cc.as_key(rule, name)
        stats = score(key)
        cc.require(stats['selected'] == option['selected'], 'Разные маски')
        spec = dict(feature=name, kind='segment', rule=rule, parameters={})
        records.append(dict(status='completed', experiment_id=i, parameters=spec, proposal=spec, result=stats))
        keys.append(key)
    return keys


def make_plan(archive, bundle, run=CREDIT):
    f1, passport, records, hashes = load_search(archive, bundle, run)
    features = f1.select(passport['features'])
    columns = {c['name']: c for c in passport['columns'] if c['role'] == 'feature'}
    fixed, pool = cc.fixed_rules(features, passport, budget=run.budget)
    pool = [k for k in pool if run.minimum <= cc.mask(features, k).sum() <= len(features)-run.minimum]
    draws = list(cc.random_rules(pool, budget=run.budget))
    model = cc.open_model(bundle/'model.onnx', passport)
    correct = cc.predict_correct(model, passport, f1)
    errors = pa.array(~correct)
    scores = {}

    def score(key):
        if key not in scores:
            scores[key] = cc.measure(features, correct, key)
        return scores[key]

    actual = [cc.spec_key(r['parameters']) for r in records]
    for key, row in zip(actual, records, strict=True):
        cc.verify_score(score(key), row['result'])
    for key in pool:
        score(key)
    first = guided_search(features, columns, errors, score, run)
    guided = [guided_search(features, columns, errors, score, run, random.Random(cc.SEED+i))
              for i in range(GUIDED_DRAWS)]
    attempts = dict(agents=actual, **fixed, planner=first, random42=draws[0], planner42=guided[0])
    if run.check_proposals:
        raw = archive.read('o2.json')
        cc.require(sha256(raw).hexdigest() == hashes['o2.json'], 'Повреждён журнал')
        proposals = json.loads(raw)['published'][:run.budget]
        sources = {'passport:' + name for name in columns}
        first_keys = []
        for item in proposals:
            proposal = item['proposal']
            rule = canonical_rule(proposal['rule'], columns, sources)
            key = cc.as_key(rule, proposal['feature'])
            score(key)
            first_keys.append(key)
        attempts[f'first{run.budget}'] = first_keys
    for keys in attempts.values():
        validate_rules(keys, scores, run)
    sampled = {'random': draws, 'planner_uniform': guided}
    batches = {}
    for name, sequences in sampled.items():
        batches[name] = [cc.top(keys, scores, run.plan['m']) for keys in sequences]
    selected = {name: cc.top(keys, scores, run.plan['m']) for name, keys in attempts.items()}
    protocol = cc.ROOT / 'docs/evidence' / run.evidence / 'protocol.snapshot'
    frozen = dict(study=run.study, protocol_sha256=cc.digest(protocol), plan=run.plan, seed=cc.SEED,
                  model_sha256=cc.digest(bundle/'model.onnx'), f1_sha256=hashes['prepared/search/f1.parquet'],
                  budget=run.budget, minimum_f1=run.minimum, pool_size=len(pool), f1=attempts, f2=selected,
                  samples={n: dict(size=len(v), plans_sha256=cc.fingerprint(v),
                                   shortlists_sha256=cc.fingerprint(batches[n])) for n, v in sampled.items()})
    return frozen, batches, scores, passport, f1, model


def overlap(agents, other, correct):
    """Клиенты и ошибки по частям объединения двух списков прошедших правил."""
    counts = {}
    for key, group in (('shared', agents & other), ('agents_only', agents & ~other),
                       ('other_only', other & ~agents)):
        counts[key + '_clients'] = int(group.sum())
        counts[key + '_errors'] = int((group & ~correct).sum())
    return counts


def evaluate(archive, bundle, out, frozen, batches, scores, passport, f1, model, *, run=CREDIT):
    cc.check_frozen(frozen, json.loads((out/'plans.json').read_bytes()))
    holdout = cc.restore_split(bundle, f1, passport, f2_rows=run.f2_rows)
    correct = cc.predict_correct(model, passport, holdout)
    selected = frozen['f2']
    required = {k for group in [list(selected.values()), *batches.values()] for keys in group for k in keys}
    final = {k: cc.measure(holdout, correct, k) for k in required}
    journal = archive.read('o2.json')
    cc.require(sha256(journal).hexdigest() == json.loads(archive.read('manifest.json'))['files']['o2.json'],
               'Не совпадает контрольная сумма журнала')
    usage = cc.validate_agent_run(json.loads(journal), frozen, final)
    passed = {k for k, v in final.items() if cc.passes(v, run.plan)}
    masks = {key: cc.mask(holdout, key) for key in passed}

    def union_mask(hits):
        union = np.zeros(len(correct), dtype=bool)
        for key in hits:
            union |= masks[key]
        return union

    def coverage(keys):
        hits = [k for k in keys if k in passed]
        union = union_mask(hits)
        n, err = int(union.sum()), int((union & ~correct).sum())
        return dict(passed=len(hits), covered=n, errors_inside=err)

    results = {}
    for name, keys in selected.items():
        attempts = frozen['f1'][name]
        hits = [k for k in keys if k in passed]
        results[name] = dict(**coverage(keys), rules=hits, passed_at_f1_positions=[attempts.index(k)+1 for k in hits],
                             intersections=sum(k[1]=='and' for k in attempts),
                             features=len({term[0] for k in attempts for term in (k[2] if k[1]=='and' else [k])}))
    unions = {name: union_mask(result['rules']) for name, result in results.items()}
    cc.export_csv(out/'overlap.csv', [
        dict(strategy=name, **overlap(unions['agents'], group, correct))
        for name, group in unions.items() if name != 'agents'
    ])
    distributions, samples = {}, []
    for name, plans in batches.items():
        counts = [coverage(keys) for keys in plans]
        samples.extend(dict(strategy=name, draw=i+1, **row) for i, row in enumerate(counts))
        observed = [r['passed'] for r in counts]
        agent = results['agents']['passed']
        distributions[name] = dict(size=len(counts), hist=Counter(observed),
                                   mean_passed=sum(observed)/len(counts),
                                   mean_errors=sum(r['errors_inside'] for r in counts)/len(counts),
                                   fewer=sum(n<agent for n in observed), same=observed.count(agent),
                                   more=sum(n>agent for n in observed))
    cc.export_csv(out/'samples.csv', samples)
    cc.export_csv(out/'f2.csv', cc.plan_rows(selected, final, confirm=True, plan=run.plan, describe=True))
    summary = dict(mode='retrospective', study=run.study, plans_sha256=cc.fingerprint(frozen),
                   agent_run=usage, data_sha256=cc.digest(bundle/'data.parquet'),
                   f2_rows=len(correct), f2_correct=int(correct.sum()), results=results, distributions=distributions)
    cc.save(out/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'evaluate'])
    parser.add_argument('--study', choices=['credit', 'letter'], default='credit')
    parser.add_argument('--study-id', required=True, type=UUID, help='Ожидаемый UUID исследования из протокола')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run = study_run(args.study, args.study_id)
    args.archive = args.archive or cc.ROOT/'exports'/run.bundle/run.study[:8]/'blindspot-o3.zip'
    args.bundle = args.bundle or cc.ROOT/'data/portfolio'/run.bundle/'blindspot'
    args.out = args.out or cc.ROOT/'tmp'/f'{args.study}-{run.study[:8]}'
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        state = make_plan(archive, args.bundle, run)
        if args.action == 'plan':
            frozen, _, scores, *_ = state
            path = args.out/'plans.json'
            if path.exists():
                cc.check_frozen(frozen, json.loads(path.read_bytes()))
            else:
                cc.save(path, frozen)
            cc.export_csv(args.out/'f1.csv', cc.plan_rows(frozen['f1'], scores, describe=True))
            print(run.study, 'F1:', frozen['budget'], 'F2:', run.plan['m'], 'SHA-256:', cc.fingerprint(frozen))
        else:
            evaluate(archive, args.bundle, args.out, *state, run=run)


if __name__ == '__main__':
    main()
