"""Сверка трёх закрытых исследований с заранее сохранёнными планами. Только локальные файлы."""
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'adult-llm'))
import compare as audit  # Общий валидатор O3 и подсчёт первых 100 строк из пилота.

FROZEN = '3f6ef2847b25eb9bb8ee50e504c8af24c633910ec6f7140ee5b92d205e390027'
NAMES = ('credit-default', 'letter-recognition', 'shopper-intent')
require = audit.require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(rule):
    if rule['op'] == 'and':
        return tuple(sorted(key(arg) for arg in rule['args']))
    return rule['feature'], rule['op'], rule['value']


def label(rule):
    if rule['op'] == 'and':
        return ' & '.join(map(label, rule['args']))
    symbol = {'le': '≤', 'ge': '≥', 'eq': '='}[rule['op']]
    return f"{rule['feature']} {symbol} {rule['value']}"


def group(table, rule):
    return audit._mask(table, rule).to_numpy(zero_copy_only=False)


def choices(task):
    if 'operands' not in task:
        return [c['rule'] for c in task['choices']]
    operands = {str(x['id']): x for x in task['operands']}
    return [dict(op='and', args=[operands[i] for i in opt['pair'].split('+')])
            for opt in task['choices']]


def trace(book, top_control):
    calls = book['model_calls']
    cost = sum(c['accounted_microrub'] for c in calls)
    known = sum(c['accounted_microrub'] for c in calls if c['billing']=='usage')
    require(book['model_budget'] == dict(calls_used=len(calls), accounted_microrub=cost),
            'Неполный учёт расходов')
    checks = {r['decision_id']: r for r in book['published']}
    ranks = {c['id']: i for i, c in enumerate(book['confirmation']['plan']['candidates'], 1)}
    research = []
    reviews = Counter()
    for source, events in [('qwen', calls), ('local', book['local_actions'])]:
        for e in events:
            if e['status'] != 'ok' or not e.get('decision_id'):
                continue
            if e['role'] != 'researcher':
                reviews[f"{source}.{e['role']}.{e['response']['decision']}"] += 1
                continue
            item = checks[e['decision_id']]
            menu = list(map(key, choices(e['prompt']['task'])))
            rule = e['response']['rule']
            placed = menu.index(key(rule)) + 1
            if item['status'] == 'completed':
                require(key(item['parameters']['rule']) == key(rule), 'Изменилось предложение')
            critic = next(x for x in calls + book['local_actions'] if x['role'] == 'critic'
                          and x['decision_id'] == e['decision_id'])
            research.append(dict(source=source, rule=label(rule), position=placed, options=len(menu),
                                 rank=ranks.get(item.get('experiment_id')), status=item['status'],
                                 critic='qwen' if critic in calls else 'local',
                                 verdict=critic['response']['decision'],
                                 control_top_position=menu.index(key(top_control))+1
                                 if key(top_control) in menu else None))
    require(len(research) == len(checks) == len(book['published']), 'Неполная история предложений')
    return dict(calls=len(calls), microrub=known, rub=known / 1_000_000, reviews=dict(reviews),
                unpriced=sum(c['billing']=='upper_bound' for c in calls),
                failed=sum(c['status']!='ok' for c in calls),
                qwen_proposals=sum(x['source'] == 'qwen' for x in research),
                qwen_nonfirst=sum(x['source'] == 'qwen' and x['position'] > 1 for x in research),
                proposals=research)


def evaluate(table, errors, rules, plan, official=None):
    summary, confirmed = audit.score(table, errors, rules, plan, official)
    masks = [group(table, rule) for rule in rules]
    require(len(set(map(key, rules))) == len(rules) == plan['m'] == 10, 'Проверить финалистов')
    visited = np.zeros_like(errors)
    details = []
    for i, (rule, mask) in enumerate(zip(rules, masks)):
        measures = audit.measure(mask, errors)
        result = audit.decision(plan, 'segment', measures, 'independent')
        if official:
            for field in ('lower', 'adjusted_p'):
                x, y = result.get(field), official[i].get(field)
                require(x==y or (x is not None and y is not None and abs(x-y)<1e-10), 'Не совпала статистика F2')
        details.append(dict(rank=i+1, rule=label(rule), rows=int(mask.sum()), errors=int(errors[mask].sum()),
                            new_rows=int((mask & ~visited).sum()), new_errors=int((mask & ~visited & errors).sum()),
                            effect=measures['effect'], lower=result.get('lower'), adjusted_p=result.get('adjusted_p'),
                            status=result['status']))
        visited |= mask
    summary.update(reviewed=min(100, int(visited.sum())), all_rows=int(visited.sum()), all_errors=int(errors[visited].sum()), groups=details)
    return summary, confirmed, first_membership(masks)


def first_membership(masks):
    """Для строки сохраняем только позицию первой подходящей группы."""
    codes = np.full(len(masks[0]),len(masks),dtype=np.int64)
    for i, mask in enumerate(masks):
        codes[(codes==len(masks)) & mask] = i
    return codes


def paired_bootstrap(left, right, wrong, truth, rng, groups=10, repeats=20000):
    # Принадлежность, прогноз и метка каждой строки остаются парными.
    # Для каждой из сторон распределяем 100 мест между группами по порядку.
    values, ids = np.unique(np.column_stack([left, right, wrong]),axis=0,return_inverse=True)
    ids = ids.ravel()
    draws = np.zeros((repeats,len(values)), dtype=np.int32)
    for value in np.unique(truth):
        counts = np.bincount(ids[truth == value],minlength=len(values))
        draws += rng.multinomial(counts.sum(),counts/counts.sum(),size=repeats).astype(np.int32)

    def estimate(side):
        left = np.full(repeats,100,dtype=int)
        errors = np.zeros(repeats)
        for rank in range(groups):
            here = values[:,side] == rank
            size = draws[:,here].sum(axis=1)
            bad = draws[:,here & (values[:,2]==1)].sum(axis=1)
            take = np.minimum(left,size)
            errors += take * bad / np.maximum(1,size)
            left -= take
        return errors
    return estimate(1)-estimate(0)


def interval(deltas):
    return np.round(np.quantile(deltas, [0.025, 0.975]), 4).tolist()


def analyse(name, rng, pins):
    folder = ROOT/'data'/'portfolio'/'BlindSpot'/name
    archive = ROOT/'exports'/'portfolio'/name/'blindspot-o3.zip'
    control_path = HERE/'controls'/f'{name}.json'
    require((digest(control_path), digest(archive)) == (pins[name]['control'],pins[name]['archive']), 'Изменился контроль или экспорт')
    control = json.loads(control_path.read_bytes())
    meta = json.loads((archive.parent/'run.json').read_bytes())
    policy = json.loads((folder/'policy.json').read_bytes())
    for file, checksum in control['hashes'].items():
        require(digest(folder/file) == checksum, 'Изменился комплект ' + name)
        if file != 'policy.json':  # Профиль сервера добавляет доступ к Qwen.
            require(meta['inputs'][file] == checksum, 'Другой файл на сервере')
    expected_profile = {k: policy[k] for k in ('threshold', 'alpha', 'min_group', 'search_fraction',
                        'seed', 'search_experiments', 'confirmation_experiments', 'max_candidates', 'max_experiments')}
    expected_profile.update(max_tokens=8192, max_calls=50, money_limit=150, temperature=0)
    require(meta['profile'] == expected_profile and meta['archive_sha256'] == digest(archive)
            and meta['strategy'] == control['strategy']
            and not control['f2_opened'] and control['seed'] == policy['seed']
            and len(meta['jobs']) == 1 and meta['jobs'][0]['status'] == 'завершена', 'Профиль запуска')
    passport = json.loads((folder/'passport.json').read_bytes())
    table = audit.read_table(folder, passport)
    a, b = audit.split_rows(table, passport, control['seed'])
    require(len(set(a) | set(b)) == len(table) == len(a)+len(b), 'Пересечение частей')
    f1, f2 = table.take(a), table.take(b)
    book = audit.load_run(archive, control, f1)
    with ZipFile(archive) as package:
        require(sha256(package.read('prepared/search/f1.parquet')).hexdigest() == control['f1_sha256'],
                'Не совпадает F1')
    conf = book['confirmation']
    plan = conf['plan']
    require(book['study'] == meta['study'] == pins[name]['study'] and conf['sha256'] == pins[name]['plan'] and all(plan[k] == v for k,v in control['criterion'].items()),
            'Неверный план')
    session = audit.open_model(folder/'model.onnx', passport)
    target = next(col['name'] for col in passport['columns'] if col['role'] == 'target')

    def wrong(data):
        return np.array(audit.predict(session, passport, data.to_pylist())) != data[target].to_numpy()

    errors = wrong(f1)
    records = [r for r in book['published'] if r['status'] == 'completed']
    n = len(records)
    require(0 < n <= len(control['f1']) == 25, 'Неожиданный бюджет F1')
    masks = {}
    for r in records:
        mask = group(f1, r['parameters']['rule'])
        audit.same_measurements(r['result'], audit.measure(mask, errors))
        masks[r['experiment_id']] = int.from_bytes(np.packbits(mask & errors).tobytes(), 'big')
    ranked = audit.ranked(records, 10, error_masks=masks, threshold=plan['threshold'])
    require([dict(id=r['experiment_id'], spec=r['parameters']) for r in ranked] == plan['candidates'],
            'Не воспроизведён отбор агентов')
    for r in control['f1']:
        actual = audit.measure(group(f1, r['rule']), errors)
        require(r['selected'] == actual['selected'] and r['reference'] == actual['reference']
                and abs(r['effect'] - actual['effect']) < 1e-12, 'Не совпали измерения контроля на F1')

    def fixed(count):
        return [control['f1'][i-1]['rule'] for i in control['plans_by_f1_count'][str(count)]]

    full, matched = fixed(25), fixed(n)
    agents = [c['spec']['rule'] for c in plan['candidates']]
    log = trace(book, full[0])
    errors = wrong(f2)
    actual, active, top = evaluate(f2, errors, agents, plan, conf['results'])

    def comparison(rules):
        base, covered, first = evaluate(f2, errors, rules, plan)
        delta = actual['expected_errors_100'] - base['expected_errors_100']
        return dict(control=base, difference_100=round(float(delta), 6),
                    common_rules=len(set(map(key, rules)) & set(map(key, agents))),
                    confirmed_only_agents=int((active & ~covered & errors).sum()),
                    confirmed_only_control=int((covered & ~active & errors).sum()),
                    shared_confirmed_errors=int((active & covered & errors).sum()),
                    shared_confirmed_rows=int((active & covered).sum())), first

    equal_caps, first = comparison(full)
    equal_counts, _ = comparison(matched)
    samples = paired_bootstrap(first, top, errors, f2[target].to_numpy(), rng)
    return dict(study=meta['study'], search_finished=meta['jobs'][0]['finished'], stop=meta['jobs'][0]['reason'],
                opened=conf['opened'], plan_sha256=conf['sha256'], agent_log=log, f1_rows=len(f1),
                agents_f1=n, control_f1=len(control['f1']), f2_rows=len(f2), f2_errors=int(errors.sum()),
                random_100=round(float(errors.mean()*100), 6), agents=actual, full=equal_caps,
                matched=equal_counts, descriptive_bootstrap_95=interval(samples)), samples


def main(dest):
    rng = np.random.default_rng(314159)
    reports, samples = {}, []
    require(digest(HERE/'frozen.sha256') == FROZEN, 'Изменился исходный список файлов')
    for line in (HERE/'frozen.sha256').read_text().splitlines():
        pin, path = line.split('  ',1)
        require(digest(ROOT/path)==pin, 'Не совпадает '+path)
    pins = json.loads((HERE/'receipts.json').read_bytes())
    for name in NAMES:
        reports[name], draws = analyse(name, rng, pins['studies'])
        samples.append(draws)
    cases = list(reports.values())
    require(max(x['search_finished'] for x in cases) <= pins['sealed'] <= min(x['opened'] for x in cases),
            'Поиск продолжался после первой F2')
    summary = dict(calls=sum(x['agent_log']['calls'] for x in cases),
                   rub=sum(x['agent_log']['microrub'] for x in cases)/1_000_000,
                   macro_agents_100=round(sum(x['agents']['expected_errors_100'] for x in cases)/3, 6),
                   macro_control_100=round(sum(x['full']['control']['expected_errors_100'] for x in cases)/3, 6),
                   macro_random_100=round(sum(x['random_100'] for x in cases)/3, 6),
                   shared_confirmed_errors=sum(x['full']['shared_confirmed_errors'] for x in cases),
                   macro_difference_100=round(sum(x['full']['difference_100'] for x in cases)/3, 6),
                   descriptive_bootstrap_95=interval(np.mean(samples, axis=0)))
    summary['unpriced'] = sum(x['agent_log']['unpriced'] for x in cases)
    summary['failed_calls'] = sum(x['agent_log']['failed'] for x in cases)
    dest.mkdir(parents=True, exist_ok=True)
    require(not any((dest/f).exists() for f in ('results.json','groups.csv')), 'Выберите свободное место для результата')
    content = json.dumps(dict(summary=summary, datasets=reports), ensure_ascii=False, indent=2, allow_nan=False)
    (dest/'results.json').write_text(content + '\n', encoding='utf-8')
    with (dest/'groups.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = None
        for name, case in reports.items():
            for arm, result in [('agents', case['agents']), ('control', case['full']['control']),
                                ('control_matched', case['matched']['control'])]:
                for row in result['groups']:
                    record = dict(dataset=name, arm=arm, f1=25 if arm=='control' else case['agents_f1'], **row)
                    if writer is None:
                        writer = csv.DictWriter(stream, list(record), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(record)
    print(summary)


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE/'results')
