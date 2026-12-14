"""Планирование сегментов по распределению признаков и опубликованным измерениям F1."""
from collections import Counter
import json
import math

import pyarrow.compute as pc
import pyarrow.parquet as pq

from .search_features import segment_grid
from .segment_reviews import ADAPTIVE, GUIDED, limited_change

_COMPARE = {'le': pc.less_equal, 'ge': pc.greater_equal, 'eq': pc.equal}
STRATEGY = 'segments-v6'


def planning_minimum(minimum, fraction, rows):
    """На меньшей выборке оставляем запас в 2√min строк. Это эвристика для поиска."""
    scale = fraction / (1 - fraction)
    target = math.ceil((minimum + 2 * math.sqrt(minimum)) * scale)
    if 2 * target > rows:
        target = math.ceil(minimum * scale)
    return max(minimum, target)


def feature_signal(column, errors, options, minimum):
    """Прежняя эвристика средних рангов для воспроизведения сравнений v3 и v4."""
    valid = pc.is_valid(column)
    values = pc.filter(column, valid)
    wrong = pc.filter(errors, valid)
    correct = pc.invert(wrong)
    n = pc.sum(wrong).as_py()
    k = len(values) - n
    if min(n, k) < minimum:
        return 0, []
    if all(item['rule']['op'] == 'eq' for item in options):
        def frequencies(mask, size):
            return {v['values']: v['counts'] / size
                    for v in pc.value_counts(pc.filter(values, mask)).to_pylist()}
        bad, good = frequencies(wrong, n), frequencies(correct, k)
        gaps = [bad.get(v, 0) - good.get(v, 0) for v in (o['rule']['value'] for o in options)]
        strength = max(gaps, default=0)
        indices = sorted((i for i, gap in enumerate(gaps) if gap > 0), key=lambda i: -gaps[i])
    else:
        # Средние ранги устойчивы к выбросам и учитывают равные значения.
        ranks = pc.add(pc.rank(values, tiebreaker='min'), pc.rank(values, tiebreaker='max'))
        shift = (pc.mean(pc.filter(ranks, wrong)).as_py() -
                 pc.mean(pc.filter(ranks, correct)).as_py()) / (2 * len(values))
        strength = abs(shift)
        op = 'le' if shift < 0 else 'ge'
        indices = [i for i, choice in enumerate(options) if choice['rule']['op'] == op]
    # При слабом сигнале обе стороны остаются доступны Исследователю.
    return max(0, strength), indices if strength >= .05 else []


def distribution_signal(column, errors, options, minimum, *, competitive=False):
    """Корреляция индикатора группы с ошибкой базового прогноза на F1 (коэффициент φ)."""
    n = len(column)
    wrong = pc.sum(errors).as_py() or 0
    if min(wrong, n - wrong) < minimum:
        return 0, []
    # Для категорий собираем две гистограммы за один проход по каждой выборке.
    categorical = all(item['rule']['op'] == 'eq' for item in options)
    if categorical:
        def counts(values):
            return {v['values']: v['counts'] for v in pc.value_counts(values).to_pylist()}
        total, missed = counts(column), counts(pc.filter(column, errors))
    scores = []
    for i, choice in enumerate(options):
        rule = choice['rule']
        value = rule['value']
        if categorical:
            size, hits = total.get(value, 0), missed.get(value, 0)
        else:
            group = pc.fill_null(_COMPARE[rule['op']](column, value), False)
            size = pc.sum(group).as_py()
            hits = pc.sum(pc.and_(group, errors)).as_py()
        if min(size, n - size) < minimum:
            continue
        phi = (n * hits - size * wrong) / math.sqrt(size * (n - size) * wrong * (n - wrong))
        if phi > 0:
            scores.append((phi, i))
    scores.sort(key=lambda item: -item[0])
    # Порог подсказки не участвует в проверке F2. При слабой связи меню остаётся полным.
    best = scores[0][0] if scores else 0
    # В первом предложении оставляем близкие варианты. Масштаб случайной
    # корреляции при перестановке индикатора ошибок равен 1/√(n−1).
    # При уточнении доступны и другие границы выбранной стороны.
    cutoff = max(.05, best - 1 / math.sqrt(n - 1)) if competitive else .05
    return best, [i for phi, i in scores if phi >= cutoff]


def _mask(data, rule):
    if rule['op'] == 'and':
        return pc.and_(*(_mask(data, term) for term in rule['args']))
    if rule['op'] == 'in':
        import pyarrow as pa
        column = data[rule['feature']]
        return pc.is_in(column, value_set=pa.array(rule['value'], type=column.type))
    return pc.fill_null(_COMPARE[rule['op']](data[rule['feature']], rule['value']), False)


def _uncovered(data, rules):
    remaining = None
    for rule in rules:
        outside = pc.invert(_mask(data, rule))
        remaining = outside if remaining is None else pc.and_(remaining, outside)
    return remaining


def _strong_rules(measurements, threshold):
    for item in measurements:
        spec = item.get('parameters', {})
        if (spec.get('kind') == 'segment' and item.get('effect') is not None
                and item['effect'] > threshold):
            yield spec['rule']


def _explore(specs):
    # Один из трёх одиночных шагов. Период 3 не совпадает с чередованием типов признаков.
    singles = sum(spec.get('kind') == 'segment' and spec['rule']['op'] != 'and' for spec in specs)
    return singles % 3 == 1


def _planning_sample(data, records, errors, threshold, min_group):
    if threshold is None or errors is None:
        return None
    measured = (dict(parameters=r['parameters'], effect=r['result']['effect'])
                for r in records if r['status'] == 'completed')
    remaining = _uncovered(data, _strong_rules(measured, threshold))
    if remaining is None or pc.sum(remaining).as_py() < min_group:
        return None
    residual = pc.filter(errors, remaining)
    wrong = pc.sum(residual).as_py()
    # Подсказка для поиска. Поддержку самих правил считаем на полной F1.
    floor = math.ceil(math.sqrt(min_group))
    if min(wrong, len(residual) - wrong) >= floor:
        return remaining, residual, floor


def _add_coverage(folder, job, method, choices):
    """В меню уходит число строк вне уже найденных групп, без меток и прогнозов."""
    threshold = job['policy'].get('threshold')
    if threshold is None:
        return
    history = [json.loads(h['summary']) for h in job['history']
               if h['study_id'] == job['id'] and h['partition'] == 'F1'
               and h['status'] == 'completed' and h['method'] == method]
    rules = list(_strong_rules(history, threshold))
    if not rules:
        return
    names = {term['feature'] for rule in rules + [c['rule'] for c in choices]
             for term in rule.get('args', [rule])}
    with pq.ParquetFile(folder / 'f1.parquet') as source:
        data = source.read(columns=sorted(names))
    add_outside_counts(data, rules, choices, _explore(item['parameters'] for item in history))


def add_outside_counts(data, rules, choices, explore):
    remaining = _uncovered(data, rules)
    for choice in choices:
        fresh = pc.and_(remaining, _mask(data, choice['rule']))
        choice['outside_previous'] = pc.sum(fresh).as_py()
    if choices[0]['rule']['op'] != 'and' and explore:
        choices.sort(key=lambda c: -c['outside_previous'] / c['selected'])


def _choice(rule, n, total):
    return {'rule': rule, 'selected': n, 'reference': total - n}


def single_choices(column, descriptor, minimum, parent=None, *, grid=None):
    ops, values, _ = grid if grid is not None else segment_grid(column, descriptor)
    counts = None
    if ops == ['eq']:
        counts = {item['values']: item['counts'] for item in pc.value_counts(column).to_pylist()}
    result = []
    for op in ops:
        for value in values:
            if parent:
                previous = parent['proposal']['rule']
                # При уточнении меняем границу, сохраняя выбранную сторону.
                if op != previous['op'] or value == previous['value']:
                    continue
            n = counts[value] if counts is not None else pc.sum(_COMPARE[op](column, value)).as_py()
            if min(n, len(column) - n) >= minimum:
                result.append(_choice(dict(feature=descriptor['name'], op=op, value=value), n, len(column)))
    result.sort(key=lambda item: -min(item['selected'], item['reference']))
    return result


def refinement_options(column, descriptor, minimum, parent, errors, min_group):
    """Восстановить подсказку по F1 и перенумеровать варианты после удаления старого правила."""
    remaining = single_choices(column, descriptor, minimum, parent)
    if not remaining:
        return None
    original = single_choices(column, descriptor, minimum)
    _, focus = distribution_signal(column, errors, original, min_group)
    if not focus:
        return {}
    indices = {(c['rule']['op'], c['rule']['value']): i for i, c in enumerate(remaining)}
    allowed = []
    for i in focus:
        rule = original[i]['rule']
        key = rule['op'], rule['value']
        if key in indices:
            allowed.append(indices[key])
    return {'focus': allowed[:16]} if allowed else None


def pair_choices(data, rules, minimum):
    """Пересечение должно быть строгим подмножеством обеих исходных групп."""
    first = _mask(data, rules[0])
    count = pc.sum(first).as_py()
    choices = []
    for other in rules[1:]:
        if other['feature'] == rules[0]['feature']:
            continue
        second = _mask(data, other)
        n = pc.sum(pc.and_(first, second)).as_py()
        if min(n, len(data) - n) >= minimum and n < min(count, pc.sum(second).as_py()):
            choices.append(_choice({'op': 'and', 'args': [rules[0], other]}, n, len(data)))
    return choices


def _intersection(data, singles, previous, minimum, uncovered_errors=None, *, guard=None):
    # Одинаковые подмножества F1 могут получиться из разных названий признаков.
    used = Counter()
    masks = {r['experiment_id']: _mask(data, r['parameters']['rule']) for r in singles}
    seen = list(masks.values())
    for pair in previous:
        args = pair['proposal']['rule']['args']
        used.update(r['feature'] for r in args)
        if all(r['op'] in _COMPARE for r in args):
            seen.append(pc.and_(*(_mask(data, r) for r in args)))

    def priority(record):
        result = record['result']
        return (-result['effect'], -min(result['selected'], result['reference']), record['proposal']['feature'])

    if uncovered_errors is not None:
        singles = [r for r in singles if pc.any(pc.and_(masks[r['experiment_id']], uncovered_errors)).as_py()]
    singles = sorted(singles, key=priority)
    # Для локализации идём по убыванию эффекта более слабого из двух
    # родителей. Для свободного поиска сначала берём малоизученные признаки.
    if guard is not None:
        from .segment_options import nearest_group
        records, min_group = guard
        history = []
        for r in records:
            if r['status'] == 'completed':
                history.append((_mask(data, r['parameters']['rule']), r['result']['selected'], r['result']['effect']))
    bases = singles if guard is not None else sorted(
        singles, key=lambda r: (r['result']['effect'] <= 0, used[r['proposal']['feature']]))
    for index, base in enumerate(bases):
        rule = base['parameters']['rule']
        ids = [base['experiment_id']]
        groups = seen.copy()
        for other in (singles[:index] if guard is not None else singles):
            candidate = other['parameters']['rule']
            if candidate['feature'] == rule['feature']:
                continue
            group = pc.and_(masks[ids[0]], masks[other['experiment_id']])
            if uncovered_errors is not None and not pc.any(pc.and_(group, uncovered_errors)).as_py():
                continue
            n = pc.sum(group).as_py()
            if (min(n, len(data) - n) < minimum
                    or n >= min(base['result']['selected'], other['result']['selected'])
                    or any(group.equals(old) for old in groups)):
                continue
            if guard is not None:
                if limited_change(nearest_group(group, n, history), min_group, minimum):
                    continue
                return {'feature': rule['feature'], 'segment_ids': [ids[0], other['experiment_id']]}
            groups.append(group)
            ids.append(other['experiment_id'])
            if len(ids) == 4:
                break
        if len(ids) > 1:
            return {'feature': rule['feature'], 'segment_ids': ids}


def next_segment(data, columns, records, closed, minimum, slots, *, errors=None, min_group=50,
                 threshold=None, strategy=STRATEGY):
    """Чередуем одиночные условия и пересечения. Используем только F1."""
    pairs = [r for r in records if r['proposal']['rule'].get('op') == 'and']
    singles = [r for r in records if r['status'] == 'completed'
               and r['parameters']['rule'].get('op') in _COMPARE
               and r['proposal']['feature'] not in closed and r['result']['effect'] is not None]
    tried = {r['proposal']['feature'] for r in records}
    completed = sum(r['status'] == 'completed' for r in records)
    quota = slots // 4
    guided_pairs = strategy == GUIDED
    measured_pairs = sum(r['status'] == 'completed' for r in pairs) if guided_pairs else len(pairs)
    due = measured_pairs < min(quota, (completed + 1) // 4)
    explore = threshold is not None and _explore(r['parameters'] for r in records if r['status'] == 'completed')
    sample = _planning_sample(data, records, errors, threshold, min_group)

    def intersection():
        if guided_pairs:
            # Отказы исключают повторы, но не расходуют места для измерений.
            # При череде отказов не позволяем парам вытеснить одиночные шаги.
            if len(pairs) - measured_pairs >= max(2, quota):
                return None
            if measured_pairs % 2 == 0 and threshold is not None:
                strong = [r for r in singles if r['result']['effect'] > threshold]
                if len(strong) > 1:
                    step = _intersection(data, strong, pairs, minimum, guard=(records, min_group))
                    if step:
                        return step
        # Чередуем поиск за пределами известных групп и локализацию сильных падений.
        if sample is not None and len(pairs) % 2 == 0:
            uncovered_errors = pc.and_(sample[0], errors)
            step = _intersection(data, singles, pairs, minimum, uncovered_errors)
            if step:
                return step
        return _intersection(data, singles, pairs, minimum)

    if due:
        step = intersection()
        if step:
            return step

    def category(name):
        return columns[name].get('categories') is not None or columns[name]['type'] == 'boolean'

    # Не тратим весь бюджет на непрерывные признаки, у которых медиана делит F1 пополам.
    counts = Counter(category(name) for name in tried)
    choices = []
    if strategy not in ('segments-v4', 'segments-v5', STRATEGY, GUIDED):
        raise ValueError('Неизвестная стратегия поиска.')
    guided = threshold is not None and strategy != 'segments-v4'
    measured = {r['proposal']['feature'] for r in singles} if guided else set()
    for name in data.column_names:
        if name in closed or name in tried:
            continue
        if any(data[name].equals(data[previous]) for previous in measured):
            continue
        options = single_choices(data[name], columns[name], minimum)
        if options:
            support = min(options[0]['selected'], options[0]['reference'])
            values, wrong, floor = data[name], errors, min_group
            if explore and sample is not None:
                remaining, wrong, floor = sample
                values = pc.filter(values, remaining)
            if wrong is None:
                signal, focus = 0, []
            elif guided:
                signal, focus = distribution_signal(values, wrong, options, floor, competitive=strategy in (STRATEGY, GUIDED))
            else:
                signal, focus = feature_signal(values, wrong, options, floor)
            choices.append((counts[category(name)], -signal, -support, name, focus))
    if choices:
        *_, name, focus = min(choices, key=lambda item: item[:3])
        return {'feature': name, 'segment_ids': [], **({'focus': focus[:16]} if focus else {})}
    if not due and measured_pairs < quota:
        return intersection()
    if guided_pairs and not due and completed < slots:
        spare = intersection()
        if spare:
            return dict(spare, spare_pair=True)


def segment_task(folder, job, method, feature, ids, passport, catalog, parent=None):
    """Контроллер и исполнитель независимо собирают одно задание из проверенных данных."""
    if not any(m['id'] == method and m['kind'] == 'segment' for m in catalog['methods']):
        raise ValueError('Пересечения применимы только к сегментам.')
    columns = {c['name']: c for c in passport['columns'] if c['role'] == 'feature'}
    if feature not in columns or not isinstance(ids, list) or len(ids) not in (0, 2, 3, 4):
        raise ValueError('Неверный набор исходных условий.')
    payload = {'strategy': 'segments-v3', 'parent': None, 'critic_message': None}
    focus = job.get('focus')
    if focus is not None and (ids or not isinstance(focus, list) or not 1 <= len(focus) <= 16):
        raise ValueError('Неверный набор вариантов для одиночного условия.')
    if parent:
        original = parent['proposal']
        if (ids or original['feature'] != feature or original['method'] != method
                or original['rule'].get('op') not in _COMPARE or original['parent']):
            raise ValueError('Можно уточнить только исходное одиночное условие.')
        payload.update(parent=parent['decision_id'], previous_rule=original['rule'])
        if parent['status'] == 'completed':
            payload['required_source'] = 'experiment:' + parent['experiment_id']
        elif parent['status'] == 'rejected' and parent['critique']['decision'] == 'refine':
            payload.update(critic_message=parent['critic_call_id'], feedback=parent['critique']['feedback'])
        else:
            raise ValueError('Решение не допускает уточнения.')
    if not ids:
        with pq.ParquetFile(folder / 'f1.parquet') as source:
            data = source.read(columns=[feature])
        minimum = planning_minimum(job['policy']['min_group'], job['policy']['search_fraction'], len(data))
        grids = {feature: segment_grid(data[feature], columns[feature])}
        choices = single_choices(data[feature], columns[feature], minimum, parent, grid=grids[feature])
        if focus is not None:
            if any(type(i) is not int or not 0 <= i < len(choices) for i in focus) or len(set(focus)) != len(focus):
                raise ValueError('Неизвестный вариант условия F1.')
            choices = [choices[i] for i in focus]
            ops = {c['rule']['op'] for c in choices}
            payload['error_direction'] = ({'le': 'lower', 'ge': 'higher', 'eq': 'overrepresented_categories'}[
                choices[0]['rule']['op']] if len(ops) == 1 else 'multiple')
        # Ограничиваем размер одного запроса для признаков с большим алфавитом.
        if len(choices) > 16:
            choices = [choices[round(i * (len(choices) - 1) / 15)] for i in range(16)]
    else:
        history = {h['id']: h for h in job['history'] if h['study_id'] == job['id']
                   and h['method'] == method and h['partition'] == 'F1' and h['status'] == 'completed'}
        if any(not isinstance(i, str) or i not in history for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Для пересечения нужны разные завершённые опыты F1.')
        rules = []
        links = []
        for i in ids:
            h = history[i]
            spec = json.loads(h['summary'])['parameters']
            rule = spec['rule']
            if (spec['kind'] != 'segment' or rule.get('op') not in _COMPARE
                    or rule.get('feature') != h['feature'] or h['feature'] not in columns):
                raise ValueError('Ожидалось одиночное условие F1.')
            rules.append(rule)
            links.append({'source': 'experiment:' + i, 'feature': h['feature']})
        if rules[0]['feature'] != feature:
            raise ValueError('Исходный признак не совпал с первым опытом.')
        with pq.ParquetFile(folder / 'f1.parquet') as source:
            data = source.read(columns=list(dict.fromkeys(h['feature'] for h in links)))
        grids = {name: segment_grid(data[name], columns[name]) for name in data.column_names}
        for rule in rules:
            ops, values, _ = grids[rule['feature']]
            if rule['op'] not in ops or rule['value'] not in values:
                raise ValueError('Исходное условие не соответствует квартилям или категориям F1.')
        minimum = planning_minimum(job['policy']['min_group'], job['policy']['search_fraction'], len(data))
        choices = pair_choices(data, rules, minimum)
        if len(choices) != len(ids) - 1:
            raise ValueError('Для пересечения недостаточно строк F1.')
        for choice, link in zip(choices, links[1:], strict=True):
            choice['evidence'] = [links[0]['source'], link['source']]
        payload['links'] = links
    if not choices:
        raise ValueError('Нет условий с достаточным числом строк на F1.')
    if 'threshold' in job['policy']:
        payload['strategy'] = STRATEGY
    if job.get('strategy') in ADAPTIVE:
        from .segment_options import compose, design, guide_pairs, screen
        payload['strategy'] = job['strategy']
        if ids:
            choices = compose(data, columns, grids, minimum, rules, links)
            payload['original_terms'] = rules
        _add_coverage(folder, job, method, choices)
        choices = screen(folder, job, method, choices, minimum, refinement=bool(parent))
        if choices and ids:
            if job['strategy'] == GUIDED:
                choices = guide_pairs(payload, choices, history, job['policy']['threshold'])
            else:
                payload['operands'] = design(choices)
        payload['min_group'] = job['policy']['min_group']
        payload['threshold'] = job['policy']['threshold']
    else:
        _add_coverage(folder, job, method, choices)
    payload['minimum_per_group'] = minimum
    payload['f1_quartiles'] = {name: grid[2] for name, grid in grids.items()}
    payload['choices'] = [dict(choice=i, **choice) for i, choice in enumerate(choices, 1)]
    return payload
