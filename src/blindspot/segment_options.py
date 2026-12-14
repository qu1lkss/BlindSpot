"""Допустимые варианты поисковых гипотез. Работает только с F1."""
import json

import pyarrow.compute as pc
import pyarrow.parquet as pq

from .segment_search import _mask, pair_choices, single_choices
from .segment_reviews import limited_change


def compose(data, columns, grids, minimum, rules, links):
    """Оба порога можно менять независимо. Варианты ограничены паспортом и поддержкой."""
    def variants(original):
        name = original['feature']
        items = single_choices(data[name], columns[name], minimum, grid=grids[name])
        # Сначала оставляем измеренный операнд. Добавляем соседние границы в ту же
        # сторону и альтернативу из другого хвоста или другую категорию.
        others = [v['rule'] for v in items if v['rule'] != original]
        same = [v for v in others if v['op']==original['op']]
        opposite = [v for v in others if v['op']!=original['op']]
        return [original, *(same[:1] + opposite[:1] + same[1:] + opposite[1:])[:2]]

    left = variants(rules[0])
    choices = []
    for other, link in zip(rules[1:],links[1:],strict=True):
        right = variants(other)
        for first in left:
            for option in pair_choices(data, [first,*right], minimum):
                option['evidence'] = [links[0]['source'],link['source']]
                choices.append(option)
    return choices


def nearest_group(current, size, history):
    nearest = None
    for group, count, effect in history:
        overlap = pc.sum(pc.and_(group, current)).as_py()
        if not overlap:
            continue
        removed, added = count - overlap, size - overlap
        similarity = overlap / (count + added)
        if nearest is None or similarity > nearest['similarity']:
            nearest = dict(similarity=similarity, changed_rows=removed+added, added=added,
                           removed=removed, effect=effect)
    return nearest


def screen(folder, job, method, choices, planning_minimum, *, refinement=False):
    """Сравниваем состав групп до обращения к модели. Равный размер ещё не означает совпадение."""
    prior = []
    for item in job['history']:
        if (item['study_id'],item['partition'],item['method'],item['status']) != (job['id'],'F1',method,'completed'):
            continue
        result = json.loads(item['summary'])
        if result['parameters']['kind'] == 'segment':
            prior.append((result['parameters']['rule'],result.get('effect')))
    rejected = job.get('rejected_segments', [])
    rules = [c['rule'] for c in choices] + [rule for rule,_ in prior] + rejected
    names = sorted({term['feature'] for rule in rules for term in rule.get('args',[rule])})
    with pq.ParquetFile(folder/'f1.parquet') as source:
        data = source.read(columns=names)

    def mask(rule):
        return _mask(data,rule).combine_chunks()

    history = []
    for rule, effect in prior:
        group = mask(rule)
        history.append((group, pc.sum(group).as_py(), effect))
    seen = [group for group,_,_ in history] + [mask(rule) for rule in rejected]
    result = []
    for option in choices:
        current = mask(option['rule'])
        if any(current.equals(group) for group in seen):
            continue
        seen.append(current)
        nearest = nearest_group(current, option['selected'], history)
        if nearest:
            option['nearest'] = nearest
        result.append(option)
    # Эвристика новизны F1. Если всё меню отклоняется, оставляем один пример
    # для протокола локального отказа, без платного выбора из заведомых отказов.
    minimum = job['policy']['min_group']
    viable = [item for item in result if not limited_change(item.get('nearest'), minimum, planning_minimum)]
    # Бессмысленно запрашивать оценку результата, если все уточнения будут отклонены.
    return viable if refinement else viable or result[:1]


def design(choices):
    """Идентификаторы относятся к одному заданию. Допускаются только проверенные сочетания."""
    operands = []
    for choice in choices:
        for side, term in zip(('left','right'),choice['rule']['args'],strict=True):
            if term not in operands:
                operands.append(term)
            choice[side] = 1 + operands.index(term)
        choice['pair'] = f"{choice['left']}+{choice['right']}"
    return [dict(id=i, **rule) for i,rule in enumerate(operands,1)]


def guide_pairs(payload, choices, history, threshold):
    """Сохраняем прямые пересечения сильных родителей, чередуя их со свободным выбором."""
    published = [json.loads(item['summary']) for item in history.values()]
    pairs = sum(item['parameters']['rule']['op'] == 'and' for item in published)

    def effect(rule):
        return next((item.get('effect') for item in published if item['parameters']['rule'] == rule), None)

    if pairs % 2 == 0:
        for choice in choices:
            terms = choice['rule']['args']
            if (all(term in payload['original_terms'] for term in terms)
                    and all((effect(term) or 0) > threshold for term in terms)):
                payload['direct_pair'] = True
                choices = [choice]
                break
    operands = design(choices)
    for term in operands:
        value = effect({k:v for k,v in term.items() if k != 'id'})
        if value is not None:
            term['effect_f1'] = value
    payload['operands'] = operands
    return choices
