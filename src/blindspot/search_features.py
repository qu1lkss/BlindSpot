"""Выбор начального признака по паспорту, методике и поисковой выборке F1."""
import json

import pyarrow.compute as pc
import pyarrow.parquet as pq


_NUMERIC_COMPARISONS = {'le': pc.less_equal, 'ge': pc.greater_equal, 'eq': pc.equal}


def search_materials(folder):
    passport = json.loads((folder / 'passport.json').read_text(encoding='utf-8-sig'))
    catalog = json.loads((folder / 'methods.json').read_text(encoding='utf-8-sig'))
    return passport, catalog


def _categories(descriptor):
    categories = descriptor.get('categories')
    if descriptor['type'] == 'boolean' and categories is None:
        return [False, True]
    return categories


def segment_grid(column, descriptor):
    """Допустимые операции, значения и исходные квартили F1 до удаления повторов."""
    categories = _categories(descriptor)
    if categories is not None:
        observed = set(pc.unique(column).to_pylist())
        return ['eq'], [value for value in categories if value in observed], None
    if len(column) == column.null_count:
        return [], [], {}
    integer = descriptor['type'] == 'integer'
    interpolation = 'nearest' if integer else 'linear'
    quantiles = pc.quantile(column, q=[.25, .5, .75], interpolation=interpolation).to_pylist()
    values = list(dict.fromkeys(quantiles))
    operators = ['le', 'ge']
    # У линейно интерполированного порога может не быть ни одной равной ему строки.
    if integer or all(pc.any(pc.equal(column, value)).as_py() for value in values):
        operators.append('eq')
    return operators, values, dict(zip(('p25', 'p50', 'p75'), quantiles, strict=True))


def segment_options(column, descriptor):
    return segment_grid(column, descriptor)[:2]


def _segment_support(column, descriptor):
    if _categories(descriptor) is not None:
        counts = pc.value_counts(column.drop_null()).field('counts').to_pylist()
    else:
        operators, values = segment_options(column, descriptor)
        counts = (pc.sum(_NUMERIC_COMPARISONS[op](column, value)).as_py()
                  for value in values for op in operators)
    return max((min(count, len(column) - count) for count in counts), default=0)


def _allows_mutation(descriptor, method):
    if not descriptor.get('mutable') or not descriptor.get('label_condition'):
        return False
    if method['kind'] == 'noise':
        parameter, limit = 'amplitude', 'noise_abs_max'
    else:
        parameter, limit = 'fraction', 'missing_probability_max'
    maximum = (descriptor.get('mutation') or {}).get(limit)
    bounds = method['ranges'].get(parameter)
    return (maximum is not None and bounds is not None and bounds[1] > 0
            and bounds[0] <= maximum and set(method['parameters']) == {parameter})


def starting_feature(folder, passport, catalog, method_id, history=()):
    method = next((entry for entry in catalog['methods'] if entry['id'] == method_id), None)
    if method is None:
        raise ValueError('Выбранная методика отсутствует в текущей версии.')
    columns = {entry['name']: entry for entry in passport['columns']}
    # Уточнение задаёт признак явно. Новую гипотезу начинаем на другом признаке.
    tested = {entry['feature'] for entry in history if entry['method'] == method_id
              and entry['partition'] == 'F1' and entry['status'] == 'completed'}
    segment = method['kind'] == 'segment'
    best_name, best_score = None, 0
    with pq.ParquetFile(folder / 'f1.parquet') as source:
        maximum = source.metadata.num_rows // 2 if segment else source.metadata.num_rows
        for name in passport['features']:
            if name in tested:
                continue
            descriptor = columns[name]
            if not segment and not _allows_mutation(descriptor, method):
                continue
            column = source.read(columns=[name])[name]
            score = _segment_support(column, descriptor) if segment else len(column) - column.null_count
            if score > best_score:
                best_name, best_score = name, score
                if best_score == maximum:
                    break
    return best_name
