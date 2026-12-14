"""Стабильный порядок уникальных результатов поиска на F1."""


from functools import lru_cache

from .knowledge import _json
from .storage import StudyError, digest


def ranked(records, limit, *, error_masks=None, threshold=None):
    eligible = [record for record in records if record['status'] == 'completed'
                and record['result']['effect'] is not None]
    eligible.sort(key=lambda record: (-record['result']['effect'],
                                      -min(record['result']['selected'], record['result']['reference']),
                                      _json({key: record['parameters'][key] for key in
                                             ('kind', 'feature', 'rule', 'parameters')})))
    size = min(limit, 20)
    selected = eligible[:size]
    if error_masks is None or threshold is None or size < 2 or len(eligible) <= size:
        return selected

    def mask(record):
        return error_masks[record['experiment_id']]

    # Нельзя заменить сильное правило из-за перекрытия с более слабыми.
    # Удаление с конца сохраняет индексы остальных заменяемых правил.
    covered = 0
    redundant = []
    for i, record in enumerate(selected):
        if record['parameters']['kind'] != 'segment' or record['result']['effect'] <= 0:
            continue
        errors = mask(record)
        if i and not (errors & ~covered):
            redundant.append(i)
        covered |= errors
    for option in eligible[size:]:
        effect = option['result']['effect']
        if not redundant or effect <= 0:
            break
        if option['parameters']['kind'] != 'segment' or not (mask(option) & ~covered):
            continue
        if effect <= threshold < selected[redundant[-1]]['result']['effect']:
            break
        selected.pop(redundant.pop())
        selected.append(option)
        covered |= mask(option)
    return selected


@lru_cache(maxsize=64)
def _error_mask(path, sha256, file_identity):
    """Кэшируем компактную маску между опросами страницы, пока файл не изменился."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if digest(path) != sha256:
        raise StudyError(409, 'integrity_error', 'Изменились прогнозы поискового опыта.')
    with pq.ParquetFile(path) as source:
        table = source.read(columns=['selected', 'truth', 'baseline'])
    wrong = pc.not_equal(table['truth'], table['baseline'])
    hits = pc.and_(wrong, table['selected']).to_numpy()
    return int.from_bytes(np.packbits(hits).tobytes(), 'big')


def for_plan(db, root, study, records, policy):
    """Одинаковое правило для предварительного списка и фиксации плана."""
    limit = policy['max_candidates']
    segments = [r for r in records if r['status'] == 'completed'
                and r['parameters']['kind'] == 'segment' and (r['result']['effect'] or 0) > 0]
    positive = sum(r['status'] == 'completed' and (r['result']['effect'] or 0) > 0 for r in records)
    if limit < 2 or len(segments) < 2 or positive <= limit:
        return ranked(records, limit)
    files = {r['id']: r for r in db.execute(
        "SELECT id, path, sha256 FROM artifact WHERE research_id=? AND kind='search_predictions' AND ready=1",
        (study,))}
    masks = {}
    for record in segments:
        key = record['experiment_id']
        file = files.get(key)
        if file is None or file['sha256'] != record['result']['sha256']:
            raise StudyError(409, 'integrity_error', 'Не найдены исходные прогнозы поискового опыта.')
        path = root / file['path']
        if not path.is_file() or path.is_symlink():
            raise StudyError(409, 'integrity_error', 'Недоступны прогнозы поискового опыта.')
        info = path.stat()
        masks[key] = _error_mask(path, file['sha256'], (info.st_ino, info.st_ctime_ns, info.st_size))
    return ranked(records, limit, error_masks=masks, threshold=policy['threshold'])
