"""Стабильный порядок уникальных результатов поиска на F1."""


from .knowledge import _json


def ranked(records, limit):
    eligible = [record for record in records if record['status'] == 'completed'
                and record['result']['effect'] is not None]
    eligible.sort(key=lambda record: (-record['result']['effect'],
                                      -min(record['result']['selected'], record['result']['reference']),
                                      _json({key: record['parameters'][key] for key in
                                             ('kind', 'feature', 'rule', 'parameters')})))
    return eligible[:min(limit, 20)]
