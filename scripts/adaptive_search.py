"""Выполнить поисковый опыт на F1 и уточнить его условие по результату."""
import argparse
import json

from search_worker import launch


DEFAULT_QUERY = 'Качество сегмента и размер группы на F1'


def run(study, project, feature=None, query=DEFAULT_QUERY, parent=None, rounds=None):
    limit = rounds if rounds is not None else (1 if parent else 2)
    if limit < 1:
        raise ValueError('Число раундов должно быть положительным.')
    results = []
    for _ in range(limit):
        task = {'method': 'segment', 'feature': feature, 'query': query}
        if parent:
            task['parent'] = parent
        result = launch(study, project, action='agents', extra=task)
        results.append(result)
        revise = result['status'] == 'rejected' and result['critique']['decision'] == 'refine'
        if result['status'] != 'completed' and not revise:
            break
        parent = result['decision_id']
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--project', default='blindspot')
    parser.add_argument('--feature', help='Явно задать признак. По умолчанию программа выбирает его на F1.')
    parser.add_argument('--query', default=DEFAULT_QUERY)
    parser.add_argument('--parent', help='Продолжить от сохранённого решения допуска')
    parser.add_argument('--rounds', type=int, help='Максимум раундов с учётом квот регламента')
    args = parser.parse_args()
    print(json.dumps(run(args.study, args.project, args.feature, args.query, args.parent, args.rounds),
                     ensure_ascii=False, indent=2))
