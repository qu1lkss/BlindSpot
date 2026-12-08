"""Выполнить поисковый опыт на F1 и уточнить его условие по результату."""
import argparse
import json

from search_worker import launch


DEFAULT_QUERY = 'Качество сегмента и размер группы на F1'


def run(study, project, feature=None, query=DEFAULT_QUERY, parent=None):
    task = {'method': 'segment', 'feature': feature, 'query': query}
    if parent:
        return [launch(study, project, action='agents', extra={**task, 'parent': parent})]
    first = launch(study, project, action='agents', extra=task)
    if first['status'] != 'completed':
        return [first]
    second = launch(study, project, action='agents',
                    extra={**task, 'parent': first['decision_id']})
    return [first, second]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--project', default='blindspot')
    parser.add_argument('--feature', help='Явно задать признак. По умолчанию программа выбирает его на F1.')
    parser.add_argument('--query', default=DEFAULT_QUERY)
    parser.add_argument('--parent', help='Продолжить от сохранённого решения допуска')
    args = parser.parse_args()
    print(json.dumps(run(args.study, args.project, args.feature, args.query, args.parent),
                     ensure_ascii=False, indent=2))
