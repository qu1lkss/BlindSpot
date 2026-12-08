"""Запросить гипотезу и проверку Критика через диспетчер Yandex AI Studio."""
import argparse
import json
from search_worker import launch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('id')
parser.add_argument('--project', default='blindspot')
parser.add_argument('--method', required=True)
parser.add_argument('--feature', help='Явно задать признак. По умолчанию программа выбирает его на F1.')
parser.add_argument('--query', default='Ограничения признака и качество F1')
args = parser.parse_args()
print(json.dumps(launch(args.id, args.project, action='agents', extra={
    'method': args.method, 'feature': args.feature, 'query': args.query,
}), ensure_ascii=False, indent=2))
