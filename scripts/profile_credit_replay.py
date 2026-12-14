"""Локальная стоимость одинакового воспроизведения правил через штатный вычислитель."""
import argparse
import csv
import json
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pyarrow.parquet as pq

from compare_credit import ROOT, SEED, as_rule, digest, fingerprint, require, save
from blindspot.datasets import split_rows
from blindspot.experiment_compute import compute_experiment


def worker(prepared, name, out):
    plans = json.loads((out/'plans.json').read_bytes())
    duration = {}
    with TemporaryDirectory() as folder:
        for phase in ('f1', 'f2'):
            with (out/f'{phase}.csv').open(encoding='utf-8') as stream:
                reference = [row for row in csv.DictReader(stream) if row['strategy'] == name]
            rows = plans[phase][name]
            start = time.perf_counter()
            for number, (key, expected) in enumerate(zip(rows, reference, strict=True)):
                spec = dict(kind='segment', feature=key[0], rule=as_rule(key), seed=SEED,
                            experiment_id=f'{phase}-{number}', deadline=time.time() + 120)
                actual = compute_experiment(prepared, Path(folder), spec, data_path=prepared/f'{phase}.parquet')
                for field in ('selected', 'reference', 'effect', 'reference_accuracy'):
                    require(actual[field] == float(expected[field]), f'{name} {phase} {key} {field}')
            duration[phase] = round(time.perf_counter() - start, 5)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    duration['peak_mib'] = round(peak / (1024**2 if sys.platform == 'darwin' else 1024), 2)
    print(json.dumps(duration))


def benchmark(args):
    bundle, out = args.bundle, args.out
    plans = json.loads((out/'plans.json').read_bytes())
    summary = json.loads((out/'summary.json').read_bytes())
    require(fingerprint(plans) == summary['plans_sha256'], 'Неверный план')
    require(digest(bundle/'model.onnx') == plans['model_sha256'] and
            digest(bundle/'data.parquet') == summary['data_sha256'], 'Проверьте модель и данные')
    table = pq.ParquetFile(bundle/'data.parquet').read()
    passport = json.loads((bundle/'passport.json').read_bytes())
    names = list(plans['f1'])
    samples = {name: [] for name in names}
    with TemporaryDirectory() as folder:
        prepared = Path(folder)
        for file in ('model.onnx', 'passport.json'):
            (prepared/file).write_bytes((bundle/file).read_bytes())
        for phase, rows in zip(('f1', 'f2'), split_rows(table, passport, SEED), strict=True):
            pq.write_table(table.take(rows), prepared/f'{phase}.parquet')
        # Каждый повтор запускаем в новом процессе. Чередуем порядок стратегий.
        for run in range(args.repeats):
            for name in names[run % len(names):] + names[:run % len(names)]:
                result = subprocess.check_output([sys.executable, '-B', __file__, '--out', str(out),
                                                  '--worker', str(prepared), name], text=True)
                samples[name].append(json.loads(result))
    medians = {}
    for name, group in samples.items():
        medians[name] = dict(f1_seconds=statistics.median(x['f1'] for x in group),
                             f2_seconds=statistics.median(x['f2'] for x in group),
                             total_seconds=round(statistics.median(x['f1'] + x['f2'] for x in group), 5),
                             peak_mib=statistics.median(x['peak_mib'] for x in group))
    save(out/'replay.json', dict(plans_sha256=fingerprint(plans), python=platform.python_version(),
                                 system=platform.system(), machine=platform.machine(), llm_calls=0,
                                 repetitions=args.repeats, medians=medians, samples=samples))
    print(json.dumps(medians, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT/'data/portfolio/credit-default/blindspot')
    parser.add_argument('--out', type=Path, default=ROOT/'tmp/credit-comparison')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(Path(args.worker[0]), args.worker[1], args.out)
    elif args.repeats < 1:
        parser.error('Нужен хотя бы один повтор')
    else:
        benchmark(args)
