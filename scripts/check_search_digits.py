"""Внешняя проверка планировщика на локальном наборе цифр scikit-learn."""
import argparse
import csv
import hashlib
import sys

import pyarrow as pa
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from check_search_generalization import METHODS, MINIMUM, freeze, evaluate, search, _json


def table(x):
    return pa.table({f'p{i:02d}': col for i, col in enumerate(x.T)})


def trial(x, y, seed):
    train, test, target, label = train_test_split(x, y, train_size=597, random_state=seed, stratify=y)
    a, b, u, v = train_test_split(test, label, train_size=720, random_state=seed + 1, stratify=label)
    data = table(a)
    columns = {name: dict(type='integer', name=name) for name in data.column_names}
    supported = [name for name in data.column_names if search.single_choices(data[name], columns[name], MINIMUM)]
    data = data.select(supported)
    for model in (DecisionTreeClassifier(max_depth=6, random_state=seed), GaussianNB()):
        model.fit(train, target)
        errors = model.predict(a) != u
        plans = {method: freeze(data, columns, errors, seed, method) for method in METHODS}
        frozen = {k: hashlib.sha256(_json(v[0]).encode()).hexdigest() for k, v in plans.items()}
        check = table(b).select(supported)
        held = model.predict(b) != v
        for method, (rules, duplicates) in plans.items():
            result = evaluate(check, held, [], rules)
            yield dict(model=type(model).__name__, seed=seed, method=method, duplicates=duplicates,
                       f1_errors=int(errors.sum()), f2_errors=int(held.sum()), passed=result['passed'],
                       signal=result['signal'], missing=result['missing'], sha256=frozen[method])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=97000)
    args = parser.parse_args()
    x, y = load_digits(return_X_y=True)
    writer = None
    for seed in range(args.start, args.start + 12):
        for row in trial(x.astype('int64'), y, seed):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()
