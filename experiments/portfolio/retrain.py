"""Новый внешний тест для трёх проектов. Запускать в окружении соответствующей модели."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parents[1] / 'data' / 'portfolio'
OUTPUT = PROJECTS / 'BlindSpot'
# Идентификаторы строк сохранены из исходных таблиц UCI.
HISTORY = {
    'credit-default': ('f1ab236', '79c2355'),
    'letter-recognition': ('220e0a5', 'a744cff'),
    'shopper-intent': ('5f5ed32', 'd28d978'),
}
SPLIT_SEED = 271828
FILES = {'model.onnx', 'data.parquet', 'passport.json', 'methods.json', 'policy.json'}


def digest(content):
    return hashlib.sha256(content).hexdigest()


def id_hash(ids):
    return digest(json.dumps(sorted(map(int, ids)), separators=(',', ':')).encode())


def archived(repo, revision, name):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:blindspot/{name}'])


def read_history(repo, frame, ds):
    past = {}
    for rev in HISTORY[repo.name]:
        raw = archived(repo, rev, 'data.parquet')
        audit = pd.read_parquet(io.BytesIO(raw)).set_index('row_id')
        if not audit.index.is_unique or not frame.loc[audit.index].equals(audit):
            raise ValueError(f'{rev} содержит другие наблюдения или идентификаторы')
        past[rev] = dict(rows=len(audit), data_sha256=digest(raw), ids=audit.index,
                         model_sha256=digest(archived(repo, rev, 'model.onnx')))
    previous = PROJECTS / 'Архив' / repo.name
    table = pd.read_parquet(previous / 'data.parquet').set_index('row_id')
    if not table.index.is_unique or not frame.loc[table.index].equals(table):
        raise ValueError('Не удалось сопоставить строки предыдущего комплекта')
    past['previous'] = dict(rows=len(table), data_sha256=digest((previous/'data.parquet').read_bytes()),
                            ids=table.index, model_sha256=digest((previous/'model.onnx').read_bytes()))
    ids = pd.Index(sorted({i for entry in past.values() for i in entry['ids']}))
    return ids, past


def split(repo, frame, ds):
    if not frame.index.is_unique or frame.isna().any().any():
        raise ValueError('Некорректные ID или пропуски')
    excluded, past = read_history(repo, frame, ds)
    # Совпадения проверяем при точности входа ONNX. Метки в ключ не входят.
    features = frame[list(ds.FIELDS)].astype('float32')
    repeated = features.duplicated(keep=False)
    example = json.loads((repo / 'example.json').read_text())
    example_values = np.asarray([example[f] for f in ds.FIELDS], dtype=np.float32)
    known_example = (features.to_numpy() == example_values).all(axis=1)
    eligible = frame.loc[~(repeated | known_example)]
    eligible = eligible.drop(index=excluded, errors='ignore')
    n_test = round(len(frame) * .25)
    n_val = len(frame) - round(len(frame) * .60) - n_test
    _, test = train_test_split(eligible, test_size=n_test, random_state=SPLIT_SEED,
                               stratify=eligible.target)
    pool = frame.loc[~repeated].drop(index=test.index)
    _, validation = train_test_split(pool, test_size=n_val, random_state=SPLIT_SEED + 1,
                                     stratify=pool.target)
    train = frame.drop(index=test.index.union(validation.index)).sample(frac=1, random_state=SPLIT_SEED + 2)
    parts = dict(train=train, validation=validation, test=test)
    if not pd.concat(parts.values()).index.sort_values().equals(frame.index.sort_values()):
        raise ValueError('Разбиение изменило исходный состав строк')
    if not test.index.intersection(excluded).empty:
        raise ValueError('В тест попали строки из прежнего аудита')
    if repeated.loc[test.index.union(validation.index)].any():
        raise ValueError('Дубликаты на границе выборок')
    if any(set(part.target) != set(frame.target) for part in parts.values()):
        raise ValueError('В одной из частей отсутствует класс')
    for entry in past.values():
        entry['overlap_new_test'] = len(entry.pop('ids').intersection(test.index))
    info = dict(rows={k: len(v) for k,v in parts.items()}, ids_sha256={k: id_hash(v.index) for k,v in parts.items()},
                eligible=len(eligible), duplicate_feature_rows_in_train=int(repeated.sum()),
                past_blindspot_overlap=len(test.index.intersection(excluded)),
                previous=past, split_seed=SPLIT_SEED, estimator_seed=ds.SEED, blindspot_seed=SPLIT_SEED + 3)
    return train, validation, test, info


def build(name, upload_root, records):
    repo = PROJECTS / name
    sys.path.insert(0, str(repo))
    import dataset as ds
    import export
    import train as pipeline
    if ds.PROJECT != name or ds.SEED != 42 or not (repo/'raw/source.zip').is_file():
        raise ValueError('Проверь исходный проект, seed и локальный архив UCI')
    dest, result = upload_root / name, records / name
    if dest.exists() or result.exists():
        raise FileExistsError('Для повторной сборки укажи свободные каталоги --output и --records')
    frame = ds.load_data()
    train, validation, test, info = split(repo, frame, ds)
    print(name, info['rows'], 'eligible', info['eligible'], flush=True)

    def fit(part):
        model = pipeline.forest(class_weight='balanced') if name == 'shopper-intent' else pipeline.build_model()
        x = part[list(ds.FIELDS)].to_numpy(dtype=np.float32)
        return model.fit(x, part.target.to_numpy())

    validated = fit(train)
    y = validation.target.to_numpy()
    labels = validated.predict(validation[list(ds.FIELDS)].to_numpy(dtype=np.float32))
    info['validation'] = dict(correct=int((labels == y).sum()), accuracy=accuracy_score(y,labels),
                              macro_f1=f1_score(y,labels,average='macro'))
    development = pd.concat([train, validation])
    final = fit(development)
    info['final_fit_rows'] = len(development)
    info['estimator'] = type(final[-1]).__name__
    if name == 'letter-recognition':
        info['epochs'] = dict(validation=validated[-1].n_iter_, final=final[-1].n_iter_)
    info['source_sha256'] = ds.SHA256
    info['code'] = {p.name:digest(p.read_bytes()) for p in
                    (repo/'train.py',repo/'dataset.py',repo/'export.py',Path(__file__))}
    upload_root.mkdir(exist_ok=True, parents=True)
    records.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=upload_root) as work:
        bundle = Path(work) / 'bundle'
        export.BUNDLE = bundle
        export.POLICY = dict(export.POLICY, search_experiments=26, max_experiments=36,
                             max_candidates=10, confirmation_experiments=10, seed=SPLIT_SEED + 3)
        # Внутри export сверяются метки и вероятности sklearn и ONNX только на development.
        export.export(final, frame, development, test)
        passport = json.loads((bundle/'passport.json').read_text())
        records_meta = passport['provenance']
        for key, file in [('model','model.onnx'), ('methods','methods.json'), ('policy','policy.json')]:
            records_meta[key]['version'] = digest((bundle/file).read_bytes())
        records_meta['passport']['version'] = digest(json.dumps(passport['columns'],sort_keys=True).encode())
        records_meta['model']['source'] += f' · retrain.py · split_seed={SPLIT_SEED}'
        records_meta['policy']['source'] = f'{name} / retrain.py'
        records_meta['passport']['source'] += ' · retrain.py'
        export.save_json(bundle/'passport.json', passport)
        if {p.name for p in bundle.iterdir()} != FILES or not test.equals(
                pd.read_parquet(bundle/'data.parquet').set_index('row_id')):
            raise ValueError('Ошибка экспорта комплекта')
        info['bundle_sha256'] = {k:digest((bundle/k).read_bytes()) for k in sorted(FILES)}
        if any(info['bundle_sha256']['model.onnx']==p['model_sha256'] for p in info['previous'].values()):
            raise ValueError('Модель совпала с архивной')
        result.mkdir()
        export.save_json(result/'training.json', info)
        bundle.rename(dest)
    print(name, info['validation'], 'final_fit', len(development), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', choices=HISTORY)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--records', type=Path, default=HERE/'records')
    args = parser.parse_args()
    build(args.project, args.output.resolve(), args.records.resolve())
