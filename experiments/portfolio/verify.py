"""Проверка загрузки во временном хранилище BlindSpot без оценки F2."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from blindspot.confirmation import origin_key
from blindspot.segment_reviews import GUIDED
from blindspot.inspection import inspect_inputs
from blindspot.storage import StudyStore, digest
from blindspot.versions import prepare_version

HERE = Path(__file__).resolve().parent
PORTFOLIO = HERE.parents[1] / 'data' / 'portfolio'
EXPECTED = {'credit-default': (4500, 3000), 'letter-recognition': (2800, 1867),
            'shopper-intent': (1849, 1233)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def vectors(table, fields):
    # Ровно в той точности, в которой группы видит модель.
    return set(map(tuple, np.column_stack([table[col].to_numpy() for col in fields]).astype('float32')))


def verify(name, sizes):
    root = PORTFOLIO / 'BlindSpot' / name
    train = read(HERE/'records'/name/'training.json')
    control = read(HERE/'controls'/f'{name}.json')
    hashes = {p.name:digest(p) for p in root.iterdir() if not p.name.startswith('.')}
    check(len(hashes)==5 and hashes==control['hashes']==train['bundle_sha256'], 'Состав или хеши файлов изменились')
    check(digest(HERE/'retrain.py')==train['code']['retrain.py'], 'Изменилась процедура обучения')
    for source in ('dataset.py','export.py','train.py'):
        check(digest(PORTFOLIO/name/source)==train['code'][source], source)
    policy = read(root/'policy.json')
    check(policy['paid'] is False and policy['language'] is None, 'Регламент содержит подключение к модели')
    check((policy['search_experiments'], policy['max_experiments'], policy['max_candidates'],
           policy['confirmation_experiments']) == (26, 36, 10, 10), 'Изменились лимиты')
    passport = read(root/'passport.json')
    source = passport['provenance']['data']
    check(source['version']==train['source_sha256'], 'Изменился источник')
    table = pq.read_table(root/'data.parquet')
    ids = set(table['row_id'].to_pylist())
    check(len(ids)==len(table)==sum(sizes), 'Размер внешнего теста или уникальность ID')
    check(hashlib.sha256(json.dumps(sorted(ids),separators=(',',':')).encode()).hexdigest()
          ==train['ids_sha256']['test'], 'Состав теста')
    features = vectors(table, passport['features'])
    check(len(features)==len(table), 'Повторы по признакам в новом тесте')
    prior = set()
    for revision, entry in train['previous'].items():
        def archived(filename):
            if revision == 'previous':
                return (PORTFOLIO/'Архив'/name/filename).read_bytes()
            return subprocess.check_output(['git','-C',str(PORTFOLIO/name),'show',
                                            f'{revision}:blindspot/{filename}'])
        raw = archived('data.parquet')
        check(hashlib.sha256(raw).hexdigest()==entry['data_sha256'], 'Архив теста')
        check(origin_key(json.loads(archived('passport.json'))['provenance']['data'])==origin_key(source),
              'Изменились автор или источник')
        old = pq.read_table(io.BytesIO(raw))
        prior.update(old['row_id'].to_pylist())
        check(not vectors(old, passport['features']).intersection(features), 'Повтор старых признаков')
        check(hashes['model.onnx']!=hashlib.sha256(archived('model.onnx')).hexdigest(), 'Старые веса')
    check(ids.isdisjoint(prior), 'Пересечение со старыми ID')
    with TemporaryDirectory() as work:
        tmp = Path(work)
        store = StudyStore(tmp/'store')
        store.initialize()
        inputs = tmp/'inputs'
        inputs.mkdir()
        for filename in hashes:
            shutil.copyfile(root/filename, inputs/filename)
        sid = store.create(inputs, hashes, 'upload')['id']
        report = store.validate(sid,0,'check',inspect_inputs)
        check(report['valid'], report['errors'])
        with store.connection(write=True) as db:
            # Более строгая имитация архива. Считаем раскрытыми все прежние F1 и F2.
            db.executemany('INSERT INTO disclosed_row(origin,row_id,research_id) VALUES (?,?,?)',
                           [(origin_key(source),json.dumps(i),sid) for i in sorted(prior)])
        prepare_version(store,sid,1,'prepare')
        prepared = store.versions/sid/'prepared'
        split = read(prepared/'split.json')
        f1, f2 = set(split['f1_ids']), set(split['f2_ids'])
        check((len(f1),len(f2))==sizes and not f1 & f2 and f1 | f2==ids, 'Разделение F1 и F2')
        check(digest(prepared/'search/f1.parquet')==control['f1_sha256'], 'F1 отличается от контроля')
    n = len(control['f1'])
    check(n==25 and not control['f2_opened'] and control['strategy']==GUIDED, 'Контрольный поиск')
    for i in range(1,n+1):
        plan = control['plans_by_f1_count'][str(i)]
        check(len(set(plan))==len(plan)==min(i,10) and min(plan)>=1 and max(plan)<=i, 'Префикс плана')
    print(f'{name}  F1={len(f1)}  F2={len(f2)}  old IDs excluded={len(prior)}  plans={n}  OK')


if __name__ == '__main__':
    for name, sizes in EXPECTED.items():
        verify(name, sizes)
