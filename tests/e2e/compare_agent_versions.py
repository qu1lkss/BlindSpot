"""Сравнение версий при выборе первого разрешённого варианта. Сеть отключена."""
import csv
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

import check_search_offline as test
from blindspot.adapters.base import open_model, predict
from blindspot.experiment_compute import matches


def report(store,study):
    book = test.journal(store,study)
    conf = book['confirmation']
    assert conf['opened'] and conf['results']
    path = store.versions/study/'prepared'
    folder = path/'search'
    passport = json.loads((folder/'passport.json').read_bytes())
    rows = pq.read_table(path/'confirmation/f2.parquet').to_pylist()
    target = next(c['name'] for c in passport['columns'] if c['role']=='target')
    predicted = predict(open_model(folder/'model.onnx',passport),passport,rows)
    errors = {i for i,(row,y) in enumerate(zip(rows,predicted,strict=True)) if row[target]!=y}
    covered, seen, left, expected = set(), set(), 100, 0.
    for item in conf['results']:
        group = {i for i,row in enumerate(rows) if matches(item['spec']['rule'],row)}
        assert len(group)==item['measurements']['selected']
        if item['status']=='подтверждено':
            covered |= group
        unseen = group - seen
        if left and unseen:
            n = min(left,len(unseen))
            expected += n * len(unseen & errors)/len(unseen)
            left -= n
        seen |= group
    return dict(errors_100=round(expected,2), confirmed_rows=len(covered),
                confirmed_errors=len(errors & covered), total_errors=len(errors))


def main():
    def offline(event,_):
        if event in ('socket.connect','socket.getaddrinfo'):
            raise AssertionError('Доступ к сети закрыт')
    sys.addaudithook(offline)
    os.environ['BLINDSPOT_PROFILES'] = os.devnull
    original = test.package
    writer = None
    for model,bundle in [('adult',test.ROOT/'experiments/adult-llm/blindspot')]+[(m,None) for m in test.MODELS]:
        for version in ('segments-v6','segments-v7'):
            extra = {}
            def inspect(store,study):
                extra.update(report(store,study))
                return original(store,study)
            with patch.object(test,'package',inspect):
                result = test.check(model,'first',42,version,bundle=bundle)
            assert extra
            row = dict(strategy=version,**result,**extra)
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
