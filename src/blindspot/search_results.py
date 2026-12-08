"""Контроллер проверяет и публикует результат поискового опыта."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from uuid import UUID

from .knowledge import _json
from .storage import StudyStore, digest


def install(db):
    db.execute('''CREATE TABLE IF NOT EXISTS search_receipt (
        research_id TEXT REFERENCES research(id), id TEXT, record TEXT NOT NULL,
        PRIMARY KEY(research_id,id))''')


def publish(store, study, decision_id):
    study, decision_id = str(UUID(study)), str(UUID(decision_id))
    with store.connection() as db:
        previous=db.execute('SELECT record FROM search_receipt WHERE research_id=? AND id=?',(study,decision_id)).fetchone()
        if previous:
            return json.loads(previous[0])
    from .isolation import search_spec
    job=search_spec(store,study)
    root=store.versions/study
    with closing(sqlite3.connect((root/'search-work/search.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        saved=db.execute('SELECT record FROM admission WHERE id=?',(decision_id,)).fetchone()
        reserve=db.execute('SELECT id,parameters,status,result FROM search_experiment WHERE decision_id=?',(decision_id,)).fetchone()
    if not saved:
        raise ValueError('Решение допуска не найдено.')
    record=json.loads(saved[0])
    if record['context'].get('study_id')!=study or record['status'] not in ('completed','error','rejected'):
        raise ValueError('Результат не завершён или относится к другой версии.')
    if record['experiment_id']:
        if (reserve is None or reserve[0]!=record['experiment_id'] or
            json.loads(reserve[1])!=record['parameters'] or reserve[2]!=record['status'] or
            json.loads(reserve[3])!=record.get('result') or record['parameters']['seed']!=job['policy']['seed'] or
            record['parameters']['experiment_id']!=record['experiment_id']):
            raise ValueError('Параметры результата расходятся с резервом опыта или регламентом.')
    metrics=[]; file=None
    if record['status']=='completed':
        import pyarrow.parquet as pq
        from .admission import check
        from .experiment_compute import matches
        from .statistics import metric_rows
        folder=root/'prepared/search'
        passport=json.loads((folder/'passport.json').read_text())
        catalog=json.loads((folder/'methods.json').read_text(encoding='utf-8-sig'))
        admitted,_=check(record['proposal'],record['critique'],record['context'],passport,catalog)
        if any(record['parameters'][key]!=value for key,value in admitted.items()):
            raise ValueError('Фактические параметры расходятся с допуском.')
        name=str(UUID(record['experiment_id']))+'.parquet'
        if record['result']['file']!=name:
            raise ValueError('Неверное имя файла опыта.')
        file=root/'search-work'/name
        target=root/'search'/name
        if not file.exists() and target.exists():
            file=target
        if file.is_symlink() or digest(file)!=record['result']['sha256']:
            raise ValueError('Контрольная сумма результата расходится.')
        source=pq.read_table(folder/'f1.parquet'); output=pq.read_table(file)
        roles={c['role']:c['name'] for c in passport['columns']}
        if (output.column_names!=['row_id','truth','baseline','prediction','selected'] or
            not output['row_id'].equals(source[roles['id']]) or not output['truth'].equals(source[roles['target']])):
            raise ValueError('Строки результата расходятся с F1.')
        selected=output['selected'].to_pylist()
        expected=[matches(admitted['rule'],row) for row in source.to_pylist()] if admitted['kind']=='segment' else [True]*len(source)
        if selected!=expected:
            raise ValueError('Маска сегмента не совпадает с правилом.')
        with store.connection() as db:
            base=db.execute("SELECT path,sha256 FROM artifact WHERE research_id=? AND kind='predictions' AND ready=1",(study,)).fetchone()
        if base is None or digest(root/base['path'])!=base['sha256'] or not output['baseline'].equals(pq.read_table(root/base['path'])['prediction']):
            raise ValueError('Исходные прогнозы не совпадают с базовым опытом.')
        truth=output['truth'].to_pylist(); prediction=output['prediction'].to_pylist(); baseline=output['baseline'].to_pylist()
        if any(type(p) is not type(passport['classes'][0]) or p not in passport['classes'] for p in prediction):
            raise ValueError('Неизвестный класс в результате.')
        if admitted['kind']=='segment' and prediction!=baseline:
            raise ValueError('Отбор строк не должен менять предсказания.')
        left=[i for i,v in enumerate(selected) if v]
        right=[i for i,v in enumerate(selected) if not v] if admitted['kind']=='segment' else left
        effect=(sum(truth[i]==baseline[i] for i in right)/len(right)-sum(truth[i]==prediction[i] for i in left)/len(left)) if left and right else None
        metrics=metric_rows([truth[i] for i in left],[prediction[i] for i in left],passport['classes']) if left else [
            {'metric':m,'value':None,'reason':'Пустой сегмент.','actual':'','predicted':''} for m in ('accuracy','macro_f1')]
        result=record['result']
        if 'reference_accuracy' in result:
            reference_accuracy = sum(truth[i] == baseline[i] for i in right) / len(right) if right else None
            if reference_accuracy != result['reference_accuracy']:
                raise ValueError('Точность группы сравнения расходится с прогнозами.')
        if (result['rows'],result['selected'],result['reference'],result['effect'],result['measurements'])!=(len(source),len(left),len(right),effect,metrics):
            raise ValueError('Измерения не совпадают с сохранёнными предсказаниями.')
    with store.connection(write=True) as db:
        previous=db.execute('SELECT record FROM search_receipt WHERE research_id=? AND id=?',(study,decision_id)).fetchone()
        if previous:
            return json.loads(previous[0])
        store.check_state(store.row(db,study),store.row(db,study)['revision'],{'поиск'})
        model = job['policy'].get('language') or {}
        if model.get('transport') == 'yandex_ai_studio':
            from .model_budget import bind_decision
            bind_decision(db, study, record)
        if record['experiment_id']:
            task=str(UUID(record['experiment_id'])); spec=record['parameters']
            db.execute('INSERT INTO experiment VALUES (?,?,?,?,?,?,?,?,?,?)',
                       (study,task,'search','сохранён' if record['status']=='completed' else 'ошибка',
                        record['created'],spec['deadline'],record['created']+record['elapsed'],record.get('reason'),
                        record.get('result',{}).get('rows'),spec['seed']))
            if file:
                target.parent.mkdir(exist_ok=True)
                if file!=target:
                    file.replace(target)
                db.execute("INSERT INTO artifact(research_id,id,kind,path,sha256,access,ready) VALUES (?,?,'search_predictions',?,?,'controller',1)",
                           (study,task,str(target.relative_to(root)),record['result']['sha256']))
                db.executemany("INSERT INTO measurement VALUES (?,?,?,'F1',?,?,?,?)",
                               [(study,task,m['metric'],m['actual'],m['predicted'],m['value'],m['reason']) for m in metrics])
                db.execute("INSERT INTO measurement VALUES (?,?,'effect','F1','','',?,?)",
                           (study,task,record['result']['effect'],record['result']['reason']))
        db.execute('INSERT INTO search_receipt VALUES (?,?,?)',(study,decision_id,_json(record)))
        db.execute('UPDATE research SET revision=revision+1 WHERE id=?',(study,))
    return record


def snapshot(db, study):
    return [json.loads(row[0]) for row in db.execute('SELECT record FROM search_receipt WHERE research_id=? ORDER BY rowid',(study,))]


def history(store, study):
    result=[]
    with store.connection() as db:
        for record in snapshot(db,study):
            if record['status']!='completed':
                continue
            experiment=record['experiment_id']
            artifact=db.execute('SELECT path,sha256 FROM artifact WHERE research_id=? AND id=? AND ready=1',(study,experiment)).fetchone()
            if artifact is None:
                raise ValueError('Не найден файл опубликованного опыта.')
            if digest(store.versions/study/artifact['path'])!=artifact['sha256']:
                raise ValueError('Изменился сохранённый поисковый опыт.')
            summary={k:record['result'][k] for k in ('rows','selected','reference','effect')}
            summary['parameters']=record['parameters']
            summary['measurements']=record['result']['measurements']
            result.append({'study_id':study,'partition':'F1','status':'completed','id':experiment,
                           'version':artifact['sha256'],'method':record['proposal']['method'],
                           'feature':record['proposal']['feature'],'origin':artifact['path'],'summary':_json(summary)})
    return result


def recover(store, study):
    path=store.versions/str(UUID(study))/'search-work/search.sqlite3'
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='admission'").fetchone():
            return []
        records=[json.loads(row[0]) for row in db.execute('SELECT record FROM admission ORDER BY rowid')]
    with store.connection() as db:
        known={r[0] for r in db.execute('SELECT id FROM search_receipt WHERE research_id=?',(study,))}
    return [publish(store,study,r['decision_id']) for r in records
            if r['decision_id'] not in known and r['status'] in ('completed','error','rejected')]


if __name__=='__main__':
    store=StudyStore(Path(os.environ['BLINDSPOT_DATA']))
    print(_json(recover(store,sys.argv[1]) if sys.argv[2]=='recover' else publish(store,sys.argv[1],sys.argv[2])))
