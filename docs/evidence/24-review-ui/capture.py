"""Локальный прогон кредитного или синтетического примера. Ключей API не требуется."""
import argparse
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

import uvicorn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE = ROOT / 'data/portfolio/BlindSpot/credit-default'
PORTFOLIO = ROOT / 'experiments/portfolio'
sys.path[:0] = [str(PORTFOLIO), str(ROOT / 'src'), str(ROOT / 'scripts')]
from control import Planner, digest
from blindspot import baseline, search_queue
from blindspot.baseline_compute import compute_baseline
from blindspot.input_schema import LanguagePolicy
from blindspot.storage import StudyStore


class ScreenRun(Planner):
    uri = 'gpt://offline/offline-simulator'

    def launch(self, *args, **kwargs):
        result = super().launch(*args, **kwargs)
        self.rounds += 1
        if self.rounds == 4:
            wait_for((self.store.directory.parent / 'search-captured').exists)
        return result


def wait_for(ready, seconds=45):
    end = monotonic() + seconds
    while monotonic() < end:
        if value := ready():
            return value
        sleep(.05)
    raise TimeoutError(ready)


def exercise(store, workspace, reference):
    p = ScreenRun()
    p.rounds = 0
    p.store = store
    task = wait_for(lambda: baseline.claim(store))
    p.study = study = task['research_id']
    root = store.versions / study
    p.folder, p.work = root / 'prepared/search', root / 'search-work'
    hidden = root / 'prepared/confirmation'
    sealed = workspace / 'sealed'
    hidden.rename(sealed)
    result = compute_baseline(p.folder, p.work / (task['id'] + '.parquet'))
    baseline.publish(store, study, task['id'], result)
    p.job = wait_for(lambda: search_queue.claim(store))
    p.calls = []
    detail = p.cycle()
    assert detail['search_job']['status'] == 'завершена', detail['search_job']
    done = [r for r in detail['search'] if r['status'] == 'completed']
    assert done
    if reference:
        assert len(done) == len(reference['f1']) == 25
        for item, archived in zip(done, reference['f1']):
            assert item['parameters']['rule'] == archived['rule']
            assert item['result']['effect'] == archived['effect']
        assert len(p.calls) == reference['simulated_calls'] == 11
        print('F1: 25 правил и снижений совпали с контрольным планом.')
    else:
        print('Число измерений F1 на синтетическом наборе', len(done))
    frozen = wait_for(lambda: store.detail(study)['confirmation'])
    assert frozen['opened'] is None and frozen['results'] is None
    selected = [c['id'] for c in frozen['plan']['candidates']]
    assert selected == detail['candidates']
    if reference:
        expected = reference['plans_by_f1_count']['25']
        assert selected == [done[i-1]['experiment_id'] for i in expected]
    sealed.rename(hidden)
    (workspace / 'unsealed').touch()
    print('План:', len(selected), 'условий. До фиксации файла F2 в исследовании не было.')
    wait_for(lambda: store.detail(study)['stage'] == 'итоги')
    results = store.detail(study)['confirmation']['results']
    assert frozen['sha256'] == store.detail(study)['confirmation']['sha256']
    assert [r['candidate_id'] for r in results] == selected
    assert all(r.get('measurements') for r in results)
    print('Исследование', study, 'SHA-256 плана', frozen['sha256'])
    if not reference:
        print('F2: все условия проверены в зафиксированном порядке.')
        return
    with (PORTFOLIO / 'results/groups.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['dataset'] == 'credit-default' and r['arm'] == 'control']
    assert len(results) == len(rows) == 10
    for r, archived in zip(results, rows):
        assert r['status'] == archived['status']
        assert r['measurements']['selected'] == int(archived['rows'])
        assert abs(r['measurements']['effect'] - float(archived['effect'])) < 1e-12
        assert abs(r['lower'] - float(archived['lower'])) < 1e-12
    print('F2: размеры, эффекты, нижние границы и статусы всех 10 строк совпали с эталоном.')


def run(workspace, output, example):
    # Только отдельная БД и тестовый профиль. Возвращает ответы автомат из control.py.
    profiles = workspace / 'profiles'
    profiles.mkdir()
    store = StudyStore(workspace / 'store')
    os.environ.update(BLINDSPOT_ACCESS_MODE='local', BLINDSPOT_DATA=str(store.directory),
                      BLINDSPOT_PROFILES=str(profiles), BLINDSPOT_MODEL_CONFIG=os.devnull)
    from blindspot.api import app
    policy = LanguagePolicy(model_uri=ScreenRun.uri, model_version='test', max_tokens=8192,
                            context_tokens=262144, max_calls=50, retries=0,
                            input_rub_per_1k=.2, output_rub_per_1k=.3)
    (profiles / 'test.json').write_text(json.dumps(dict(language=policy.model_dump(), paid=True, money_limit=150)))
    bundle, reference = ROOT / 'examples/binary', None
    if not example:
        bundle = BUNDLE
        reference = json.loads((PORTFOLIO / 'controls/credit-default.json').read_text())
        for name, checksum in reference['hashes'].items():
            assert digest(bundle / name) == checksum
    node = os.environ.get('NODE', 'node')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        url = 'http://127.0.0.1:' + str(listener.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level='error'))
        thread = Thread(target=server.run, kwargs=dict(sockets=[listener]), daemon=True)
        thread.start()
        try:
            wait_for(lambda: server.started)
            subprocess.run([sys.executable, 'tests/e2e/check_http.py', url], check=True)
            subprocess.run([node, 'tests/e2e/check_browser.cjs', url], check=True, timeout=90)
            # В отличие от check_browser.cjs, отдельный браузер снимков не подменяет ответы API.
            with subprocess.Popen([node, HERE / 'capture.cjs', url, bundle, output, workspace]) as browser:
                try:
                    exercise(store, workspace, reference)
                    if browser.wait(timeout=45) != 0:
                        raise RuntimeError('Ошибка при выполнении сценария в браузере.')
                finally:
                    if browser.poll() is None:
                        browser.terminate()
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def offline(event, args):
    if event == 'socket.connect' and args[1][0] != '127.0.0.1':
        raise AssertionError('Только локальные соединения')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Нужны активные assert.')
    os.chdir(ROOT)
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Новый каталог для снимков')
    parser.add_argument('--example', action='store_true', help='Использовать общедоступный комплект examples/binary')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as d:
        run(Path(d), output, args.example)
