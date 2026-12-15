"""Временный экземпляр BlindSpot для очного показа без доступа к AI Studio."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from unittest.mock import patch
from uuid import UUID

import uvicorn
from fastapi.responses import JSONResponse, Response

from capture import HERE, ROOT, BUNDLE, PORTFOLIO, Planner, ScreenRun, LanguagePolicy, StudyStore
from capture import digest, baseline, compute_baseline, search_queue, wait_for
from blindspot import agent_models
import dispatch_jobs


EXAMPLE = {
    'data.csv': '98f5ba3184b8bcedb40088dc417058f1bc1c86137dc5ee962994573c060ec238',
    'model.onnx': '27a6afc1d6b39872483ff5881e15ffb92a055e84b2f4cf9263ca732e5f4f7438',
    'methods.json': 'ab365ba96dc5896732c434cba3eea76db216505f69da24adcc7edc266602a2a2',
    'policy.json': '77f7776be626160d8dc06a69cda22827bc9cf956c186f57f9be87ff8925b5644',
    'passport.json': 'b46719de95e4781a07717172331d9ff1ab563d87ed0e4260b5ff22c34dfa87b9',
}


def bundles():
    credit = json.loads((PORTFOLIO / 'controls/credit-default.json').read_text())['hashes']
    found = {}
    for name, path, hashes in [('example', ROOT / 'examples/binary', EXAMPLE), ('credit', BUNDLE, credit)]:
        if all((path / f).is_file() and digest(path / f) == expected for f, expected in hashes.items()):
            found[name] = (path, hashes)
        elif name == 'credit':
            print('Кредитный комплект отсутствует или изменён. Доступен только учебный пример.')
        else:
            raise RuntimeError('Файлы examples/binary не прошли проверку SHA-256.')
    return found


def local_app(workspace, key, allowed):
    # Временная конфигурация задаётся до импорта приложения.
    profiles = workspace / 'profiles'
    profiles.mkdir()
    store = StudyStore(workspace / 'store')
    os.environ.update(BLINDSPOT_ACCESS_MODE='local', BLINDSPOT_DATA=str(store.directory),
                      BLINDSPOT_PROFILES=str(profiles), BLINDSPOT_MODEL_CONFIG=os.devnull,
                      BLINDSPOT_ACCOUNTS=str(workspace / 'unused'))
    from blindspot.api import app
    language = LanguagePolicy(model_uri=ScreenRun.uri, model_version='test', max_tokens=8192,
                              context_tokens=262144, max_calls=50, retries=0,
                              input_rub_per_1k=.2, output_rub_per_1k=.3)
    # Генерация полностью локальна. Поля тарифа нужны валидатору регламента.
    (profiles / 'demo.json').write_text(json.dumps(dict(language=language.model_dump(), paid=True, money_limit=150)))
    profile, = agent_models.available_profiles(profiles)

    @app.middleware('http')
    async def guard(request, call_next):
        if not secrets.compare_digest(request.headers.get('X-BlindSpot-Demo', ''), key):
            return Response(status_code=403)
        path = request.url.path
        if request.method == 'POST' and path == '/studies':
            # Проверяем файлы до отправки в валидатор ONNX. Поддержаны только два известных комплекта.
            if not 0 < int(request.headers.get('content-length', '0')) < 1_000_000:
                return JSONResponse({'message': 'Выбери демонстрационный комплект.'}, status_code=413)
            await request.body()
            async with request.form() as form:
                uploads = [(name, item) for name, item in form.multi_items() if hasattr(item, 'filename')]
                hashes = {item.filename: hashlib.sha256(await item.read()).hexdigest()
                          for name, item in uploads if item.filename.split('.')[0] == name}
                if (len(uploads) != 5 or form.get('agent_profile') != profile['id'] or
                    not any(hashes == expected for _, expected in allowed.values())):
                    return JSONResponse({'message': 'Выбери комплект кнопкой над формой.'}, status_code=422)
        if request.method == 'POST' and path.endswith('/confirm'):
            study = str(UUID(path.split('/')[2]))
            sealed = workspace / study
            if sealed.exists():
                chk = store.detail(study)['confirmation']
                if not chk or chk['opened'] is not None:
                    return JSONResponse({'message': 'Сначала зафиксируй план.'}, status_code=409)
                sealed.rename(store.versions / study / 'prepared/confirmation')
        return await call_next(request)

    return app, store


def run_job(store, workspace, task):
    study = task['research_id']
    root = store.versions / study
    folder, work = root / 'prepared/search', root / 'search-work'
    if task.get('kind') != 'search':
        try:
            (root / 'prepared/confirmation').rename(workspace / study)
            result = compute_baseline(folder, work / (task['id'] + '.parquet'))
            baseline.publish(store, study, task['id'], result)
            print('Базовый расчёт выполнен. Файл F2 вынесен из каталога исследования.')
        except Exception as exc:
            with store.connection(write=True) as db:
                baseline.fail(db, study, task['id'], str(exc))
        return

    # Как в тестовом стенде, облачные обращения и запуск Docker заменены локальными функциями.
    # В отличие от unittest допускаем очередь следующих демонстраций и остановку пользователем.
    p = Planner()
    p.uri = ScreenRun.uri
    p.store, p.study, p.job, p.folder, p.work, p.calls = store, study, task, folder, work, []

    def command(project, action, version, job, *, body):
        if action != 'next-search':
            raise ValueError('Неизвестная команда локальной демонстрации.')
        return search_queue.next_round(store, version, job, body)

    try:
        with patch.object(dispatch_jobs, 'launch', p.launch), patch.object(dispatch_jobs, 'command', command):
            result = dispatch_jobs.execute('demo', task)
    except Exception as exc:
        result = {'status': 'ошибка', 'reason': str(exc)}
    search_queue.finish(store, study, task['id'], result['status'], result['reason'])
    print(f"Поиск завершён. Ответов имитатора {len(p.calls)}. Внешних запросов 0.")


def main(workspace, check):
    allowed = bundles()
    key = secrets.token_hex(24)
    app, store = local_app(workspace, key, allowed)
    env = dict(os.environ, BLINDSPOT_DEMO_KEY=key)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        url = 'http://127.0.0.1:' + str(listener.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', proxy_headers=False))
        thread = Thread(target=server.run, kwargs=dict(sockets=[listener]), daemon=True)
        thread.start()
        try:
            wait_for(lambda: server.started)
            command = [os.environ.get('NODE', 'node'), HERE / 'demo.cjs', url,
                       'check' if check else 'show', *allowed]
            with subprocess.Popen(command, env=env) as browser:
                try:
                    print('BlindSpot запущен. «Новое исследование» → выбор комплекта → «Загрузить и проверить».')
                    print('Закрой окно демонстрации, чтобы остановить приложение и удалить временную базу.')
                    while browser.poll() is None:
                        task = baseline.claim(store) or search_queue.claim(store)
                        if task:
                            run_job(store, workspace, task)
                        else:
                            sleep(.15)
                    if browser.returncode:
                        raise RuntimeError('Демонстрация закрылась с ошибкой.')
                finally:
                    if browser.poll() is None:
                        browser.terminate()
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def disable_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise RuntimeError('Демонстрация не выполняет исходящих запросов.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Автоматически пройти сценарий в фоновом браузере')
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.addaudithook(disable_network)
    try:
        with TemporaryDirectory(prefix='blindspot-demo-') as d:
            main(Path(d), args.check)
    except KeyboardInterrupt:
        print('Демонстрация остановлена.')
