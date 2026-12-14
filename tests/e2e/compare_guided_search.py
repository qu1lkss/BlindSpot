"""Парный тест на синтетике. По умолчанию без модели, --local запускает установленную Qwen через LM Studio."""
from collections import Counter
import argparse
import csv
import json
import os
from pathlib import Path
import random
from http.client import HTTPConnection
import sys
from tempfile import TemporaryDirectory

from check_agent_synthetic import FAMILIES, make_bundle
from check_search_offline import AutomaticSearchTest, confirmation, journal
from compare_agent_versions import report
from model_api import chat_request

MODEL = 'qwen2.5-coder-7b-instruct-mlx'


def local_answer(request):
    prompt = request['prompt']
    content = json.dumps(dict(context=prompt['context'],task=prompt['task']),ensure_ascii=False)
    setup = dict(model_uri=MODEL, max_tokens=256, temperature=0., response_format='json_schema')
    body = chat_request(setup, prompt['system'], content, request['schema'])
    connection = HTTPConnection('127.0.0.1',1234, timeout=105)
    try:
        connection.request('POST','/v1/chat/completions',json.dumps(dict(body,ttl=60)).encode(),
                           {'Content-Type':'application/json'})
        response = connection.getresponse()
        result = json.loads(response.read())
        if response.status != 200 or result.get('model') != MODEL:
            raise RuntimeError(str(result.get('error', 'Не та локальная модель'))[:350])
        return result['choices'][0]['message']['content']
    finally:
        connection.close()


def prepare(folder, version, mode, seed):
    run = AutomaticSearchTest()
    run.strategy = version
    run.fixture = folder
    run.review = 'refine'
    run.prepare(calls=50, experiments=17)
    hidden = run.folder.parent/'confirmation'
    hidden.rename(run.store.directory/'sealed')
    rng = random.Random(seed)
    original = run.generate

    def answer(request, deadline):
        role = request['role']
        task = request['prompt']['task']
        run.verdict = 'reject' if mode == 'stress' else 'accept'
        reply = original(request, deadline)
        if mode == 'local':
            reply['content'] = local_answer(request)
            print('local', len(run.calls), role, reply['content'][:96], file=sys.stderr, flush=True)
        elif role == 'researcher':
            option = rng.choice(task['choices']) if mode == 'stress' else task['choices'][0]
            field = 'pair' if 'operands' in task else 'choice'
            reply['content'] = json.dumps({field:option[field], 'reason':'Проверка группы.'})
        return reply

    run.generate = answer
    detail = run.cycle()
    run.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
    done = [r for r in detail['search'] if r['status']=='completed']
    run.assertLessEqual(len(done),16)
    run.assertLessEqual(len(run.calls),50)
    frozen = confirmation.freeze(run.store,run.study,detail['revision'],'freeze')
    run.assertIsNone(frozen['opened'])
    run.assertEqual(frozen['plan']['m'],min(5,len(done)))
    return run, hidden, frozen['sha256']


def evaluate(state):
    run, hidden, digest = state
    (run.store.directory/'sealed').rename(hidden)
    revision = run.store.detail(run.study)['revision']
    result = confirmation.confirm(run.store,run.study,revision,'confirm')
    run.assertEqual(result['sha256'],digest)
    log = journal(run.store,run.study)
    counts = Counter(r['status'] for r in result['results'])
    roles = Counter(r['role'] for r in log['model_calls'])
    summary = report(run.store,run.study)
    return dict(f1=sum(r['status']=='completed' for r in log['published']), f2=len(result['results']),
                researcher=roles['researcher'], critic=roles['critic'], review=roles['result_critic'],
                invalid=sum(c['status']!='ok' for c in log['model_calls']),
                confirmed=counts['подтверждено'], **summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES)
    parser.add_argument('--seeds',nargs='+',type=int,default=[62510])
    args = parser.parse_args()

    def offline(event, params):
        if args.local and event == 'socket.getaddrinfo' and params[:2] == ('127.0.0.1',1234):
            return
        if args.local and event == 'socket.connect' and params[1] == ('127.0.0.1',1234):
            return
        if event in ('socket.connect','socket.getaddrinfo'):
            raise AssertionError('Сетевой вызов из теста запрещён')
    sys.addaudithook(offline)
    os.environ['BLINDSPOT_PROFILES'] = os.devnull
    branches = [('segments-v8','first'), ('segments-v8','local')] if args.local else [
        (v,m) for v in ('segments-v7','segments-v8') for m in ('first','stress')]
    writer = None
    for seed in args.seeds:
        for family in args.families:
            with TemporaryDirectory() as work:
                path = Path(work)/'bundle'
                data_seed = seed + FAMILIES.index(family)
                make_bundle(path, family, data_seed)
                policy = path/'policy.json'
                policy.write_text(json.dumps(dict(json.loads(policy.read_bytes()),max_candidates=5,
                                                  confirmation_experiments=5)))
                states = {}
                try:
                    for version, mode in branches:
                        states[version,mode] = prepare(path,version,mode,data_seed)
                    for (version,mode), state in states.items():
                        row = dict(family=family, seed=data_seed, version=version, mode=mode, **evaluate(state))
                        if writer is None:
                            writer = csv.DictWriter(sys.stdout,list(row),lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                        sys.stdout.flush()
                finally:
                    for run,_,_ in states.values():
                        run.doCleanups()


if __name__ == '__main__':
    main()
