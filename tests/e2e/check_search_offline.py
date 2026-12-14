"""Local end-to-end regression runs using real bundles and a scripted model transport."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests/unit')]
from test_automatic_search import AutomaticSearchTest
import model_api
from blindspot import agent_models, confirmation, search_queue
from blindspot.exports import journal, package, replay
from blindspot.experiment_compute import matches
from blindspot.knowledge import _json
from blindspot.language import closing_transaction
from blindspot.storage import StudyError, StudyStore
from blindspot.input_schema import LanguagePolicy
from blindspot.validation import validate_bundle

MODELS = ('credit-default', 'letter-recognition', 'shopper-intent')
SCENARIOS = ('first', 'last', 'sample', 'correct', 'invalid', 'pause', 'mixed', 'stop', 'timeout', 'truncated')


def simulated_api(t, root, path, respond, scenario):
    language = LanguagePolicy(
        model_uri='gpt://offline/qwen3.6-35b-a3b', model_version='qwen3.6-35b-a3b',
        api='chat', response_format='prompt', max_tokens=8192, context_tokens=262144,
        max_calls=50, retries=0, call_seconds=120, input_rub_per_1k=.2, output_rub_per_1k=.3,
    ).model_dump()
    profiles = root / 'profiles'
    profiles.mkdir()
    config = profiles / 'test.json'
    config.write_text(_json(dict(language=language, paid=True, money_limit=150)))
    profile, = agent_models.available_profiles(profiles)
    agent_models.apply_profile(path, profiles, profile['id'], expand_search=True)
    agent_models.set_confirmation_limit(path, 10)
    api = model_api.YandexAPI(language, money_limit=150, config_path=config)

    def generate(event, end):
        def service(endpoint, *, headers, data, deadline):
            t.assertEqual(endpoint, model_api.CHAT_URL)
            body = json.loads(data)
            t.assertEqual(body['max_tokens'], 8192)
            t.assertEqual(body['model'], language['model_uri'])
            job = json.loads(body['messages'][1]['content'])
            t.assertEqual(job['task'], event['prompt']['task'])
            t.assertEqual(job['context'], event['prompt']['context'])
            reply = respond(dict(role=event['role'], prompt=job), deadline)
            truncated = scenario == 'truncated' and len(t.calls) == 4
            tokens = 8192 if truncated else 2000
            return dict(model=language['model_uri'],
                        choices=[dict(finish_reason='length' if truncated else 'stop',
                                      message=dict(role='assistant', content='' if truncated else reply['content']))],
                        usage=dict(prompt_tokens=1000, completion_tokens=tokens, total_tokens=1000 + tokens))

        with patch.object(model_api, 'authorization', return_value='Bearer offline'), \
                patch.object(model_api, '_request_json', service):
            return api.generate(event, end)
    return generate


def check(model, scenario, seed, strategy='segments-v7', *, bundle=None):
    t = AutomaticSearchTest()
    t.strategy = strategy
    rng = random.Random(seed)
    t.review = 'stop' if scenario == 'stop' else 'refine'
    original = t.generate
    requests = []

    def respond(request, deadline):
        role = request['role']
        task = request['prompt']['task']
        requests.append((role, request['prompt']['context']['feature']))
        t.verdict = 'accept'
        if role == 'critic':
            if scenario == 'correct' and len(requests) in (2, 10):
                t.verdict = 'refine'
            if scenario == 'mixed':
                t.verdict = rng.choice(['accept']*6 + ['reject', 'refine'])
            if 'risks' in task and (task['proposal']['rule']['op']=='and' or task['proposal'].get('parent')):
                if t.verdict == 'refine':
                    t.verdict = 'reject'
        reply = original(request, deadline)
        if scenario == 'timeout' and len(requests) == 6:
            raise TimeoutError('Нет ответа после отправки запроса.')
        if role == 'researcher':
            choices = task['choices']
            choice = 1 if scenario == 'first' else len(choices) if scenario == 'last' else rng.randint(1,len(choices))
            option = choices[choice-1]
            args = (dict(pair=option['pair']) if 'operands' in task else dict(choice=choice))
            reply['content'] = _json(dict(**args, reason='Проверить группу на F1.'))
        if ((scenario == 'invalid' and len(requests) in (1, 8, 15)) or
                (scenario == 'pause' and len(requests) in (5, 6))):
            reply['content'] = 'broken'
        return reply

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        inputs = root / 'bundle'
        shutil.copytree(bundle or ROOT / 'data/portfolio' / model / 'blindspot', inputs,
                        ignore=shutil.ignore_patterns('.DS_Store'))
        path = inputs / 'policy.json'
        generate = simulated_api(t, root, path, respond, scenario)
        t.store = StudyStore(root / 'store')
        t.store.initialize()
        try:
            with patch.object(t, 'generate', generate):
                t.prepare_bundle(inputs, validate_bundle)
                d = t.cycle()
                if scenario in ('pause','timeout'):
                    t.assertEqual(d['search_job']['status'], 'ошибка')
                    previous = d['search']
                    with t.store.connection(write=True) as db:
                        db.execute("UPDATE search_job SET created=created-86400,finished=finished-86400,deadline=deadline-86400")
                    with closing_transaction(t.work / 'search.sqlite3') as db:
                        db.execute("UPDATE run SET deadline=deadline-86400")
                    search_queue.enqueue(t.store, t.study, d['revision'], 'continue')
                    t.job = search_queue.claim(t.store)
                    d = t.cycle()
                    t.assertEqual(d['search'][:len(previous)], previous)
            t.assertEqual(d['search_job']['status'], 'завершена', d['search_job'])
            calls = journal(t.store, t.study)['model_calls']
            local = journal(t.store, t.study).get('local_actions',[])
            if strategy in ('segments-v7','segments-v8'):
                t.assertFalse(any(c['role']=='researcher' and len(c['prompt']['task']['choices'])<2 for c in calls))
                t.assertFalse(any(c['role']=='critic' and not c['prompt']['task']['risks'] for c in calls))
                t.assertTrue(all(c['accounted_microrub']==0 and c['billing']=='local' for c in local))
            t.assertEqual(len(calls), len(requests))
            t.assertLessEqual(len(calls), 50)
            cost = 800000 * (len(calls) - int(scenario == 'timeout'))
            if scenario == 'truncated':
                cost += (8192-2000)*300
                t.assertEqual(calls[3]['error_code'], 'output_limit')
            t.assertEqual(d['model_budget']['usage_microrub'], cost)
            t.assertLessEqual(d['model_budget']['accounted_microrub'], 150_000_000)
            t.assertEqual(d['model_budget']['accounted_microrub'], sum(c['accounted_microrub'] for c in calls))
            t.assertEqual(len({c['id'] for c in calls}), len(calls))
            t.assertEqual(len({c['request_sha256'] for c in calls}), len(calls))
            t.assertFalse(any(re.search(r'\bf2\.parquet\b', _json(c['prompt'])) for c in calls))
            t.assertNotIn('prediction', str([c['prompt']['task'].get('choices') for c in calls]))
            experiments = [r for r in d['search'] if r['status']=='completed']
            t.assertGreater(len(experiments), 0)
            t.assertLessEqual(len(experiments), 25)
            t.assertEqual(len({_json(r['parameters']['rule']) for r in experiments}), len(experiments))
            rows = pq.read_table(t.folder / 'f1.parquet').to_pylist()
            groups = set()
            for exp in experiments:
                group = bytes(matches(exp['parameters']['rule'], row) for row in rows)
                t.assertEqual(group.count(1), exp['result']['selected'])
                groups.add(group)
            t.assertEqual(len(groups), len(experiments))
            t.assertEqual(len(d['candidates']), min(len(experiments),10))
            args = t.store,t.study,d['revision'],'freeze'
            frozen = confirmation.freeze(*args)
            t.assertEqual(confirmation.freeze(*args), frozen)
            t.assertIsNone(frozen['opened'])
            t.assertEqual([r['id'] for r in frozen['plan']['candidates']], d['candidates'])
            rev = t.store.detail(t.study)['revision']
            args = t.store,t.study,rev,'verify'
            report = confirmation.confirm(*args)
            t.assertEqual(confirmation.confirm(*args), report)
            t.assertEqual([r['candidate_id'] for r in report['results']],d['candidates'])
            t.assertTrue(all(r.get('measurements') for r in report['results']))
            with t.assertRaises(StudyError):
                confirmation.confirm(t.store,t.study,rev,'again')
            final = t.store.detail(t.study)
            t.assertEqual(final['model_budget'],d['model_budget'])
            t.assertEqual(final['stage'],'итоги')
            archive = root/'result.zip'
            archive.write_bytes(package(t.store,t.study))
            with ZipFile(archive) as z:
                t.assertIn('o1.html',z.namelist())
                t.assertFalse(any(Path(path).name == 'f2.parquet' for path in z.namelist()))
                t.assertEqual(json.loads(z.read('o2.json'))['confirmation']['sha256'],frozen['sha256'])
            result = replay(archive,root,d['candidates'][0])
            t.assertEqual((result['model_calls'],result['effect_difference']),(0,0))
            statuses = Counter(r['status'] for r in report['results'])
            return dict(model=model,scenario=scenario,seed=seed,calls=len(calls),local=len(local),
                        compositions=sum('operands' in c['prompt']['task'] for c in calls),
                        critic=sum(c['role']=='critic' for c in calls),f1=len(experiments),
                        f2=len(report['results']), passed=statuses['подтверждено'],
                        signals=statuses['обнаружен сигнал'],missing=statuses['недостаточно данных'],
                        invalid=sum(c['status']=='error' for c in calls),duplicates=len(calls)-len({c['request_sha256'] for c in calls}))
        finally:
            t.doCleanups()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategy',choices=['segments-v6','segments-v7','segments-v8'],default='segments-v8')
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--models',choices=MODELS,nargs='+',default=MODELS)
    parser.add_argument('--cases',choices=SCENARIOS,nargs='+',default=SCENARIOS)
    args = parser.parse_args()
    writer = None
    # Refuse any network use, including API requests, even on a configured VM.
    def offline(event, _):
        if event in ('socket.connect','socket.getaddrinfo'):
            raise AssertionError('Network is disabled in offline tests')
    sys.addaudithook(offline)
    os.environ['BLINDSPOT_PROFILES'] = os.devnull
    for model in args.models:
        report = validate_bundle(ROOT / 'data/portfolio'/model/'blindspot')
        if not report['valid']:
            raise ValueError(report['errors'])
        for seed in args.seeds:
            for scenario in args.cases:
                result = check(model,scenario,seed,args.strategy)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout,fieldnames=list(result),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(result)
                sys.stdout.flush()


if __name__ == '__main__':
    main()
