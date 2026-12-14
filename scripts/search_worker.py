"""Запуск проверки поискового контейнера с доверенного хоста Compose."""

import argparse
import json
import subprocess
import os
import selectors
from time import time
from uuid import UUID, uuid4


def docker(*args, **kwargs):
    return subprocess.run(["docker", *args], check=True, text=True, stdout=subprocess.PIPE,
                          **kwargs).stdout.strip()


def launch(study_id, project, control_id_sha256=None, *, action="check", task=None, deadline=None, extra=None):
    study_id = str(UUID(study_id))
    controller = docker("compose", "-p", project, "ps", "-q", "controller")
    if not controller:
        raise ValueError("Сначала запустите контроллер Compose.")
    if action=='agents':
        recovered=json.loads(docker('exec',controller,'python','-m','blindspot.search_results',study_id,'recover'))
        if recovered:
            return {**recovered[-1], 'recovered':True}
    container = json.loads(docker("inspect", controller))[0]
    volume = next(m["Name"] for m in container["Mounts"]
                  if m["Type"] == "volume" and m["Destination"] == "/var/lib/blindspot")
    job = json.loads(docker("exec", controller, "python", "-m", "blindspot.isolation", "spec", study_id))
    if set(extra or {}) - {'method', 'feature', 'parent', 'query', 'segment_ids', 'focus'}:
        raise ValueError('Неизвестное поле поискового задания.')
    job.update(extra or {})
    job["task_id"] = str(UUID(task)) if task else str(uuid4())
    job["control_id_sha256"] = control_id_sha256
    name = "blindspot-search-" + job["task_id"]
    version = "versions/" + study_id
    mount = f"type=volume,src={volume},volume-nocopy,volume-subpath={version}/"
    if action == 'agents':
        if (job['policy'].get('language') or {}).get('transport') != 'yandex_ai_studio':
            raise ValueError('Для нового поиска нужен регламент языковой модели.')
        if not job['search_deadline'] or not job['overall_deadline']:
            raise ValueError('Для поиска нужен завершённый базовый опыт.')
        deadline = min(deadline or job['overall_deadline'], job['overall_deadline'], job['search_deadline'])
        job['search_deadline'] = deadline
    try:
        command = [
            "run", "--rm", "-i", "--pull", "never", "--name", name, "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "10001:10001", "--cpus", "1", "--memory", f"{job['memory_mb']}m",
            "--memory-swap", f"{job['memory_mb']}m", "--pids-limit", "128",
            "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
            "--mount", mount + "prepared/search,dst=/input,readonly",
            "--mount", mount + "search-work,dst=/index",
            "--tmpfs", f"/work:rw,nosuid,nodev,mode=0700,uid=10001,gid=10001,size={job['disk_mb']}m",
            container["Image"], "python", "-m", "blindspot.isolation", action,
        ]
        seconds = job['policy']['seconds']['total'] if action == 'baseline' else job['seconds']
        timeout = min(seconds, max(0, deadline-time())) if deadline else seconds
        if action == 'agents':
            from cloud_dispatcher import CloudRound
            from model_api import YandexAPI
            ends = min(deadline, time() + timeout)

            def controller_rpc(module, args, body):
                # Завершение записи бюджета допускается после срока вычисления.
                remaining = 5 if args[0] == 'settle' else ends - time()
                if remaining <= 0:
                    raise TimeoutError('Истёк срок поиска.')
                data = docker('exec', '-i', controller, 'python', '-m', module, *args,
                              input=json.dumps(body), timeout=remaining)
                reply = json.loads(data)
                if isinstance(reply, dict) and 'error' in reply:
                    raise ValueError(reply['error'])
                return reply

            plan = controller_rpc('blindspot.cloud_context', [study_id], extra or {})
            api = YandexAPI(job['policy']['language'], money_limit=job['policy']['money_limit'])
            bridge = CloudRound(plan, api, lambda op, body: controller_rpc(
                'blindspot.model_budget', [op, study_id], body), job['task_id'])
            result = bridge.outcome(relay(command, job, ends, bridge))
            if result.get('decision_id'):
                published=json.loads(docker('exec', controller, 'python', '-m', 'blindspot.search_results',
                                            study_id, result['decision_id']))
                return {**published, 'calls_used':result['calls_used']}
            return result
        output = docker(*command, input=json.dumps(job), stderr=subprocess.PIPE, timeout=timeout)
    except (KeyboardInterrupt, subprocess.TimeoutExpired, TimeoutError):
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise
    finally:
        if action == 'agents':
            subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(output)


def relay(command, job, deadline, api):
    """Контейнер видит только ответы на собственные запросы, без сети хоста."""
    with subprocess.Popen(['docker', *command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        try:
            process.stdin.write((json.dumps(job) + '\n').encode())
            process.stdin.flush()
            pending = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    while b'\n' not in pending:
                        remaining = deadline - time()
                        if remaining <= 0 or not selector.select(remaining):
                            raise TimeoutError('Истёк срок поиска.')
                        chunk = os.read(process.stdout.fileno(), 65536)
                        if not chunk:
                            raise ValueError('Поисковый процесс завершился без результата.')
                        pending.extend(chunk)
                        if len(pending) > 1024 * 1024:
                            raise ValueError('Превышен размер сообщения поискового процесса.')
                    line, _, pending = pending.partition(b'\n')
                    event=json.loads(line)
                    if event.get('type')!='model_request':
                        process.wait(timeout=max(.001,deadline-time()))
                        if process.returncode:
                            raise ValueError('Поисковый процесс завершился с ошибкой.')
                        return event
                    try:
                        response={'raw':api.generate(event,deadline)}
                    except (ValueError,OSError,TimeoutError,KeyError) as error:
                        response={'error':str(error)[:2000]}
                    process.stdin.write((json.dumps(response, ensure_ascii=False)+'\n').encode())
                    process.stdin.flush()
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="UUID подготовленной версии")
    parser.add_argument("--project", default="blindspot", help="Имя проекта Compose")
    parser.add_argument("--control-id-sha256", help="Хеш контрольного ID для испытания изоляции")
    args = parser.parse_args()
    print(json.dumps(launch(args.id, args.project, args.control_id_sha256), ensure_ascii=False, indent=2))
