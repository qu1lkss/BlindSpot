"""Запуск проверки поискового контейнера с доверенного хоста Compose."""

import argparse
import json
import subprocess
import selectors
import tempfile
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
    job.update(extra or {})
    job["task_id"] = str(UUID(task)) if task else str(uuid4())
    job["control_id_sha256"] = control_id_sha256
    name = "blindspot-search-" + job["task_id"]
    version = "versions/" + study_id
    mount = f"type=volume,src={volume},volume-nocopy,volume-subpath={version}/"
    if action == 'agents' and job.get('overall_deadline'):
        deadline = min(deadline or job['overall_deadline'], job['overall_deadline'])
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
        timeout = min(job['seconds'], max(0, deadline-time())) if deadline else job['seconds']
        if action == 'agents':
            from model_api import LocalAPI
            api = LocalAPI(job['policy']['language'], job['policy']['seed'])
            result = relay(command, job, time()+timeout, api)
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
    with tempfile.TemporaryFile(mode='w+') as errors, subprocess.Popen(
        ['docker', *command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
        text=True, bufsize=1,
    ) as process:
        try:
            process.stdin.write(json.dumps(job)+'\n')
            process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining=deadline-time()
                    if remaining<=0 or not selector.select(remaining):
                        raise TimeoutError('Истёк срок поиска.')
                    line=process.stdout.readline(1024*1024+1)
                    if not line:
                        errors.seek(0)
                        raise ValueError('Поисковый процесс завершился без результата: '+errors.read()[-1500:])
                    if len(line)>1024*1024:
                        raise ValueError('Превышен размер сообщения поискового процесса.')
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
                    process.stdin.write(json.dumps(response,ensure_ascii=False)+'\n')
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
