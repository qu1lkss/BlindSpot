"""Доверенный диспетчер Docker. Запускается на ВМ из каталога проекта."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import signal
import subprocess
import sys
from threading import Event
from time import time

from search_worker import docker, launch


def command(project, action, *ids, body=None):
    return json.loads(docker("compose", "-p", project, "exec", "-T", "controller", "python", "-m",
                             "blindspot.dispatch", action, *ids, input=json.dumps(body)))


def execute(project, job):
    study, task = job["research_id"], job["id"]
    if job.get("kind") != "search":
        return launch(study, project, action="baseline", task=task, deadline=job["deadline"])

    closed_features = []
    invalid_rounds = 0
    seen = set()
    while time() < job["deadline"]:
        plan = command(project, "next-search", study, task, body=closed_features)
        if "context" not in plan:
            return plan
        context = plan["context"]
        step = (context["method"], context["feature"], context.get("parent"),
                tuple(context.get("segment_ids", [])), plan.get('progress'))
        if step in seen:
            return {"status": "ошибка", "reason": "Повтор шага без нового решения. Поиск прерван."}
        result = launch(study, project, action="agents", task=task, deadline=job["deadline"], extra=context)
        if result["status"] == "invalid_reply":
            invalid_rounds += 1
            if invalid_rounds >= 2:
                return {"status": "ошибка", "reason": "Модель дважды подряд вернула некорректный ответ."}
            # Не повторяем запрос и не запускаем опыт. Следующий шаг заново проверит бюджет.
            seen.add(step)
            closed_features.append(context["feature"])
            continue
        invalid_rounds = 0
        if result["status"] not in ("completed", "rejected", "stopped"):
            return {"status": "ошибка", "reason": result.get("reason")}
        if not result.get("recovered"):
            seen.add(step)
        if result["status"] == "stopped":
            if not context.get("parent") and 'progress' not in plan:
                return {"status": "завершена", "reason": result.get("reason")}
            closed_features.append(context["feature"])
    return {"status": "ошибка", "reason": "Истёк срок поиска."}


def process(project):
    job = command(project, "claim")
    if not job:
        return False
    return run_job(project, job)


def run_job(project, job):
    study, task = job["research_id"], job["id"]
    search = job.get("kind") == "search"
    with subprocess.Popen([sys.executable, __file__, "--worker", "--project", project],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True, text=True) as worker:
        try:
            worker.stdin.write(json.dumps(job))
            worker.stdin.close()
            worker.stdin = None
            while True:
                try:
                    raw, _ = worker.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    if time() >= job["deadline"] or not command(project, "active", study, task):
                        raise TimeoutError
            if worker.returncode:
                raise ValueError("Исполнитель не завершил расчёт.")
            result = json.loads(raw)
            command(project, "finish-search" if search else "publish", study, task, body=result)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            reason = "Истёк срок или расчёт остановлен." if isinstance(error, TimeoutError) else "Ошибка исполнителя."
            command(project, "finish-search" if search else "fail", study, task,
                    body={"status": "ошибка", "reason": reason})
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()
                subprocess.run(["docker", "rm", "-f", "blindspot-search-" + task],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not search and worker.returncode == 0:
        try:
            launch(study, project, action="sync")
        except (ValueError, OSError, subprocess.SubprocessError):
            print("Не удалось обновить индекс версии.", flush=True)
    return True


def serve(project, *, stop=None):
    """Один базовый расчёт и один поиск. У каждого свой процесс с отдельным сроком."""
    stop = stop or Event()
    running = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while not stop.is_set():
            for kind, (_, worker) in list(running.items()):
                if worker.done():
                    worker.result()
                    del running[kind]
            if not running:
                job = command(project, 'claim')
            elif 'baseline' not in running:
                job = command(project, 'claim-baseline')
            elif 'search' not in running:
                # Между публикацией метрик и синхронизацией индекса эта
                # версия уже видна в интерфейсе, но ещё занята записью.
                job = command(project, 'claim-search', running['baseline'][0])
            else:
                job = None
            if job:
                lane = job.get('kind', 'baseline')
                running[lane] = (job['research_id'], pool.submit(run_job, project, job))
            elif running:
                wait([w for _, w in running.values()], timeout=1, return_when=FIRST_COMPLETED)
            else:
                stop.wait(1)
    for _, worker in running.values():
        worker.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="blindspot")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--recover", action="store_true", help="Прервать незавершённые задачи после перезапуска диспетчера")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            print(json.dumps(execute(args.project, json.load(sys.stdin))))
        except (ValueError, OSError, KeyError, subprocess.SubprocessError):
            sys.exit("Ошибка поискового исполнителя.")
    else:
        if args.recover:
            interrupted = json.loads(docker("compose", "-p", args.project, "exec", "-T", "controller",
                                            "python", "-m", "blindspot.dispatch", "interrupt"))
            for task in interrupted:
                subprocess.run(["docker", "rm", "-f", "blindspot-search-" + task],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if args.once:
            process(args.project)
        else:
            serve(args.project)
