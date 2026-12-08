"""Доверенный диспетчер Docker. Запускается на ВМ из каталога проекта."""
import argparse
import json
import os
import signal
import subprocess
import sys
from time import sleep, time

from search_worker import docker, launch


def execute(project, job):
    study = job["research_id"]
    if job.get("kind") == "search":
        context = {"method": job["method"], "query": "Ограничения признака и качество на F1"}
        if job["parent"]:
            context["parent"] = job["parent"]
        result = launch(study, project, action="agents", task=job["id"],
                        deadline=job["deadline"], extra=context)
        succeeded = result["status"] in ("completed", "rejected", "stopped")
        return {"status": "завершена" if succeeded else "ошибка",
                "reason": result.get("reason")}
    return launch(study, project, action="baseline", task=job["id"], deadline=job["deadline"])


def process(project):
    def command(action, *ids, body=None):
        return json.loads(docker("compose", "-p", project, "exec", "-T", "controller", "python", "-m",
                                 "blindspot.dispatch", action, *ids, input=json.dumps(body)))

    job = command("claim")
    if not job:
        return False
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
                    if time() >= job["deadline"] or not command("active", study, task):
                        raise TimeoutError
            if worker.returncode:
                raise ValueError("Исполнитель не завершил расчёт.")
            result = json.loads(raw)
            command("finish-search" if search else "publish", study, task, body=result)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            reason = "Истёк срок или расчёт остановлен." if isinstance(error, TimeoutError) else "Ошибка исполнителя."
            command("finish-search" if search else "fail", study, task,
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
        while True:
            worked = process(args.project)
            if args.once:
                break
            if not worked:
                sleep(1)
