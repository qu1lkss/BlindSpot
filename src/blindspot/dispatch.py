"""Команды доверенного диспетчера; рабочий контейнер не видит основную SQLite."""
import json
import os
from pathlib import Path
import sys

from . import baseline, search_queue
from .storage import StudyStore


def main():
    store = StudyStore(Path(os.environ["BLINDSPOT_DATA"]))
    action = sys.argv[1]
    if action == "claim":
        return baseline.claim(store) or search_queue.claim(store)
    if action == "claim-baseline":
        return baseline.claim(store)
    if action == "claim-search":
        return search_queue.claim(store, exclude_study=sys.argv[2])
    if action == "interrupt":
        with store.connection(write=True) as db:
            running = db.execute("""SELECT research_id,id FROM experiment
                                    WHERE kind='baseline' AND status='выполняется'""").fetchall()
            reason = "Диспетчер перезапущен во время расчёта."
            for row in running:
                baseline.fail(db, *row, reason)
            search = db.execute("SELECT id FROM search_job WHERE status='выполняется'").fetchall()
            search_queue.interrupt(db, reason)
            return [row["id"] for row in [*running, *search]]
    study, task = sys.argv[2:]
    if action == "active":
        return search_queue.active(store, study, task)
    report = json.load(sys.stdin)
    if action == "next-search":
        return search_queue.next_round(store, study, task, report)
    if action == "finish-search":
        return search_queue.finish(store, study, task, report["status"], report["reason"])
    if action == "publish":
        baseline.publish(store, study, task, report)
    elif action == "fail":
        with store.connection(write=True) as db:
            baseline.fail(db, study, task, report["reason"])
    else:
        raise ValueError(action)


if __name__ == "__main__":
    print(json.dumps(main()))
