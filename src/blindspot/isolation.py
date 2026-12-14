"""Две точки входа: доверенный контроллер и изолированный процесс поиска."""

import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import time

from .storage import StudyError, StudyStore, digest
from .segment_reviews import ADAPTIVE
from .time_budget import remaining


SEARCH_FILES = {"model.onnx", "f1.parquet", "passport.json", "methods.json"}


def verified_search(db, root, study_id):
    from .versions import verified
    rows = db.execute("SELECT path,sha256 FROM artifact WHERE research_id=? AND access='search' AND ready=1",
                      (study_id,)).fetchall()
    folder = root / "prepared/search"
    expected = {Path(r["path"]).name: r["sha256"] for r in rows}
    if ({r["path"] for r in rows} != {"prepared/search/" + name for name in SEARCH_FILES}
            or {p.name for p in folder.iterdir()} != SEARCH_FILES or any(p.is_symlink() for p in folder.iterdir())):
        raise StudyError(409, "search_files", "Состав поискового каталога изменился.")
    verified(root, rows)
    return expected


def search_spec(store, study_id):
    from .versions import input_records, verified
    root = store.versions / study_id
    with store.connection() as db:
        study = store.row(db, study_id)
        store.check_state(study, study["revision"], {"подготовлена", "базовый расчёт", "поиск"})
        verified(root, input_records(db, study_id))
        expected = verified_search(db, root, study_id)
    policy = json.loads((root / "inputs/policy.json").read_text(encoding="utf-8-sig"))
    from .history import completed_history
    from .input_schema import Policy
    from .search_queue import strategy_for
    policy = Policy.model_validate(policy).model_dump()
    with store.connection() as db:
        strategy = strategy_for(db, study_id)
        rejected = []
        if strategy in ADAPTIVE:
            from .search_results import snapshot
            rejected = [r['proposal']['rule'] for r in snapshot(db,study_id)
                        if r['status']=='rejected' and r['proposal']['kind']=='segment']
        count, ready = db.execute("""SELECT COUNT(*),MAX(status='сохранён') FROM experiment
                                     WHERE research_id=? AND kind='baseline'""", (study_id,)).fetchone()
        now = time()
        left = remaining(db, study_id, policy["seconds"], now)
        active = db.execute("""SELECT id,deadline FROM search_job
                               WHERE research_id=? AND status='выполняется'""", (study_id,)).fetchone()
        deadline = now + left.search
        if active:
            deadline = min(deadline, active["deadline"])
    return {"id": study_id, "history": completed_history(store, study_id), "hashes": expected, "memory_mb": policy["memory_mb"],
            "disk_mb": policy["disk_mb"], "seconds": policy["seconds"]["search"], 'policy': policy,
            'strategy': strategy, 'rejected_segments': rejected,
            'search_deadline': deadline if ready else None, 'active_search_task': active["id"] if active else None,
            'experiments_used': count, 'overall_deadline': now + left.total if count else None}


def check_search_input(job):
    import pyarrow.parquet as pq

    folder = Path("/input")
    checksums = job["hashes"]
    if set(checksums) != SEARCH_FILES or {p.name for p in folder.iterdir()} != SEARCH_FILES:
        raise ValueError("Неверный состав входов поиска.")
    for name in SEARCH_FILES:
        if digest(folder / name) != checksums[name]:
            raise ValueError("Изменился поисковый материал: " + name)
    passport = json.loads((folder / "passport.json").read_text())
    id_column = next(c["name"] for c in passport["columns"] if c["role"] == "id")
    ids = pq.read_table(folder / "f1.parquet", columns=[id_column])[id_column]
    hidden_hash = job.get("control_id_sha256")
    found = None
    if hidden_hash:
        found = any(hashlib.sha256(str(v.as_py()).encode()).hexdigest() == hidden_hash for v in ids)

    work = Path("/work")
    probe = work / job["task_id"]
    probe.write_text("ok")
    probe.unlink()
    return {"research_id": job["id"], "rows": len(ids), "inputs": sorted(SEARCH_FILES),
            "network_interfaces": sorted(name for _, name in socket.if_nameindex()
                                         if int((Path("/sys/class/net") / name / "flags").read_text(), 16) & 1),
            "socket_visible": Path("/var/run/docker.sock").exists(),
            "database_visible": Path("/var/lib/blindspot/blindspot.sqlite3").exists(),
            "versions_visible": Path("/var/lib/blindspot/versions").exists(),
            "f2_visible": (folder / "f2.parquet").exists(),
            "shared_home_visible": bool(list(Path("/home").iterdir())),
            "input_readonly": bool(os.statvfs(folder).f_flag & os.ST_RDONLY),
            "work_writable": True, "control_id_found": found}


if __name__ == "__main__":
    if sys.argv[1:] == ['agents']:
        from .search_agents import run_agents
        output = run_agents(json.loads(sys.stdin.readline()))
    elif sys.argv[1:] == ["check"]:
        output = check_search_input(json.load(sys.stdin))
    elif sys.argv[1:] in (["context"], ["sync"]):
        from .knowledge import retrieve, synchronize
        job = json.load(sys.stdin)
        check_search_input(job)
        arguments = Path("/input"), Path("/index"), job["id"]
        if sys.argv[1] == "sync":
            output = synchronize(*arguments, job["history"])
        else:
            feature = job.get("feature")
            if feature is None:
                from .search_features import search_materials, starting_feature
                passport, catalog = search_materials(arguments[0])
                feature = starting_feature(arguments[0], passport, catalog, job["method"], job["history"])
                if feature is None:
                    raise ValueError("На F1 нет подходящего признака для этой методики.")
            output = retrieve(*arguments, job["method"], feature, job["query"], job["history"])
    elif sys.argv[1:] == ["baseline"]:
        from .baseline_compute import compute_baseline
        job = json.load(sys.stdin)
        check_search_input(job)
        output = compute_baseline(Path("/input"), Path("/index") / (job["task_id"] + ".parquet"))
    elif len(sys.argv) == 3 and sys.argv[1] == "spec":
        store = StudyStore(Path(os.environ["BLINDSPOT_DATA"]))
        try:
            output = search_spec(store, sys.argv[2])
        except StudyError as exc:
            sys.exit(str(exc))
    else:
        sys.exit("Ожидается spec UUID или check.")
    print(json.dumps(output, ensure_ascii=False))
