"""Контроль без LLM. Создаёт один новый JSON с планами по F1 до проверки F2."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/e2e"))
import check_search_offline as offline
from blindspot import candidates, confirmation, search_queue
from blindspot.storage import StudyStore, digest
from blindspot.segment_reviews import GUIDED

FILES = ("model.onnx", "data.parquet", "passport.json", "policy.json", "methods.json")


def deny_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("Контроль выполняется без доступа к сети.")


class Planner(offline.AutomaticSearchTest):
    strategy = GUIDED
    verdict = "accept"
    review = "refine"

    def start_search(self, study):
        # После штатного разделения убираем F2 из временного исследования до базового расчёта.
        hidden = self.store.versions / study / "prepared/confirmation"
        hidden.rename(self.store.directory.parent / "sealed")
        super().start_search(study)

    def generate(self, request, deadline):
        answer = super().generate(request, deadline)
        if request["role"] == "researcher":
            task = request["prompt"]["task"]
            key = "pair" if "operands" in task else "choice"
            first = task["choices"][0]
            answer["content"] = json.dumps({key: first[key], "reason": "Первый допустимый вариант."})
        return answer


def freeze(planner, detail):
    version = planner.store.versions / planner.study
    policy = confirmation.load_policy(version)
    budget = dict(calls=policy["language"]["max_calls"], f1=policy["search_experiments"] - 1,
                  f2=policy["max_candidates"], money_limit=policy["money_limit"],
                  max_tokens=policy["language"]["max_tokens"])
    planner.assertEqual(budget, dict(calls=50, f1=25, f2=10, money_limit=150, max_tokens=8192))
    planner.assertEqual(detail["search_job"]["status"], "завершена", detail["search_job"])
    log = offline.journal(planner.store, planner.study)
    calls, local = log["model_calls"], log.get("local_actions", [])
    planner.assertLessEqual(len(calls), budget["calls"])
    planner.assertTrue(all(c["status"] == "ok" for c in calls + local))
    menus = {c["decision_id"]: len(c["prompt"]["task"]["choices"])
             for c in calls + local if c["role"] == "researcher"}
    records = detail["search"]
    planner.assertEqual(len(menus), len(records))
    planner.assertTrue(all(r["status"] in ("completed", "rejected") for r in records))
    # Локальные отказы не расходуют опыт. N всегда означает число измерений.
    done = [r for r in records if r["status"] == "completed"]
    planner.assertGreater(len(done), 0)
    planner.assertLessEqual(len(done), budget["f1"])
    index = {r["experiment_id"]: i for i, r in enumerate(done, 1)}
    plans = {}
    with planner.store.connection() as db:
        planner.assertEqual(search_queue.strategy_for(db, planner.study), planner.strategy)
        for n in range(1, len(done) + 1):
            selected = candidates.for_plan(db, version, planner.study, done[:n], policy)
            plans[str(n)] = [index[r["experiment_id"]] for r in selected]
    frozen = confirmation.freeze(planner.store, planner.study, detail["revision"], "freeze")
    planner.assertIsNone(frozen["opened"])
    planner.assertIsNone(frozen["results"])
    plan = frozen["plan"]
    planner.assertEqual(plans[str(len(done))], [index[c["id"]] for c in plan["candidates"]])
    return dict(
        strategy=planner.strategy, seed=policy["seed"], profile=budget,
        selection="first, accept, refine_1", simulated_calls=len(calls),
        simulated_by_role=dict(Counter(c["role"] for c in calls)), local_actions=len(local),
        rejected=len(records) - len(done), f2_opened=False, f1_sha256=digest(planner.folder / "f1.parquet"),
        criterion={k: plan[k] for k in ("method", "metric", "threshold", "alpha", "min_group")},
        f1=[dict(number=i, options=menus[r["decision_id"]], rule=r["parameters"]["rule"],
                 selected=r["result"]["selected"], reference=r["result"]["reference"],
                 effect=r["result"]["effect"]) for i, r in enumerate(done, 1)],
        plans_by_f1_count=plans,
    )


def run(bundle, name):
    hashes = {item: digest(bundle / item) for item in FILES}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = root / "inputs"
        inputs.mkdir()
        for item, expected in hashes.items():
            shutil.copyfile(bundle / item, inputs / item)
            if digest(inputs / item) != expected:
                raise RuntimeError(f"При копировании изменился файл {item}.")
        planner = Planner()
        planner.store = StudyStore(root / "store")
        planner.store.initialize()
        transport = offline.simulated_api(planner, root, inputs / "policy.json", planner.generate, "first")
        with patch.object(planner, "generate", transport), patch.object(
            confirmation, "confirm", side_effect=AssertionError("Открытие F2 запрещено.")
        ):
            planner.prepare_bundle(inputs, offline.validate_bundle)
            result = freeze(planner, planner.cycle())
    return dict(dataset=name, hashes=hashes, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Папка с пятью файлами для BlindSpot")
    parser.add_argument("output", type=Path, help="Новый файл за пределами комплекта")
    parser.add_argument("--name", help="Название набора данных")
    args = parser.parse_args()
    bundle, output = args.bundle.resolve(), args.output.resolve()
    if output.is_relative_to(bundle) or output.exists() or args.output.is_symlink():
        parser.error("Выберите свободное имя файла за пределами исходного комплекта.")
    name = args.name or (bundle.parent.name if bundle.name == "blindspot" else bundle.name)
    sys.addaudithook(deny_network)
    os.environ["BLINDSPOT_PROFILES"] = os.devnull
    result = run(bundle, name)
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as dest:
        dest.write(data)
    n = len(result["f1"])
    print(name, "F1", n, "план", len(result["plans_by_f1_count"][str(n)]), "SHA-256", digest(output))


if __name__ == "__main__":
    main()
