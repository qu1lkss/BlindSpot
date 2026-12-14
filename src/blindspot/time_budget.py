"""Лимиты активной работы. Время ожидания решения пользователя в них не входит."""
from typing import NamedTuple


class Remaining(NamedTuple):
    search: float
    total: float


def _legacy_end(db, study, job, limit):
    # До появления finished известен только момент последнего действия в задании.
    # Без следов работы и при таймауте берём весь интервал до предельного срока.
    if job["reason"] == "Истёк срок поиска.":
        return limit
    last = db.execute("""
        SELECT MAX(t) FROM (
            SELECT finished AS t FROM experiment
            WHERE research_id=? AND kind='search' AND started>=? AND started<?
            UNION ALL
            SELECT json_extract(record,'$.finished') FROM model_call
            WHERE research_id=? AND json_extract(record,'$.task_id')=?
        )""", (study, job["created"], limit, study, job["id"])).fetchone()[0]
    return min(last, limit) if last is not None else limit


def remaining(db, study, seconds, now):
    baseline = db.execute("""SELECT COALESCE(SUM(MAX(0,COALESCE(finished,?)-started)),0)
                             FROM experiment WHERE research_id=? AND kind='baseline' AND status!='очередь'""",
                          (now, study)).fetchone()[0]
    jobs = db.execute("""SELECT id,status,created,deadline,finished,reason FROM search_job
                         WHERE research_id=? ORDER BY created""", (study,)).fetchall()
    used = 0
    for index, job in enumerate(jobs):
        if job["status"] == "очередь":
            continue
        limit = min(now, job["deadline"])
        if index + 1 < len(jobs):
            limit = min(limit, jobs[index + 1]["created"])
        end = job["finished"]
        if end is None:
            end = limit if job["status"] == "выполняется" else _legacy_end(db, study, job, limit)
        used += max(0, min(end, limit) - job["created"])
    if not jobs:
        # При запуске без диспетчера доступны только интервалы самих вызовов и опытов.
        intervals = db.execute("""
            SELECT started,finished FROM experiment WHERE research_id=? AND kind='search'
            UNION ALL
            SELECT json_extract(record,'$.started'),json_extract(record,'$.finished')
            FROM model_call WHERE research_id=? ORDER BY 1""", (study, study))
        previous = 0
        for start, end in intervals:
            if start is not None and end is not None:
                used += max(0, end - max(previous, start))
                previous = max(previous, end)
    return Remaining(max(0, seconds["search"] - used), max(0, seconds["total"] - baseline - used))
