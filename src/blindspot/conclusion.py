"""Заключение O1 для просмотра и печати."""
from collections import Counter
from html import escape
import json


def describe_rule(rule):
    op = rule['op']
    if op == 'and':
        return ' и '.join(describe_rule(part) for part in rule['args'])
    symbol = {'eq': '=', 'le': '≤', 'ge': '≥', 'in': '∈'}[op]
    return f"{rule['feature']} {symbol} {json.dumps(rule['value'], ensure_ascii=False)}"


def describe_spec(spec):
    if spec['kind'] == 'segment':
        return describe_rule(spec['rule'])
    params = spec['parameters']
    if spec['kind'] == 'missing':
        return f"Пропуски в {spec['feature']}, вероятность {params['fraction']:.2%}"
    return f"Шум в {spec['feature']}, амплитуда {params['amplitude']}"


def percentage(value, unit='%'):
    return 'нет оценки' if value is None else f'{100 * value:.2f} {unit}'


def conclusion_html(study):
    report = study['confirmation']
    out = ['<!doctype html><html lang="ru"><meta charset="utf-8">',
           '<title>Заключение BlindSpot</title>',
           '<style>body{font:16px system-ui;max-width:65rem;margin:2rem auto;padding:1rem}'
           'article{border-top:1px solid #888}@media print{article{break-inside:avoid}}</style>',
           '<h1>Заключение BlindSpot</h1>', '<p>Исследование ' + escape(study['id']) + '</p>']
    if study['stage'] != 'итоги' or not report or report['results'] is None:
        out.append('<h2>Промежуточное состояние</h2><p>Этап — ' + escape(study['stage']) + '.</p>')
        baseline = study.get('baseline')
        if baseline and baseline.get('reason'):
            out.append('<p>Базовый расчёт — ' + escape(baseline['reason']) + '</p>')
        for issue in (study.get('validation') or {}).get('errors', []):
            out.append('<p>' + escape(issue['field']) + ' — ' + escape(issue['message']) + '</p>')
        for record in study.get('search', []):
            spec = record.get('parameters')
            title = describe_spec(spec) if spec else record['proposal']['reason']
            out.append('<p>' + escape(title) + ' — ' + escape(record.get('reason') or record['status']) + '</p>')
        out.append('<p>Итог независимой проверки ещё не сформирован.</p>')
        return '\n'.join([*out, '</html>'])
    plan = report['plan']
    candidates = {c['id']: c['spec'] for c in plan['candidates']}
    results = report['results']
    counters = Counter(item['status'] for item in results)
    out.extend([f"<p>В плане {plan['m']} кандидатов. Подтверждено проблем: {counters['подтверждено']}.</p>",
                '<p>SHA-256 плана: <code>' + escape(report['sha256']) + '</code></p>'])
    if not results:
        out.append('<p>Кандидатов для независимой проверки нет. F2 осталась закрыта.</p>')
    for item in results:
        spec = candidates[item['candidate_id']]
        out.append('<article><h2>' + escape(describe_spec(spec)) + '</h2>')
        out.append('<p>' + escape(item['status']) + '. ' + escape(item['reason']) + '</p>')
        measured = item.get('measurements')
        if measured:
            selected = next((m['value'] for m in measured['measurements'] if m['metric'] == 'accuracy'), None)
            reference = measured.get('reference_accuracy')
            if reference is None and selected is not None and measured['effect'] is not None:
                reference = selected + measured['effect']
            labels = ('В сегменте', 'Вне сегмента') if spec['kind'] == 'segment' else ('После изменения', 'До изменения')
            out.append(f"<p>Accuracy на F2. {labels[0]} — {percentage(selected)} ({measured['selected']} строк). "
                       f"{labels[1]} — {percentage(reference)} ({measured['reference']} строк).</p>")
            out.append(f"<p>Снижение — {percentage(measured['effect'], 'п. п.')}. "
                       f"Нижняя граница — {percentage(item['lower'], 'п. п.')}. "
                       f"Порог — {percentage(plan['threshold'], 'п. п.')}.</p>")
        evidence = (item.get('spec') or {}).get('experiment_id', '—')
        out.append('<p>Опыт F1: ' + escape(item['candidate_id']) + '. Измерение F2: ' + escape(evidence) + '</p></article>')
    return '\n'.join([*out, '</html>'])
