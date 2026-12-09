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
    out = ['<!doctype html><html lang="ru"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>Заключение BlindSpot</title>',
           '''<style>
           * { box-sizing: border-box; }
           body { margin: 0; background: linear-gradient(135deg,#dce6ec,#f6f9fb); color: #192c39; font: 16px/1.6 system-ui, sans-serif; }
           main { width: min(92%, 64rem); margin: clamp(1rem, 4vw, 3rem) auto; overflow-wrap: anywhere; }
           header { border: 1px solid #738a98; border-radius: 20px; padding: clamp(1.3rem, 4vw, 3rem); color: #f6fbff; background: linear-gradient(115deg,#263945,#456273); }
           header p { margin-bottom: 0; color: #dce9f0; font: .86rem/1.6 monospace; }
           h1, h2 { font-weight: 580; letter-spacing: -.045em; line-height: 1.12; }
           h1 { margin: 0; font-size: clamp(2.1rem, 6vw, 4.3rem); }
           h2 { margin-top: 1.6rem; }
           article { margin-block: 1rem; padding: .4rem 1.5rem 1rem; background: rgb(255 255 255 / 76%); border: 1px solid #bacbd5; border-radius: 14px; }
           @media print { body, header, header p, article { background: white; color: black; } main { width: 100%; } article { break-inside: avoid; } }
           </style></head><body><main>''',
           '<header><h1>Заключение BlindSpot</h1><p>Исследование ' + escape(study['id']) + '</p></header>']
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
        return '\n'.join([*out, '</main></body></html>'])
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
    return '\n'.join([*out, '</main></body></html>'])
