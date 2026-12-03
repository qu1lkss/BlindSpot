"""Заключение O1 для просмотра и печати."""
from collections import Counter
from html import escape

from .storage import StudyError


def conclusion_html(study):
    report = study['confirmation']
    if not report or report['results'] is None or study['stage'] != 'итоги':
        raise StudyError(409, 'conclusion_pending', 'Заключение появится по завершении подтверждения.')
    results = report['results']
    counters = Counter(item['status'] for item in results)
    out = ['<!doctype html><html lang="ru"><meta charset="utf-8">',
           '<title>Заключение BlindSpot</title>',
           '<style>body{font:16px system-ui;max-width:65rem;margin:2rem auto;padding:1rem}'
           'table{border-collapse:collapse}th,td{padding:.55rem;border:1px solid #888;text-align:left}'
           '@media print{body{margin:0}thead{display:table-header-group}tr{break-inside:avoid}}</style>',
           '<h1>Заключение BlindSpot</h1>', '<p>Исследование ' + escape(study['id']) + '</p>',
           f"<p>В плане {report['plan']['m']} кандидатов. Подтверждено проблем: {counters['подтверждено']}.</p>",
           '<p>SHA-256 плана: <code>' + escape(report['sha256']) + '</code></p>']
    if not results:
        out.append('<p>Кандидатов для независимой проверки нет. F2 осталась закрыта.</p>')
    else:
        out.append('<table><thead><tr><th>Опыт F1</th><th>Измерение F2</th><th>Снижение accuracy</th>'
                   '<th>Нижняя граница</th><th>Решение</th><th>Основание</th></tr></thead><tbody>')
        def display_number(value):
            return format(value, '.6f') if value is not None else 'Не определено'

        for item in results:
            cells = [item['candidate_id'], (item.get('spec') or {}).get('experiment_id', '—'),
                     display_number((item.get('measurements') or {}).get('effect')),
                     display_number(item['lower']), item['status'], item['reason']]
            out.append('<tr>' + ''.join('<td>' + escape(str(value)) + '</td>' for value in cells) + '</tr>')
        out.append('</tbody></table>')
    return '\n'.join([*out, '</html>'])
