"""Критик выбирает решение, численные аргументы всегда берём из задания F1."""

GUIDED = 'segments-v8'
ADAPTIVE = ('segments-v7', GUIDED)


def limited_change(nearest, min_group, planning_minimum):
    """Эвристика расходования бюджета F1. Не меняет критерий подтверждения на F2."""
    if not nearest:
        return False
    return (nearest['changed_rows'] < min_group or
            nearest['similarity'] >= .8 and max(nearest['added'], nearest['removed']) < planning_minimum)


def _points(value):
    if value is None:
        return 'нет оценки'
    return f'{value * 100:.2f}'.replace('.', ',') + ' п. п.'


def proposal_actions(task):
    """Коды разрешены только для рисков, выявленных при сравнении состава групп."""
    actions = {}
    proposal = task['proposal']
    for risk in task['risks']:
        if risk == 'coverage_tradeoff':
            evidence = ('Группа целиком в ранее найденных сегментах. '
                        f"Другой вариант охватывает {task['best_alternative_coverage']} новых строк F1.")
            change = 'Искать группу с новыми строками.'
        else:
            prior = task['nearest']
            if risk == 'near_duplicate':
                evidence = (f"По сравнению с ближайшей группой изменилось {prior['changed_rows']} строк F1 "
                            f"(добавлено {prior['added']}, исключено {prior['removed']}).")
            elif risk == 'weak_parent':
                evidence = ('Группа входит в ранее проверенную, где снижение точности составило '
                            f"{_points(prior['effect'])} В подгруппе {task['support']['selected']} строк F1.")
            else:
                raise ValueError('Неизвестный риск гипотезы.')
            change = ('Выбрать границу или категорию с меньшим пересечением.' if risk == 'near_duplicate'
                      else 'Проверить другую границу, чтобы отделить подгруппу с возможными ошибками.')
        actions['accept_'+risk] = dict(decision='accept',reason=evidence,feedback='Проверить отдельную гипотезу на F1.')
        actions['reject_'+risk] = dict(decision='reject',reason=evidence,feedback='Пропустить эту группу.')
        if task['alternatives'] and not proposal.get('parent') and proposal['rule']['op']!='and':
            actions['refine_'+risk] = dict(decision='refine',reason=evidence,feedback=evidence+' '+change)
    return actions


def result_actions(task):
    evidence = (f"На F1 снижение точности — {_points(task['effect'])}, порог — {_points(task['threshold'])} "
                f"В группе {task['selected']} строк, вне её {task['reference']}.")
    actions = {'stop':dict(decision='stop',feedback=evidence+' Завершить эту ветку.')}
    for i, option in enumerate(task['alternatives'],1):
        rule = option['rule']
        op = {'le':'≤','ge':'≥','eq':'='}[rule['op']]
        condition = f"{rule['feature']} {op} {rule['value']}"
        feedback = f"{evidence} Рассмотреть {condition} ({option['selected']} строк F1)."
        actions[f'refine_{i}'] = dict(decision='refine',feedback=feedback)
    return actions


def review_options(role, task):
    if task.get('strategy') not in ADAPTIVE:
        return None
    if role == 'result_critic':
        return result_actions(task)
    if role == 'critic' and task['risks']:
        nearest = task.get('nearest')
        if limited_change(nearest, task['min_group'], task['minimum_per_group']):
            return None  # Локальное решение, без генерации.
        return proposal_actions(task)
