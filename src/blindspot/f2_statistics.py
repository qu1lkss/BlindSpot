"""Односторонняя оценка разности частот ошибок на F2."""
import math

METHOD = 'clopper-pearson-bonferroni-v2'
LEGACY = 'hoeffding-bonferroni'
SIGNAL = 'обнаружен сигнал'


def _errors(size, accuracy):
    # Исторические журналы содержат точную долю, без округления интерфейса.
    raw = size * (1 - accuracy)
    count = round(raw)
    if not 0 <= count <= size or abs(raw - count) > 1e-7:
        raise ValueError('Не удалось восстановить целое число ошибок.')
    return count


def _counts(kind, measured):
    n, k = measured['selected'], measured['reference']
    if kind == 'segment':
        accuracy = next(r['value'] for r in measured['measurements'] if r['metric'] == 'accuracy')
        reference = measured.get('reference_accuracy')
        if reference is None:
            reference = accuracy + measured['effect']
        a, b = _errors(n, accuracy), _errors(k, reference)
    elif kind in ('noise', 'missing'):
        a, b = measured['lost'], measured['gained']
        if n != k or type(a) is not int or type(b) is not int or min(a,b) < 0 or a+b > n:
            raise ValueError('Несовместимые числа пар.')
    else:
        raise ValueError('Неизвестный вид проверки.')
    effect = (a*k - b*n) / (n*k)
    if not math.isclose(effect, measured['effect'], abs_tol=1e-12, rel_tol=0):
        raise ValueError('Измеренная разность расходится со счётчиками.')
    return a, n, b, k, effect


def exact_decision(plan, kind, measured):
    from scipy.special import betaincinv, betainccinv
    from scipy.stats import binomtest, fisher_exact

    try:
        a, n, b, k, effect = _counts(kind, measured)
    except (KeyError, ValueError, StopIteration, TypeError, OverflowError):
        return {'status': 'недостаточно данных', 'lower': None,
                'reason': 'Нет согласованных счётчиков для проверки.'}

    # На каждую из двух односторонних границ выделяем половину уровня.
    # Для пар считаем частоты потерь и исправлений на одних и тех же строках.
    # Объединение границ не требует независимости этих двух частот.
    tail = plan['alpha'] / (2 * plan['m'])
    lo = 0. if a == 0 else float(betaincinv(a, n-a+1, tail))
    hi = 1. if b == k else float(betainccinv(b+1, k-b, tail))
    lower = lo-hi
    if kind == 'segment':
        test = 'fisher'
        p = fisher_exact([[a, n-a], [b, k-b]], alternative='greater').pvalue
    else:
        test = 'mcnemar'
        p = binomtest(a, a+b, .5, alternative='greater').pvalue if a+b else 1.
    adjusted = min(1., float(p) * plan['m'])
    exploratory = plan.get('mode') == 'exploratory'
    if lower > plan['threshold']:
        status = 'порог пройден' if exploratory else 'подтверждено'
        reason = 'Нижняя граница превышает порог.'
    elif effect > plan['threshold'] and adjusted <= plan['alpha']:
        status = SIGNAL
        reason = 'Ухудшение заметно, но нижняя граница не превысила порог.'
    else:
        status = 'порог не пройден' if exploratory else 'не подтверждено'
        reason = ('Измеренное снижение не превышает порог.' if effect <= plan['threshold']
                  else 'С учётом числа проверок данных для сигнала недостаточно.')
    return dict(status=status, reason=reason, lower=lower, signal_test=test, adjusted_p=adjusted)
