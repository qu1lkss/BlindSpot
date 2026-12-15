"""Односторонние границы для разности, стандартизованной по составу F2."""
import csv
import json
import sys
from pathlib import Path
from scipy.stats import beta, binomtest

def bound(count, size, alpha, upper):
    if upper:
        v = 1.0 if count == size else beta.ppf(1-alpha, count+1, size-count)
    else:
        v = 0.0 if count == 0 else beta.ppf(alpha, count, size-count+1)
    ref = binomtest(count, size, alternative='less' if upper else 'greater').proportion_ci(1-alpha)
    assert abs(v-(ref.high if upper else ref.low)) < 1e-9
    return v

def analyse(data):
    m = data['family_size']
    assert m == len(data['groups']) == 10
    alpha = .05/(4*m)
    for g in data['groups']:
        d = dict(rank=g['rank'])
        diff = lower = 0.
        for key, other in [('fp','tn'), ('fn','tp')]:
            left, right = g['group'], g['complement']
            a, b = left[key], right[key]
            n, k = a + left[other], b + right[other]
            assert a + b == data['f2'][key] and n + k == data['f2'][key] + data['f2'][other]
            w = (n+k)/data['f2']['n']
            d[key+'_weight'] = w
            d[key+'_effect'] = a/n - b/k
            d[key+'_lower'] = bound(a,n,alpha,False) - bound(b,k,alpha,True)
            diff += d[key+'_effect'] * w
            lower += d[key+'_lower'] * w
        yield dict(**d, standardized=diff, lower=lower, above=lower>.05)

if __name__ == '__main__':
    source = Path(__file__).resolve().parents[1]/'docs/evidence/23-review-robustness/results.json'
    rows = list(analyse(json.loads(source.read_text(encoding='utf-8'))['credit']))
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
