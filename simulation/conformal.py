"""Prediction sees observed trial data only. Test truths enter the evaluation separately."""
import numpy as np
from models import ols


def weighted_q(scores, weights, wtest, alpha):
    """Left empirical quantile with calibration mass at each score and test mass at infinity."""
    scores, weights, wtest = map(lambda x: np.asarray(x, dtype=float), (scores, weights, wtest))
    if scores.ndim != 1 or weights.shape != scores.shape:
        raise ValueError('Each calibration score needs exactly one calibration weight')
    valid_weights = np.isfinite(weights).all() and (weights > 0).all()
    valid_test_weights = np.isfinite(wtest).all() and (wtest > 0).all()
    if not (0 < alpha < 1 and valid_weights and valid_test_weights and np.isfinite(scores).all()):
        raise ValueError('Nonfinite scores or invalid weights or alpha')
    if not len(scores):
        return np.full(wtest.shape, np.inf)
    order = np.argsort(scores, kind='stable')
    cumulative_mass = np.cumsum(weights[order])
    required_mass = (1 - alpha) * (cumulative_mass[-1] + wtest)
    quantile_index = np.searchsorted(cumulative_mass, required_mass, side='left')
    return np.r_[scores[order], np.inf][quantile_index]


def pseudo(a, y, mu):
    a = np.asarray(a, dtype=int)
    return 4 * (a - 0.5) * (y - mu[np.arange(len(a)), a]) + mu[:, 1] - mu[:, 0]


def fit_stage(mu_fit, a, r, y, model, x):
    mm = model[r[model]]
    if not len(mm) or any(mu_fit.empty):
        return (np.zeros(len(x)), True, 0)
    z = pseudo(a[mm], y[mm], mu_fit.value[mm])
    try:
        tau, deg = ols(x, mm, z)
        return (tau, False, int(deg))
    except np.linalg.LinAlgError:
        return (np.zeros(len(x)), True, 1)


def weights(p, cap):
    return 1 / np.maximum(p, 1 / cap)


def ess(w):
    return float(w.sum() ** 2 / np.dot(w, w)) if len(w) else 0.0


def predict(alg, mu_fit, p_fit, stage, a, r, y, cal, test, arm_test, cap, alpha):
    """arm_test is factual assignment in A1 or the independent auxiliary draw in A2."""
    mu = mu_fit.value
    p = p_fit.value
    cc = cal[r[cal]]
    before = p[cc, a[cc]]
    w = weights(before, cap)
    cnt = np.bincount(a[cc], minlength=2)
    use = 1 - arm_test if alg == 1 else arm_test
    pt = p[test, use]
    wt = weights(pt, cap)
    n = len(test)
    out = dict(ess=ess(w), ess0=ess(w[a[cc] == 0]), ess1=ess(w[a[cc] == 1]), cal0=cnt[0],
        cal1=cnt[1], trunc_cal=np.mean(before < 1 / cap) if len(w) else np.nan,
        trunc_test=np.mean(pt < 1 / cap), min_p_test=np.min(pt), max_weight_test=np.max(wt),
        min_p_cal=np.min(before) if len(w) else np.nan,
        degenerate=mu_fit.degenerate + p_fit.degenerate, failed_fits=mu_fit.failed + p_fit.failed)
    if alg == 1:
        qs = []
        for arm in (0, 1):
            ca = cc[a[cc] == arm]
            q = weighted_q(np.abs(y[ca] - mu[ca, arm]), weights(p[ca, arm], cap),
                weights(p[test, arm], cap), alpha)
            if mu_fit.empty[arm]:
                q[:] = np.inf
            qs.append(q)
        out.update(qarm=np.column_stack(qs), muarm=mu[test], center=mu[test, use],
            q=np.choose(use, qs), empty_cal=cnt[use] == 0,
            fallback=np.array(mu_fit.empty)[use] | (cnt[use] == 0))
    else:
        tau, bad, deg = stage
        score = np.abs(pseudo(a[cc], y[cc], mu[cc]) - tau[cc])
        q = weighted_q(score, w, wt, alpha)
        if bad:
            q[:] = np.inf
        out.update(q=q, center=tau[test], empty_cal=np.full(n, len(cc) == 0),
            fallback=np.full(n, bad or not len(cc)), degenerate=out['degenerate'] + deg)
    return out


def union_stats(center, q, shifts, target):
    """All components are translates of a common symmetric interval."""
    shifts = np.asarray(shifts, dtype=float)
    if shifts.ndim == 1:
        shifts = shifts[:, None]
    shifts = np.sort(shifts, axis=0)
    distance = lambda point: np.min(np.abs(point - center - shifts), axis=0)
    gaps = np.diff(shifts, axis=0)
    width = 2 * q
    return (distance(target) <= q, width + np.minimum(gaps, width).sum(axis=0), distance(0) > q,
        width + shifts[-1] - shifts[0], np.any(gaps > width, axis=0), center + shifts[0] - q > 0,
        center + shifts[-1] + q < 0)


def evaluate(out, alg, delta, d, ii, mu, p, cap, return_lengths=False):
    a = d['a'][ii]
    truth = d['ite'][ii]
    fact = d['fact'][ii]
    q = out['q']
    d0, d1 = delta
    if alg == 1:
        ctr = np.where(a == 1, fact - out['center'], out['center'] - fact)
        sh = [np.zeros(len(a)), np.where(a == 1, d0, -d1)]
    else:
        ctr = out['center']
        sh = [0.0, -d1, d0, d0 - d1]
    if d0 == 0 and d1 == 0:
        covered = np.abs(truth - ctr) <= q
        length = 2 * q
        excl = np.abs(ctr) > q
        hull = length
        dis = np.zeros(len(a), bool)
        above = ctr - q > 0
        below = ctr + q < 0
    else:
        covered, length, excl, hull, dis, above, below = union_stats(ctr, q, sh, truth)
    if np.isnan(length).any() or not np.isfinite(truth).all():
        raise ValueError('Invalid target or prediction')
    finite = np.isfinite(length)
    keys = ('ess', 'ess0', 'ess1', 'cal0', 'cal1', 'trunc_cal', 'trunc_test', 'min_p_test',
        'min_p_cal', 'max_weight_test', 'degenerate', 'failed_fits')
    z = {k: out[k] for k in keys}
    z.update(test_n=len(a), coverage=covered.mean(), median_length=np.median(length),
        norm_length=np.median(length) / d['sd'], infinite=(~finite).mean(),
        finite_coverage=covered[finite].mean() if finite.any() else np.nan,
        finite_mean=length[finite].mean() if finite.any() else np.nan,
        finite_median=np.median(length[finite]) if finite.any() else np.nan,
        exclude_zero=excl.mean(), positive=above.mean(), negative=below.mean(),
        disconnected=dis.mean(), hull_median=np.median(hull), fallback=out['fallback'].mean(),
        calibration_infinite=(~finite & ~out['fallback']).mean(),
        empty_cal=out['empty_cal'].mean(), outcome_mse=np.mean((mu[ii] - d['tilde'][ii]) ** 2),
        brier=np.mean((p[ii] - d['rp'][ii]) ** 2),
        ipw_mae=np.mean(np.abs(1 / d['p'][ii] - weights(p[ii], cap))), true_ite_sd=np.std(truth),
        true_ite_mean=np.mean(truth), ite_q10=np.quantile(truth, 0.1), ite_q90=np.quantile(truth, 0.9))
    for j in (0, 1):
        subset = a == j
        z['coverage' + str(j)] = covered[subset].mean()
        z['length' + str(j)] = np.median(length[subset])
        if alg == 1:
            po = out['muarm'][:, j]
            radius = out['qarm'][:, j]
            yt = d['pot'][ii, j]
            z['po_coverage' + str(j)] = np.mean(np.minimum(np.abs(yt - po),
                np.abs(yt - po + delta[j])) <= radius)
    z.update(hits=int(covered.sum()), finite_n=int(finite.sum()),
        finite_hits=int((covered & finite).sum()), finite_length_sum=length[finite].sum())
    return (z, length[finite]) if return_lengths else z
