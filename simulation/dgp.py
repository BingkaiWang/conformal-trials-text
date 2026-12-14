"""Synthetic and finite-empirical Brighten populations. Truth stays outside model inputs."""
from dataclasses import dataclass
from functools import lru_cache
import re
import numpy as np
import pandas as pd
from scipy.special import expit, roots_hermitenorm
from scipy.optimize import brentq
from textlaw import CUTS, ROOT, TRIAL_MAX, NTEST, draw_text, posterior_table, rng_for
COEF = {'strong': (1.0, 5.5, 0.2, 2.1), 'moderate': (3.95, 3.95, 1.49, 1.49),
    'none': (3.95, 3.95, 2.11, 0.0)}
MEAN, MASS, T_SD = posterior_table(CUTS)
HELP = '\\b(mental health|brain health|mood|manage daily issues|depress\\w*|anxi\\w*|stress\\w*|help[- ]seeking|therapy|counsel\\w*)\\b'
INCENTIVE = '\\b(financial incentives?|incentives?|gift cards?|giftcards?|compensation|compensated|money|cash|paid|payment|payments|pay|reward[s]?)\\b'
PHQ = {'Not at all': 0, 'Several days': 1, 'More than half the days': 2, 'Nearly every day': 3}
CATEGORY_LEVELS = {'gender': ['Female', 'Male'],
    'education': ['Community College', 'Elementary School', 'Graduate Degree', 'High School', 'University'],
    'working status': ['No', 'Yes'],
    'marital_status': ['Married/Partner', 'Separated/Widowed/Divorced', 'Single'],
    'device': ['Android', 'Not mentioned', 'iPhone']}
CAT = list(CATEGORY_LEVELS)


def motivation(s):
    t = str(s).lower()
    return int(bool(re.search(HELP, t))) - int(bool(re.search(INCENTIVE, t)))


@dataclass(frozen=True)
class Scenario:
    name: str
    n: int
    miss: tuple
    info: str = 'moderate'
    domain: str = 'synthetic'
    hetero: bool = True
    rho: float = 0.5
    delta: tuple = (0.0, 0.0)
    floor: float = 0.05


@lru_cache(maxsize=1)
def brighten():
    need = CAT + ['age', 'download_reason'] + ['phq9_' + str(j) for j in range(1, 10)]
    d = pd.read_csv(ROOT / 'data' / 'Brighten data.csv', usecols=need, keep_default_na=False)
    items = pd.DataFrame({k: d[k].map(PHQ) for k in need if k.startswith('phq9_')})
    total = items.sum(axis=1, min_count=9).to_numpy()
    complete = np.where(np.isfinite(total), total, np.nanmean(total))
    s = (complete - complete.mean()) / complete.std()
    raw = d.download_reason.map(motivation).to_numpy()
    t = (raw - raw.mean()) / raw.std()
    encoded = pd.DataFrame({k: pd.Categorical(d[k], categories=v) for k, v in CATEGORY_LEVELS.items()})
    if encoded.isna().any().any():
        raise ValueError('Unexpected Brighten baseline category')
    dummy = pd.get_dummies(encoded, drop_first=True, dtype=float)
    x = np.column_stack([pd.to_numeric(d.age), total, np.isnan(total), dummy])
    profile = pd.DataFrame(x).fillna(-9999).astype(str).agg('|'.join, axis=1)
    mean_t = pd.Series(t).groupby(profile).transform('mean').to_numpy()
    reason = d.download_reason.str.strip().str.casefold()
    available = ~reason.isin(['', 'no response']).to_numpy()
    return dict(s=s, t=t, x=x, mean_t=mean_t, raw=raw, total=total, available=available)


def clip_p(lin, floor=0.05):
    return np.clip(expit(lin), floor, 0.99)


def eta_for(lp, w, missing, floor):
    if missing == 0:
        return np.inf
    return brentq(lambda e: np.sum(w * clip_p(e + lp, floor)) - (1 - missing), -35, 35, xtol=1e-13)


@lru_cache(maxsize=None)
def population(domain, info, miss, hetero, delta, floor=0.05):
    if domain == 'brighten':
        b = brighten()
        s, t = (b['s'], b['t'])
        w = np.full(len(s), 1 / len(s))
        lp = 1.49 * s - (1.49 * t if info != 'none' else 0.0)
        bs = bh = 3.95
        eb2 = lambda a: np.sum(w * ((bs + 0.5 * a * hetero) * s + (bh + a * hetero) * t + a * hetero) ** 2) + 1.0
        m = t
    else:
        bs, bh, gs, gu = COEF[info]
        vals, ix = np.unique(MEAN[MASS > 0], return_inverse=True)
        pw = np.bincount(ix, weights=MASS[MASS > 0])
        nodes, nw = roots_hermitenorm(160)
        nw = nw / np.sqrt(2 * np.pi)
        s = np.repeat(nodes, len(vals))
        m = np.tile(vals, len(nodes))
        w = np.outer(nw, pw).ravel()
        lp = gs * s - gu * m / T_SD
        if info == 'none':
            m = np.zeros_like(m)
        noise2 = 0.49 + 0.56 * np.sqrt(2 / np.pi) + 0.16
        eb2 = lambda a: (bs + 0.5 * a * hetero) ** 2 + (bh + a * hetero) ** 2 + (a * hetero) ** 2 + noise2
    eta = tuple((eta_for(lp, w, j, floor) for j in miss))
    first, second = ([], [])
    for a in (0, 1):
        om = 1 - (clip_p(eta[a] + lp, floor) if miss[a] else np.ones_like(lp))
        d = delta[a]
        mu = (bs + 0.5 * a * hetero) * s + (bh + a * hetero) * m + a * hetero
        first.append(np.sum(w * (mu - om * d)))
        second.append(eb2(a) + np.sum(w * om * (d * d - 2 * d * mu)))
    return (eta, float(np.sqrt(np.mean(second) - np.mean(first) ** 2)))


def paired_errors(a, factual, innovation, rho):
    other = rho * factual + np.sqrt(1 - rho * rho) * innovation
    return (np.where(a == 0, factual, other), np.where(a == 1, factual, other))


def make(sc, rep):
    b = brighten() if sc.domain == 'brighten' else None
    idx = np.r_[np.arange(sc.n), TRIAL_MAX + np.arange(NTEST)]
    size = TRIAL_MAX + NTEST
    rng = rng_for(rep, 30)
    s_all = rng.normal(size=size)
    hidden = rng.normal(size=size)
    a = rng.integers(0, 2, size=size)
    aux = rng.integers(0, 2, size=size)
    f, innov = rng.normal(size=(2, size))
    unif = rng.random(size)
    if b is None:
        h, _, key = draw_text(rep)
        s = s_all
        t = MEAN[key] / T_SD
        m = MEAN[key]
        if sc.info == 'none':
            h = hidden
            m = np.zeros_like(m)
        bs, bh, gs, gu = COEF[sc.info]
        lp = gs * s - gu * t
        x = s[:, None]
        sigma = 0.7 + 0.4 * np.abs(h)
        eidx = idx
    else:
        rngb = rng_for(rep, 15)
        rows = rngb.integers(0, len(b['s']), size=size)
        text_rows = rows if sc.info != 'none' else rngb.integers(0, len(b['s']), size=size)
        s = b['s'][rows]
        h = b['t'][rows]
        t = b['t'][text_rows]
        m = h if sc.info != 'none' else b['mean_t'][rows]
        bs = bh = 3.95
        lp = 1.49 * s - (1.49 * t if sc.info != 'none' else 0.0)
        x = b['x'][rows]
        sigma = 1.0
        eidx = text_rows[idx]
    eta, sd = population(sc.domain, sc.info, sc.miss, sc.hetero, sc.delta, sc.floor)
    p = np.column_stack([clip_p(v + lp, sc.floor) if sc.miss[i] else np.ones(size) for i,
        v in enumerate(eta)])
    rpot = unif[:, None] < p
    eps = paired_errors(a, f, innov, sc.rho)
    mu = np.column_stack([bs * s + bh * m + j * sc.hetero * (1 + 0.5 * s + m) for j in (0, 1)])
    latent = np.column_stack([bs * s + bh * h + j * sc.hetero * (1 + 0.5 * s + h) for j in (0, 1)])
    tilde = latent + np.column_stack([sigma * e for e in eps])
    y = tilde - ~rpot * np.array(sc.delta)
    take = lambda v: v[idx]
    fact = y[np.arange(size), a]
    r = rpot[np.arange(size), a]
    return dict(x=take(x), a=take(a), aux=take(aux), obs=take(r),
        yobs=take(np.where(r, fact, np.nan)), fact=take(fact), pot=take(y), tilde=take(tilde),
        ite=take(y[:, 1] - y[:, 0]), mu=take(mu), latent=take(latent), p=take(p), rp=take(rpot),
        s=take(s), text=take(t), h=take(h), eidx=eidx, sd=sd, oracle_score=take(m),
        available=b['available'][eidx] if b is not None else None)
