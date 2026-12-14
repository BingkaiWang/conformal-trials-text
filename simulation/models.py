"""Train-only feature transformations and nuisance regressions."""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class Infeasible(Exception):
    pass


def scale_train(x, tr):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            z = np.nanmedian(x[tr], axis=0)
        x = np.where(np.isfinite(x), x, np.nan_to_num(z))
    avg = x[tr].mean(axis=0)
    sd = x[tr].std(axis=0)
    keep = sd > 1e-10
    return (x[:, keep] - avg[keep]) / sd[keep]


class Design:

    def __init__(self, x, tr, emb, availability=None):
        self.tr = tr
        self.emb = emb
        self.raw = x
        self.base = scale_train(x, tr)
        self.pc = {}
        self.cache = {'structured': self.base}
        self.availability = availability

    def design(self, spec):
        if spec in self.cache:
            return self.cache[spec]
        if spec == 'availability':
            indicator = scale_train(np.asarray(self.availability)[:, None], self.tr)
            self.cache[spec] = np.column_stack([self.base, indicator])
            return self.cache[spec]
        if spec == 'oracle':
            return self.base
        tag = 'apple' if spec == 'apple5' else 'minilm'
        e = self.emb[tag]()
        if spec == 'ridge':
            return np.column_stack([self.raw, e])
        k = int(spec.removeprefix('pc').removeprefix('apple'))
        if tag not in self.pc:
            train = e[self.tr].astype('float64')
            avg = train.mean(axis=0)
            train -= avg
            gram = train @ train.T
            vals, vec = eigh(gram, subset_by_index=[max(0, len(train) - 50), len(train) - 1],
                check_finite=False)
            v = vals[::-1]
            left = vec[:, ::-1]
            pos = v > max(1e-12, v[0] * 1e-11)
            load = train.T @ left[:, pos] / np.sqrt(v[pos])
            self.pc[tag] = scale_train((e - avg) @ load, self.tr)
        scores = self.pc[tag]
        if k > scores.shape[1]:
            raise Infeasible(f'{spec} exceeds centered training rank {scores.shape[1]}')
        self.cache[spec] = np.column_stack([self.base, scores[:, :k]])
        return self.cache[spec]


def ols(x, rows, y):
    if len(rows) == 0:
        return (np.zeros(len(x)), True)
    design = np.column_stack([np.ones(len(x)), x])
    coef, _, rank, _ = np.linalg.lstsq(design[rows], y, rcond=1e-10)
    return (design @ coef, rank < design.shape[1])


def logistic(x, y, penalty=1.0):
    model = LogisticRegression(C=1.0 / penalty, solver='lbfgs', max_iter=250, tol=1e-07)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    return model


def supervised(x, rows, y, binary):
    grid = (0.1, 1.0, 10.0, 100.0)

    def pipeline(lam):
        model = LogisticRegression(C=1 / lam, solver='lbfgs',
            max_iter=350) if binary else Ridge(alpha=lam, solver='lsqr')
        return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
            StandardScaler(), model)
    folds = min(3, min(np.bincount(y.astype(int), minlength=2))) if binary else min(3, len(y))
    if folds >= 2:
        splitter = StratifiedKFold(folds, shuffle=True,
            random_state=73) if binary else KFold(folds, shuffle=True, random_state=73)
        splits = list(splitter.split(rows, y))
        losses = []
        for lam in grid:
            loss = []
            for it, iv in splits:
                fitted = pipeline(lam).fit(x[rows[it]], y[it])
                pred = fitted.predict_proba(x[rows[iv]])[:, 1] if binary else fitted.predict(x[rows[iv]])
                loss.extend((y[iv] - pred) ** 2)
            losses.append(np.mean(loss))
        best = grid[int(np.argmin(losses))]
    else:
        best = 10.0
    return (pipeline(best).fit(x[rows], y), folds < 2)


@dataclass
class Fit:
    value: np.ndarray
    empty: tuple = (False, False)
    degenerate: int = 0
    failed: int = 0


def fit_mu(design, spec, a, obs, yobs, oracle_mu=None):
    if spec == 'oracle':
        return Fit(oracle_mu)
    x = design.design(spec)
    mu = np.zeros((len(x), 2))
    empty = []
    deg = fail = 0
    for arm in (0, 1):
        rows = design.tr[(a[design.tr] == arm) & obs[design.tr]]
        empty.append(not len(rows))
        if not len(rows):
            continue
        try:
            if spec == 'ridge':
                model, bad = supervised(x, rows, yobs[rows], False)
                mu[:, arm] = model.predict(x)
            else:
                mu[:, arm], bad = ols(x, rows, yobs[rows])
            deg += int(bad)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, ConvergenceWarning):
            empty[-1] = True
            fail += 1
    return Fit(mu, tuple(empty), deg, fail)


def fit_p(design, spec, a, obs, true_p=None):
    if spec == 'oracle':
        return Fit(true_p)
    x = design.design(spec)
    tt = design.tr
    y = obs[tt].astype(int)
    if len(np.unique(y)) < 2:
        return Fit(np.full((len(x), 2), (y.sum() + 0.5) / (len(y) + 1)), degenerate=1)
    train = np.column_stack([a, x])
    try:
        if spec == 'ridge':
            model, bad = supervised(train, tt, y, True)
        else:
            model = logistic(train[tt], y)
            bad = False
        return Fit(np.column_stack([model.predict_proba(np.column_stack([np.full(len(a), j), x]))[:, 1] for j in (0, 1)]),
            degenerate=int(bad))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, ConvergenceWarning):
        return Fit(np.full((len(x), 2), (y.sum() + 0.5) / (len(y) + 1)), degenerate=1, failed=1)
