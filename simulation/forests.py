"""Random-forest models for the synthetic sensitivity analysis."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from conformal import pseudo
from models import Fit

def estimator(seed):
    def predict(train, response, query, *, trees, leaf, probability=False):
        cls = RandomForestClassifier if probability else RandomForestRegressor
        model = cls(n_estimators=trees, min_samples_leaf=leaf, random_state=seed, n_jobs=1)
        model.fit(train, response)
        return model.predict_proba(query)[:, 1] if probability else model.predict(query)
    return predict

SETTINGS = {
    1: dict(outcome_trees=500, probability_trees=500, outcome_leaf=5, probability_leaf=10),
    2: dict(outcome_trees=1000, probability_trees=500, outcome_leaf=5, probability_leaf=50, stage_trees=1000, stage_leaf=5),
}

def nuisance(forest, x, d, train, settings):
    a, r, y = d["a"], d["obs"], d["yobs"]
    mu = np.zeros((len(x), 2))
    empty = []
    for arm in (0, 1):
        fit = train[(a[train] == arm) & r[train]]
        empty.append(len(fit) == 0)
        if len(fit):
            mu[:, arm] = forest(x[fit], y[fit], x, trees=settings["outcome_trees"],
                                        leaf=settings["outcome_leaf"])
    both_classes = np.unique(r[train]).size == 2
    if both_classes:
        predictors = np.column_stack((a[train], x[train]))
        query = np.vstack([np.column_stack((np.full(len(x), arm), x)) for arm in (0, 1)])
        p = forest(predictors, r[train], query, trees=settings["probability_trees"],
                           leaf=settings["probability_leaf"], probability=True).reshape(2, -1).T
    else:
        p = np.full((len(x), 2), (r[train].sum()+.5)/(len(train)+1))
    return Fit(mu, empty=tuple(empty)), Fit(p, degenerate=int(not both_classes))


def second_stage(forest, x, d, model, mu, settings):
    respondents = model[d["obs"][model]]
    if not len(respondents) or any(mu.empty):
        return np.zeros(len(x)), True, 0
    z = pseudo(d["a"][respondents], d["yobs"][respondents], mu.value[respondents])
    tau = forest(x[respondents], z, x, trees=settings["stage_trees"], leaf=settings["stage_leaf"])
    return tau, False, 0
