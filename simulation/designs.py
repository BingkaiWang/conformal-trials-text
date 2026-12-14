"""Prespecified data-generating and analysis grids. Overlapping comparisons share an ID."""
import json
from pathlib import Path
from itertools import product
import pandas as pd
from dgp import Scenario

PRIMARY = ('structured', 'pc5', 'oracle')
def main_grid():
    scenarios, runs = {}, {}

    def scenario(n=500, info='moderate', miss=(.6, .6), domain='synthetic',
                 rho=.5, delta=(0, 0), floor=.05):
        name = (f'{domain}_{info}_n{n}_m{miss[0]*100:.0f}-{miss[1]*100:.0f}'
                f'_floor{floor:g}_rho{rho:g}_d{delta[0]:g}-{delta[1]:g}')
        sc = Scenario(name, n, miss, info, domain, True, rho, delta, floor)
        scenarios[name] = sc
        return sc

    def add(sc, section, pairs=None, algs=(1, 2), fixed_stage=None, shift=(0, 0), alpha=.1):
        if pairs is None:
            pairs = zip(PRIMARY, PRIMARY)
        for outcome, observation in pairs:
            for alg in algs:
                stage = (fixed_stage or outcome) if alg == 2 else 'unused'
                key = (sc.name, alg, outcome, observation, stage, *shift, round(1/sc.floor), alpha)
                runs.setdefault(key, set()).add(section)

    for n, missing, info in product((200, 500), (.3, .6), ('strong', 'moderate', 'none')):
        add(scenario(n, info, (missing, missing), floor=.10), 'Main')
    for missing in (.3, .6):
        methods = ('structured', 'availability', 'pc5', 'oracle')
        add(scenario(miss=(missing, missing), domain='brighten', floor=.10), 'Brighten', zip(methods, methods))
    return scenarios, method_grid(runs)


def method_grid(runs):
    cols = ['scenario', 'alg', 'y', 'r', 'stage', 'd0', 'd1', 'cap', 'alpha']
    return pd.DataFrame([dict(id=i, **dict(zip(cols, key)), sections='|'.join(sorted(sections)))
                         for i, (key, sections) in enumerate(runs.items())])


def supplement_grid():
    cfg = json.loads(Path(__file__).with_name("supplement.json").read_text())
    populations, cells = {}, {}
    methods = cfg["methods"]
    reference_n = cfg["reference_n"]
    reference_missing = tuple(cfg["reference_missing"])
    reference_floor = cfg["reference_floor"]

    def population(n=reference_n, missing=reference_missing, floor=reference_floor, delta=(0, 0)):
        name = (f"synthetic_{cfg['text_information']}_n{n}_m{100*missing[0]:.0f}-{100*missing[1]:.0f}"
                f"_floor{floor:g}_rho{cfg['error_correlation']:g}_d{delta[0]:g}-{delta[1]:g}")
        populations[name] = Scenario(name, n, tuple(missing), cfg["text_information"], "synthetic",
                                     cfg["heterogeneous"], cfg["error_correlation"], tuple(delta), floor)
        return populations[name]

    def add(pop, section, pairs, fixed_stage=False, shift=(0, 0)):
        for y, r in pairs:
            for alg in (1, 2):
                stage = "unused" if alg == 1 else ("structured" if fixed_stage else y)
                key = (pop.name, alg, y, r, stage, *shift, round(1/pop.floor), cfg["alpha"])
                cells.setdefault(key, set()).add(section)

    ref = population()
    add(ref, "B2a", product(methods, repeat=2), fixed_stage=True)
    for missing in (reference_missing, tuple(cfg["differential_missing"])):
        add(population(missing=missing), "B2b", zip(methods, methods))
    for shift in cfg["analysis_shifts"]:
        add(population(delta=cfg["true_mnar_shift"]), "B3", zip(methods, methods), shift=shift)
    for rep in cfg["representations"]:
        add(ref, "B4y", [(rep, "pc5")], fixed_stage=True)
        add(ref, "B4r", [("pc5", rep)], fixed_stage=True)
    for missing, floor in product(cfg["small_missing"], cfg["small_floors"]):
        add(population(cfg["small_n"], (missing, missing), floor), "B5", zip(methods, methods))
    return populations, method_grid(cells)
