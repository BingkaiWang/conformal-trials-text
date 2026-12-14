"""Exact forward and inverse laws for the five sampled phrases."""
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
MASTER = 20261211
TRIAL_MAX, NTEST = 500, 1000
BANKS = [(ROOT / 'simulation' / 'phrases' / (name + '_bank.txt')).read_text().splitlines()
         for name in ('extrinsic', 'neutral', 'intrinsic')]
WORDS = np.array(sum(BANKS, []))
assert all(len(b) == len(set(b)) == 50 for b in BANKS)
# Rows index engagement strata, columns index the three disjoint 50-phrase banks.
BANK_PROBS = np.array([[1, 0, 0], [.5, .5, 0], [0, 1, 0], [0, .5, .5], [0, 0, 1]])
CUTS = np.array([-1.40, -.53, .53, 1.40])
# Distinct phrases can occur in several banks. Group by their exact membership.
vocabulary = sorted(set(WORDS))
membership = np.array([[word in bank for bank in BANKS] for word in vocabulary])
classes, group = np.unique(membership, axis=0, return_inverse=True)
K = len(classes)
word_group = dict(zip(vocabulary, group))
PHRASE_GROUP = np.array([word_group[w] for w in WORDS])
GROUP_PROBS = (BANK_PROBS @ classes.T) * np.bincount(group)[None, :] / 50.
NO_RESPONSE = K**5
POWERS = K ** np.arange(5)


def rng_for(rep, stream):
    return np.random.default_rng(np.random.SeedSequence([MASTER, rep, stream]))


def posterior_table(cuts):
    edges = np.r_[-np.inf, cuts, np.inf]
    prior = np.diff(ndtr(edges))
    density = np.exp(-.5 * edges**2) / np.sqrt(2*np.pi)
    tier_mean = -np.diff(density) / prior
    masses, means = np.zeros(NO_RESPONSE+1), np.zeros(NO_RESPONSE+1)
    for banks in product(range(K), repeat=5):
        key = int(np.dot(banks, POWERS))
        joint = prior * np.prod(GROUP_PROBS[:, banks], axis=1)
        if joint.sum():
            means[key] = joint @ tier_mean / joint.sum()
            masses[key] = .98 * joint.sum()
    masses[-1] = .02  # independent nonresponse, E(H|U)=0
    assert np.isclose(masses.sum(), 1) and abs(masses@means) < 1e-13
    return means, masses, np.sqrt(masses @ means**2)


def draw_text(rep):
    """The same independent participant draws are paired across scenario contrasts."""
    rng = rng_for(rep, 10)
    h_text = rng.normal(size=TRIAL_MAX + NTEST)
    tiers = np.searchsorted(CUTS, h_text)
    ranks = rng.random((len(tiers), 5))
    bank_id = (
        (ranks >= BANK_PROBS[tiers, 0, None]).astype(int)
        + (ranks >= np.cumsum(BANK_PROBS, axis=1)[tiers, 1, None]).astype(int))
    phrase = bank_id * 50 + rng.integers(0, 50, size=bank_id.shape)
    no_response = rng.random(len(tiers)) < .02
    code = PHRASE_GROUP[phrase] @ POWERS
    code[no_response] = NO_RESPONSE
    return h_text, phrase, code


def sentences(phrase, code):
    return ['No response' if k == NO_RESPONSE else '; '.join(WORDS[row]) for row, k in zip(phrase, code)]
