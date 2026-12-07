"""Prespecified V4 decision primitives. This module does not execute a study.

The protocol fixes grid order and candidate order; team approval remains pending.
"""
from itertools import product
import math

GRID_VALUES = {
    'B1': {'C': (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)},
    'B2': {'n_estimators': (200, 300), 'max_depth': (8, 12, 16, 20, None)},
    'B3': {'n_estimators': (150, 300), 'max_depth': (4, 6), 'learning_rate': (0.05, 0.1, 0.2)},
}
FINAL_CANDIDATES = ('B1', 'B2', 'B3', 'A2', 'A3-15', 'A3-10', 'A3-5')
BOOTSTRAP_PAIRS = (('B2_minus_B1', 'B2', 'B1'), ('B3_minus_B1', 'B3', 'B1'),
                   ('A1_minus_B3', 'A1', 'B3'), ('REDUCED_minus_A2', 'REDUCED', 'A2'),
                   ('FINAL_minus_B3', 'FINAL', 'B3'))


def configurations(family, parameter_order):
    values = GRID_VALUES[family]
    if len(parameter_order) != len(values) or set(parameter_order) != set(values):
        raise ValueError('Parameter order must list every grid parameter exactly once')
    return [dict(zip(parameter_order, combination))
            for combination in product(*(values[p] for p in parameter_order))]


def select_configuration(scores, *, tie_order):
    if not scores or len(scores) != len(tie_order) or set(scores) != set(tie_order):
        raise ValueError('Tie order must specify every configuration exactly once')
    if not all(math.isfinite(float(v)) for v in scores.values()):
        raise ValueError('Non-finite CV AP')
    return min(tie_order, key=lambda key: (-scores[key], tie_order.index(key)))


def select_final(scores, feature_counts, *, tie_order):
    if set(scores) != set(FINAL_CANDIDATES) or set(feature_counts) != set(FINAL_CANDIDATES):
        raise ValueError('Exactly all prespecified FINAL candidates are required')
    if len(tie_order) != len(scores) or set(tie_order) != set(scores):
        raise ValueError('FINAL tie order must specify each candidate exactly once')
    if not all(math.isfinite(float(v)) for v in scores.values()):
        raise ValueError('Non-finite validation AP')
    expected = {'B1': 21, 'B2': 21, 'B3': 21, 'A2': 21, 'A3-15': 15, 'A3-10': 10, 'A3-5': 5}
    if feature_counts != expected:
        raise ValueError('Candidate feature counts do not match the protocol')
    return min(tie_order, key=lambda key: (-scores[key], feature_counts[key], tie_order.index(key)))


def select_reduced(a2_ap, reduced_scores, *, tolerance, fallback):
    if set(reduced_scores) != {5, 10, 15} or not all(
        math.isfinite(float(v)) for v in [a2_ap, *reduced_scores.values(), tolerance]
    ) or tolerance < 0:
        raise ValueError('Invalid reduced scores or numerical tolerance')
    eligible = [k for k, ap in reduced_scores.items() if a2_ap - ap <= 0.01 + tolerance]
    if eligible:
        return f'A3-{min(eligible)}'
    if fallback != 'A2':
        raise ValueError('An approved fallback is required')
    return 'A2'
