import math
import subprocess
import sys
from pathlib import Path
import pytest
from diabetes_research.v4_policy import (BOOTSTRAP_PAIRS, FINAL_CANDIDATES, configurations,
    select_configuration, select_final, select_reduced)


def test_grid_cardinality_and_explicit_order():
    assert len(configurations('B1', ('C',))) == 10
    assert len(configurations('B2', ('n_estimators', 'max_depth'))) == 10
    assert len(configurations('B3', ('n_estimators', 'max_depth', 'learning_rate'))) == 12
    with pytest.raises(ValueError): configurations('B2', ('max_depth',))


def test_full_precision_and_configuration_ties():
    assert select_configuration({'a': 0.5, 'b': 0.500000000001}, tie_order=['a', 'b']) == 'b'
    assert select_configuration({'a': 0.5, 'b': 0.5}, tie_order=['b', 'a']) == 'b'
    with pytest.raises(ValueError): select_configuration({'a': math.nan}, tie_order=['a'])


def test_final_all_arms_and_ties():
    scores = dict.fromkeys(FINAL_CANDIDATES, 0.5)
    sizes = dict(zip(FINAL_CANDIDATES, (21, 21, 21, 21, 15, 10, 5)))
    assert select_final(scores, sizes, tie_order=list(FINAL_CANDIDATES)) == 'A3-5'
    scores['B1'] = 0.50000000001
    assert select_final(scores, sizes, tie_order=list(FINAL_CANDIDATES)) == 'B1'
    del scores['A3-10']
    with pytest.raises(ValueError): select_final(scores, sizes, tie_order=list(FINAL_CANDIDATES))


def test_reduction_and_fallback():
    assert select_reduced(.5, {5: .49, 10: .5, 15: .51}, tolerance=1e-12, fallback='A2') == 'A3-5'
    assert select_reduced(.5, {5: .4, 10: .4, 15: .4}, tolerance=1e-12, fallback='A2') == 'A2'
    with pytest.raises(ValueError): select_reduced(.5, {5: .4, 10: .4, 15: .4}, tolerance=0, fallback=None)


def test_five_declared_pairs():
    assert [x[0] for x in BOOTSTRAP_PAIRS] == ['B2_minus_B1', 'B3_minus_B1', 'A1_minus_B3', 'REDUCED_minus_A2', 'FINAL_minus_B3']


def test_entrypoint_is_closed_even_with_flags(tmp_path):
    runner = Path(__file__).parents[1] / 'scripts' / 'run_a4_dev.py'
    result = subprocess.run([sys.executable, str(runner), '--quick', '--data', str(tmp_path/'missing.csv')], capture_output=True, text=True)
    assert result.returncode != 0 and ('error:' in result.stderr or 'unrecognized arguments' in result.stderr)
    assert not list(tmp_path.iterdir())


def test_final_frozen_order_and_reduced_numerical_boundary():
    scores=dict.fromkeys(FINAL_CANDIDATES, .4)
    sizes=dict(zip(FINAL_CANDIDATES,(21,21,21,21,15,10,5)))
    scores['B1']=scores['B2']=.6
    assert select_final(scores,sizes,tie_order=list(FINAL_CANDIDATES))=='B1'
    assert select_reduced(.5,{5:.49-0.5e-12,10:.49,15:.49},tolerance=1e-12,fallback='A2')=='A3-5'
    assert select_reduced(.5,{5:.49-2e-12,10:.49,15:.49},tolerance=1e-12,fallback='A2')=='A3-10'
