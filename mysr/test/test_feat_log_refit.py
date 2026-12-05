"""Full-training log refit must preserve replay and decline transactionally."""
import copy
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mysr import _feat_log_refit as refit_module
from mysr._feat_log_refit import _log_atom, refit_log_initialization
from mysr._feature_initialization import fit_affine, formula, predict_affine
from mysr.feat_engine import FeatureBundleProposal, FeatureEngineeringEnsemble
from mysr.feature_engineering import FeatureComplexitySpec, FeatureNode, FeatureProposal


def _fixture():
    rng = np.random.default_rng(33631)
    X = rng.uniform(-.8, 1.5, (128, 5))
    costs = FeatureComplexitySpec.from_user(5)
    atom = _log_atom(.6, -2.8, 3)
    nodes = (atom, FeatureNode('mul', (FeatureNode.variable(2), atom)),
             FeatureNode('mul', (FeatureNode.variable(0), FeatureNode.variable(4))))
    names = [f'x{i}' for i in range(5)]
    generated = tuple(f'feat_v1_{i}' for i in range(3))
    proposals = [FeatureProposal(operator='feat_evolved', left_index=0, right_index=0,
        name=name, expression=node.expression(names), node=node, feature_kind='feat_evolved',
        complexity=node.ast_complexity(costs), depth=node.depth, invariance_score=0.,
        relevance_score=1., support_fraction=1., accepted=True)
        for name, node in zip(generated, nodes)]
    bundle = FeatureBundleProposal(nodes=nodes, names=generated,
        expressions=tuple(node.expression(names) for node in nodes),
        downstream_columns=tuple(names)+generated, construction_nmse=.01, validation_nmse=.02,
        baseline_validation_nmse=1., improvement_score=.98, complexity=29., generation=0,
        coefficients=(.95, -.2, .1), accepted=True)
    engine = SimpleNamespace(accepted_proposals_=proposals, proposals_=proposals,
        accepted_bundles_=[bundle], report_={'curve_parameter_search': {
            'selected_shape': dict(family='log_abs', column=3, modulator=2, slope=.6, intercept=-2.8)}})
    ensemble = FeatureEngineeringEnsemble([('feat', engine)], names, max_generated_features=3)
    values = ensemble.transform(X)
    y = .95*values[:, 5]-.2*values[:, 6]+.1*values[:, 7]+.025*X[:, 2]+.15+rng.normal(0, .001, len(X))
    head = fit_affine(values, y, [5, 6, 7])
    report = dict(status='proposed', head=head, formulas=[formula(head, ensemble.get_feature_names_out())],
        linear_solve_calls=4, internal_validation_nmse=.02, proposed_complexity=29,
        required_features=list(generated))
    return X, y, ensemble, engine, report, costs


def test_refit_updates_nodes_bundles_and_reports_without_mutating_selection():
    X, y, ensemble, engine, report, costs = _fixture()
    original = pickle.dumps((ensemble, report))
    result, head = refit_log_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    assert result is not ensemble and head['log_parameter_refit']['status'] == 'accepted'
    assert pickle.dumps((ensemble, report)) == original
    assert head['linear_solve_calls'] == 5 and head['log_parameter_refit']['linear_solve_attempts'] == 1
    old = predict_affine(report['head'], ensemble.transform(X))
    new = predict_affine(head['head'], result.transform(X))
    # An irreducible noise realization prevents arbitrary reduction ratios.
    # Independent QR verifies the global linear optimum for this fixed pole.
    design = np.column_stack([ensemble.transform(X)[:, 5:8], X[:, 2], np.ones(len(X))])
    q, r = np.linalg.qr(design, mode='reduced')
    oracle = design @ np.linalg.solve(r, q.T@y)
    np.testing.assert_allclose(new, oracle, rtol=2e-11, atol=2e-12)
    assert np.mean((new-y)**2) < np.mean((old-y)**2)
    for proposal, record in zip(result.accepted_proposals_, result.report_['accepted_features']):
        assert proposal.expression == proposal.node.expression(result.variable_names_in_) == record['expression']
        assert proposal.complexity == proposal.node.ast_complexity(costs)
    for bundle, record in zip(result.accepted_bundles_, result.report_['accepted_bundles']):
        assert list(bundle.expressions) == record['expressions']
        assert bundle.expressions == tuple(node.expression(result.variable_names_in_) for node in bundle.nodes)
        assert record['selection_metric_scope'] == 'before_full_training_parameter_refit'
    assert head['internal_validation_nmse'] == report['internal_validation_nmse']
    assert head['internal_validation_scope'] == 'before_full_training_parameter_refit'
    assert result.report_['engine_reports']['feat']['parameter_scope'] == 'before_full_training_log_refit'


@pytest.mark.parametrize('operation', ['deepcopy', 'pickle'])
def test_refit_roundtrip_preserves_aliases_and_transforms(operation):
    X, y, ensemble, engine, report, costs = _fixture()
    result, head = refit_log_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    restored = copy.deepcopy((result, head)) if operation == 'deepcopy' else pickle.loads(pickle.dumps((result, head)))
    np.testing.assert_array_equal(restored[0].transform(X), result.transform(X))
    assert restored[1] == head


def test_fresh_process_replays_the_saved_feature_graph(tmp_path):
    X, y, ensemble, engine, report, costs = _fixture()
    result, head = refit_log_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    (tmp_path/'state.pkl').write_bytes(pickle.dumps((result, head)))
    np.savez(tmp_path/'inputs.npz', X=X, expected=result.transform(X))
    script = '''import pickle,sys,types
from pathlib import Path
package=types.ModuleType('mysr');package.__path__=[sys.argv[1]];sys.modules['mysr']=package
import numpy as np
folder=Path(sys.argv[2])
ensemble,head=pickle.loads((folder/'state.pkl').read_bytes())
with np.load(folder/'inputs.npz') as arrays:
    np.testing.assert_array_equal(ensemble.transform(arrays['X']),arrays['expected'])
assert 'juliacall' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', script, str(Path(__file__).parents[1]), str(tmp_path)],
        check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))


@pytest.mark.parametrize('failure', ['shape', 'nonfinite', 'missing_modulator', 'unsafe_scale', 'linalg', 'worse_loss'])
def test_declines_leave_the_original_graph_and_initializer_intact(monkeypatch, failure):
    X, y, ensemble, engine, report, costs = _fixture()
    if failure == 'shape':
        engine.report_['curve_parameter_search']['selected_shape']['family'] = 'exp'
    elif failure == 'nonfinite':
        X[0, 0] = np.nan
    elif failure == 'missing_modulator':
        report['head']['indices'] = [5, 7]
        report['head']['coefficients'] = report['head']['coefficients'][:2]
    elif failure == 'unsafe_scale':
        monkeypatch.setattr(refit_module, 'aligned_scale', lambda *args: None)
    elif failure == 'linalg':
        def reject(*args, **kwargs):
            raise np.linalg.LinAlgError('test numerical rejection')
        monkeypatch.setattr(refit_module.np.linalg, 'lstsq', reject)
    else:
        solve = refit_module.np.linalg.lstsq
        def perturb(*args, **kwargs):
            result = solve(*args, **kwargs)
            beta = result[0].copy(); beta[0] += 100.
            return (beta, *result[1:])
        monkeypatch.setattr(refit_module.np.linalg, 'lstsq', perturb)
    before = pickle.dumps((ensemble, report))
    result, head = refit_log_initialization(ensemble, engine, X, y, ensemble.get_feature_names_out(), report, costs)
    assert result is ensemble and head['log_parameter_refit']['status'] == 'declined'
    assert head['head'] == report['head'] and head['formulas'] == report['formulas']
    assert pickle.dumps((ensemble, report)) == before


def test_public_preparation_uses_the_refitted_matrix_and_metadata():
    from mysr import MySRRegressor
    from mysr.feature_engineering import FEATEngineConfig, FeatureEngineeringConfig, SurrogateEngineConfig
    rng = np.random.default_rng(33637)
    X = rng.uniform(-.8, 1.5, (128, 5))
    clean = (1.1-.2*X[:, 2])*np.log(2.7-.6*X[:, 3])+.1*X[:, 0]*X[:, 4]-.15
    y = clean+rng.normal(0, .01*np.std(clean), len(X))
    model = MySRRegressor(maxsize=30, auto_feature_engineering=True,
        feature_engineering_config=FeatureEngineeringConfig(max_generated_features=3,
            surrogate_engine=SurrogateEngineConfig(enabled=False),
            feat_engine=FEATEngineConfig(enabled=True, population_size=8, generations=2,
                max_evaluations=32, max_seed_nodes=24, max_depth=4, max_bundle_size=3,
                max_generated_features=3, unary_operators=('log_abs',), binary_operators=('add','mul','div'),
                seed_layout='screened_global', seed_screen_budget=32, evolution_reserve=8,
                proxy_model='sparse_affine', proxy_max_terms=3, proxy_max_complexity=30,
                min_validation_improvement=.03, seed_search=True, seed_max_terms=3,
                parameterized_curve_budget=512, parameterized_curve_interactions=True,
                parameterized_curve_families=('log_abs',))))
    transformed, names, complexities, _ = model._fit_auto_feature_engineering(
        X, y, np.asarray([f'x{i}' for i in range(5)]), None, None, None, np.random.RandomState(33641))
    head = model.feature_engineering_report_['search_initialization']
    assert head['status'] == 'proposed' and head['log_parameter_refit']['status'] == 'accepted'
    np.testing.assert_array_equal(transformed, model.feature_engineer_.transform(X))
    assert list(names) == model.feature_engineer_.get_feature_names_out()
    for i, proposal in enumerate(model.feature_engineer_.accepted_proposals_):
        assert complexities[5+i] == proposal.complexity
        assert model.engineered_feature_expressions_[proposal.name] == proposal.expression
        assert model.engineered_feature_metadata_[i]['expression'] == proposal.expression
        assert model.feature_engineering_report_['accepted_features'][i]['expression'] == proposal.expression
        np.testing.assert_array_equal(transformed[:, 5+i], proposal.node.evaluate(X))
