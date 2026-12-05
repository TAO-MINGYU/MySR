"""Single public custom-loss entry, preset retention and actual objective values."""

import inspect
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import clone

from mysr import MySRRegressor, TemplateExpressionSpec, jl
from mysr.deprecated import DEPRECATED_KWARGS
from mysr.julia_helpers import jl_serialize
from mysr.sr import _LOSS_PRESETS, _validate_custom_objective

REMOVED = ("elementwise_loss", "loss_function_expression", "loss", "full_objective")
MSE = """
function single_api_mse(expression, dataset, options)
    prediction, valid = eval_tree_array(expression, dataset.X, options)
    valid || return Inf
    errors = (prediction .- dataset.y).^2
    return dataset.weights === nothing ? sum(errors) / dataset.n :
        sum(errors .* dataset.weights) / sum(dataset.weights)
end
"""


def small_model(tmp_path, **overrides):
    config = {
        "binary_operators": ["+", "*"],
        "niterations": 1,
        "populations": 1,
        "population_size": 8,
        "ncycles_per_iteration": 3,
        "tournament_selection_n": 3,
        "maxsize": 7,
        "parallelism": "serial",
        "deterministic": True,
        "random_state": 41,
        "progress": False,
        "verbosity": 0,
        "child_refinement": "none",
        "should_optimize_constants": False,
        "output_directory": str(tmp_path),
    }
    config.update(overrides)
    return MySRRegressor(**config)


@pytest.mark.parametrize("name", REMOVED)
@pytest.mark.parametrize("value", [None, "(x, y) -> (x-y)^2"])
def test_removed_custom_loss_keywords_reject_every_public_route(tmp_path, name, value):
    assert name not in inspect.signature(MySRRegressor).parameters
    assert name not in MySRRegressor().get_params()
    assert name not in DEPRECATED_KWARGS
    with pytest.raises(TypeError, match=name):
        MySRRegressor(**{name: value})
    with pytest.raises(ValueError, match=name):
        MySRRegressor().set_params(**{name: value})
    with pytest.raises(TypeError, match=name):
        MySRRegressor.from_file(run_directory=tmp_path, **{name: value})


def test_single_loss_constructor_clone_and_checkpoint_contract():
    model = MySRRegressor(loss_function=MSE)
    assert clone(model).get_params() == model.get_params()
    restored = pickle.loads(pickle.dumps(model))
    assert restored.loss_function == MSE
    assert not set(REMOVED).intersection(restored.__dict__)


@pytest.mark.parametrize(
    "source", ["1.0", "L2DistLoss()", "(x, y) -> x-y", "(a,b,c,d,e)->0.0"]
)
def test_invalid_objectives_give_single_api_guidance(source):
    with pytest.raises(ValueError, match="loss_function"):
        _validate_custom_objective(jl.seval(source))


@pytest.mark.parametrize(
    "source", ["(args...) -> 0.0", "(e,d,o,args...) -> 0.0", "(e,d,o,idx) -> 0.0"]
)
def test_three_four_and_vararg_objectives_are_accepted(source):
    _validate_custom_objective(jl.seval(source))


@pytest.mark.parametrize("value", [1.0, {}, lambda x: x])
def test_loss_source_must_be_a_string(tmp_path, value):
    with pytest.raises(TypeError, match="Julia source"):
        small_model(tmp_path, loss_function=value).fit([[0.0], [1.0]], [0.0, 1.0])


@pytest.mark.parametrize("template", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("precision", [32, 64])
def test_custom_values_match_predictions_for_numeric_and_parameter_templates(
    tmp_path, template, weighted, precision
):
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = x[:, 0] ** 2 + 0.25
    weights = np.arange(1, len(y) + 1) if weighted else None
    spec = (
        TemplateExpressionSpec(
            expressions=["f"],
            variable_names=["x"],
            parameters={"p": 1},
            combine="f(x) + p[1]",
        )
        if template
        else None
    )
    model = small_model(
        tmp_path, expression_spec=spec, loss_function=MSE, precision=precision
    )
    model.fit(x, y, weights=weights)
    assert len(model.equations_) > 0
    assert model.julia_options_.loss_function is None
    assert model.julia_options_.loss_function_expression is not None
    for index, row in model.equations_.iterrows():
        errors = (model.predict(x, index=index) - y) ** 2
        expected = np.average(errors, weights=weights)
        np.testing.assert_allclose(row.loss, expected, rtol=2e-5, atol=2e-6)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(
        restored.predict(x), model.predict(x), rtol=2e-5, atol=2e-6
    )
    restored.set_params(warm_start=True).fit(x, y, weights=weights)


@pytest.mark.parametrize("four_args", [False, True])
def test_actual_batch_dataset_and_optional_indices(tmp_path, four_args):
    source = (
        """
    begin
        batch_sizes = Int[]
        full_sizes = Int[]
        function batch_objective(expression, dataset, options, idx)
            push!(full_sizes, dataset.n)
            X = idx === nothing ? dataset.X : dataset.X[:, idx]
            y = idx === nothing ? dataset.y : dataset.y[idx]
            push!(batch_sizes, length(y))
            prediction, valid = eval_tree_array(expression, X, options)
            valid || return Inf
            return sum((prediction .- y).^2) / length(y)
        end
        batch_objective
    end
    """
        if four_args
        else """
    begin
        batch_sizes = Int[]
        full_sizes = Int[]
        function batch_objective_three(expression, dataset, options)
            push!(batch_sizes, dataset.n)
            prediction, valid = eval_tree_array(expression, dataset.X, options)
            valid || return Inf
            return sum((prediction .- dataset.y).^2) / dataset.n
        end
        batch_objective_three
    end
    """
    )
    x = np.linspace(-1, 1, 40).reshape(-1, 1)
    model = small_model(tmp_path, loss_function=source, batching=True, batch_size=5)
    model.fit(x, x[:, 0] ** 2)
    sizes = list(jl.seval("batch_sizes"))
    assert 5 in sizes and len(x) in sizes
    if four_args:
        assert set(jl.seval("full_sizes")) == {len(x)}


@pytest.mark.parametrize("preset", sorted(_LOSS_PRESETS))
def test_every_builtin_preset_still_fits(tmp_path, preset):
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = x[:, 0] ** 2
    mode = (
        "asymmetry"
        if preset.startswith("asymmetric_")
        else "symmetry"
        if preset == "gaussian_nll"
        else "none"
    )
    uncertainty = (
        {"sigma_minus": np.full_like(y, 0.2), "sigma_plus": np.full_like(y, 0.4)}
        if mode == "asymmetry"
        else {"sigma": np.full_like(y, 0.2)}
        if mode == "symmetry"
        else {}
    )
    model = small_model(
        tmp_path, loss_preset=preset, uncertainty_mode=mode, loss_scale="linear"
    )
    model.fit(x, y, **uncertainty)
    assert len(model.equations_) > 0
    assert np.isfinite(model.equations_.loss).all()
    assert str(model.julia_options_.loss_preset) == preset
    assert model.loss_function is None


@pytest.mark.parametrize(
    "options", [{"loss_preset": "l1"}, {"uncertainty_mode": "symmetry"}]
)
def test_custom_and_builtin_uncertainty_boundaries_are_retained(tmp_path, options):
    with pytest.raises(ValueError, match="cannot be combined"):
        small_model(tmp_path, loss_function=MSE, **options).fit(
            [[0.0], [1.0]], [0.0, 1.0]
        )


@pytest.mark.parametrize(
    "old_kind", ["elementwise_loss", "loss_function", "loss_function_expression"]
)
def test_legacy_loss_sources_migrate_privately_with_equal_weighted_values(
    tmp_path, old_kind
):
    model = small_model(tmp_path)
    state = model.__getstate__()
    state.pop("_custom_loss_api_version")
    state.update(elementwise_loss=None, loss_function_expression=None)
    state[old_kind] = (
        "(p,t,w) -> w * abs(p-t)^3" if old_kind == "elementwise_loss" else MSE
    )
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    assert not set(REMOVED).intersection(restored.get_params())
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = x[:, 0] ** 2
    weights = np.arange(1, len(y) + 1)
    restored.fit(x, y, weights=weights)
    for index, row in restored.equations_.iterrows():
        residual = restored.predict(x, index=index) - y
        errors = (
            np.abs(residual) ** 3 if old_kind == "elementwise_loss" else residual**2
        )
        np.testing.assert_allclose(
            row.loss, np.average(errors, weights=weights), rtol=2e-5, atol=2e-6
        )


def test_named_template_custom_objective_replays_in_a_fresh_process(tmp_path):
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    spec = TemplateExpressionSpec(
        expressions=["f"], variable_names=["x"], combine="f(x)"
    )
    model = small_model(tmp_path, loss_function=MSE, expression_spec=spec).fit(
        x, x[:, 0] ** 2
    )
    path = tmp_path / "custom.pkl"
    path.write_bytes(pickle.dumps(model))
    script = """
import json, pickle, sys
import numpy as np
from mysr import MySRRegressor
with open(sys.argv[1], 'rb') as f: model = pickle.load(f)
x = np.linspace(-1, 1, 12).reshape(-1, 1)
prediction = model.predict(x)
assert model.julia_options_.loss_function_expression is not None
model.set_params(warm_start=True).fit(x, x[:, 0] ** 2)
print('REPLAY=' + json.dumps(prediction.tolist()))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        check=False,
        cwd=tmp_path,
        env=os.environ.copy(),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(
        line for line in result.stdout.splitlines() if line.startswith("REPLAY=")
    )
    np.testing.assert_allclose(
        json.loads(line[7:]), model.predict(x), rtol=2e-5, atol=2e-6
    )


@pytest.mark.parametrize("old_kind", ["elementwise_loss", "loss_function"])
@pytest.mark.parametrize("change_constraint", [False, True])
def test_legacy_resume_preserves_all_other_compatibility_checks(
    tmp_path, old_kind, change_constraint
):
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = x[:, 0] ** 2
    weights = np.arange(1, len(y) + 1)
    model = small_model(tmp_path, loss_function=MSE).fit(x, y, weights=weights)
    old_source = "(p,t,w) -> w*(p-t)^2" if old_kind == "elementwise_loss" else MSE
    legacy_options = jl.seval("""
        function (options, hook, source)
            values = map(fieldnames(typeof(options))) do name
                name === hook ? source : name === :loss_function_expression ? nothing :
                    getfield(options, name)
            end
            return typeof(options)(values...)
        end
    """)(model.julia_options_, jl.Symbol(old_kind), jl.seval(old_source))
    state = model.__getstate__()
    state.pop("_custom_loss_api_version")
    state.update(
        elementwise_loss=None, loss_function_expression=None, loss_function=None
    )
    state[old_kind] = old_source
    state["julia_options_stream_"] = jl_serialize(legacy_options)
    restored = MySRRegressor.__new__(MySRRegressor)
    restored.__setstate__(state)
    restored.set_params(warm_start=True)
    if change_constraint:
        from juliacall import JuliaError

        restored.set_params(maxsize=9)
        with pytest.raises(JuliaError, match="maxsize"):
            restored.fit(x, y, weights=weights)
    else:
        restored.fit(x, y, weights=weights)
        assert "_legacy_loss_migration_source_" not in restored.__dict__
        assert restored.julia_options_.loss_function_expression is not None
