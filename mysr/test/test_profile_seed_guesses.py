import json

import numpy as np
import pytest

from mysr.profile_seed_guesses import plan_profile_guesses


def test_ranked_and_grouped_guesses_share_library_but_reserve_different_hypotheses():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(512, 2))
    y = 3 * x[:, 0] + 1.5 * x[:, 1] + 0.1 * np.sin(x[:, 0])
    args = dict(groups={"first": {"features": ["p"], "operators": ["sin"]},
                        "second": {"features": ["q"]}},
                unary_operators=["sin"], binary_operators=["+", "*"], max_guesses=2)
    ranked, a = plan_profile_guesses(x, y, ["p", "q"], grouped=False, **args)
    grouped, b = plan_profile_guesses(x, y, ["p", "q"], grouped=True, **args)
    assert a["library_sha256"] == b["library_sha256"]
    assert a["library_size"] == b["library_size"] > 2
    assert len(set(ranked)) == len(set(grouped)) == 2
    assert ranked != grouped
    assert {r["reserved_for"] for r in b["selected"]} == {"first", "second"}
    for r in b["selected"]:
        excluded = "q" if r["reserved_for"] == "first" else "p"
        assert excluded not in r["equation"]
        assert np.isfinite(r["skill"]) and r["skill"] > 0
    assert (grouped, b) == plan_profile_guesses(x, y, ["p", "q"], grouped=True, **args)
    json.dumps(b, allow_nan=False)


@pytest.mark.parametrize(("operators", "constant"), [(["+"], False), (["+", "*"], True)])
def test_missing_operators_and_constant_targets_return_empty(operators, constant):
    x = np.arange(64.)[:, None]
    guesses, report = plan_profile_guesses(
        x, np.ones(64) if constant else x[:, 0], ["p"], groups={},
        unary_operators=[], binary_operators=operators, grouped=True)
    assert guesses == [] and report["library_size"] == 0
