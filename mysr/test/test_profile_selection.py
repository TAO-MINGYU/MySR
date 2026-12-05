import numpy as np
import pandas as pd
import pytest

from mysr.profile_selection import select_profile_row


def test_near_zero_gap_is_inclusive_and_preserves_labels_and_stable_ties():
    # Unit variance gives gap 1e-10. The simplest eligible row is exactly
    # one gap above the minimum, which itself is exactly at the activation gate.
    equations = pd.DataFrame(
        {"loss": [1e-10, 2e-10, 2e-10, 2.1e-10, -9.0, 0.0],
         "complexity": [12, 5, 5, 1, 1, np.nan]},
        index=[50, 23, 11, 8, 2, 1],
    )
    assert select_profile_row(equations, [-1, 1], selected_row=50) == 23


@pytest.mark.parametrize(("loss", "target"), [
    ([1e-9, 1.01e-9], [-1, 1]),
    ([0.0, 0.0], [2, 2]),
    ([0.0, 0.0], [np.nan, 1]),
    ([np.inf, np.nan], [-1, 1]),
])
def test_preserves_original_row_when_gate_is_inactive(loss, target):
    equations = pd.DataFrame({"loss": loss, "complexity": [8, 1]}, index=[19, 42])
    assert select_profile_row(equations, target, selected_row=19) == 19


def test_precise_profile_selection_uses_the_absolute_threshold_and_then_loss():
    from mysr.profile_selection import select_precise_profile_row
    equations = pd.DataFrame(
        {"loss": [1e-20, 1e-18, 5e-19, 1.001e-18, -1e-24, np.inf],
         "complexity": [14, 9, 9, 1, 0, 0]}, index=[21, 17, 13, 1, 0, 8])
    assert select_precise_profile_row(equations, [-1., 1.], selected_row=21) == 13


def test_precise_profile_selection_falls_back_to_ordinary_near_zero_selection():
    from mysr.profile_selection import select_precise_profile_row
    equations = pd.DataFrame({"loss": [2e-15, 1e-11, -1e-20], "complexity": [17, 4, 1]},
                             index=["most_precise", "simpler", "invalid"])
    args = dict(selected_row="most_precise")
    assert select_profile_row(equations, [-1., 1.], **args) == "simpler"
    assert select_precise_profile_row(equations, [-1., 1.], **args) == "simpler"
