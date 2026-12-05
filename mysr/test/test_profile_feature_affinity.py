import numpy as np

from mysr.profile_feature_affinity import plan_profile_feature_affinity


def test_source_specific_rows_keep_current_and_other_groups_soft():
    names = ["a", "b", "c", "d", "unknown"]
    groups = [dict(name="ab", share=0.4, features=["a", "b"]),
              dict(name="cd", share=0.4, features=["c", "d"]),
              dict(name="general", share=0.2)]
    pooled, local, report = plan_profile_feature_affinity(names, groups=groups)
    ab = local["ab"]
    assert ab[0, 1] == 3 * ab[0, 2]  # Source a stays near b.
    assert ab[2, 3] == 3 * ab[2, 0]  # Source c stays near d, even in profile ab.
    assert ab[4, 0] == 3 * ab[4, 2]  # Unknown source follows the current profile.
    np.testing.assert_allclose(local["general"][0], [0, .25, .25, .25, .25])
    for m in [*local.values(), pooled]:
        assert np.all(np.diag(m) == 0) and np.all(m[~np.eye(5, dtype=bool)] > 0)
        np.testing.assert_allclose(m.sum(axis=1), 1)
    np.testing.assert_allclose(pooled, .4*ab + .4*local["cd"] + .2*local["general"])
    assert report["mixture_weights"] == report["shares"]


def test_event_pooling_overlap_and_single_feature():
    groups = dict(p=dict(share=.5, features=["a", "b"]), q=dict(share=.5, features=["b", "c"]))
    pooled, local, report = plan_profile_feature_affinity(
        ["a", "b", "c", "d"], groups=groups, event_weights={"p": 3})
    np.testing.assert_allclose(pooled, .75*local["p"] + .25*local["q"])
    assert np.isclose(local["p"][1, 0], 3 * local["p"][1, 2])  # Shared b uses current p first.
    assert report["mixture_weights"] == {"p": .75, "q": .25}
    one, _, single = plan_profile_feature_affinity(["a"], groups={"p": {"share": 1}},
                                                  event_weights={"p": 0})
    np.testing.assert_array_equal(one, [[1.]])
    assert single["no_possible_move"] and single["all_event_weights_zero"]
