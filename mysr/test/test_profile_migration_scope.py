"""Profile routing and legal migration under a shared asynchronous budget."""

import numpy as np
import pytest

from mysr import MySRRegressor, jl
from mysr.afe_profile import PROFILE_WEIGHT_FIELDS


@pytest.fixture(scope="module")
def migration_probe():
    return jl.seval("""begin
      using Random
      function(options, mode)
        SR=MySRCore.SymbolicRegression
        X=reshape(Float32.(1:48),2,:); y=zeros(Float32,24)
        data=SR.Dataset(X,y)
        pops=[SR.Population([SR.PopMember(data,
            SR.create_expression(Float32(i),options,data),options;
            deterministic=options.deterministic) for _ in 1:options.population_size])
            for i in 1:options.populations]
        saved=([pops],SR.HallOfFame(options,data))
        routes=[options.migration ? SR.random_migration_source(options,i;
            rng=Random.Xoshiro(951+i)) : nothing for i in 1:options.populations]
        result=SR.equation_search(X,y;options,niterations=3,parallelism=Symbol(mode),
            numprocs=mode=="multiprocessing" ? 2 : nothing,
            saved_state=saved,return_state=true,progress=false,verbosity=0)
        values=[[let tree=SR.get_tree(member.tree)
            tree.degree==0 && tree.constant ? Float64(tree.val) : NaN
          end for member in pop.members]
            for pop in result[1][1]]
        (values,routes)
      end
    end""")


@pytest.mark.parametrize("scope", ["intra", "inter", "mixed", "disabled"])
@pytest.mark.parametrize("policy", ["best_only", "best_plus_novelty"])
@pytest.mark.parametrize("parallelism", ["serial", "multithreading", "multiprocessing"])
def test_actual_profile_migration_channels(
    tmp_path, migration_probe, scope, policy, parallelism
):
    weights = {key: 0.0 for key in PROFILE_WEIGHT_FIELDS}
    weights["weight_do_nothing"] = 1.0
    model = MySRRegressor(
        binary_operators=["+"],
        unary_operators=[],
        niterations=0,
        populations=6,
        population_size=8,
        ncycles_per_iteration=1,
        tournament_selection_n=2,
        maxsize=7,
        migration=scope != "disabled",
        migration_intra_profile_weight=0.0
        if scope == "inter"
        else 1.0
        if scope == "intra"
        else 0.6,
        migration_inter_profile_weight=0.0
        if scope == "intra"
        else 1.0
        if scope == "inter"
        else 0.4,
        migration_policy=policy,
        fraction_replaced=1.0,
        hof_migration=False,
        fraction_replaced_guesses=0.0,
        crossover_probability=0.0,
        should_simplify=False,
        should_optimize_constants=False,
        child_refinement="none",
        parent_selection="tournament",
        survival_strategy="regularized_evolution",
        semantic_backprop={"top_k": 0},
        population_profiles=[
            {"name": "same_a", "share": 0.4, "alpha": 0.7},
            {"name": "same_b", "share": 0.4},
            {"name": "singleton", "share": 0.2},
        ],
        parallelism="serial",
        deterministic=parallelism == "serial",
        random_state=909,
        progress=False,
        verbosity=0,
        output_directory=str(tmp_path),
        **weights,
    )
    x = np.arange(48, dtype=np.float32).reshape(24, 2)
    model.fit(x, np.zeros(24, dtype=np.float32))
    profiles = [str(p.name) for p in model.julia_options_.population_profiles]
    assert profiles == ["same_a"] * 3 + ["same_b"] * 2 + ["singleton"]
    native_values, routes = migration_probe(model.julia_options_, parallelism)
    values = [list(pop) for pop in native_values]
    # Probe every population's eligible route independently of completion order.
    # A shared received-cycle budget does not promise all asynchronous profiles
    # will publish candidates before the search returns.
    for i, source in enumerate(routes):
        if scope == "disabled" or (scope == "intra" and profiles[i] == "singleton"):
            assert source is None
            continue
        assert source is not None and 1 <= int(source) <= len(profiles)
        assert int(source) != i + 1
        if scope == "intra":
            assert profiles[int(source) - 1] == profiles[i]
        elif scope == "inter":
            assert profiles[int(source) - 1] != profiles[i]
    moved_groups = set()
    crossed_groups = set()
    for i, population in enumerate(values):
        allowed = {j + 1 for j, name in enumerate(profiles) if name == profiles[i]}
        assert set(population) <= set(range(1, 7)), (i, profiles, values)
        if scope == "intra":
            assert set(population) <= allowed, (i, profiles, values)
        if set(population) - allowed:
            crossed_groups.add(profiles[i])
        if any(value != i + 1 for value in population):
            moved_groups.add(profiles[i])
    if scope == "intra":
        assert moved_groups <= {"same_a", "same_b"}
        if parallelism == "serial":
            assert moved_groups == {"same_a", "same_b"}
        assert set(values[-1]) == {6.0}
    elif scope == "disabled":
        assert not moved_groups
    elif parallelism == "serial":
        assert crossed_groups, (profiles, values)
