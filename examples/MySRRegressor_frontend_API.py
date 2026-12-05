# Includes legacy parameter mappings adapted from PySR 2.0.0-beta.3 for MySR.
"""MySRRegressor frontend API configuration reference, 2026-10-20.

This version follows the current MySR numerical frontend API.
It covers all 174 explicit constructor parameters, including rarely used options,
and documents fit, public methods, nested configurations, and output attributes.
Its region-based layout follows the option-by-option style in Optical_Potential.py.

Edit the configuration in build_model(), call model = build_model(), and then
call fit_model(model, X, y). Each nested configuration is a standalone example.
Pass its return value to the corresponding constructor parameter to enable it.
Running or importing this file directly leaves MySR, Julia, and the search unstarted.
All build_model defaults come from the actual Python constructor signature.
None leaves the override unspecified. The backend may still enable the feature,
and its resolved default may differ from the Python parameter default.

The frontend implementation is in mysr/sr.py. Install the current frontend with
its matching MySRCore before using the examples. This file leaves PYTHONPATH,
the Julia project, thread counts, the environment, and the source files unchanged.
"""

from __future__ import annotations


# region MySRRegressor: all explicit constructor options
def build_model():
    """Return a MySRRegressor with editable configuration without calling fit."""
    from mysr import MySRRegressor

    return MySRRegressor(
        # region Expression structure, operators, and search space
        # Binary operators. None uses the default operators.
        # Type: list[str] | None
        binary_operators=None,
        # Unary operators. None leaves the list unspecified. Use built-in names or Julia function source.
        # Type: list[str] | None
        unary_operators=None,
        # Expression structure. None is equivalent to an ordinary ExpressionSpec(). TemplateExpressionSpec is also supported.
        # Type: AbstractExpressionSpec | None
        expression_spec=None,
        # Maximum expression complexity, evaluated using the current complexity settings.
        # Type: int
        maxsize=30,
        # Maximum expression depth. None uses the default rule.
        # Type: int | None
        maxdepth=None,
        # endregion
        # region Main populations, profiles, and search size
        # Number of main search iterations.
        # Type: int
        niterations=100,
        # Total number of main search populations, independent of the number of individuals per population.
        # Type: int
        populations=31,
        # List of profiles. Each profile needs a name and share, and the shares must sum to 1. The optional afe flag marks AFE recipients.
        # Type: Sequence[Mapping[str, Any]] | None
        population_profiles=None,
        # Number of individuals in each main population.
        # Type: int
        population_size=27,
        # Evolution cycles per population per main iteration. With None, Core determines the count from the time limit.
        # Type: int | None
        ncycles_per_iteration=None,
        # endregion
        # region Loss, dimensional policy, and final model selection
        # The custom loss entry point accepts Julia source and receives the complete expression, dataset, and options.
        # Supports ordinary and template expressions. An optional fourth argument, idx, selects the batch. The function returns a scalar.
        # Type: str | None
        loss_function=None,
        # Loss scale for model comparison and scoring. The prediction target stays on its original scale.
        # Type: Literal['log', 'linear']
        loss_scale="log",
        # Built-in loss preset. The available values and their use with uncertainty are listed below.
        # Type: str
        loss_preset="default",
        # Use none for no measurement uncertainty, symmetry with fit(sigma=...), or asymmetry with left and right sigma.
        # Type: Literal['none', 'symmetry', 'asymmetry']
        uncertainty_mode="none",
        # Positive threshold for robust losses such as Huber and pseudo-Huber.
        # Type: float
        robust_delta=1.0,
        # Positive degrees of freedom for Student-t loss.
        # Type: float
        student_nu=4.0,
        # Select from equations_. best balances error and complexity, accuracy minimizes loss, and score maximizes score.
        # simplicity chooses the least complex model within the allowed training loss gap using training data alone.
        # Type: Literal['best', 'accuracy', 'score', 'simplicity']
        model_selection="best",
        # Absolute gap on the native training loss scale for simplicity only. This value is in native loss units, independent of normalized RMSE. The default admits only ties at the best loss.
        # Type: float
        model_selection_loss_tolerance=0.0,
        # empirical applies no hard dimensional rejection, theoretical enforces target units, and semi_theoretical uses C_dim * f.
        # Type: Literal['empirical', 'semi_theoretical', 'theoretical']
        formula_type="empirical",
        # endregion
        # region Complexity, structural constraints, and exponent limits
        # Complexity penalty coefficient.
        # Type: float
        parsimony=0.0,
        # Complexity limits for each operator's operand subtrees. Use -1 for no limit and a tuple matching the operator's arity for multi-argument operators.
        # Type: dict[str, int | tuple[int, ...]] | None
        constraints=None,
        # Restrict constant exponents of binary ^/pow. None disables this. integer allows integers, fractional allows non-integer rationals, and rational also allows integers.
        # Type: Literal['integer', 'fractional', 'rational'] | None
        exponent_mode=None,
        # Closed interval for constrained exponents. With exponent_mode enabled, None resolves to (-4, 4).
        # Type: tuple[float, float] | None
        exponent_range=None,
        # Maximum denominator after reduction, from 1 to 256. None defaults to 1 in integer mode and 8 in the other modes.
        # Type: int | None
        exponent_max_denominator=None,
        # Limits on operator nesting, for example {"sin": {"sin": 0}}.
        # Type: dict[str, dict[str, int]] | None
        nested_constraints=None,
        # Complexity for each operator, for example {"sin": 2, "+": 1}.
        # Type: dict[str, int | float] | None
        complexity_of_operators=None,
        # Complexity of constant nodes. None uses the default.
        # Type: float | None
        complexity_of_constants=None,
        # Julia function source for custom complexity over complete expressions. AFE does not support arbitrary mappings.
        # Type: str | None
        complexity_mapping=None,
        # Gradually increase maxsize during the initial portion of the search. None uses the default rule.
        # Type: float | None
        warmup_maxsize_by=None,
        # Enable adaptive parsimony pressure based on expression complexity frequency in the acceptance rule.
        # Type: bool
        use_frequency=True,
        # Apply complexity-frequency pressure in tournament selection.
        # Type: bool
        use_frequency_in_tournament=True,
        # Scale of frequency-based adaptive parsimony pressure.
        # Type: float
        adaptive_parsimony_scaling=1040.0,
        # Simplify expressions during the search.
        # Type: bool
        should_simplify=True,
        # endregion
        # region Mutation, crossover, and affinity
        # Global base mutation weight for adding a node. None leaves the base weight unchanged.
        # Type: float | None
        weight_add_node=None,
        # Global base mutation weight for inserting a node.
        # Type: float | None
        weight_insert_node=None,
        # Global base mutation weight for deleting a node.
        # Type: float | None
        weight_delete_node=None,
        # Global base mutation weight for keeping the original expression.
        # Type: float | None
        weight_do_nothing=None,
        # Global base mutation weight for perturbing a constant.
        # Type: float | None
        weight_mutate_constant=None,
        # Global base mutation weight for replacing an operator with one of the same arity.
        # Type: float | None
        weight_mutate_operator=None,
        # Global base mutation weight for replacing a feature reference.
        # Type: float | None
        weight_mutate_feature=None,
        # Global base mutation weight for swapping operands.
        # Type: float | None
        weight_swap_operands=None,
        # Global base mutation weight for rotating the expression tree.
        # Type: float | None
        weight_rotate_tree=None,
        # Global base mutation weight for randomly rebuilding the expression.
        # Type: float | None
        weight_randomize=None,
        # Global base mutation weight for simplification.
        # Type: float | None
        weight_simplify=None,
        # Global base mutation weight for constant optimization.
        # Type: float | None
        weight_optimize=None,
        # Global base mutation weight for replacing a subtree via backsolving.
        # Type: float | None
        weight_backsolve=None,
        # Semantic backpropagation configuration. None keeps the built-in implementation. See semantic_backprop_config_example.
        semantic_backprop=None,
        # Relative weight of semantic backpropagation mutation. Disabled by default. A profile can override it by setting the corresponding field.
        weight_semantic_backprop=0.0,
        # Relative weight of semantic crossover within a crossover event. Disabled by default.
        weight_semantic_crossover=0.0,
        # Probability of crossover.
        # Type: float
        crossover_probability=0.2,
        # Enable the default simulated annealing plugin.
        # Type: bool
        annealing=True,
        # Scale of the default simulated annealing acceptance rule.
        # Type: float
        alpha=3.17,
        # Perturbation scale for the default ConstantMutation.
        # Type: float
        perturbation_factor=0.129,
        # Probability of flipping a constant's sign in the default ConstantMutation.
        # Type: float
        probability_negate_constant=0.00743,
        # Skip mutations that fail.
        # Type: bool
        skip_mutation_failures=True,
        # family uses an operator-family replacement prior and none uses uniform weights. Explicit profile affinity can apply independently.
        # Type: Literal['family', 'none']
        mutation_affinity="family",
        # Relative weight for built-in same-family operator replacements. It must be positive.
        # Type: float
        mutation_affinity_strength=4.0,
        # Uniform exploration fraction when mixing weights for valid replacement targets, in [0, 1].
        # Type: float
        mutation_affinity_exploration=0.2,
        # Global operator replacement matrices keyed by arity. Rows are source operators and columns are targets, in configured order.
        # Type: Mapping[int, ArrayLike] | None
        operator_affinity=None,
        # New-node operator weights keyed by arity, in configured operator order. Unspecified arities stay uniform.
        # Type: Mapping[int, ArrayLike] | None
        operator_generation_weights=None,
        # Fraction of uniform exploration when new-node weights are enabled, in [0, 1]. A profile can override it independently.
        # Type: float
        operator_generation_exploration=0.2,
        # endregion
        # region Parent selection, lexicase, and population survival
        # Candidate count for tournaments. Also used in the fallback when lexicase cannot evaluate individual cases.
        # Type: int
        tournament_selection_n=15,
        # Probability parameter for rank-based tournament selection.
        # Type: float
        tournament_selection_p=0.982,
        # Parent selection strategy, epsilon_lexicase or tournament.
        # Type: Literal['tournament', 'epsilon_lexicase']
        parent_selection="epsilon_lexicase",
        # Lexicase tolerance. None derives it from epsilon_mode and the data.
        # Type: float | None
        epsilon=None,
        # mad uses dynamic candidate MAD, mad_population uses population MAD, absolute uses absolute tolerance, and relative uses relative tolerance.
        # Type: Literal['mad', 'mad_population', 'absolute', 'relative']
        epsilon_mode="mad",
        # Population survival strategy, age_fitness_pareto or regularized_evolution. CAF has been removed.
        # Type: Literal['regularized_evolution', 'age_fitness_pareto']
        survival_strategy="age_fitness_pareto",
        # endregion
        # region Constant optimization and parent-offspring competition
        # Constant optimizer: BFGS, NelderMead, LinearBFGS, or LeastSquaresBFGS (least squares on native residuals).
        # FrontierLeastSquaresBFGS also performs bounded constant refinement of frontier members on the full training set, changing the search trajectory.
        # Type: Literal['BFGS', 'NelderMead', 'LinearBFGS', 'LeastSquaresBFGS', 'FrontierLeastSquaresBFGS']
        optimizer_algorithm="BFGS",
        # Number of additional random restarts for constant optimization.
        # Type: int
        optimizer_nrestarts=2,
        # Function evaluation limit for constant optimization. None uses the default.
        # Type: int | None
        optimizer_f_calls_limit=None,
        # Probability of running constant optimization.
        # Type: float
        optimize_probability=0.14,
        # Iteration budget for constant optimization.
        # Type: int
        optimizer_iterations=8,
        # Enable constant optimization. This also affects some refinement and semi-theoretical dimensional paths.
        # Type: bool
        should_optimize_constants=True,
        # Offspring refinement before the evolutionary acceptance gate. none preserves the original evaluation and optimization order, safe bounds refinement, and thorough uses the configured optimization budget.
        # Type: Literal['none', 'safe', 'thorough']
        child_refinement="safe",
        # endregion
        # region Population migration, HOF, and seed injection
        # Replacement fraction for ordinary population migration. The actual replacement count is sampled.
        # Type: float
        fraction_replaced=0.00036,
        # Replacement fraction for migration from the global HOF/Pareto frontier.
        # Type: float
        fraction_replaced_hof=0.0614,
        # Replacement fraction for subsequent injection of user guesses.
        # Type: float
        fraction_replaced_guesses=0.001,
        # Ordinary population migration first chooses a within-profile or cross-profile channel using the weights below, then selects a source population.
        # Type: bool
        migration=True,
        # Enable injection of individuals from the shared HOF/Pareto frontier.
        # Type: bool
        hof_migration=True,
        # best_only favors top candidates and best_plus_novelty also prioritizes new structures. Both enforce the recipient's hard feature scope.
        # Type: Literal['best_only', 'best_plus_novelty']
        migration_policy="best_only",
        # Relative weights for the two channels, independent of group size. A weight of 0 disables its channel. Two zeros skip ordinary migration.
        # When a channel has no source, renormalize the other enabled channels. Both share fraction_replaced without changing the HOF budget.
        migration_intra_profile_weight=0.6,
        migration_inter_profile_weight=0.4,
        # Number of top candidates each population keeps for migration.
        # Type: int
        topn=12,
        # endregion
        # region Data preprocessing and the AFE switch
        # Keep exactly k original or AFE-augmented columns in their original order for evolution. None disables feature selection.
        # The grouped-importance selection proxy uses at most 4096 rows. The search keeps all rows and the original target.
        # k must be a positive integer no larger than the available column count. Resuming reuses the mask. Refit if k changes.
        # Clean, denoise, or resample your data before calling fit.
        # Type: int | None
        select_k_features=None,
        # Variable sampling. uniform preserves uniform sampling. relevance uses a training-set distance association prior and keeps all search input columns.
        # relevance uses up to 256 rows with positive weights per output and retains 50% uniform probability mass. Non-uniform weights use a separate weighted empirical kernel.
        # relevance_adaptive is experimental and retains 10% to 50% uniform mass. Check the reported mode and effective row count.
        # Type: Literal['uniform', 'relevance', 'relevance_adaptive']
        feature_sampling="uniform",
        # Enable frontend AFE. Supply a bool.
        # Type: bool
        auto_feature_engineering=False,
        # AFE configuration object or nested dictionary. Required when AFE is enabled. All nested fields are documented below.
        # Type: FeatureEngineeringConfig | dict[str, Any] | None
        feature_engineering_config=None,
        # endregion
        # region Stopping conditions
        # Backend expression-evaluation budget. None leaves this condition unset. The budget excludes some frontend AFE work.
        # Type: int | None
        max_evals=None,
        # Backend search timeout in seconds. None leaves this condition unset.
        # Type: float | None
        timeout_in_seconds=None,
        # Early stopping condition, either a numeric loss threshold or the source of a Julia predicate.
        # Type: float | str | None
        early_stop_condition=None,
        # endregion
        # region Parallel execution, performance, and search surrogates
        # serial, multithreading, or multiprocessing. None selects the automatic default. Check the effective CPU allocation before a full run.
        # Type: Literal['serial', 'multithreading', 'multiprocessing'] | None
        parallelism=None,
        # Number of multiprocessing workers. Julia's thread count is configured separately.
        # Type: int | None
        procs=None,
        # Multiprocessing cluster manager. Leave as None on a single machine.
        # Type: Literal['slurm', 'pbs', 'lsf', 'sge', 'qrsh', 'scyld', 'htc'] | None
        cluster_manager=None,
        # Heap-size hint for Julia workers, in bytes. Workers may exceed this hint.
        # Type: int | None
        heap_size_hint_in_bytes=None,
        # Multiprocessing worker startup timeout in seconds. None uses the default.
        # Type: float | None
        worker_timeout=None,
        # Modules to import on Julia workers.
        # Type: list[str] | None
        worker_imports=None,
        # auto subsamples large datasets. True and False allow explicit control.
        # Type: bool | Literal['auto']
        batching="auto",
        # Number of rows in the subsample. None uses a default based on dataset size.
        # Type: int | None
        batch_size=None,
        # Search precision in bits, 16, 32, or 64. Some features require Float32 or Float64.
        # Type: Literal[16, 32, 64]
        precision=32,
        # Enable the fast evolution cycle.
        # Type: bool
        fast_cycle=False,
        # Enable vectorized backend evaluation when the operators and numeric types support it.
        # Type: bool
        turbo=False,
        # Enable Bumper-based evaluation in the backend.
        # Type: bool
        bumper=False,
        # Automatic differentiation backend for constant optimization. None uses the default path. Numeric types, operators, and exponent constraints affect availability.
        # Type: Literal['Zygote', 'Mooncake', 'Enzyme'] | None
        autodiff_backend=None,
        # Enable the backend surrogate gate for candidate evaluation. This gate is independent of the frontend AFE surrogate_engine.
        # Type: bool
        search_surrogate_enabled=False,
        # knn is currently the only supported surrogate.
        # Type: Literal['knn']
        search_surrogate_model="knn",
        # Number of exact evaluations to collect before enabling the surrogate gate.
        # Type: int
        search_surrogate_warmup_evals=32,
        # Target fraction of exact evaluations in the candidate stream handled by the surrogate. The overall fraction of program work can differ.
        # Type: float
        search_surrogate_true_eval_fraction=0.25,
        # Exploration fraction reserved for exact evaluations by the surrogate gate.
        # Type: float
        search_surrogate_exploration_fraction=0.15,
        # Surrogate uncertainty compensation coefficient.
        # Type: float
        search_surrogate_uncertainty_scale=0.25,
        # Cost gap required for the surrogate to reject a candidate.
        # Type: float
        search_surrogate_reject_margin=0.05,
        # Maximum number of observation probes used in candidate descriptors.
        # Type: int
        search_surrogate_probe_size=64,
        # Number of KNN neighbors.
        # Type: int
        search_surrogate_neighbors=8,
        # Maximum number of exact observations retained by the surrogate.
        # Type: int
        search_surrogate_max_samples=2048,
        # offspring gates candidates and parent scores parents on the current data.
        # With the main switch enabled, ("refinement",) enables exact offspring-expression refinement reuse on its own.
        # Supply a Sequence[str] containing each stage at most once.
        search_surrogate_stages=("offspring",),
        # current_surrogate ranks parents approximately and evaluates the selected parents exactly. current_exact is the comparison baseline.
        # tournament uses scalar cost. epsilon_lexicase uses the complete per-sample loss vector.
        # Approximate and exact rankings may differ. This option applies only when the parent stage is enabled.
        # Type: Literal['current_surrogate', 'current_exact']
        search_surrogate_parent_mode="current_surrogate",
        # Separate limits for the exact training sample count per parent model and for its scoring-request FIFO.
        # Type: positive integer
        search_surrogate_parent_max_samples=128,
        # Limit on the total payload of a parent model's persistent arrays, including training arrays and retained prediction descriptors.
        # This limit excludes the exact per-case cache for the active population and covers only part of process memory.
        # Type: positive integer in bytes
        search_surrogate_parent_max_bytes=67108864,
        # endregion
        # region Randomness, search state reuse, and user-provided seeds
        # Random seed or a NumPy RandomState.
        # Type: int | np.random.RandomState | None
        random_state=None,
        # Require deterministic execution. Use serial mode and an explicit seed.
        # Type: bool
        deterministic=False,
        # Resume an existing main search state. Currently unavailable with AFE.
        # Type: bool
        warm_start=False,
        # User-supplied seed expressions. Supports strings for ordinary expressions, template dictionaries, Julia objects, and nested structures for multiple outputs.
        # Type: list[str] | list[list[str]] | list[dict[str, str]] | list[list[dict[str, str]]] | list[AnyValue] | list[list[AnyValue]] | None
        guesses=None,
        # endregion
        # region RNN-GPSR seeding and neural feedback
        # Enable seeding with an RNN, a lightweight GPSR search, and elite feedback. Requires the optional torch dependency.
        # Type: bool
        rnn_gpsr_seeding=False,
        # Initialization strategy. profile_diverse allocates a shared budget by profile, preserves constants, and deduplicates. legacy reproduces the earlier path.
        # Type: str
        rnn_gpsr_seed_strategy="legacy",
        # Fraction of profile_diverse seeds reserved for structural diversity. With 0, select by cost and deduplicate.
        # Type: float
        rnn_gpsr_diversity_fraction=0.25,
        # Seed fraction relative to the full initial population. The new strategy treats this as a cap and retains random members if too few valid unique seeds are available.
        # Type: float
        rnn_gpsr_seed_fraction=0.5,
        # Number of bootstrap-round candidates, scored using the true backend objective. The new strategy shares the total budget across profiles.
        # Type: int
        rnn_gpsr_candidate_count=160,
        # Number of expression candidates requested from the RNN each round.
        # Type: int
        rnn_gpsr_proposal_count=160,
        # Number of independent lightweight GPSR populations per round.
        # Type: int
        rnn_gpsr_populations=1,
        # Number of individuals in each lightweight GPSR population.
        # Type: int
        rnn_gpsr_population_size=8,
        # Number of lightweight GPSR iterations per round.
        # Type: int
        rnn_gpsr_niterations=1,
        # Evolution cycles per lightweight GPSR iteration. None uses the backward-compatible default.
        # Type: int | None
        rnn_gpsr_ncycles_per_iteration=None,
        # Deprecated alias for rnn_gpsr_ncycles_per_iteration. If both are provided, their values must agree.
        # Type: int | None
        rnn_gpsr_cycles=None,
        # Number of alternating rounds of RNN generation, GPSR, and feedback.
        # Type: int
        rnn_gpsr_rounds=3,
        # Fraction of lightweight GPSR elites used for feedback each round.
        # Type: float
        rnn_gpsr_feedback_fraction=0.2,
        # Evaluate a random control. legacy compares entire groups. The new strategy retains candidates jointly and protects control group quality.
        # Type: bool
        rnn_gpsr_quality_gate=True,
        # Maximum expression complexity for lightweight GPSR. None derives the limit from the main search and the defaults.
        # Type: int | None
        rnn_gpsr_maxsize=None,
        # RNN hidden state width.
        # Type: int
        rnn_hidden_size=32,
        # Recurrent cell type, lstm or gru.
        # Type: Literal['lstm', 'gru']
        rnn_cell="lstm",
        # Expression token embedding dimension.
        # Type: int
        rnn_embedding_size=16,
        # Number of RNN layers.
        # Type: int
        rnn_num_layers=1,
        # Learning rate for the RNN's AdamW optimizer.
        # Type: float
        rnn_learning_rate=0.001,
        # Weight decay for the RNN's AdamW optimizer.
        # Type: float
        rnn_weight_decay=0.0001,
        # Maximum number of training epochs per round.
        # Type: int
        rnn_epochs=64,
        # Early stopping patience when validation performance stops improving.
        # Type: int
        rnn_patience=12,
        # Entropy regularization weight for the generation distribution.
        # Type: float
        rnn_entropy_weight=0.005,
        # Holdout fraction for validating neural ranking.
        # Type: float
        rnn_validation_fraction=0.2,
        # Minimum holdout Spearman correlation required before using neural ranking.
        # Type: float
        rnn_min_validation_spearman=0.05,
        # Top fraction of expressions used for training and feedback.
        # Type: float
        rnn_top_fraction=0.2,
        # Weight of the pairwise ranking loss.
        # Type: float
        rnn_rank_loss_weight=0.35,
        # Weight of the supervised loss on elite expressions.
        # Type: float
        rnn_elite_supervision_weight=0.15,
        # Diversity regularization weight for generated expressions.
        # Type: float
        rnn_diversity_weight=0.02,
        # Length penalty when ranking RNN proposals.
        # Type: float
        rnn_length_penalty=0.0,
        # RNN sampling temperature.
        # Type: float
        rnn_sampling_temperature=1.0,
        # Number of top tokens retained during sampling. Use 0 to disable top-k filtering.
        # Type: int
        rnn_sampling_top_k=0,
        # Cumulative probability threshold for nucleus sampling. Use 1 to disable this filter.
        # Type: float
        rnn_sampling_top_p=1.0,
        # Fraction of proposals each round reserved for known high-quality training expressions, also called elite replay.
        # Type: float
        rnn_replay_fraction=0.25,
        # endregion
        # region Progress, logging, and display
        # Verbosity of search output.
        # Type: int
        verbosity=1,
        # Output verbosity for dependency installation and updates. None uses the default.
        # Type: int | None
        update_verbosity=None,
        # Significant digits to display. Computation keeps its configured precision.
        # Type: int
        print_precision=5,
        # Show progress.
        # Type: bool
        progress=True,
        # Collect phase timings, the stopping reason, and accepted work records for this search. fit still returns the model.
        # Disabled by default. Older Core versions can continue searching. search_stats_status_ reports that statistics are unavailable.
        # Type: bool
        return_statistics=False,
        # Logger specification, such as TensorBoardLoggerSpec.
        # Type: AbstractLoggerSpec | None
        logger_spec=None,
        # Julia input stream, such as stdin or devnull.
        # Type: str
        input_stream="stdin",
        # endregion
        # region Dependencies and temporary files
        # Write this run's results to a temporary directory.
        # Type: bool
        temp_equation_file=False,
        # Parent directory for the temporary directory.
        # Type: str | None
        tempdir=None,
        # Clean up internal temporary files.
        # Type: bool
        delete_tempfiles=True,
        # Update Julia dependencies before the run.
        # Type: bool
        update=False,
        # endregion
        # region Output paths and export configuration
        # Output root directory. None resolves to outputs.
        # Type: str | None
        output_directory=None,
        # Run identifier for the output directory. None generates it automatically.
        # Type: str | None
        run_id=None,
        # Precompute the JAX export column in equations_.
        # Type: bool
        output_jax_format=False,
        # Precompute the PyTorch export column in equations_.
        # Type: bool
        output_torch_format=False,
        # Map custom Julia operator names to Python or SymPy callables.
        # Type: dict[str, Callable] | None
        extra_sympy_mappings=None,
        # Map custom SymPy callables to torch callables.
        # Type: dict[Callable, Callable] | None
        extra_torch_mappings=None,
        # Map custom SymPy callables to JAX function name strings.
        # Type: dict[Callable, str] | None
        extra_jax_mappings=None,
        # endregion
    )


# endregion


# region fit: all inputs
def fit_model(
    model,
    X,
    y,
    *,
    weights=None,
    sigma=None,
    sigma_minus=None,
    sigma_plus=None,
    variable_names=None,
    complexity_of_variables=None,
    feature_affinity=None,
    X_dimensions=None,
    y_dimensions=None,
):
    """Train only when called explicitly. Load X and y with your own data-loading code."""
    return model.fit(
        X=X,  # NumPy array or DataFrame of shape (n_samples, n_features).
        y=y,  # Shape (n_samples,) or (n_samples, n_outputs) for multi-output targets.
        weights=weights,  # Nonnegative observation weights shaped like y. Use weights or measurement uncertainty exclusively.
        sigma=sigma,  # Positive measurement uncertainties for symmetry.
        sigma_minus=sigma_minus,  # Positive lower-side widths for asymmetry.
        sigma_plus=sigma_plus,  # Positive upper-side widths for asymmetry. Supply them with sigma_minus.
        variable_names=variable_names,  # Original input column names, in X order.
        complexity_of_variables=complexity_of_variables,  # A scalar applies to every input. A list follows the original X column order.
        feature_affinity=feature_affinity,  # Global square matrix of replacement weights. See the profile notes for column rules.
        X_dimensions=X_dimensions,  # Seven-component dimension vector or mapping for each original input column, used by formula_type.
        y_dimensions=y_dimensions,  # Target dimensions for formula_type, one set per target for multi-output fits.
    )


# Dimension vector order: length, mass, time, current, temperature, luminosity, amount.
# Use (1,0,0,0,0,0,0) for length and (0,0,0,0,0,0,0) for dimensionless quantities. Legacy unit strings are unsupported.
# formula_type='semi_theoretical' requires X_dimensions, y_dimensions, and constant optimization. The result is C_dim * f.
# formula_type='theoretical' also requires both sets of dimensions. The complete expression must match the target dimensions.
# formula_type='empirical' allows omitted dimensions. Provided values are checked for format and shape, with no hard dimensional rejection.
# Supply dimensions for the original input columns. AFE derives dimensions for generated columns, and feature selection keeps the dimensions aligned with selected columns.
# AFE currently supports single-output fits. weights, sigma, sigma_minus, sigma_plus, and warm_start are unsupported.
# Arbitrary Julia complexity_mapping is also unsupported. AFE augments the columns before select_k_features.
# Clean, denoise, or resample the data before fit(X, y). MySR uses the provided target values directly.
# endregion


# region Profiles: all fields and an AFE recipient example
def population_profiles_example():
    """Pass the return value as population_profiles. afe=True marks the group that receives generated features."""
    return [
        {
            "name": "raw",  # Required, user-defined, and unique across groups.
            "share": 0.6,  # Required positive finite number. Shares across all groups must sum to 1.
            "afe": False,  # Defaults to False. This group can use only the permitted original inputs.
            "operator_affinity": None,  # Optionally supply a complete operator replacement matrix for each arity.
            "feature_affinity": None,  # Optionally supply a matrix or a function from names to a matrix.
            "forbidden_features": [],  # Original input names, for example ["x2"].
            "rnn_gpsr_seeding": None,  # Inherit the global setting under the new strategy. False disables seeding for this group.
            "rnn_gpsr_seed_fraction": None,  # Inherit the global setting field by field under the new strategy. A value of 0 reserves no seed slots.
            "rnn_gpsr_diversity_fraction": None,  # Inherit the global structural diversity fraction under the new strategy.
            "weight_add_node": None,
            "weight_insert_node": None,
            "weight_delete_node": None,
            "weight_do_nothing": None,
            "weight_mutate_constant": None,
            "weight_mutate_operator": None,
            "weight_mutate_feature": None,
            "weight_swap_operands": None,
            "weight_rotate_tree": None,
            "weight_randomize": None,
            "weight_simplify": None,
            "weight_optimize": None,
            "weight_backsolve": None,
            "semantic_backprop": None,  # The dictionary inherits individual fields. None inherits the entire global configuration.
            "weight_semantic_backprop": None,
            "weight_semantic_crossover": None,
            "migration_intra_profile_weight": None,
            "migration_inter_profile_weight": None,
            "crossover_probability": None,
            "annealing": None,
            "alpha": None,
            "perturbation_factor": None,
            "probability_negate_constant": None,
            "skip_mutation_failures": None,
            "mutation_affinity": None,
            "mutation_affinity_strength": None,
            "mutation_affinity_exploration": None,
        },
        {
            "name": "engineered",
            "share": 0.4,
            "afe": True,  # Set exactly one group to True when AFE is enabled.
            "operator_affinity": None,
            "feature_affinity": None,  # The AFE recipient uses uniform weights by default and accepts an explicit local prior.
            "forbidden_features": [],
        },
    ]


# To enable this example, call model.set_params(population_profiles=population_profiles_example(),
#     auto_feature_engineering=True,
#     feature_engineering_config=build_feature_engineering_config())
# Each population_profiles entry represents one group of populations. Names must be unique, and each share is relative to all populations.
# Each of the 22 search scalars above inherits the effective global value if omitted or None. Explicit 0 and False values take effect.
# Local settings leave the global configuration and other profiles unchanged. Existing matrix overrides and hard feature visibility rules still apply.
# The three profile RNN fields require the global strategy='profile_diverse'. Setting a profile to True cannot override a disabled global switch.
# The new strategy shares the total budget for candidates and lightweight evolution across recipient groups according to demand.
# afe=True marks an AFE recipient and requires AFE to be enabled separately.
# Shares are allocated by the largest remainder method. Each group must receive at least one population.
# The AFE group can use eligible original and generated columns. Other groups use only original columns. The AFE group keeps its share even when no features are generated.
# Local feature_affinity in the AFE group uses the final search columns after generation and selection. None ignores global affinity on the original columns.
# With joint AFE enabled, ordinary groups use original columns before generation and selection for both local and global feature_affinity.
# With AFE disabled, affinity uses the final search columns. A builder receives the corresponding tuple of column names and is resolved once per configuration.
# Matrix rows are current features and columns are replacement targets. Weights are finite, nonnegative, and relative. A row with all eligible weights zero falls back to uniform sampling.
# operator_affinity must cover the configured arities. Each nonempty row needs a positive target. Use a 0x0 matrix when an arity has no operators.
# Affinity is a soft preference for replacement. Hard operator and feature exclusions are separate, and new random leaves are still sampled uniformly.
# forbidden_features disables inputs by their original names and also disables generated features that depend on those inputs.
# Ordinary migration defaults to within-profile and cross-profile weights of 0.6 and 0.4. Each local field can inherit its global setting.
# A single-population profile can receive from the external channel. Without profiles, other populations belong to the internal channel.
# Migration waits until the source publishes actual candidates. Temporary random populations from initialization are excluded as sources.
# Both migration_policy options enforce the recipient's hard feature scope. Expressions containing generated columns cannot enter ordinary groups.
# The HOF remains globally shared. share allocates backend populations and leaves the frontend AFE generation budget unchanged.
# Removed profile fields: id, role, operator_preference_strength, mutation_weights,
# crossover_weights, exploration_floor, and allow_afe. These fields can no longer be enabled.


def feature_affinity_builder_example(names):
    """Build a complete square matrix from the final column names when the number of generated columns is unknown. Adjust target column weights as needed."""
    import numpy as np

    weights = np.ones((len(names), len(names)))
    # if "x2" in names:
    #     weights[:, names.index("x2")] = 5.0
    return weights


def operator_affinity_example():
    """This example uses unary_operators=[] and binary_operators=["+", "*", "/"]."""
    import numpy as np

    return {
        1: np.zeros((0, 0)),
        2: np.array([[1, 1, 1], [1, 1, 5], [1, 5, 1]], dtype=float),
    }


# endregion


# region AFE: top-level options and all fields for both generation engines
def build_feature_engineering_config():
    """Return an AFE configuration with the surrogate enabled and FEAT disabled by default. This function only creates the configuration."""
    from mysr import FEATEngineConfig, FeatureEngineeringConfig, SurrogateEngineConfig

    return FeatureEngineeringConfig(
        # region surrogate_engine: all 57 fields
        surrogate_engine=SurrogateEngineConfig(
            # Enable this feature generation engine.
            # Type: bool
            enabled=True,
            # Symmetry candidate operators: sub, add, mul, and div.
            # Type: tuple[CandidateOperator, ...]
            candidate_operators=("sub", "add", "mul", "div"),
            # Set of composition operators. An empty tuple uses the engine's default family. The available families are listed below.
            # Type: tuple[CompositionOperator, ...]
            composition_operators=(),
            # Candidate unary transformations enabled by this tuple.
            # Type: tuple[UnaryOperator, ...]
            candidate_unary_operators=(
                "square",
                "cube",
                "sqrt_abs",
                "reciprocal",
                "abs",
                "log_abs",
                "exp",
                "sin",
                "cos",
            ),
            # Pairwise symmetry candidates.
            # Type: bool
            enable_pairwise_symmetry=True,
            # Unary composition candidates.
            # Type: bool
            enable_unary_composition=True,
            # Bounded recursive feature composition.
            # Type: bool
            enable_recursive_composition=True,
            # Separability candidates.
            # Type: bool
            enable_separability=True,
            # Symmetry candidates with a scale parameter.
            # Type: bool
            enable_parameterized_symmetry=True,
            # Constant-power composition candidates, subject to the global exponent policy.
            # Type: bool
            enable_power_composition=True,
            # Structural basis candidates.
            # Type: bool
            enable_structural_basis=True,
            # Anti-invariance candidates.
            # Type: bool
            enable_anti_invariance=True,
            # Gradient probes for structural checks.
            # Type: bool
            enable_gradient_probes=True,
            # Structural unary basis.
            # Type: bool
            enable_structural_unary_basis=True,
            # Basic symmetric polynomial basis.
            # Type: bool
            enable_elementary_symmetric_basis=True,
            # Dimensionless composition basis.
            # Type: bool
            enable_dimensionless_basis=True,
            # Permutation-symmetric basis.
            # Type: bool
            enable_permutation_basis=True,
            # Minimum score for gradient-based structural candidates.
            # Type: float
            gradient_min_score=0.85,
            # Relative perturbation step size for gradient probes.
            # Type: float
            gradient_step_fraction=0.001,
            # Maximum number of variable pairs used by gradient probes.
            # Type: int
            max_gradient_pairs=128,
            # Maximum number of structural candidates.
            # Type: int
            max_structural_candidates=256,
            # Minimum score for structural candidates.
            # Type: float
            structural_min_score=0.1,
            # Set of candidate constant powers for AFE.
            # Type: tuple[float, ...]
            power_exponents=(0.5, 1.5, 2.5, -0.5),
            # Minimum R² for a surrogate model to contribute structural evidence.
            # Type: float
            surrogate_min_r2=0.8,
            # Size of the surrogate ensemble.
            # Type: int
            surrogate_ensemble_size=3,
            # Fraction of the surrogates that must consistently support the structural evidence.
            # Type: float
            surrogate_stability_min_fraction=2.0 / 3.0,
            # Data fraction used to construct and screen features.
            # Type: float
            construction_fraction=0.15,
            # Data fraction held out for validation.
            # Type: float
            validation_fraction=0.15,
            # Minimum score for invariance evidence.
            # Type: float
            invariance_min_score=0.9,
            # Minimum score for separability evidence.
            # Type: float
            separability_min_score=0.92,
            # Minimum score for composition candidates.
            # Type: float
            composition_min_score=0.35,
            # Minimum improvement for composition candidates.
            # Type: float
            composition_min_improvement=0.05,
            # Score threshold for high-confidence compositions.
            # Type: float
            high_confidence_composition_score=0.98,
            # Minimum input relevance fraction.
            # Type: float
            relevance_min_fraction=0.05,
            # Relative tolerance for detecting invariance.
            # Type: float
            invariance_relative_tolerance=0.01,
            # Number of perturbations per structural test.
            # Type: int
            n_perturbations=4,
            # Set of perturbation scales for structural tests.
            # Type: tuple[float, ...]
            perturbation_scales=(0.18, 0.35, 0.55),
            # Maximum number of ordinary variable-pair candidates.
            # Type: int
            max_candidate_pairs=256,
            # Maximum number of parameterized structural candidates.
            # Type: int
            max_parameterized_candidates=24,
            # Minimum evidence score required to search for a scale parameter.
            # Type: float
            parameter_search_min_score=0.4,
            # Lower bound for the scale parameter search.
            # Type: float
            parameter_min=0.125,
            # Upper bound for the scale parameter search.
            # Type: float
            parameter_max=8.0,
            # Initial grid size for the scale parameter search.
            # Type: int
            parameter_grid_size=9,
            # Tolerance for treating a parameter value as effectively the identity.
            # Type: float
            parameter_identity_tolerance=0.05,
            # Tolerance for detecting a scale parameter near a search boundary.
            # Type: float
            parameter_boundary_tolerance=0.04,
            # Minimum improvement required to accept a parameterized candidate.
            # Type: float
            parameter_min_improvement=0.04,
            # Maximum number of composition candidates.
            # Type: int
            max_composition_candidates=512,
            # Maximum number of separability partitions.
            # Type: int
            max_separability_partitions=32,
            # Maximum size of a candidate variable subset.
            # Type: int
            max_subset_size=3,
            # Maximum feature composition depth.
            # Type: int
            max_composition_depth=3,
            # Beam width for recursive composition.
            # Type: int
            composition_beam_width=32,
            # Maximum number of features generated by this engine. The top-level configuration also applies a combined limit.
            # Type: int
            max_generated_features=24,
            # Total candidate budget shared within this engine.
            # Type: int
            max_total_candidates=1024,
            # Feature complexity penalty.
            # Type: float
            complexity_penalty=0.015,
            # Limit on input magnitude for exponential function candidates.
            # Type: float
            exp_input_limit=20.0,
            # Hidden layer sizes for MLP surrogates.
            # Type: tuple[int, ...]
            hidden_layer_sizes=(32, 32),
            # Maximum number of training iterations for MLP surrogates.
            # Type: int
            max_iter=1000,
        ),
        # endregion
        # region feat_engine: all 20 fields
        feat_engine=FEATEngineConfig(
            # Enable this feature generation engine.
            # Type: bool
            enabled=False,
            # Population size for FEAT feature expressions, independent of the main MySR populations.
            # Type: int
            population_size=24,
            # Number of FEAT generations.
            # Type: int
            generations=8,
            # FEAT candidate evaluation limit, independent of backend max_evals.
            # Type: int
            max_evaluations=240,
            # Maximum depth of a FEAT feature expression.
            # Type: int
            max_depth=3,
            # Maximum number of features in each FEAT bundle.
            # Type: int
            max_bundle_size=4,
            # Maximum number of features generated by this engine. The top-level configuration also applies a combined limit.
            # Type: int
            max_generated_features=6,
            # Maximum number of initial FEAT candidate nodes.
            # Type: int
            max_seed_nodes=96,
            # Binary operators for FEAT feature generation, configured separately from binary_operators for the main search.
            # Type: tuple[CandidateOperator, ...]
            binary_operators=("add", "sub", "mul", "div", "normalized_sub"),
            # Unary operators for FEAT feature generation, configured separately from unary_operators for the main search.
            # Type: tuple[UnaryOperator, ...]
            unary_operators=(
                "square",
                "cube",
                "sqrt_abs",
                "abs",
                "log_abs",
                "reciprocal",
                "exp",
                "sin",
                "cos",
            ),
            # Data fraction used to construct and screen features.
            # Type: float
            construction_fraction=0.2,
            # Data fraction held out for validation.
            # Type: float
            validation_fraction=0.2,
            # Ridge regularization strength for scoring FEAT bundles.
            # Type: float
            ridge_alpha=0.001,
            # Crossover rate within FEAT.
            # Type: float
            crossover_rate=0.45,
            # Mutation rate within FEAT.
            # Type: float
            mutation_rate=0.85,
            # Minimum validation improvement required to accept a FEAT bundle.
            # Type: float
            min_validation_improvement=0.03,
            # Maximum absolute feature value.
            # Type: float
            max_abs_value=1000000000000.0,
            # Minimum feature standard deviation, used to screen out nearly constant features.
            # Type: float
            min_feature_std=1e-10,
            # Correlation threshold for identifying duplicate features.
            # Type: float
            duplicate_correlation=0.9995,
            # Parameterized curve projection budget. Use 0 to disable projections or None to keep the existing exp and reciprocal families.
            parameterized_curve_budget=0,
            parameterized_curve_interactions=False,
            # Set ("log_abs",) to enable translated logarithms. The corresponding FEAT unary operator must also be enabled.
            parameterized_curve_families=None,
            # Complexity tie-breaker for candidates with nearly equal scores.
            # Type: float
            complexity_tiebreak=0.0001,
        ),
        # endregion
        max_generated_features=12,  # Positive integer limit on generated features after combining both engines.
    )


# feature_engineering_config also accepts a nested dictionary with the same structure:
#     {"surrogate_engine": {"enabled": True}, "feat_engine": {"enabled": False},
#      "max_generated_features": 12}
# Enable the surrogate, FEAT, or both. At least one engine must be enabled when AFE is on.
# Each engine's max_generated_features and the top-level combined limit apply at different budget levels.
# Surrogate composition_operators: sub/add/mul/div/normalized_sub/hypot/log_ratio/
# exp_ratio/sin_ratio/cos_ratio. Unary candidates: square/cube/sqrt_abs/reciprocal/abs/
# log_abs/exp/sin/cos. Feature generation uses these operators independently of the main search operator lists.
# The backend uses generated features as input leaves and includes their expanded complexity in the cost. Prediction replays their formulas automatically.
# MySRRegressor's global exponent_* policy also filters AFE's power_exponents.
# The legacy feature_engineering_config.mode field and its suggest/augment modes have been removed. Set formula_type at the top level of the constructor.
# endregion


# region Expression structure: ordinary expressions, templates, and custom value types
def expression_spec_example():
    """An ordinary expression has no additional constructor fields."""
    from mysr import ExpressionSpec

    return ExpressionSpec()


def template_expression_spec_example():
    """Pass the return value as expression_spec. This example requires columns x1 and x2."""
    from mysr import TemplateExpressionSpec

    return TemplateExpressionSpec(
        combine="f(x1, x2) + p[1]",  # Julia template composition rule. Derivatives such as D(f, 1)(x) are also supported.
        expressions=["f"],  # Names of subexpressions that can evolve.
        variable_names=["x1", "x2"],  # Names of the input columns bound to the template arguments.
        parameters={"p": 1},  # Defaults to None. This example includes one optimizable parameter.
    )


# The template composition rule constrains which inputs each subexpression can see. Parameter leaves do not count as input features.
# Profile visibility rules also apply to generated AFE columns referenced in the template composition.
# Direct column bindings can project feature_affinity. Composite bindings have no automatic affinity aggregation rule.
# Leave feature_affinity unset with composite bindings. Template exports have different capabilities from ordinary ExpressionSpec exports.


# endregion


# Configure mutations with weight_*, perturbation_factor, and probability_negate_constant.
# Configure annealing with annealing and alpha, and complexity-frequency pressure with use_frequency and use_frequency_in_tournament.
# default_mutations, mutations, default_plugins, and plugins have been removed. Explicit None is unsupported for these options.
# Backend defaults still apply automatically. This frontend no longer accepts mutation or plugin configuration objects.


# region Logging configuration and abstract extension points
def logger_spec_example():
    """All TensorBoardLoggerSpec fields. Pass the resulting spec as logger_spec to start logging."""
    from mysr import TensorBoardLoggerSpec

    return TensorBoardLoggerSpec(
        log_dir="logs/run",
        log_interval=1,
        overwrite=False,
    )


# log_dir is the log directory, log_interval is the logging interval, and overwrite controls overwriting.
# These defaults come from the constructor fields. The current log_interval is 1. The value 10 in older docstrings is outdated.
# AbstractLoggerSpec: implement create_logger(), write_hparams(logger, hparams), and close(logger).
# AbstractExpressionSpec: implement julia_expression_spec() and create_exports(model, equations,
# search_output, i=None), and declare supports_sympy, supports_torch,
# supports_jax, supports_latex, and evaluates_in_julia.
# These Python extension points are separate from MySRRegressor kwargs.
# endregion

# region Saving, prediction, export, and examples for all public methods
# Run these examples independently as appropriate for the fitted state, dependencies, and expression type.
# model.get_params(deep=True)                         # Read constructor options.
# model.set_params(niterations=200, maxsize=35)       # Change known constructor options via **params.
# model.predict(X=X_new, index=None)                 # Pass original columns and AFE replays its transforms. index can select an equation explicitly.
# NumPy arrays and lists use the original training column order and width, including columns removed by feature selection.
# DataFrames match by name. predict leaves caller-supplied column names unchanged, including default RangeIndex columns.
# model.score(X=X_test, y=y_test, sample_weight=None) # Return R², separate from the internal search loss.
# model.get_best(index=None)                         # Return the selected equations_ row. Use a list of indices for multiple outputs.
# model.sympy(index=None)                            # Return a SymPy expression if the expression type supports export.
# model.latex(index=None, precision=3)               # Return a LaTeX formula.
# model.jax(index=None)                             # Return {'callable': fn, 'parameters': array}. Requires JAX.
# model.pytorch(index=None)                          # Return a torch model. Requires torch.
# model.latex_table(indices=None, precision=3, columns=None) # Default columns: equation, complexity, loss, and score.
# model.refresh(run_directory=None)                 # Reload the HOF and regenerate exports without resuming the search.
# model.get_hof(search_output=None)  # Collect the HOF.
# model.get_equation_file(i=None)                    # Return the CSV path. For multiple outputs, i selects the output number.
# model.get_pkl_filename()                           # Return the checkpoint.pkl path and create its parent directory.
#
# # Load from an existing run directory:
# from mysr import MySRRegressor
# restored = MySRRegressor.from_file(
#     equation_file=None,  # Legacy placeholder. Only None is accepted.
#     run_directory="outputs/your_run_id",  # Required.
#     binary_operators=None,
#     unary_operators=None,
#     n_features_in=None,
#     feature_names_in=None,
#     selection_mask=None,
#     nout=1,
#     # **mysr_kwargs can provide other valid constructor options. set_params applies them after loading the pickle.
# )
# # A complete checkpoint.pkl usually supplies operator and feature metadata. Supply the metadata yourself when recovering from CSV only.
# # To resume a configuration that supports warm_start, call set_params(warm_start=True) and then fit again.
# # Older profile configurations still support prediction and export. Resuming with the removed id/role schema is unsupported.
# endregion

# region Metadata routing methods inherited from scikit-learn
# These methods were verified on the MySRRegressor class in env_1_mysr. Availability depends on the scikit-learn version.
# Pipelines and meta-estimators use routing to forward metadata. Direct model.fit calls are generally unaffected.
# from sklearn import set_config
# from sklearn.utils.metadata_routing import UNCHANGED
# set_config(enable_metadata_routing=True)
# model.get_metadata_routing()
# model.set_fit_request(
#     X_dimensions=UNCHANGED,
#     complexity_of_variables=UNCHANGED,
#     feature_affinity=UNCHANGED,
#     sigma=UNCHANGED,
#     sigma_minus=UNCHANGED,
#     sigma_plus=UNCHANGED,
#     variable_names=UNCHANGED,
#     weights=UNCHANGED,
#     y_dimensions=UNCHANGED,
# )
# model.set_predict_request(index=UNCHANGED)
# model.set_score_request(sample_weight=UNCHANGED)
# # True requests the metadata, False leaves it unrequested, None disallows it, a string sets an alias, and UNCHANGED retains the current setting.
# endregion

# region Deprecated constructor aliases retained for compatibility and omitted from build_model
DEPRECATED_PARAMETER_ALIASES = {
    "fractionReplaced": "fraction_replaced",
    "fractionReplacedHof": "fraction_replaced_hof",
    "npop": "population_size",
    "hofMigration": "hof_migration",
    "shouldOptimizeConstants": "should_optimize_constants",
    "weightAddNode": "weight_add_node",
    "weightDeleteNode": "weight_delete_node",
    "weightDoNothing": "weight_do_nothing",
    "weightInsertNode": "weight_insert_node",
    "weightMutateConstant": "weight_mutate_constant",
    "weightMutateOperator": "weight_mutate_operator",
    "weightSwapOperands": "weight_swap_operands",
    "weightRandomize": "weight_randomize",
    "weightSimplify": "weight_simplify",
    "crossoverProbability": "crossover_probability",
    "perturbationFactor": "perturbation_factor",
    "batchSize": "batch_size",
    "warmupMaxsizeBy": "warmup_maxsize_by",
    "useFrequency": "use_frequency",
    "useFrequencyInTournament": "use_frequency_in_tournament",
    "ncyclesperiteration": "ncycles_per_iteration",
}
# The constructor accepts these aliases via **kwargs, maps them to current names, and issues a FutureWarning. Prefer the current names.
# Replace legacy multithreading=True/False with parallelism='multithreading'/'serial'.
# Constructor weights and variable_names are still accepted with a warning and ignored. Pass them to fit.
# julia_project and julia_kwargs are still accepted with a warning and ignored. They cannot inject arbitrary backend settings.
# **kwargs handles known compatibility options. Unknown names raise TypeError.
# The compatibility mappings equations -> equations_ and raw_julia_state_ -> julia_state_ still issue warnings.
# Accessing equation_file_ now raises NotImplementedError. Use output_directory_, run_id_, and get_equation_file.
# The removed survival_strategy='competitive_age_fitness', legacy profile fields, and AFE mode are unavailable.
# fit has no X_units, y_units, or category parameter. These options from older PySR examples do not apply to MySR.
# endregion

# elementwise_loss, loss_function_expression, loss, and full_objective have been removed. Passing None still raises an error.
# denoise and the dedicated Xresampled input have been removed. Prepare X and y before calling fit.
# X_units, y_units, dimensional_constraint_penalty, and dimensionless_constants_only have been removed.
# None and False are also unsupported for these legacy options. A model with non-None legacy dimensional settings supports prediction, export, or a fresh fit.

# region Supported parameter combinations and current limits
LOSS_PRESETS = (
    "asymmetric_gaussian_nll",
    "asymmetric_huber",
    "asymmetric_pseudo_huber",
    "asymmetric_student_t_nll",
    "default",
    "gaussian_nll",
    "huber",
    "l1",
    "l2",
    "log_cosh",
    "pseudo_huber",
)
# Custom loss_function can only be used with loss_preset='default'.
# gaussian_nll requires uncertainty_mode='symmetry'. asymmetric_* requires 'asymmetry'.
# asymmetry with the default preset uses the default asymmetric likelihood. Use loss_scale='linear' when a likelihood loss can be negative.
# Use weights or a sigma-based uncertainty input exclusively. Use either sigma or the pair sigma_minus and sigma_plus.
# exponent_* constraints require exponent_mode and a binary ^/pow operator. The denominator in integer mode must be 1.
# exponent_range must lie in [-1e6, 1e6]. The number of candidates is capped. Negative bases raised to non-integer powers remain outside the real domain.
# deterministic requires serial execution and a fixed random_state. Multithreaded runs may follow different trajectories.
# Set JULIA_NUM_THREADS or PYTHON_JULIACALL_THREADS before starting the process to control Julia threads. procs sets the process count.
# Check CPU affinity, CPU quota, load, and memory before choosing parallelism. Actual resources depend on the environment.
# For a full run, use the available cores according to the resource allocation. This API reference starts no full runs.
# parent_selection='epsilon_lexicase' safely falls back to tournament if the loss cannot be decomposed per sample. See the diagnostic.
# survival_strategy controls population-level survival. Parent-offspring competition in child_refinement comes first.
# rnn_gpsr_cycles is a legacy alias for rnn_gpsr_ncycles_per_iteration. Both default to None in the signature.
# The constructor retains the original parameters. The effective budget defaults to 4 at runtime. If both values are supplied, they must agree.
# rnn_gpsr_maxsize=None resolves to min(maxsize, 7).
# profile_diverse places user guesses first and then inserts exactly deduplicated evaluated members that satisfy the recipient profile.
# The RNN learns structure. The archive of evaluated members preserves constants. Older checkpoints with no strategy use legacy.
# For multiple outputs, i in get_equation_file(i=...) is the output file number starting at 1. Equation row indices are separate.
# endregion

# region Exact public method signatures, including rarely used parameters, for reference
PUBLIC_METHOD_SIGNATURES = {
    "fit": "(self, X, y, *, weights=None, sigma=None, sigma_minus=None, sigma_plus=None, variable_names: ArrayLike[str] | None=None, complexity_of_variables: float | list[float] | None=None, feature_affinity: ArrayLike | None=None, X_dimensions: ArrayLike[DimensionVector] | None=None, y_dimensions: DimensionVector | ArrayLike[DimensionVector] | None=None) -> MySRRegressor",
    "from_file": "(cls, equation_file: None=None, *, run_directory: PathLike, binary_operators: list[str] | None=None, unary_operators: list[str] | None=None, n_features_in: int | None=None, feature_names_in: ArrayLike[str] | None=None, selection_mask: NDArray[np.bool_] | None=None, nout: int=1, **mysr_kwargs) -> MySRRegressor",
    "get_best": "(self, index: int | list[int] | None=None) -> pd.Series | list[pd.Series]",
    "get_equation_file": "(self, i: int | None=None) -> Path",
    "get_hof": "(self, search_output=None) -> pd.DataFrame | list[pd.DataFrame]",
    "get_metadata_routing": "(self)",
    "get_params": "(self, deep=True)",
    "get_pkl_filename": "(self) -> Path",
    "jax": "(self, index=None)",
    "latex": "(self, index: int | list[int] | None=None, precision: int=3) -> str | list[str]",
    "latex_table": "(self, indices: list[int] | None=None, precision: int=3, columns: list[str] | None=None) -> str",
    "predict": "(self, X, index: int | list[int] | None=None) -> ndarray",
    "pytorch": "(self, index=None)",
    "refresh": "(self, run_directory: PathLike | None=None) -> None",
    "score": "(self, X, y, sample_weight=None)",
    "set_fit_request": "(self, *, X_dimensions=UNCHANGED, complexity_of_variables=UNCHANGED, feature_affinity=UNCHANGED, sigma=UNCHANGED, sigma_minus=UNCHANGED, sigma_plus=UNCHANGED, variable_names=UNCHANGED, weights=UNCHANGED, y_dimensions=UNCHANGED)",
    "set_params": "(self, **params)",
    "set_predict_request": "(self, *, index=UNCHANGED)",
    "set_score_request": "(self, *, sample_weight=UNCHANGED)",
    "sympy": "(self, index: int | list[int] | None=None)",
}
# endregion

# region Read-only result attributes, separate from constructor parameters
RESULT_ATTRIBUTES = {
    "equations_": "Equation results as a DataFrame or a list of DataFrames for multiple outputs. It may include equation, loss, complexity, score, and lambda_format.",
    "n_features_in_": "Number of input features. Preprocessing and AFE can involve original or augmented columns. Check this count against the raw and search feature names.",
    "feature_names_in_": "Feature names recorded by the estimator.",
    "display_feature_names_in_": "Feature names used for display.",
    "selection_mask_": "Feature selection mask.",
    "feature_selection_report_": "Selection budget, selected columns and names, group importance, and reuse status on resume. Reports disabled when the option is None.",
    "feature_sampling_report_": "Requested and actual sampling modes, training row count, probabilities, setup time, and fallback reason. Sampling uses training targets only.",
    "nout_": "Number of target outputs.",
    "complexity_of_variables_": "Resolved complexities of variables and generated features.",
    "feature_affinity_": "Global variable replacement matrix used for this fit.",
    "X_dimensions_": "Resolved input dimensions.",
    "y_dimensions_": "Resolved target dimensions.",
    "expression_spec_": "Effective expression spec. Returns ExpressionSpec() when none was supplied.",
    "parent_selection_diagnostic_": "Selection diagnostics for the most recent fit, including configuration, fallback, and per-case counts.",
    "search_stats_": "Backend search statistics for this fit when return_statistics=True. The accepted work records may omit other work.",
    "search_stats_status_": "available/disabled/backend_unavailable/legacy_checkpoint/csv_recovery.",
    "run_id_": "Actual run identifier.",
    "output_directory_": "Actual output root directory.",
    "julia_options_stream_": "Serialized Julia options as a byte array.",
    "julia_state_stream_": "Serialized Julia search state as a byte array.",
    "julia_options_": "Deserialized Julia options. Reading them may reconstruct Julia types.",
    "julia_state_": "Deserialized Julia state. Reading it may reconstruct Julia types.",
    "logger_": "Logger for the run.",
    "equation_file_contents_": "Cached contents of the equation CSV.",
    "show_pickle_warnings_": "Warning control state used when saving checkpoints.",
    "raw_n_features_in_": "Number of original input columns for AFE.",
    "raw_feature_names_in_": "Names of the original inputs for AFE.",
    "augmented_feature_names_": "Augmented feature names after AFE and before final feature selection.",
    "search_feature_names_": "Final search column names actually passed to the backend.",
    "feature_engineering_config_": "Normalized AFE configuration.",
    "feature_engineer_": "Fitted AFE ensemble that can replay the generated features.",
    "feature_engineering_report_": "AFE acceptance, rejection, and use report, including profile_feature_scope and feature_usage.",
    "feature_engineering_engine_reports_": "Reports from each feature generation engine.",
    "engineered_feature_names_": "Accepted generated feature names. Final feature selection or the chosen equation may use only a subset.",
    "engineered_feature_expressions_": "Mapping from each generated feature name to its formula in terms of the original inputs.",
    "engineered_feature_complexities_": "Complexity of generated features after expansion.",
    "engineered_feature_dimensions_": "Dimensions recorded for generated features.",
    "engineered_feature_metadata_": "Generated feature provenance and metadata such as structural_gate and utility_gate.",
    "engineered_feature_bundles_": "Accepted feature bundles.",
    "rnn_gpsr_diagnostics_": "Diagnostics for RNN-GPSR training, lightweight search, feedback, and quality gates.",
    "rnn_gpsr_initialization_report_": "Seed requests, actual insertions, uniqueness, and reasons for shortfalls by profile or population.",
    "equations": "Deprecated attribute that returns equations_ and warns.",
    "raw_julia_state_": "Deprecated attribute that returns julia_state_ and warns.",
    "equation_file_": "Removed legacy attribute. Access raises NotImplementedError.",
}
# Example: model.engineered_feature_expressions_,
# model.feature_engineering_report_["profile_feature_scope"], and model.parent_selection_diagnostic_.
# AFE and RNN attributes become available or meaningful after the corresponding path runs. Fit the model before reading them.
# output_directory_ manages temporary outputs. tempdir_ in older documentation is not a stable result attribute.
# endregion

# region Source provenance and coverage baseline
SOURCE_SHA256 = {
    "mysr/feature_sampling.py": "1267b71c039d0c35b78091cadc19aac7a4ef26848f1dbb8999074f7b27332b1c",
    "mysr/rnn_gpsr.py": "cf39a0096bb53d1805b88a2c63310771e99af93d12d65a34904dd5a18b1fe60c",
    "mysr/feature_selection.py": "6db3f4ddea76b4c610dfafb4f3e33bb64463be5694e71ab35dd4451b12e862ad",
    "mysr/migration.py": "45544ad9033197a2cf92ae052fa5d3d842811ad894ca98e921ee57208922a5ac",
    "mysr/semantic.py": "2e2fee2980666d9d2060398fb62aca87f443e555f89ba20fc4089112820b7c4b",
    "mysr/sr.py": "54e8991a8da1636203ee62c1f60741eb497a8fc7fc1fb0b4b4bbfb3048cbbb4d",
    "mysr/param_groupings.yml": "56b10c1f37bfc0a459de4810997abe32a12fe7bb3ff4f44421010ad1c65341cd",
    "mysr/afe_profile.py": "c3060158e9878fda63dd935ded6884e9cd2eab862474764115a7a65ea1c12ded",
    "mysr/operator_generation.py": "cc6a5a6699de1997c5a6770b562e13f1a15a64151238b06ca71fa75d2a560cce",
    "mysr/feature_engineering.py": "5cb705882095279cea7d719f68c88591b988cc24cf00fa7a42f4bdedb3e94193",
    "mysr/mutations.py": "5071802d92e67015abdf5de753ac42052ad55870a9c97a6e7a027579e760625d",
    "mysr/plugins.py": "bb0b836eae669ddef87aa8adefc4094adb73864dacf17a21ebf3adbbeb73fa2c",
    "mysr/expression_specs.py": "a635df5c66d2bc7732de0eb73d45e78123430199d23ac12ecce38070e49548e1",
    "mysr/logger_specs.py": "a40b20c2b824d6df54ca3859c1f3e209430bedb13583a08c4c46baaffa7ec62b",
    "mysr/deprecated.py": "c0b78cf4b98bf935dd3cf1070fc25600e1731c6e8ef059c0b52e9c2340190ca8",
    "mysr/exponent_policy.py": "da78806931358343b856b48dbd446fe77afcd0c780f007b1d40012e890df90e4",
    "mysr/_model_selection.py": "0010363746d633e6e6f989dbe9149444bab27427221d0ae3b5804030bf9d373d",
    "mysr/_checkpoint.py": "fc8253d6adfd2b67de77462611e738ffddc64e4ee41f7b97b1888f1f5ac38aaf",
    "mysr/_profile_options.py": "ae3eef3c1c12823eec5dd60049732ecaaea3e174c60b4930fbc7baf945baf563"
}
CONSTRUCTOR_PARAMETER_COUNT = 174
CONSTRUCTOR_PARAMETER_NAMES = (
    "model_selection",
    "model_selection_loss_tolerance",
    "binary_operators",
    "unary_operators",
    "expression_spec",
    "niterations",
    "populations",
    "population_profiles",
    "population_size",
    "max_evals",
    "maxsize",
    "maxdepth",
    "warmup_maxsize_by",
    "timeout_in_seconds",
    "constraints",
    "nested_constraints",
    "exponent_mode",
    "exponent_range",
    "exponent_max_denominator",
    "loss_function",
    "loss_scale",
    "loss_preset",
    "uncertainty_mode",
    "robust_delta",
    "student_nu",
    "complexity_of_operators",
    "complexity_of_constants",
    "complexity_mapping",
    "parsimony",
    "formula_type",
    "mutation_affinity",
    "mutation_affinity_strength",
    "mutation_affinity_exploration",
    "operator_affinity",
    "operator_generation_weights",
    "operator_generation_exploration",
    "search_surrogate_enabled",
    "search_surrogate_model",
    "search_surrogate_warmup_evals",
    "search_surrogate_true_eval_fraction",
    "search_surrogate_exploration_fraction",
    "search_surrogate_uncertainty_scale",
    "search_surrogate_reject_margin",
    "search_surrogate_probe_size",
    "search_surrogate_neighbors",
    "search_surrogate_max_samples",
    "search_surrogate_stages",
    "search_surrogate_parent_mode",
    "search_surrogate_parent_max_samples",
    "search_surrogate_parent_max_bytes",
    "use_frequency",
    "use_frequency_in_tournament",
    "adaptive_parsimony_scaling",
    "alpha",
    "annealing",
    "early_stop_condition",
    "ncycles_per_iteration",
    "fraction_replaced",
    "fraction_replaced_hof",
    "fraction_replaced_guesses",
    "rnn_gpsr_seeding",
    "rnn_gpsr_seed_strategy",
    "rnn_gpsr_diversity_fraction",
    "rnn_gpsr_seed_fraction",
    "rnn_gpsr_candidate_count",
    "rnn_gpsr_proposal_count",
    "rnn_gpsr_populations",
    "rnn_gpsr_population_size",
    "rnn_gpsr_niterations",
    "rnn_gpsr_ncycles_per_iteration",
    "rnn_hidden_size",
    "rnn_cell",
    "rnn_embedding_size",
    "rnn_num_layers",
    "rnn_learning_rate",
    "rnn_weight_decay",
    "rnn_epochs",
    "rnn_patience",
    "rnn_entropy_weight",
    "rnn_validation_fraction",
    "rnn_min_validation_spearman",
    "rnn_top_fraction",
    "rnn_rank_loss_weight",
    "rnn_elite_supervision_weight",
    "rnn_diversity_weight",
    "rnn_length_penalty",
    "rnn_sampling_temperature",
    "rnn_sampling_top_k",
    "rnn_sampling_top_p",
    "rnn_replay_fraction",
    "rnn_gpsr_cycles",
    "rnn_gpsr_rounds",
    "rnn_gpsr_feedback_fraction",
    "rnn_gpsr_quality_gate",
    "rnn_gpsr_maxsize",
    "weight_add_node",
    "weight_insert_node",
    "weight_delete_node",
    "weight_do_nothing",
    "weight_mutate_constant",
    "weight_mutate_operator",
    "weight_mutate_feature",
    "weight_swap_operands",
    "weight_rotate_tree",
    "weight_randomize",
    "weight_simplify",
    "weight_optimize",
    "weight_backsolve",
    "semantic_backprop",
    "weight_semantic_backprop",
    "weight_semantic_crossover",
    "crossover_probability",
    "skip_mutation_failures",
    "migration",
    "hof_migration",
    "migration_policy",
    "migration_intra_profile_weight",
    "migration_inter_profile_weight",
    "topn",
    "should_simplify",
    "should_optimize_constants",
    "child_refinement",
    "optimizer_algorithm",
    "optimizer_nrestarts",
    "optimizer_f_calls_limit",
    "optimize_probability",
    "optimizer_iterations",
    "perturbation_factor",
    "probability_negate_constant",
    "tournament_selection_n",
    "tournament_selection_p",
    "parent_selection",
    "epsilon",
    "epsilon_mode",
    "survival_strategy",
    "parallelism",
    "procs",
    "cluster_manager",
    "heap_size_hint_in_bytes",
    "worker_timeout",
    "worker_imports",
    "batching",
    "batch_size",
    "fast_cycle",
    "turbo",
    "bumper",
    "precision",
    "autodiff_backend",
    "random_state",
    "deterministic",
    "warm_start",
    "guesses",
    "verbosity",
    "update_verbosity",
    "print_precision",
    "progress",
    "return_statistics",
    "logger_spec",
    "input_stream",
    "run_id",
    "output_directory",
    "temp_equation_file",
    "tempdir",
    "delete_tempfiles",
    "update",
    "output_jax_format",
    "output_torch_format",
    "extra_sympy_mappings",
    "extra_torch_mappings",
    "extra_jax_mappings",
    "select_k_features",
    "feature_sampling",
    "auto_feature_engineering",
    "feature_engineering_config",
)
# endregion

if __name__ == "__main__":
    print(
        "MySRRegressor frontend API reference. Edit the configuration, then call build_model() and fit_model() explicitly."
    )
    print(
        f"Constructor parameters: {CONSTRUCTOR_PARAMETER_COUNT}. Public methods: {len(PUBLIC_METHOD_SIGNATURES)}."
    )


# region Semantic backpropagation: library building, fitting, and profile inheritance
def semantic_backprop_config_example():
    """Configure semantic_backprop globally or per profile. Fitting uses the actual search column names."""
    return {
        "mutation_strategy": "constant",  # Alternatively use library. The default keeps robust constant replacement.
        "library": None,  # For example, ["x0", "x0*x0"]. Use the final search column names.
        "library_mode": "extend",  # replace uses only user entries and outputs from the library builder.
        "library_builder": None,  # Julia: ctx -> ["x0", ...].
        "fitter": None,  # Julia: (target, library, ctx) -> expression or nothing.
        "max_library_size": 500,
        "top_k": 10,
        "lambda_": 0.01,
        "max_iter": 10,
    }


# Both new weights default to 0. weight_backsolve remains separate and shares the library and fitter settings.
# In a profile dictionary, omitted or None values inherit field by field. library=[] clears user entries. callback="builtin" restores the built-in strategy.
# The runtime library uses the current population, candidate donor, current data, and permitted features. Populations keep separate mutable libraries.
# The fitter returns nothing to drop a candidate. The result still passes feature, size, dimension, and expression checks.
# Semantic backsolving currently supports ordinary, unshared expressions. Unsupported semantic operations stay disabled for templates and shared graphs.
# endregion
