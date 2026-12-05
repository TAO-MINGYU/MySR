# Includes legacy parameter mappings adapted from PySR 2.0.0-beta.3 for MySR.
"""MySRRegressor 前端 API 完整配置参考 — 2026-10-20。

基于当前 MySR 数值前端 API 整理版本。
覆盖 174 个显式构造参数；少用选项也保留，并补全 fit/公共方法/嵌套配置/输出属性。
模仿 Optical_Potential.py 的 region 分组与逐项配置形式。

使用方式：编辑 build_model() 的配置，调用 model = build_model()，然后 fit_model(model, X, y)。
嵌套配置示例是独立示例，需将返回值填入对应构造参数，不会自动全部启用。
直接运行或导入本文件不会导入 MySR、启动 Julia 或执行搜索。
所有 build_model 默认值来自真实 Python 构造签名；None 表示不显式覆盖，
不能把 None 当作关闭功能或将文档中的后端默认值误当作 Python 参数默认值。

前端源码：mysr/sr.py
实际使用时请确认已安装当前前端及其匹配的 MySRCore；
本文件不会自行更改 PYTHONPATH、Julia project、线程数、环境或源码。
"""

from __future__ import annotations


# region MySRRegressor：全部显式构造选项
def build_model():
    """返回用户可编辑配置的 MySRRegressor；本函数自身不调用 fit。"""
    from mysr import MySRRegressor

    return MySRRegressor(
        # region 表达式、算符与搜索空间
        # 二元算符列表；None 使用默认算符。
        # 类型：list[str] | None
        binary_operators=None,
        # 一元算符列表；None 不指定。可使用内置名字或 Julia 函数源码。
        # 类型：list[str] | None
        unary_operators=None,
        # 表达式结构：None 等效普通 ExpressionSpec()，也可用 TemplateExpressionSpec。
        # 类型：AbstractExpressionSpec | None
        expression_spec=None,
        # 表达式最大复杂度，按当前 complexity 设置计算。
        # 类型：int
        maxsize=30,
        # 表达式最大深度；None 由默认规则解析。
        # 类型：int | None
        maxdepth=None,
        # endregion
        # region 正式种群、Profile 与搜索规模
        # 正式搜索的迭代数。
        # 类型：int
        niterations=100,
        # 正式搜索种群总数，独立于每个种群的个体数。
        # 类型：int
        populations=31,
        # Profile 列表：每项 name/share 必填，share 总和为 1；可设置 afe 接收标记。
        # 类型：Sequence[Mapping[str, Any]] | None
        population_profiles=None,
        # 每个正式种群的个体数。
        # 类型：int
        population_size=27,
        # 每个种群、每次正式迭代中的进化循环数。None 由 Core 按时限决定。
        # 类型：int | None
        ncycles_per_iteration=None,
        # endregion
        # region 损失、量纲策略与最终模型选择
        # 唯一自定义损失入口：Julia 源码，接收完整 expression、dataset、options。
        # 普通/模板表达式通用；可选第四参数 idx 控制批次；函数返回一个标量。
        # 类型：str | None
        loss_function=None,
        # 用于模型比较/评分的 loss 尺度；不是对预测目标做 log 变换。
        # 类型：Literal['log', 'linear']
        loss_scale="log",
        # 内置损失预设；完整可选值、与 uncertainty 的搭配见后文。
        # 类型：str
        loss_preset="default",
        # none 无测量不确定度；symmetry 使用 fit(sigma=...)；asymmetry 使用左右 sigma。
        # 类型：Literal['none', 'symmetry', 'asymmetry']
        uncertainty_mode="none",
        # Huber/pseudo-Huber 等鲁棒损失的正阈值。
        # 类型：float
        robust_delta=1.0,
        # Student-t 损失的正自由度。
        # 类型：float
        student_nu=4.0,
        # 从 equations_ 中选结果：best 综合误差/复杂度，accuracy 最小 loss，score 最大 score。
        # simplicity 在允许的训练 loss 差值内选最低复杂度；不读取验证／测试数据。
        # 类型：Literal['best', 'accuracy', 'score', 'simplicity']
        model_selection="best",
        # 仅供 simplicity 使用的绝对原生训练 loss 差值；不是 NRMSE，默认只允许最佳 loss 的平局。
        # 类型：float
        model_selection_loss_tolerance=0.0,
        # empirical 不做硬量纲拒绝；theoretical 强制目标量纲；semi_theoretical 使用 C_dim * f。
        # 类型：Literal['empirical', 'semi_theoretical', 'theoretical']
        formula_type="empirical",
        # endregion
        # region 复杂度、结构约束与指数限制
        # 复杂度惩罚系数。
        # 类型：float
        parsimony=0.0,
        # 各算符的参数子树复杂度限制；-1 表示不限；二元用二元组，多元用相应长度元组。
        # 类型：dict[str, int | tuple[int, ...]] | None
        constraints=None,
        # 对二元 ^/pow 的常数指数施加离散约束；None 关闭，integer 整数，fractional 非整数有理数，rational 包含整数的有理数。
        # 类型：Literal['integer', 'fractional', 'rational'] | None
        exponent_mode=None,
        # 受限指数的闭区间；开启 exponent_mode 后 None 解析为 (-4, 4)。
        # 类型：tuple[float, float] | None
        exponent_range=None,
        # 约分后的最大分母 1..256；None 在 integer 模式为 1，其他模式为 8。
        # 类型：int | None
        exponent_max_denominator=None,
        # 算符嵌套次数限制，例如 {"sin": {"sin": 0}}。
        # 类型：dict[str, dict[str, int]] | None
        nested_constraints=None,
        # 每个算符的复杂度，如 {"sin": 2, "+": 1}。
        # 类型：dict[str, int | float] | None
        complexity_of_operators=None,
        # 常数节点复杂度；None 使用默认解析。
        # 类型：float | None
        complexity_of_constants=None,
        # 自定义完整表达式复杂度的 Julia 函数源码；AFE 不支持任意映射。
        # 类型：str | None
        complexity_mapping=None,
        # 在搜索前一部分逐步放宽 maxsize；None 使用默认规则。
        # 类型：float | None
        warmup_maxsize_by=None,
        # 在接受规则中启用表达式复杂度频率相关的自适应简约压力。
        # 类型：bool
        use_frequency=True,
        # 在 tournament 选择中使用复杂度频率压力。
        # 类型：bool
        use_frequency_in_tournament=True,
        # 频率相关自适应简约压力的尺度。
        # 类型：float
        adaptive_parsimony_scaling=1040.0,
        # 搜索中是否化简表达式。
        # 类型：bool
        should_simplify=True,
        # endregion
        # region 变异、交叉与 Affinity
        # 全局变异基础权重：添加节点；None 不显式覆盖。
        # 类型：float | None
        weight_add_node=None,
        # 全局变异基础权重：插入节点。
        # 类型：float | None
        weight_insert_node=None,
        # 全局变异基础权重：删除节点。
        # 类型：float | None
        weight_delete_node=None,
        # 全局变异基础权重：保持原式。
        # 类型：float | None
        weight_do_nothing=None,
        # 全局变异基础权重：扰动常数。
        # 类型：float | None
        weight_mutate_constant=None,
        # 全局变异基础权重：替换同元数算符。
        # 类型：float | None
        weight_mutate_operator=None,
        # 全局变异基础权重：替换特征引用。
        # 类型：float | None
        weight_mutate_feature=None,
        # 全局变异基础权重：交换操作数。
        # 类型：float | None
        weight_swap_operands=None,
        # 全局变异基础权重：旋转表达式树。
        # 类型：float | None
        weight_rotate_tree=None,
        # 全局变异基础权重：随机重建表达式。
        # 类型：float | None
        weight_randomize=None,
        # 全局变异基础权重：化简。
        # 类型：float | None
        weight_simplify=None,
        # 全局变异基础权重：优化常数。
        # 类型：float | None
        weight_optimize=None,
        # 全局变异基础权重：反向求解替换子表达式。
        # 类型：float | None
        weight_backsolve=None,
        # 语义反传配置；None 保留内置默认实现，详见 semantic_backprop_config_example。
        semantic_backprop=None,
        # 语义反传变异的相对权重；默认关闭，Profile 同名字段可覆盖。
        weight_semantic_backprop=0.0,
        # crossover 事件中语义交叉的相对权重；默认关闭。
        weight_semantic_crossover=0.0,
        # 交叉操作的概率。
        # 类型：float
        crossover_probability=0.2,
        # 是否启用默认模拟退火插件。
        # 类型：bool
        annealing=True,
        # 默认 simulated annealing 接受规则的尺度。
        # 类型：float
        alpha=3.17,
        # 默认 ConstantMutation 的扰动尺度。
        # 类型：float
        perturbation_factor=0.129,
        # 默认 ConstantMutation 的常数翻号概率。
        # 类型：float
        probability_negate_constant=0.00743,
        # 变异失败时是否跳过。
        # 类型：bool
        skip_mutation_failures=True,
        # family 使用算符族替换先验，none 使用平权；显式局部 Profile affinity 可独立生效。
        # 类型：Literal['family', 'none']
        mutation_affinity="family",
        # 内置同族算符替换的相对权重，必须为正。
        # 类型：float
        mutation_affinity_strength=4.0,
        # 合法替换目标的全局均匀探索混合比例，范围 [0, 1]。
        # 类型：float
        mutation_affinity_exploration=0.2,
        # 全局按元数组织的算符替换矩阵；行是源算符，列是目标，顺序与算符配置一致。
        # 类型：Mapping[int, ArrayLike] | None
        operator_affinity=None,
        # 按元数组织的新节点算符权重，顺序与算符配置一致；未指定元数保持均匀。
        # 类型：Mapping[int, ArrayLike] | None
        operator_generation_weights=None,
        # 已启用新节点权重时的均匀探索比例，范围 [0, 1]；可由 Profile 独立覆盖。
        # 类型：float
        operator_generation_exploration=0.2,
        # endregion
        # region 父代选择、Lexicase 与种群 Survival
        # tournament 的候选数；也是 lexicase 无法逐案评估时的回退配置。
        # 类型：int
        tournament_selection_n=15,
        # tournament 排名选择的概率参数。
        # 类型：float
        tournament_selection_p=0.982,
        # 父代选择：epsilon_lexicase 或 tournament。
        # 类型：Literal['tournament', 'epsilon_lexicase']
        parent_selection="epsilon_lexicase",
        # lexicase 容忍度；None 由 epsilon_mode/数据解析。
        # 类型：float | None
        epsilon=None,
        # mad 动态候选 MAD，mad_population 种群 MAD，absolute 绝对容忍，relative 相对容忍。
        # 类型：Literal['mad', 'mad_population', 'absolute', 'relative']
        epsilon_mode="mad",
        # 种群生存策略：age_fitness_pareto 或 regularized_evolution；CAF 已移除。
        # 类型：Literal['regularized_evolution', 'age_fitness_pareto']
        survival_strategy="age_fitness_pareto",
        # endregion
        # region 常数优化与子代亲子竞争
        # 常数优化：BFGS、NelderMead、LinearBFGS、LeastSquaresBFGS（原生残差最小二乘）。
        # FrontierLeastSquaresBFGS 还会对完整训练集上的前沿成员做有界常数精修，改变搜索路径。
        # 类型：Literal['BFGS', 'NelderMead', 'LinearBFGS', 'LeastSquaresBFGS', 'FrontierLeastSquaresBFGS']
        optimizer_algorithm="BFGS",
        # 常数优化的额外随机重启数。
        # 类型：int
        optimizer_nrestarts=2,
        # 常数优化的函数调用上限；None 使用默认解析。
        # 类型：int | None
        optimizer_f_calls_limit=None,
        # 常数优化触发概率。
        # 类型：float
        optimize_probability=0.14,
        # 常数优化的迭代预算。
        # 类型：int
        optimizer_iterations=8,
        # 是否优化常数，也影响部分 refinement/半理论量纲路径。
        # 类型：bool
        should_optimize_constants=True,
        # 子代精修：none 保留历史评估/优化时序，safe 有界精修，thorough 用配置优化预算；在进化接受门前使用。
        # 类型：Literal['none', 'safe', 'thorough']
        child_refinement="safe",
        # endregion
        # region 种群迁移、HOF 与种子注入
        # 普通种群迁移的替换比例；实际替换数随机抽样。
        # 类型：float
        fraction_replaced=0.00036,
        # 全局 HOF/Pareto 迁移的替换比例。
        # 类型：float
        fraction_replaced_hof=0.0614,
        # 后续用户 guesses 种子注入的替换比例。
        # 类型：float
        fraction_replaced_guesses=0.001,
        # 普通种群迁移：先按下方权重选择 Profile 内/之间的通道，再选来源种群。
        # 类型：bool
        migration=True,
        # 开启从共享 HOF/Pareto 注入个体。
        # 类型：bool
        hof_migration=True,
        # best_only 优秀候选；best_plus_novelty 再优先新结构；均检查接收方硬特征范围。
        # 类型：Literal['best_only', 'best_plus_novelty']
        migration_policy="best_only",
        # 两个通道的相对选择权重；不随组大小放大。0 关闭通道，两者 0 跳过普通迁移。
        # 通道无来源时对其余启用通道归一化；二者共用 fraction_replaced，不改变 HOF 预算。
        migration_intra_profile_weight=0.6,
        migration_inter_profile_weight=0.4,
        # 每个种群为迁移保留的优秀候选数量。
        # 类型：int
        topn=12,
        # endregion
        # region 数据预处理与 AFE 开关
        # 恰好保留 k 个原始/AFE 增强列，按原顺序进入演化；None 关闭。
        # 分组重要性筛选代理最多使用 4096 行；实际搜索保留全部行和原始目标。
        # k 必须是正整数且不大于可用列数；续跑复用 mask，改 k 需重新拟合。
        # 数据清洗、降噪和重采样请在调用 fit 前完成。
        # 类型：int | None
        select_k_features=None,
        # 变量抽样：uniform 保留既有均匀行为；relevance 用训练集距离关联先验，保留全部搜索输入列。
        # relevance 每输出最多使用 256 个正权重行并保留 50% 均匀质量；非均匀权重使用独立加权经验核。
        # relevance_adaptive 为实验选项，保留 10%–50%；检查报告中的实际模式及有效行数。
        # 类型：Literal['uniform', 'relevance', 'relevance_adaptive']
        feature_sampling="uniform",
        # 开启前端 AFE；None 不是合法开关，必须是 bool。
        # 类型：bool
        auto_feature_engineering=False,
        # AFE 配置对象或嵌套字典；AFE 开启时必填；完整嵌套字段见后文。
        # 类型：FeatureEngineeringConfig | dict[str, Any] | None
        feature_engineering_config=None,
        # endregion
        # region 停止条件
        # 后端表达式评估预算；None 不设置此停止条件，不包含前端 AFE 的全部工作量。
        # 类型：int | None
        max_evals=None,
        # 后端搜索超时秒数；None 不设置此停止条件。
        # 类型：float | None
        timeout_in_seconds=None,
        # 提前停止条件，可为 loss 数值阈值或 Julia 判断函数源码。
        # 类型：float | str | None
        early_stop_condition=None,
        # endregion
        # region 并行、计算性能与搜索代理
        # serial、multithreading 或 multiprocessing；None 使用自动默认；完整运行前检查有效 CPU 配额。
        # 类型：Literal['serial', 'multithreading', 'multiprocessing'] | None
        parallelism=None,
        # multiprocessing worker 数；不控制 Julia 多线程数。
        # 类型：int | None
        procs=None,
        # 多进程集群管理器；单机保持 None。
        # 类型：Literal['slurm', 'pbs', 'lsf', 'sge', 'qrsh', 'scyld', 'htc'] | None
        cluster_manager=None,
        # Julia worker 的堆大小提示，单位字节；不是硬内存上限。
        # 类型：int | None
        heap_size_hint_in_bytes=None,
        # 多进程 worker 启动超时秒数；None 使用默认。
        # 类型：float | None
        worker_timeout=None,
        # 需要在 Julia workers 上导入的模块名。
        # 类型：list[str] | None
        worker_imports=None,
        # auto 对大数据自动使用子样本；也可显式 True/False。
        # 类型：bool | Literal['auto']
        batching="auto",
        # 子样本行数；None 使用数据规模相关默认规则。
        # 类型：int | None
        batch_size=None,
        # 搜索数值位宽 16/32/64；部分功能仅支持 Float32/Float64。
        # 类型：Literal[16, 32, 64]
        precision=32,
        # 快速进化循环选项。
        # 类型：bool
        fast_cycle=False,
        # 启用后端向量化求值优化，需满足算符/数值类型要求。
        # 类型：bool
        turbo=False,
        # 启用后端 Bumper 求值优化。
        # 类型：bool
        bumper=False,
        # 常数优化的 AD 后端；None 为默认路径；受类型/算符/指数限制影响。
        # 类型：Literal['Zygote', 'Mooncake', 'Enzyme'] | None
        autodiff_backend=None,
        # 开启后端候选评估代理门；与前端 AFE 的 surrogate_engine 是两个功能。
        # 类型：bool
        search_surrogate_enabled=False,
        # 当前仅 knn。
        # 类型：Literal['knn']
        search_surrogate_model="knn",
        # 积累多少真实评估后开始使用代理门。
        # 类型：int
        search_surrogate_warmup_evals=32,
        # 代理候选流的目标真实评估份额；不代表所有程序工作的固定比例。
        # 类型：float
        search_surrogate_true_eval_fraction=0.25,
        # 代理门的真实评估探索份额。
        # 类型：float
        search_surrogate_exploration_fraction=0.15,
        # 代理不确定度补偿系数。
        # 类型：float
        search_surrogate_uncertainty_scale=0.25,
        # 代理拒绝候选时所需的代价差距。
        # 类型：float
        search_surrogate_reject_margin=0.05,
        # 代理构建候选描述时使用的观测探针数上限。
        # 类型：int
        search_surrogate_probe_size=64,
        # KNN 的邻居数。
        # 类型：int
        search_surrogate_neighbors=8,
        # 代理保留的真实观测样本数上限。
        # 类型：int
        search_surrogate_max_samples=2048,
        # offspring 控制候选门控，parent 控制当前数据上的父代评分。
        # 主开关开启时，可用 ("refinement",) 单独启用精确子代表达式精修复用。
        # 类型为 Sequence[str]，每个阶段只写一次。
        search_surrogate_stages=("offspring",),
        # current_surrogate 近似父代排序并真评选中父代；current_exact 为比较基线。
        # tournament 使用标量 cost；epsilon_lexicase 使用完整逐样本 loss 向量。
        # 不承诺近似排序与精确排序相同；无 parent 阶段时此配置不生效。
        # 类型：Literal['current_surrogate', 'current_exact']
        search_surrogate_parent_mode="current_surrogate",
        # 单个父代模型的真值训练样本与评分请求 FIFO 分别不超过此数量。
        # 类型：正整数
        search_surrogate_parent_max_samples=128,
        # 父代模型持久数组总 payload 上限，含训练与保留的预测描述。
        # 不包括活人口精确 case cache，不等于整个进程内存上限。
        # 类型：正整数，字节
        search_surrogate_parent_max_bytes=67108864,
        # endregion
        # region 随机数、复用状态与用户种子
        # 随机种子或 NumPy RandomState。
        # 类型：int | np.random.RandomState | None
        random_state=None,
        # 确定性执行要求；与串行模式和显式种子搭配。
        # 类型：bool
        deterministic=False,
        # 继续已有正式搜索状态；AFE 当前不支持。
        # 类型：bool
        warm_start=False,
        # 用户初始表达式种子；普通字符串、模板字典、Julia 对象及多输出嵌套形式。
        # 类型：list[str] | list[list[str]] | list[dict[str, str]] | list[list[dict[str, str]]] | list[AnyValue] | list[list[AnyValue]] | None
        guesses=None,
        # endregion
        # region RNN-GPSR 种子与神经反馈
        # 开启 RNN -> 轻量 GPSR -> 精英反馈种子生成；需要可选 torch 依赖。
        # 类型：bool
        rnn_gpsr_seeding=False,
        # 初始化策略：profile_diverse 按 Profile 分配总预算、保常数并去重；legacy 复现旧路径。
        # 类型：str
        rnn_gpsr_seed_strategy="legacy",
        # profile_diverse 中用于结构多样性的种子份额；0 按代价去重选择。
        # 类型：float
        rnn_gpsr_diversity_fraction=0.25,
        # 相对于完整初始种群的种子份额；新策略为上限，合法唯一种子不足保留随机成员。
        # 类型：float
        rnn_gpsr_seed_fraction=0.5,
        # bootstrap 轮候选数量，使用真实后端目标评分；新策略在 Profile 之间分配总预算。
        # 类型：int
        rnn_gpsr_candidate_count=160,
        # 每轮 RNN 请求生成的表达式候选数。
        # 类型：int
        rnn_gpsr_proposal_count=160,
        # 每轮轻量 GPSR 的独立种群数。
        # 类型：int
        rnn_gpsr_populations=1,
        # 每个轻量 GPSR 种群的个体数。
        # 类型：int
        rnn_gpsr_population_size=8,
        # 每轮轻量 GPSR 的迭代数。
        # 类型：int
        rnn_gpsr_niterations=1,
        # 每次轻量 GPSR 迭代的进化循环数；None 使用兼容默认值。
        # 类型：int | None
        rnn_gpsr_ncycles_per_iteration=None,
        # 弃用但仍兼容的 rnn_gpsr_ncycles_per_iteration 别名；两者同时提供时必须一致。
        # 类型：int | None
        rnn_gpsr_cycles=None,
        # RNN/GPSR/反馈的交替轮数。
        # 类型：int
        rnn_gpsr_rounds=3,
        # 每轮用于反馈的轻量 GPSR 精英份额。
        # 类型：float
        rnn_gpsr_feedback_fraction=0.2,
        # 是否评估随机对照；legacy 整组比较，新策略联合保留候选并保护对照组质量。
        # 类型：bool
        rnn_gpsr_quality_gate=True,
        # 轻量 GPSR 最大表达式复杂度；None 根据正式搜索和默认值解析。
        # 类型：int | None
        rnn_gpsr_maxsize=None,
        # RNN 隐状态宽度。
        # 类型：int
        rnn_hidden_size=32,
        # 循环单元类型：lstm 或 gru。
        # 类型：Literal['lstm', 'gru']
        rnn_cell="lstm",
        # 表达式 token 的嵌入维度。
        # 类型：int
        rnn_embedding_size=16,
        # RNN 层数。
        # 类型：int
        rnn_num_layers=1,
        # RNN AdamW 学习率。
        # 类型：float
        rnn_learning_rate=0.001,
        # RNN AdamW 权重衰减。
        # 类型：float
        rnn_weight_decay=0.0001,
        # 每轮最多训练 epoch 数。
        # 类型：int
        rnn_epochs=64,
        # 验证效果无改善的提前停止耐心值。
        # 类型：int
        rnn_patience=12,
        # 生成分布的熵正则权重。
        # 类型：float
        rnn_entropy_weight=0.005,
        # 神经排名训练的留出验证比例。
        # 类型：float
        rnn_validation_fraction=0.2,
        # 使用神经排名前要求的最小留出 Spearman 相关。
        # 类型：float
        rnn_min_validation_spearman=0.05,
        # 训练/反馈采用的顶部表达式份额。
        # 类型：float
        rnn_top_fraction=0.2,
        # 成对排名损失权重。
        # 类型：float
        rnn_rank_loss_weight=0.35,
        # 精英表达式监督损失权重。
        # 类型：float
        rnn_elite_supervision_weight=0.15,
        # 生成表达式的多样性正则权重。
        # 类型：float
        rnn_diversity_weight=0.02,
        # RNN 提案排序的长度惩罚。
        # 类型：float
        rnn_length_penalty=0.0,
        # RNN 采样温度。
        # 类型：float
        rnn_sampling_temperature=1.0,
        # 采样保留的顶部 token 数；0 表示不开 top-k 限制。
        # 类型：int
        rnn_sampling_top_k=0,
        # nucleus 采样累计概率阈值；1 表示不开此限制。
        # 类型：float
        rnn_sampling_top_p=1.0,
        # 每轮提案保留的已知优质训练表达式份额，即精英重放。
        # 类型：float
        rnn_replay_fraction=0.25,
        # endregion
        # region 进度、日志与显示
        # 搜索输出详细程度。
        # 类型：int
        verbosity=1,
        # 依赖安装/更新输出程度；None 使用默认。
        # 类型：int | None
        update_verbosity=None,
        # 控制打印的有效数字，不改变计算精度。
        # 类型：int
        print_precision=5,
        # 是否显示进度。
        # 类型：bool
        progress=True,
        # 显式收集本次搜索的阶段计时、停止原因和已接收工作记录；fit 仍返回 model。
        # 默认关闭；旧 Core 可继续搜索，search_stats_status_ 会说明统计不可用。
        # 类型：bool
        return_statistics=False,
        # 日志对象，如 TensorBoardLoggerSpec。
        # 类型：AbstractLoggerSpec | None
        logger_spec=None,
        # Julia 输入流，如 stdin 或 devnull。
        # 类型：str
        input_stream="stdin",
        # endregion
        # region 依赖与临时文件
        # 是否把本次结果放入临时目录。
        # 类型：bool
        temp_equation_file=False,
        # 临时目录的父目录。
        # 类型：str | None
        tempdir=None,
        # 是否清理内部临时文件。
        # 类型：bool
        delete_tempfiles=True,
        # 是否在运行前更新 Julia 依赖。
        # 类型：bool
        update=False,
        # endregion
        # region 输出位置与导出配置
        # 输出根目录；None 默认解析为 outputs。
        # 类型：str | None
        output_directory=None,
        # 本次输出目录中的运行标识；None 自动生成。
        # 类型：str | None
        run_id=None,
        # 在 equations_ 中预生成 JAX 导出列。
        # 类型：bool
        output_jax_format=False,
        # 在 equations_ 中预生成 PyTorch 导出列。
        # 类型：bool
        output_torch_format=False,
        # 自定义 Julia 算符名 -> Python/SymPy callable。
        # 类型：dict[str, Callable] | None
        extra_sympy_mappings=None,
        # 自定义 SymPy callable -> torch callable。
        # 类型：dict[Callable, Callable] | None
        extra_torch_mappings=None,
        # 自定义 SymPy callable -> JAX 函数名字符串。
        # 类型：dict[Callable, str] | None
        extra_jax_mappings=None,
        # endregion
    )


# endregion


# region fit：全部输入选项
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
    """显式调用才开始训练；X/y 由用户自己的数据读取代码提供。"""
    return model.fit(
        X=X,  # (n_samples, n_features)，NumPy array 或 DataFrame。
        y=y,  # (n_samples,) 或多输出 (n_samples, n_outputs)。
        weights=weights,  # 与 y 同形状的非负观测权重；不能与测量不确定度混用。
        sigma=sigma,  # symmetry 的正测量不确定度。
        sigma_minus=sigma_minus,  # asymmetry 的正下侧宽度。
        sigma_plus=sigma_plus,  # asymmetry 的正上侧宽度；必须与 sigma_minus 一起提供。
        variable_names=variable_names,  # 原始输入列名，顺序对应 X。
        complexity_of_variables=complexity_of_variables,  # 标量统一赋值，列表按原始 X 列顺序。
        feature_affinity=feature_affinity,  # 全局替换权重方阵；列规则见 Profile 说明。
        X_dimensions=X_dimensions,  # 原始输入每列一个七分量量纲向量或映射，供 formula_type 使用。
        y_dimensions=y_dimensions,  # 目标量纲；多输出逐目标提供，供 formula_type 使用。
    )


# 量纲向量顺序：length, mass, time, current, temperature, luminosity, amount。
# 例如长度 (1,0,0,0,0,0,0)，无量纲 (0,0,0,0,0,0,0)；不接受旧式单位字符串。
# formula_type='semi_theoretical' 要求 X_dimensions/y_dimensions 和常数优化；结果为 C_dim * f。
# formula_type='theoretical' 也要求两项量纲，完整表达式必须符合目标量纲。
# formula_type='empirical' 可省略量纲；提供时仍校验格式和形状，不启用硬量纲拒绝。
# 量纲按原始输入列提供；AFE 自动推导生成列量纲，特征选择会同步筛选量纲。
# AFE 当前仅支持单输出；不支持 weights、sigma/sigma_minus/sigma_plus、warm_start，
# 也不支持任意 Julia complexity_mapping。AFE 会先增强列，再做 select_k_features。
# 数据清洗、降噪和重采样由用户在 fit(X, y) 前完成；MySR 直接使用提供的目标值。
# endregion


# region Profile：完整字段及 AFE 接收组示例
def population_profiles_example():
    """用返回值替换 population_profiles；afe=True 标记生成特征接收组。"""
    return [
        {
            "name": "raw",  # 必填，自定义且分组之间唯一。
            "share": 0.6,  # 必填、正有限数；所有组的 share 总和为 1。
            "afe": False,  # 默认 False；该组只使用允许的原始输入。
            "operator_affinity": None,  # 可提供各元数完整算符替换矩阵。
            "feature_affinity": None,  # 可提供矩阵或 names -> matrix 函数。
            "forbidden_features": [],  # 原始输入名，例如 ["x2"]。
            "rnn_gpsr_seeding": None,  # 新策略中继承全局；False 关闭本组播种。
            "rnn_gpsr_seed_fraction": None,  # 新策略中逐字段继承；0 不占种子位置。
            "rnn_gpsr_diversity_fraction": None,  # 新策略中继承全局结构多样性份额。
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
            "semantic_backprop": None,  # 字典逐字段继承；None 继承全局。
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
            "afe": True,  # AFE 开启时恰有一组为 True。
            "operator_affinity": None,
            "feature_affinity": None,  # AFE 接收组默认平权，允许显式局部 prior。
            "forbidden_features": [],
        },
    ]


# 启用示例：model.set_params(population_profiles=population_profiles_example(),
#     auto_feature_engineering=True,
#     feature_engineering_config=build_feature_engineering_config())。
# population_profiles 每个条目代表一组种群，name 必须唯一，share 相对于全部 populations。
# 上述 22 个搜索标量逐项继承全局有效值；省略/None 继承，0/False 明确生效。
# 局部配置不修改全局或其他 Profile；原有矩阵覆盖及硬特征可见性规则继续生效。
# Profile 三个 RNN 字段需全局 strategy='profile_diverse'；总开关 False 时局部 True 不越权。
# 新策略按目的组需求共享候选/轻量演化总预算，不给每组额外复制一份预算。
# afe=True 自身不启用 AFE；AFE 关闭时不能标记接收组。
# 分组份额按最大余数法分配，每组必须至少分到一个种群。
# AFE 组可用合法原始列+生成列；其他组只用原始列；没有生成特征时仍保留 AFE 组份额。
# AFE 的局部 feature_affinity 以生成和筛选后的最终搜索列为基准；None 忽略全局原始列 affinity。
# 联合 AFE 模式中，普通组的局部/全局 feature_affinity 对应生成/筛选前的原始列。
# 非 AFE 模式则对应最终搜索列。函数 builder 接收对应列名 tuple，每条配置解析一次。
# 矩阵行是当前特征，列是替换目标；有限非负相对权重，全零合法行退回均匀采样。
# operator_affinity 必须覆盖配置元数，每行有正目标；空元数给 0x0 矩阵。
# affinity 是软替换偏好；不能当作算符/特征的硬禁用列表；新建随机叶子仍均匀采样。
# forbidden_features 按原始名称禁用，并禁用依赖这些原始列的所有生成特征。
# 普通 migration 的 Profile 内/之间选择权重默认 0.6/0.4，支持全局→局部逐字段继承。
# 单种群 Profile 可从外部通道接收；无 Profile 时其他种群属于内部通道。
# 来源尚未发布真实候选时不迁入；初始化用的临时随机种群不作为迁移来源。
# 两种 migration_policy 均检查接收方硬特征范围；含生成列的式子不能迁入普通组。
# HOF 仍然全局共享；share 分配后端种群，不分配前端 AFE 生成预算。
# 已经移除的 Profile 字段：id、role、operator_preference_strength、mutation_weights、
# crossover_weights、exploration_floor、allow_afe；它们不是可重新打开的注释选项。


def feature_affinity_builder_example(names):
    """生成列数未知时，用最终列名构建完整方阵；可自行修改目标列的相对权重。"""
    import numpy as np

    weights = np.ones((len(names), len(names)))
    # if "x2" in names:
    #     weights[:, names.index("x2")] = 5.0
    return weights


def operator_affinity_example():
    """本例对应 unary_operators=[]、binary_operators=["+", "*", "/"]。"""
    import numpy as np

    return {
        1: np.zeros((0, 0)),
        2: np.array([[1, 1, 1], [1, 1, 5], [1, 5, 1]], dtype=float),
    }


# endregion


# region AFE：顶层及两个生成引擎的全部配置字段
def build_feature_engineering_config():
    """返回 AFE 配置；默认 surrogate 开、FEAT 关；仅调用此函数不会运行 AFE。"""
    from mysr import FEATEngineConfig, FeatureEngineeringConfig, SurrogateEngineConfig

    return FeatureEngineeringConfig(
        # region surrogate_engine：全部 57 个字段
        surrogate_engine=SurrogateEngineConfig(
            # 开启该特征生成引擎。
            # 类型：bool
            enabled=True,
            # 对称性候选算符：sub、add、mul、div。
            # 类型：tuple[CandidateOperator, ...]
            candidate_operators=("sub", "add", "mul", "div"),
            # 组合算符集合；空元组使用引擎默认族；可选族见后文。
            # 类型：tuple[CompositionOperator, ...]
            composition_operators=(),
            # 候选一元变换，按此元组启用。
            # 类型：tuple[UnaryOperator, ...]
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
            # 两变量对称性候选。
            # 类型：bool
            enable_pairwise_symmetry=True,
            # 一元组合候选。
            # 类型：bool
            enable_unary_composition=True,
            # 有界递归特征组合。
            # 类型：bool
            enable_recursive_composition=True,
            # 可分离性候选。
            # 类型：bool
            enable_separability=True,
            # 带比例参数的对称性候选。
            # 类型：bool
            enable_parameterized_symmetry=True,
            # 常数幂组合候选，仍受全局指数策略约束。
            # 类型：bool
            enable_power_composition=True,
            # 结构基候选。
            # 类型：bool
            enable_structural_basis=True,
            # 反不变性候选。
            # 类型：bool
            enable_anti_invariance=True,
            # 梯度探针结构检查。
            # 类型：bool
            enable_gradient_probes=True,
            # 结构性一元基。
            # 类型：bool
            enable_structural_unary_basis=True,
            # 基本对称多项式基。
            # 类型：bool
            enable_elementary_symmetric_basis=True,
            # 无量纲组合基。
            # 类型：bool
            enable_dimensionless_basis=True,
            # 置换对称基。
            # 类型：bool
            enable_permutation_basis=True,
            # 梯度结构候选的最小得分。
            # 类型：float
            gradient_min_score=0.85,
            # 梯度探针的相对扰动步长。
            # 类型：float
            gradient_step_fraction=0.001,
            # 梯度探针变量对上限。
            # 类型：int
            max_gradient_pairs=128,
            # 结构候选数量上限。
            # 类型：int
            max_structural_candidates=256,
            # 结构候选最低得分。
            # 类型：float
            structural_min_score=0.1,
            # AFE 常数幂候选集合。
            # 类型：tuple[float, ...]
            power_exponents=(0.5, 1.5, 2.5, -0.5),
            # 允许代理模型提供结构证据的最低 R²。
            # 类型：float
            surrogate_min_r2=0.8,
            # 代理模型集成大小。
            # 类型：int
            surrogate_ensemble_size=3,
            # 结构证据需在多少比例的代理中稳定成立。
            # 类型：float
            surrogate_stability_min_fraction=2.0 / 3.0,
            # 构造/筛选特征所用数据份额。
            # 类型：float
            construction_fraction=0.15,
            # 留出验证数据份额。
            # 类型：float
            validation_fraction=0.15,
            # 不变性证据最低得分。
            # 类型：float
            invariance_min_score=0.9,
            # 可分离性证据最低得分。
            # 类型：float
            separability_min_score=0.92,
            # 组合候选最低得分。
            # 类型：float
            composition_min_score=0.35,
            # 组合候选最低改善量。
            # 类型：float
            composition_min_improvement=0.05,
            # 高置信度组合的得分门槛。
            # 类型：float
            high_confidence_composition_score=0.98,
            # 输入相关性最低份额。
            # 类型：float
            relevance_min_fraction=0.05,
            # 不变性判断的相对容忍度。
            # 类型：float
            invariance_relative_tolerance=0.01,
            # 每项结构测试的扰动次数。
            # 类型：int
            n_perturbations=4,
            # 结构测试的扰动尺度集合。
            # 类型：tuple[float, ...]
            perturbation_scales=(0.18, 0.35, 0.55),
            # 普通变量对候选上限。
            # 类型：int
            max_candidate_pairs=256,
            # 参数化结构候选上限。
            # 类型：int
            max_parameterized_candidates=24,
            # 进行比例参数搜索的最低证据得分。
            # 类型：float
            parameter_search_min_score=0.4,
            # 比例参数搜索下界。
            # 类型：float
            parameter_min=0.125,
            # 比例参数搜索上界。
            # 类型：float
            parameter_max=8.0,
            # 比例参数初始网格大小。
            # 类型：int
            parameter_grid_size=9,
            # 判定参数接近恒等值的容忍度。
            # 类型：float
            parameter_identity_tolerance=0.05,
            # 比例参数靠近边界的容忍度。
            # 类型：float
            parameter_boundary_tolerance=0.04,
            # 接受参数化候选的最低改善量。
            # 类型：float
            parameter_min_improvement=0.04,
            # 组合候选数量上限。
            # 类型：int
            max_composition_candidates=512,
            # 可分离性分区数量上限。
            # 类型：int
            max_separability_partitions=32,
            # 候选变量子集的最大大小。
            # 类型：int
            max_subset_size=3,
            # 特征组合最大深度。
            # 类型：int
            max_composition_depth=3,
            # 递归组合的 beam 宽度。
            # 类型：int
            composition_beam_width=32,
            # 该引擎生成特征上限；顶层配置还会施加联合上限。
            # 类型：int
            max_generated_features=24,
            # 该引擎共享的候选总预算。
            # 类型：int
            max_total_candidates=1024,
            # 特征复杂度惩罚。
            # 类型：float
            complexity_penalty=0.015,
            # 指数函数候选的输入幅度限制。
            # 类型：float
            exp_input_limit=20.0,
            # MLP 代理模型的隐藏层大小。
            # 类型：tuple[int, ...]
            hidden_layer_sizes=(32, 32),
            # MLP 代理模型训练迭代上限。
            # 类型：int
            max_iter=1000,
        ),
        # endregion
        # region feat_engine：全部 20 个字段
        feat_engine=FEATEngineConfig(
            # 开启该特征生成引擎。
            # 类型：bool
            enabled=False,
            # FEAT 特征表达式种群大小，与正式 MySR populations 独立。
            # 类型：int
            population_size=24,
            # FEAT 演化代数。
            # 类型：int
            generations=8,
            # FEAT 候选评估上限，与后端 max_evals 独立。
            # 类型：int
            max_evaluations=240,
            # FEAT 特征表达式最大深度。
            # 类型：int
            max_depth=3,
            # 每个 FEAT 特征组合包的最大特征数。
            # 类型：int
            max_bundle_size=4,
            # 该引擎生成特征上限；顶层配置还会施加联合上限。
            # 类型：int
            max_generated_features=6,
            # FEAT 初始候选节点上限。
            # 类型：int
            max_seed_nodes=96,
            # FEAT 特征生成用的二元算符，不是正式搜索 binary_operators。
            # 类型：tuple[CandidateOperator, ...]
            binary_operators=("add", "sub", "mul", "div", "normalized_sub"),
            # FEAT 特征生成用的一元算符，不是正式搜索 unary_operators。
            # 类型：tuple[UnaryOperator, ...]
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
            # 构造/筛选特征所用数据份额。
            # 类型：float
            construction_fraction=0.2,
            # 留出验证数据份额。
            # 类型：float
            validation_fraction=0.2,
            # FEAT 包评价的 Ridge 正则强度。
            # 类型：float
            ridge_alpha=0.001,
            # FEAT 内部交叉率。
            # 类型：float
            crossover_rate=0.45,
            # FEAT 内部变异率。
            # 类型：float
            mutation_rate=0.85,
            # 接受 FEAT 包的最低验证改善量。
            # 类型：float
            min_validation_improvement=0.03,
            # 特征数值绝对值上限。
            # 类型：float
            max_abs_value=1000000000000.0,
            # 特征最小标准差，筛除常量近似。
            # 类型：float
            min_feature_std=1e-10,
            # 判定重复特征的相关系数阈值。
            # 类型：float
            duplicate_correlation=0.9995,
            # 参数曲线投影预算；0关闭。None保留既有exp/reciprocal族。
            parameterized_curve_budget=0,
            parameterized_curve_interactions=False,
            # 显式("log_abs",)启用平移对数；仍须允许对应FEAT一元算符。
            parameterized_curve_families=None,
            # 近似同分候选的复杂度决胜项。
            # 类型：float
            complexity_tiebreak=0.0001,
        ),
        # endregion
        max_generated_features=12,  # 两个引擎合并后的正整数生成特征上限。
    )


# feature_engineering_config 也接受同结构嵌套字典：
#     {"surrogate_engine": {"enabled": True}, "feat_engine": {"enabled": False},
#      "max_generated_features": 12}
# 可仅开 surrogate、仅开 FEAT，或两者同时开；开启 AFE 时不能两者都关。
# 两个引擎的局部 max_generated_features 和顶层联合上限是不同层次的预算。
# Surrogate composition_operators：sub/add/mul/div/normalized_sub/hypot/log_ratio/
# exp_ratio/sin_ratio/cos_ratio；一元候选：square/cube/sqrt_abs/reciprocal/abs/
# log_abs/exp/sin/cos。它们是特征生成的算符，独立于正式搜索算符列表。
# 生成特征在后端作为输入叶子使用，其展开复杂度计入成本，预测自动重放生成公式。
# AFE 内部的 power_exponents 仍受 MySRRegressor 的全局 exponent_* 策略筛选。
# 旧 feature_engineering_config.mode 已移除，没有 suggest/augment 模式；formula_type 在构造器顶层设置。
# endregion


# region 表达式结构：普通表达式、模板及自定义值类型
def expression_spec_example():
    """普通表达式没有额外构造字段。"""
    from mysr import ExpressionSpec

    return ExpressionSpec()


def template_expression_spec_example():
    """用返回值替换 expression_spec；本例需要 x1、x2 两列。"""
    from mysr import TemplateExpressionSpec

    return TemplateExpressionSpec(
        combine="f(x1, x2) + p[1]",  # Julia 模板组合规则，也支持 D(f, 1)(x) 等。
        expressions=["f"],  # 可演化的子表达式名字。
        variable_names=["x1", "x2"],  # 模板参数绑定的输入列名。
        parameters={"p": 1},  # 默认 None；本例演示一个可优化参数。
    )


# 模板固定组合规则约束子表达式可见输入；参数叶子不是输入特征。
# AFE 生成列仍按 Profile 输入可见范围检查，包括模板固定组合中的引用。
# 直接列绑定可投影 feature_affinity；组合表达式绑定没有自动 affinity 聚合规则，
# 这种组合绑定不能同时提供非空 feature_affinity。模板导出能力与普通 ExpressionSpec 不同。


# endregion


# 变异使用 weight_*、perturbation_factor、probability_negate_constant 配置。
# 退火使用 annealing/alpha；频率复杂度压力使用 use_frequency/use_frequency_in_tournament。
# default_mutations/mutations/default_plugins/plugins 已移除，包括显式传 None。
# 后端自动默认机制继续运行；本前端不再接收变异/插件配置对象。


# region 日志配置与抽象扩展入口
def logger_spec_example():
    """TensorBoardLoggerSpec 的全部字段；填入 logger_spec 后才建立日志。"""
    from mysr import TensorBoardLoggerSpec

    return TensorBoardLoggerSpec(
        log_dir="logs/run",
        log_interval=1,
        overwrite=False,
    )


# log_dir：日志目录；log_interval：记录间隔；overwrite：是否覆盖。
# 以上默认来自对象构造字段；当前 log_interval 是 1，不能用旧 docstring 中的 10 替代。
# AbstractLoggerSpec：实现 create_logger()、write_hparams(logger, hparams)、close(logger)。
# AbstractExpressionSpec：实现 julia_expression_spec()、create_exports(model, equations,
# search_output, i=None)，并声明 supports_sympy/supports_torch/
# supports_jax/supports_latex，以及 evaluates_in_julia 属性。
# 以上是 Python 用户扩展入口，非额外 MySRRegressor kwargs。
# endregion

# region 保存、预测、导出与所有公共方法调用示例
# 以下是独立调用示例，需根据训练状态/依赖/表达式类型选择使用，并非一起运行的流水线。
# model.get_params(deep=True)                         # 读取构造选项。
# model.set_params(niterations=200, maxsize=35)       # 修改选项；**params 只能是已知构造选项。
# model.predict(X=X_new, index=None)                 # 输入原始列，AFE 自动重放；index 可强制指定式子。
# NumPy/list 仍按原训练列顺序和宽度传入，包括 feature selection 已删除的列。
# DataFrame 按名称对应；predict 不会重命名调用者自己的列（含默认 RangeIndex 列）。
# model.score(X=X_test, y=y_test, sample_weight=None) # R²，非内部搜索 loss。
# model.get_best(index=None)                         # 最终选择的 equations_ 行；多输出可用索引列表。
# model.sympy(index=None)                            # SymPy 公式；要求表达式支持该导出。
# model.latex(index=None, precision=3)               # LaTeX 公式。
# model.jax(index=None)                             # {'callable': fn, 'parameters': array}，需要 JAX。
# model.pytorch(index=None)                          # torch 模型，需要 torch。
# model.latex_table(indices=None, precision=3, columns=None) # 默认 equation/complexity/loss/score。
# model.refresh(run_directory=None)                 # 重新读取 HOF/生成导出；不继续运行搜索。
# model.get_hof(search_output=None)  # 汇总 HOF。
# model.get_equation_file(i=None)                    # CSV 文件路径；多输出 i 对应输出编号。
# model.get_pkl_filename()                           # checkpoint.pkl 路径；会创建父目录。
#
# # 从已有运行目录加载：
# from mysr import MySRRegressor
# restored = MySRRegressor.from_file(
#     equation_file=None,  # 旧占位参数；非 None 已经不支持。
#     run_directory="outputs/your_run_id",  # 必填。
#     binary_operators=None,
#     unary_operators=None,
#     n_features_in=None,
#     feature_names_in=None,
#     selection_mask=None,
#     nout=1,
#     # **mysr_kwargs：其他合法构造选项，加载 pickle 后用 set_params 应用。
# )
# # 有完整 checkpoint.pkl 时通常不需要重复算符/特征元数据；仅 CSV 重建则需相应元数据。
# # 继续已有搜索：对于支持 warm_start 的配置，set_params(warm_start=True) 后再次 fit。
# # 旧 Profile 配置可以预测/导出，但删除的 id/role schema 不能继续搜索。
# endregion

# region scikit-learn 继承的 metadata routing 前端入口
# 以下已在本次 env_1_mysr 的实际 MySRRegressor 类中核对；可用性取决于 sklearn 版本。
# 用于 Pipeline/元估计器转交参数，通常不影响直接 model.fit 的参数传递。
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
# # 各值：True 请求，False 不请求，None 不允许此 metadata，字符串表示别名；UNCHANGED 保持。
# endregion

# region 已弃用但仍接收的构造别名；只做兼容目录，不加入当前 build_model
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
# 这些别名经 **kwargs 接收，映射到新名称并发出 FutureWarning；请优先修改新名称。
# multithreading=True/False：旧并行入口，使用 parallelism='multithreading'/'serial' 替代。
# 构造器中的 weights/variable_names：仍接收但警告并忽略，必须传给 fit。
# julia_project/julia_kwargs：仍接收但警告并忽略，不能用它们向后端注入任意配置。
# **kwargs 不是任意后端关键字转发入口，未知名称报 TypeError。
# 旧属性 equations -> equations_、raw_julia_state_ -> julia_state_ 仍有警告兼容。
# equation_file_ 属性已经直接报 NotImplementedError；用 output_directory_/run_id_ 及 get_equation_file。
# 已移除的 survival_strategy='competitive_age_fitness'、旧 Profile 字段及 AFE mode 不属于可用选项。
# fit 当前无 X_units、y_units、category 参数；不要从旧 PySR 示例把它们复制为当前 MySR 选项。
# endregion

# elementwise_loss/loss_function_expression/loss/full_objective 已删除，传 None 也报错。
# denoise 与专用重采样输入 Xresampled 已删除；请先处理好 X/y 再调用 fit。
# X_units/y_units/dimensional_constraint_penalty/dimensionless_constants_only 已删除。
# 旧参数传 None/False 也不支持；旧模型带非 None 的旧量纲设置时只允许预测/导出或 fresh fit。

# region 参数组合与当前边界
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
# loss_preset 非 default 时不能与 loss_function 自定义损失混用。
# gaussian_nll 要求 uncertainty_mode='symmetry'；asymmetric_* 要求 'asymmetry'。
# asymmetry+default 使用默认非对称似然；似然损失可负时需 loss_scale='linear'。
# weights 与 sigma/sigma_minus/sigma_plus 互斥；sigma 与左右 sigma 也不可混用。
# exponent_* 限制要求开启 exponent_mode 并启用二元 ^/pow；integer 的分母只能为 1。
# exponent_range 必须在 [-1e6,1e6]，候选数有上限；负底数+非整数指数仍不属于实数定义域。
# deterministic 需要 serial 和固定 random_state；多线程并不保证逐运行轨迹完全相同。
# Julia 多线程数由进程启动前的 JULIA_NUM_THREADS/PYTHON_JULIACALL_THREADS 控制；procs 是进程数。
# parallelism 不代表自动获得整台服务器资源，应先核对 affinity、CPU quota、负载、内存。
# 完整任务应按实际可用资源充分使用多核；本 API 汇总不会自行启动完整任务。
# parent_selection='epsilon_lexicase' 在无法拆解逐样本损失时安全回退 tournament，见 diagnostic。
# survival_strategy 是种群层生存选择；child_refinement 的亲子竞争在其前面发生。
# rnn_gpsr_cycles 是 rnn_gpsr_ncycles_per_iteration 的旧别名；原始签名两者为 None，
# 构造器保留原始参数；执行时有效预算默认 4；显式同时提供则必须一致。
# rnn_gpsr_maxsize=None 解析为 min(maxsize, 7)。
# profile_diverse 先放用户 guesses，再注入精确去重且符合目的 Profile 的真实成员。
# RNN 学结构；常数由已评估成员档案保留。旧检查点缺 strategy 时按 legacy 解释。
# get_equation_file(i=...) 的多输出文件编号从 1 开始；它不是 equations_ 的行号。
# endregion

# region 公共方法精确签名：补全少用参数；以下字符串仅供查阅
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

# region 结果属性：只读检查入口，不是构造参数
RESULT_ATTRIBUTES = {
    "equations_": "方程结果 DataFrame；多输出为 DataFrame 列表，可含 equation/loss/complexity/score/lambda_format 等。",
    "n_features_in_": "输入特征数量；预处理与 AFE 路径可能涉及原始/增强列，优先结合 raw/search 名称检查。",
    "feature_names_in_": "估计器记录的特征名。",
    "display_feature_names_in_": "打印用特征名。",
    "selection_mask_": "特征筛选 mask。",
    "feature_selection_report_": "筛选预算、选中列/名称、分组重要性和续跑复用状态；None 关闭时报告 disabled。",
    "feature_sampling_report_": "抽样请求/实际模式、训练行数、概率、设置耗时和回退原因；不使用验证/测试目标。",
    "nout_": "目标输出数。",
    "complexity_of_variables_": "解析后的变量/生成特征复杂度。",
    "feature_affinity_": "本次拟合使用的全局变量替换矩阵。",
    "X_dimensions_": "解析后的输入量纲。",
    "y_dimensions_": "解析后的目标量纲。",
    "expression_spec_": "有效表达式 spec；未显式设置时返回 ExpressionSpec()。",
    "parent_selection_diagnostic_": "最近 fit 的选择配置/回退/逐案数量等诊断；不是运行时事件计数。",
    "search_stats_": "return_statistics=True 时的本次后端搜索统计；已接收 bookkeeping 不等于全部实际工作。",
    "search_stats_status_": "available/disabled/backend_unavailable/legacy_checkpoint/csv_recovery。",
    "run_id_": "实际运行标识。",
    "output_directory_": "实际输出根目录。",
    "julia_options_stream_": "序列化 Julia 选项字节数组。",
    "julia_state_stream_": "序列化 Julia 搜索状态字节数组。",
    "julia_options_": "解序列化 Julia 选项，读取可能重建 Julia 类型。",
    "julia_state_": "解序列化 Julia 状态，读取可能重建 Julia 类型。",
    "logger_": "运行日志对象。",
    "equation_file_contents_": "缓存的 CSV 方程内容。",
    "show_pickle_warnings_": "保存检查点时的警告控制状态。",
    "raw_n_features_in_": "AFE 原始输入列数。",
    "raw_feature_names_in_": "AFE 原始输入名称。",
    "augmented_feature_names_": "AFE 增强后的名称，位于最终 feature selection 之前。",
    "search_feature_names_": "实际传入后端的最终搜索列名。",
    "feature_engineering_config_": "规范化后的 AFE 配置。",
    "feature_engineer_": "拟合好的 AFE ensemble，可重放生成特征。",
    "feature_engineering_report_": "AFE 接受/拒绝与使用报告；含 profile_feature_scope/feature_usage 等。",
    "feature_engineering_engine_reports_": "各生成引擎的报告。",
    "engineered_feature_names_": "接受的生成特征名；不保证最终公式实际采用，也不保证均被 feature selection 保留。",
    "engineered_feature_expressions_": "生成特征名 -> 原始输入公式。",
    "engineered_feature_complexities_": "生成特征展开后的复杂度。",
    "engineered_feature_dimensions_": "生成特征量纲记录。",
    "engineered_feature_metadata_": "生成特征来源与 structural_gate/utility_gate 等信息。",
    "engineered_feature_bundles_": "接受的特征组合包。",
    "rnn_gpsr_diagnostics_": "RNN-GPSR 训练、轻量搜索、反馈和质量门诊断。",
    "rnn_gpsr_initialization_report_": "各 Profile/population 的种子需求、实际注入、唯一性和不足原因。",
    "equations": "弃用属性，返回 equations_ 并警告。",
    "raw_julia_state_": "弃用属性，返回 julia_state_ 并警告。",
    "equation_file_": "已移除读取行为的旧属性；访问报 NotImplementedError。",
}
# 使用示例：model.engineered_feature_expressions_；
# model.feature_engineering_report_["profile_feature_scope"]；model.parent_selection_diagnostic_。
# AFE/RNN 属性仅在对应路径运行后存在或有有效内容；不要在未 fit 的对象上直接读取。
# TEMP 输出的实现通过 output_directory_ 管理，旧文档中的 tempdir_ 不应当作当前稳定结果属性。
# endregion

# region 来源与覆盖基线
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
        "MySRRegressor 前端 API 参考；请编辑配置后显式调用 build_model()/fit_model()。"
    )
    print(
        f"构造参数：{CONSTRUCTOR_PARAMETER_COUNT}；公共方法：{len(PUBLIC_METHOD_SIGNATURES)}。"
    )


# region Semantic backprop：建库、拟合及 Profile 继承
def semantic_backprop_config_example():
    """全局或 Profile 中的 semantic_backprop；拟合时使用实际搜索列名。"""
    return {
        "mutation_strategy": "constant",  # 或 library；默认保留稳健常数替换。
        "library": None,  # 如 ["x0", "x0*x0"]；使用最终搜索列名。
        "library_mode": "extend",  # replace 仅使用用户项/建库函数输出。
        "library_builder": None,  # Julia: ctx -> ["x0", ...]。
        "fitter": None,  # Julia: (target, library, ctx) -> expression 或 nothing。
        "max_library_size": 500,
        "top_k": 10,
        "lambda_": 0.01,
        "max_iter": 10,
    }


# 两个新权重默认 0；weight_backsolve 独立保留且共用配置的库/拟合设置。
# Profile 字典省略/None 逐字段继承；library=[] 清空用户项；callback="builtin" 恢复内置策略。
# runtime 库由当前种群/候选 donor/当前数据和合法特征生成，各种群不共享可变库。
# fitter 返回 nothing 放弃候选；最终仍检查特征、尺寸、量纲和表达式限制。
# 语义逆求解当前只支持普通非共享表达式；模板/共享图不启用不支持的语义操作。
# endregion
