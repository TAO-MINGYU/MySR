# 开发结构与扩展边界

本文描述当前未发布候选源码。Python 前端和 Julia Core 是两个独立包；公共
`MySRRegressor` 路径、checkpoint schema3 和搜索统计 schema1 保持不变。

| 位置 | 职责与边界 |
| --- | --- |
| `mysr/sr.py` | estimator 参数、fit/predict 编排、Julia 调用及结果呈现。 |
| `mysr/_checkpoint.py` | 状态编码与旧字段迁移；成功解码后才更新 estimator。表达式 reducer 仍在 `_sympy_pickle.py`。 |
| `mysr/afe_profile.py`、`_profile_options.py` | 前者校验/规范化 profiles，后者编译 Julia groups 和本地搜索控制。规范化结果只在本次 `_run` 内共享。 |
| `MySRCore.jl/src/OptionsStruct.jl` 及各 options view | 基础配置、局部覆盖与 warm-start 合同。特定 view 保留自己的兼容性检查。 |
| `MySRCore.jl/src/SymbolicRegression.jl` | 搜索阶段编排、worker 状态、结果接收和生命周期。`SearchStatistics.jl` 在同一模块内定义 observer。 |

## 数据与生命周期

前端先验证和变换训练数据，再构造 native options、序列化状态并调用 Core。
profile 装配顺序是 scope → semantic → search controls → migration → operator
generation → feature sampling。新一轮 fit 重新读取当前参数，不复用上轮的编译列表。
后端可省略等于全局值的局部覆盖，因此传入配置与有效覆盖集应分别检查。

资源分三个移交点管理：

- `configure_workers`：从 `addprocs` 成功返回 IDs 到 import/setup 成功期间，负责
  自建进程；调用者传入的进程仍归调用者所有。
- `_create_workers`：负责输入 reader 和已配置的自建进程，直到 `SearchState`
  构造成功。该函数保留在主入口文件，维持远端本地加载的 `file=@__FILE__` 语义。
- `_equation_search`：接管 state；正常结束执行等待和 `on_search_end!`，异常路径
  只清理资源。已有原始错误时，清理失败作为次要诊断，不覆盖原始错误。

统计 observer 记录现有提交/接收事件和阶段耗时。资源清理不额外接收结果、更新
HOF 或增加接收计数。Options、RuntimeOptions 和 SearchState 的类型布局不变。

## 扩展时修改哪里

- 新增 profile 字段时，先确定前端规范化、继承规则和 backend 有效值，再接入
  明确的编译步骤。默认关闭的功能继续省略可选 kwargs，保持旧 backend 路径。
- 新增 options view 时，检查本地控制与底层配置的兼容性；通过原有 dispatch
  保留内层策略，不直接剥掉所有 wrapper。添加一个能体现该策略的反例即可。
- 新增 checkpoint 迁移时，保留输入状态、迁移/拒绝优先级及已有表达式编码路径。
  改磁盘原子写入或 Julia loss 对齐时，应单独审查各自的实现边界。
- 新增生命周期回调时，明确它属于正常完成还是异常清理，并明确资源所有者。
  参考 `test/search_lifecycle.jl` 的实际 owned/external worker 异常路径。

验证优先复用 checkpoint、profile bridge、warm-start、统计和并发测试；用最少的
新契约用例覆盖实际风险。运行路径必须指向同一 session 的前后端源码。
