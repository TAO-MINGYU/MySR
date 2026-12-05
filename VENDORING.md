# Upstream source baseline

## Python frontend

| Field | Value |
| --- | --- |
| Directory | `mysr/` |
| Upstream project | PySR |
| Upstream version | 2.0.0-beta.3 development snapshot |
| Upstream commit | `85c2cc657d01362aaef667def6d590fae797da67` |
| Upstream repository | https://github.com/MilesCranmer/PySR |
| License | Apache License 2.0 |

## Julia backend

The backend source lives in the separate `TAO-MINGYU/MySRCore.jl` repository.
It is based on SymbolicRegression.jl 2.0.0-beta.8 at commit
`35d45fd625dc8df0067df60c72b615d83518ed44`.

https://github.com/astroautomata/SymbolicRegression.jl

The release configuration resolves MySRCore using the GitHub URL and pinned Git
commit in `mysr/juliapkg.json`. It follows the JuliaPkg pattern used by the
pinned PySR baseline to resolve SymbolicRegression.jl. This works without
registering MySRCore in the Julia General registry first.

When developing both repositories together, `mysr/test/generate_dev_juliapkg.py`
can temporarily switch the same MySRCore package entry to a local `path + dev: true`.
Restore the pinned `url + rev` configuration before building distribution artifacts.
The local path is specific to the development configuration.

When incorporating updates from PySR or SymbolicRegression.jl, start from the
pinned commits above and compare, merge, and test each change. Preserve the
changes made in MySR and MySRCore by merging updates at the file or change level.

`NOTICE` records the upstream attributions and the named PySR contributors.
Modified upstream files carry modification notices. In `mysr/juliapkg.json`, the
`_notice` field records the modification notice.

## Algorithmic inspiration: AI Feynman

The surrogate branch of MySR's automatic feature engineering draws on AI
Feynman's use of surrogate interpolation, symmetry, separability,
compositionality, and recursive dimensionality reduction.

- Udrescu and Tegmark, *AI Feynman: A physics-inspired method for symbolic
  regression*, Science Advances 6 (2020).
- Udrescu et al., *AI Feynman 2.0: Pareto-optimal symbolic regression exploiting
  graph modularity*, NeurIPS 2020.
- Official repository https://github.com/SJ001/AI-Feynman (MIT License).

`mysr/feature_engineering.py` is an independent implementation designed for MySR's
interfaces. MySR does not copy, package, or execute the official AI Feynman source
files and ships and runs independently of AI Feynman. If official source code is
copied in the future, retain its MIT copyright and license text separately.

## Algorithmic inspiration: FEAT

MySR's lightweight FEAT-like branch draws on the FEAT (Feature Engineering
Automation Tool) paper and public documentation. It uses ideas from the
evolution of sets of expressions, downstream linear models, epsilon-lexicase
parent selection, and multiobjective survival based on error and complexity.

- Official repository https://github.com/cavalab/feat (GNU GPLv3).
- Reference commit reviewed here `2967e6e5f7eee75ecf34062708e7b0b87c0b9145`.

`mysr/feat_engine.py` is a lightweight implementation written independently for
MySR's public interface under Apache-2.0. MySR does not copy, import, compile,
package, or vendor official FEAT GPLv3 source code. It also runs independently
of the official implementation's C++, Shogun, and Eigen stack. Review any future
direct integration with the official implementation as a separate licensing and
distribution decision.
