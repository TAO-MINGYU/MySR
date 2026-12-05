# Prediction checkpoints

In the enhanced paired backend, searches retain an independent copy of each
initialized population before its first genetic dispatch. An early stop can
therefore return the configured population sizes even when some dispatches
were not received. Received results replace their own initial snapshots;
unreceived work is still unreceived in search statistics. The retained initial
members have native full-data scores, but do not represent the latest pending
worker state or newly published migration donors.

Compatible continuation reuses these populations and recomputes their losses.
It still performs evaluation work and is not a free resume. Old checkpoints
containing undersized populations retain the existing regeneration behavior;
loading them does not silently repair their serialized state. Existing AFE
continuation restrictions also remain in effect.

The native search checkpoint remains a pair of populations and HOF state. It
does not contain RNG stream counters or a worker schedule. Each search
invocation, including compatible warm continuation, starts its local per-output
and per-population event indices at zero. A continued search therefore retains
discovered expressions without promising the same trajectory as one uninterrupted
run. Within an invocation, completed population events advance evolution,
optimization, migration and surrogate report indices independently of tracing.

MySR preserves the arithmetic order of ordinary NumPy expressions when saving
and restoring a model. This includes unevaluated sums, products and powers:
rewriting `(x + a) * b` into `x * b + a * b` can change floating-point results.
The saved SymPy export and the NumPy callable retain the same expression tree.
Runtime lambdas are rebuilt lazily after restoration.
Deep copies also retain ordinary SymPy objects in the exported equation table.

Checkpoint serialization uses local reductions for native SymPy nodes. It does
not change SymPy's global evaluation settings. Existing atom precision, symbol
assumptions and custom reducers remain available. Existing checkpoint formats
remain loadable under their original semantics; a tree already simplified by an
older serializer requires the retained equation exports to recover its original
operation order.

NumPy expressions using restricted powers also support `Min` and `Max`; their
generated functions receive the required standard-library namespace. The
restricted-power domain checks remain the same.

Prediction, metadata and search-state restoration can be checked without
repeating a search. Keep the matching source/runtime, saved equations and
validation predictions when auditing a checkpoint. These contracts do not
establish a search-quality or speed advantage over another method.
