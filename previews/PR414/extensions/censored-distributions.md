# CensoredDistributions extension

`ComposedDistributionsCensoredDistributionsExt` is loaded automatically when CensoredDistributions is available alongside ComposedDistributions.

## Scope

It makes CensoredDistributions' censoring wrappers, `PrimaryCensored` and `IntervalCensored`, leaves of a composed tree. Censoring an `Uncertain` or `Shared` leaf keeps the estimated or tied parameters visible to the codec. Load CensoredDistributions to use it.

## Public API

ComposedDistributionsCensoredDistributionsExt.ComposedDistributionsCensoredDistributionsExt

```julia
ComposedDistributionsCensoredDistributionsExt
```

Makes CensoredDistributions' censoring wrappers (`PrimaryCensored`, `IntervalCensored`) leaves of a composed tree, through ComposedDistributions' leaf protocol (`inner_dist`, `rewrap_leaf`, `node_attributes`, `from_table`, `has_varying`, `instantiate`, `set_extra_leaf_params`, `leaf_mean`, `leaf_var`, `leaf_detail_lines`).

Censoring an `Uncertain` or `Shared` leaf pushes that wrapper outside the censoring, so the codec sees the estimated or tied parameters directly. The primary event and solver method of a `PrimaryCensored`, and the boundaries of an `IntervalCensored`, are static leaf metadata (table attributes).

It reads CensoredDistributions' public accessors only.
