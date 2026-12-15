# [CensoredDistributions extension](@id extension-censored-distributions)

`ComposedDistributionsCensoredDistributionsExt` is loaded automatically when CensoredDistributions is available alongside ComposedDistributions.

## Scope

It makes CensoredDistributions' censoring wrappers, `PrimaryCensored` and `IntervalCensored`, leaves of a composed tree.
Censoring an `Uncertain` or `Shared` leaf keeps the estimated or tied parameters visible to the codec.
Load CensoredDistributions to use it.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsCensoredDistributionsExt)]
```
