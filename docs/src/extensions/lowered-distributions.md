# [LoweredDistributions extension](@id extension-lowered-distributions)

`ComposedDistributionsLoweredDistributionsExt` is loaded automatically when ComposableRecurrences and LoweredDistributions are both available alongside ComposedDistributions.

## Scope

It adds the LoweredDistributions `Expectation` target for composed trees.
`lower(tree, Expectation)` returns one ComposableRecurrences `Convolution` per output event, keyed by event name.
Each delay's kernel has its own length: its `1 - cutoff` quantile by default, its upper bound when it is truncated, and at most `max_delay` when that is set.
`Expectation` is public but not exported from LoweredDistributions, so import it by name.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsLoweredDistributionsExt)]
```
