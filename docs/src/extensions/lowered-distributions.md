# [LoweredDistributions extension](@id extension-lowered-distributions)

`ComposedDistributionsLoweredDistributionsExt` is loaded automatically when ComposableRecurrences and LoweredDistributions are both available alongside ComposedDistributions.

## Scope

It adds the LoweredDistributions `Expectation` target for composed trees.
`lower(tree, Expectation; lags)` returns one ComposableRecurrences `Convolution` per output event, keyed by event name.
`Expectation` is public but not exported from LoweredDistributions, so import it by name.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsLoweredDistributionsExt)]
```
