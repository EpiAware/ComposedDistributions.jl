# [LoweredDistributions extension](@id extension-lowered-distributions)

`ComposedDistributionsLoweredDistributionsExt` is loaded automatically when ComposableRecurrences and LoweredDistributions are both available alongside ComposedDistributions.

## Scope

It adds the LoweredDistributions `Expectation` target for composed trees.
`lower(tree, Expectation)` returns one ComposableRecurrences `Convolution` per output event, keyed by event name.
With `max_delay`, every kernel has the lags from 0 to `max_delay`, whatever the parameters, and an event that puts more than `cutoff` of its mass past them is an error; `cutoff = nothing` leaves that mass out on purpose.
Without it, each delay's kernel has its own length: its `1 - cutoff` quantile by default, or its upper bound when it is truncated.
`Expectation` is public but not exported from LoweredDistributions, so import it by name.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsLoweredDistributionsExt)]
```
