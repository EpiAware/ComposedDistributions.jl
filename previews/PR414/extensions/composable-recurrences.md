# ComposableRecurrences extension

`ComposedDistributionsComposableRecurrencesExt` is loaded automatically when ComposableRecurrences is available alongside ComposedDistributions.

## Scope

It lets a composed tree act as a ComposableRecurrences delay, and builds the per-event `Convolution` operators behind `lower(tree, Expectation)`. Load ComposableRecurrences to use it; the [LoweredDistributions extension](/extensions/lowered-distributions#extension-lowered-distributions) exposes the operators.

## Public API

ComposedDistributionsComposableRecurrencesExt.ComposedDistributionsComposableRecurrencesExt

```julia
ComposedDistributionsComposableRecurrencesExt
```

Makes composed trees work inside ComposableRecurrences (CR) operators.
- `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay with a single output (its terminal event).

- the per-event `Convolution` operators behind `LoweredDistributions.lower(tree, Expectation; max_delay, cutoff, width)`, which the LoweredDistributions extension exposes; each delay's kernel gets its own length, or every kernel the lags to `max_delay`.

Both censor each delay of the tree on the lag grid with CR's `delay_masses` and convolve the delays on the way to an event. `lower` walks down the tree, so a delay that many events share is censored once. A `Resolve` outcome scales the kernels past it by the outcome probability. No convolution code lives here.

CR dispatches to each leaf's own `delay_masses`: a wrapper leaf from another package (e.g. ModifiedDistributions' `thin`) takes part by giving its own type a method.
