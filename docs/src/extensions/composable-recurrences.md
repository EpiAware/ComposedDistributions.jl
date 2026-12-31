# [ComposableRecurrences extension](@id extension-composable-recurrences)

`ComposedDistributionsComposableRecurrencesExt` is loaded automatically when ComposableRecurrences is available alongside ComposedDistributions.

## Scope

It lets a composed tree act as a ComposableRecurrences delay, and builds the per-event `Convolution` operators behind `lower(tree, Expectation)`.
Load ComposableRecurrences to use it; the [LoweredDistributions extension](@ref extension-lowered-distributions) exposes the operators.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsComposableRecurrencesExt)]
```
