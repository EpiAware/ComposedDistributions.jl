# [ForwardDiff extension](@id extension-forward-diff)

`ComposedDistributionsForwardDiffExt` is loaded automatically when ForwardDiff is available alongside ComposedDistributions.

## Scope

It makes gradients of grouped records of dates faster.
The records are gone through once for all the fitted numbers, and not once for each.
The gradients are the same without it.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsForwardDiffExt)]
```
