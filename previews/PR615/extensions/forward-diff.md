# ForwardDiff extension

`ComposedDistributionsForwardDiffExt` is loaded automatically when ForwardDiff is available alongside ComposedDistributions.

## Scope

It makes gradients of grouped records of dates faster. The records are gone through once for all the fitted numbers, and not once for each. The gradients are the same without it.

## Public API

ComposedDistributionsForwardDiffExt.ComposedDistributionsForwardDiffExt

```julia
ComposedDistributionsForwardDiffExt
```

Gives ForwardDiff the backward pass of a score of grouped records of dates, so that its cost does not grow with the length of the plan for each number fitted.
