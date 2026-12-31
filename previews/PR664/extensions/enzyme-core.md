# EnzymeCore extension

`ComposedDistributionsEnzymeCoreExt` is loaded automatically when EnzymeCore is available alongside ComposedDistributions.

## Scope

It marks the quadrature-window helpers of a `Compete` race inactive for Enzyme, so Enzyme can differentiate a race. Loading Enzyme loads it.

## Public API

ComposedDistributionsEnzymeCoreExt.ComposedDistributionsEnzymeCoreExt

```julia
ComposedDistributionsEnzymeCoreExt
```

Marks for Enzyme the functions whose results carry no derivative: the window and panel breaks a `Compete` race is integrated on, whether a time is too short for its step, which outcome a record saw, and records that are read as data. Enzyme then runs them as plain code. A record can only be read as data when none of its times is fitted, so that is checked first and is an error otherwise.
