# EnzymeCore extension

`ComposedDistributionsEnzymeCoreExt` is loaded automatically when EnzymeCore is available alongside ComposedDistributions.

## Scope

It marks the quadrature-window helpers of a `Compete` race inactive for Enzyme, so Enzyme can differentiate a race. Loading Enzyme loads it.

## Public API

ComposedDistributionsEnzymeCoreExt.ComposedDistributionsEnzymeCoreExt

```julia
ComposedDistributionsEnzymeCoreExt
```

Marks the quadrature-window helpers of a `Compete` race inactive for Enzyme. The window and its panel breaks are points on the time axis chosen from the causes' quantiles and supports; they carry no derivative, like a quadrature node count. Enzyme then runs them as plain code and never traces into the quantile inversions behind them, which it cannot differentiate. The gradient still flows through the integrand evaluated on that window.
