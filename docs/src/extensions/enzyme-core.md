# [EnzymeCore extension](@id extension-enzyme-core)

`ComposedDistributionsEnzymeCoreExt` is loaded automatically when EnzymeCore is available alongside ComposedDistributions.

## Scope

It marks the quadrature-window helpers of a `Compete` race inactive for Enzyme, so Enzyme can differentiate a race.
Loading Enzyme loads it.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsEnzymeCoreExt)]
```
