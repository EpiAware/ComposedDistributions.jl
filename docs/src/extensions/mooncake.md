# [Mooncake extension](@id extension-mooncake)

`ComposedDistributionsMooncakeExt` is loaded automatically when Mooncake is available alongside ComposedDistributions.

## Scope

It gives Mooncake zero-derivative rules for the codec's path splitter and error helpers, so Mooncake can differentiate a composed tree.
Loading Mooncake loads it.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsMooncakeExt)]
```
