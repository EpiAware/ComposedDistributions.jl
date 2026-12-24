# [ReverseDiff extension](@id extension-reverse-diff)

`ComposedDistributionsReverseDiffExt` is loaded automatically when ReverseDiff is available alongside ComposedDistributions.

## Scope

It keeps gradients right when a compiled ReverseDiff tape is used again at new parameter values, as with `AutoReverseDiff(compile = true)`.
Races, hidden events and quantiles choose where to integrate or search from the parameters, so each of these calls is worked out again for the new values.
The gradient of a tape that is not compiled is the same, and faster to work out.

A compiled tape that is itself differentiated, as for a Hessian, keeps the choices it was recorded with.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsReverseDiffExt)]
```
