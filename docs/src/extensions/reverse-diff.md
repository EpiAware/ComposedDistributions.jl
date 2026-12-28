# [ReverseDiff extension](@id extension-reverse-diff)

`ComposedDistributionsReverseDiffExt` is loaded automatically when ReverseDiff is available alongside ComposedDistributions.

## Scope

It keeps gradients right when a compiled ReverseDiff tape is used again at new parameter values, as with `AutoReverseDiff(compile = true)`.
Races, hidden events and quantiles choose where to integrate or search from the parameters, so each of these calls is worked out again for the new values.
The gradient of a tape that is not compiled is the same, and faster to work out.

A compiled tape that is itself differentiated, as for a Hessian, keeps the choices it was recorded with.

Two kinds of score need `AutoReverseDiff(compile = false)` away from where the tape was recorded:

- a [`branching`](@ref) tree whose `logpdf` averages over a parent's event that was not seen by its `obs_time`, where a function in `varying` holds a fitted number; a replay too far away is an error that says so.
- a step that is a mixture of different families, where a parameter says when one of them can end, as in `MixtureModel([Gamma(a, b) + shift, LogNormal(m, s)])`; a replay is then wrong with no error.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsReverseDiffExt)]
```
