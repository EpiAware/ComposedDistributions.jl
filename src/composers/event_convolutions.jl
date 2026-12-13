# The tree -> ComposableRecurrences seam (#396, design in #409). The generic
# lives here so it is documented and callable by name without
# ComposableRecurrences; its method is in
# `ComposedDistributionsComposableRecurrencesExt`, which also gives trees a
# `ComposableRecurrences.delay_masses` method so a tree is a CR delay.

@doc raw"
Push a series through a composed tree: one ComposableRecurrences
`Convolution` per output event.

`event_convolutions(tree; lags, width = 1)` compiles `tree` into a
`NamedTuple` of `ComposableRecurrences.Convolution` operators keyed by the
tree's non-origin [`event_names`](@ref).
Applying each to an input series gives the expected series at that event,
`map(op -> op(x), event_convolutions(tree; lags))`.
It needs ComposableRecurrences loaded; continuous leaves also need
CensoredDistributions, which ComposableRecurrences uses to censor them.

Each event's kernel is the chain of delays from the root origin to it,
as a ComposableRecurrences tuple chain, so each link is censored on the lag
grid and the links are convolved:

  - a [`Sequential`](@ref) step extends the chain;
  - a [`Parallel`](@ref) branch starts from the chain to the branch origin;
  - a [`Resolve`](@ref) outcome adds a one-element link `[p]` that scales the
    chain by the outcome probability; a [`NoEvent`](@ref) outcome has no
    event, and its mass is left out rather than renormalised;
  - a [`Compete`](@ref) cause adds its cause-resolved (defective) delay.

This is the per-link model.
To censor a chain's collapsed total once instead, use
`ComposableRecurrences.delay_masses(observed_distribution(chain), lags)`, or
[`elapsed_between`](@ref) for an intermediate event.
A tree is also a ComposableRecurrences delay with a single output:
`ComposableRecurrences.delay_masses(tree, lags)` is the kernel of its
terminal event (summed over one_of outcomes; intermediate events are not
included), so `Convolution(tree; lags)` and `Recurrence(tree; lags)` take it.

A tree with an uncertain or varying leaf is rejected: pin it with
[`update`](@ref) or resolve it with [`instantiate`](@ref) first (per time,
inside a `ComposableRecurrences.TimeVarying`).
A [`Choose`](@ref), a `Compete` whose cause is itself a tree, and a chain step
after a `Parallel` or one_of node are rejected too.

# Arguments
- `tree`: a composed distribution from [`compose`](@ref).

# Keyword Arguments
- `lags`: the number of lags in each kernel, from lag 0.
- `width`: the width of a lag in the delays' own unit; `1` by default.

# Examples
```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions

chain = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
ops = event_convolutions(chain; lags = 10)
infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
map(op -> op(infections), ops)  # (admit = [...], death = [...])
```

# See also
- [`observed_distribution`](@ref): the collapsed total of a chain.
- [`event_names`](@ref): the event names the result is keyed by.
"
function event_convolutions end
