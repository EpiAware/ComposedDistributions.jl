@doc raw"""
    ComposedDistributionsLoweredDistributionsExt

Gives composed trees the LoweredDistributions `Expectation` target.

  - `LoweredDistributions.lower(tree, Expectation; lags, width)`, one
    ComposableRecurrences `Convolution` per output event.

It loads with both ComposableRecurrences and LoweredDistributions, and the
operators are built by the ComposableRecurrences extension.
"""
module ComposedDistributionsLoweredDistributionsExt

using ComposedDistributions: ComposedDistributions, AbstractOneOf, Choose,
    Parallel, Sequential
using LoweredDistributions: LoweredDistributions, Expectation

@doc raw"""
    LoweredDistributions.lower(tree, ::Type{Expectation}; lags, width = 1)

Lower a composed tree to its expected-value form: one ComposableRecurrences
`Convolution` per output event.

`lower(tree, Expectation; lags, width = 1)` compiles `tree` into a
`NamedTuple` of `ComposableRecurrences.Convolution` operators keyed by the
tree's non-origin [`event_names`](@ref).
Applying each to an input series gives the expected series at that event,
`map(op -> op(x), lower(tree, Expectation; lags))`.
It needs ComposableRecurrences and LoweredDistributions loaded; continuous
leaves also need CensoredDistributions, which ComposableRecurrences uses to
censor them.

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
A single delay is not a tree, so it has no `Expectation` lowering; use
`Convolution(d; lags)` for it.

# Arguments
- `tree`: a composed distribution from [`compose`](@ref).

# Keyword Arguments
- `lags`: the number of lags in each kernel, from lag 0.
- `width`: the width of a lag in the delays' own unit; `1` by default.

# Examples
```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions
using LoweredDistributions: lower, Expectation

chain = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
ops = lower(chain, Expectation; lags = 10)
infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
map(op -> op(infections), ops)  # (admit = [...], death = [...])
```

# See also
- [`observed_distribution`](@ref): the collapsed total of a chain.
- [`event_names`](@ref): the event names the result is keyed by.
"""
function LoweredDistributions.lower(
        d::Union{Sequential, Parallel, AbstractOneOf, Choose},
        ::Type{Expectation}; lags, width = 1
    )
    return ComposedDistributions._event_convolutions(d; lags, width)
end

end
