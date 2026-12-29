@doc raw"""
    ComposedDistributionsLoweredDistributionsExt

Gives composed trees the LoweredDistributions `Expectation` target.

  - `LoweredDistributions.lower(tree, Expectation; max_delay, cutoff,
    width)`, one ComposableRecurrences `Convolution` per output event.

It loads with both ComposableRecurrences and LoweredDistributions, and the
operators are built by the ComposableRecurrences extension.
"""
module ComposedDistributionsLoweredDistributionsExt

using ComposedDistributions: ComposedDistributions, AbstractOneOf, Branching,
    Choose, During, GroupedBranching, MovingBranching, Parallel, Sequential
using LoweredDistributions: LoweredDistributions, Expectation

@doc raw"""
    LoweredDistributions.lower(
        tree, ::Type{Expectation}; max_delay = nothing, cutoff = 1e-3,
        width = 1
    )

Lower a composed tree to its expected-value form: one ComposableRecurrences
`Convolution` per output event.

`lower(tree, Expectation)` compiles `tree` into a
`NamedTuple` of `ComposableRecurrences.Convolution` operators keyed by the
tree's non-origin [`event_names`](@ref ComposedDistributions.event_names).
Applying each to an input series gives the expected series at that event,
`map(op -> op(x), lower(tree, Expectation))`.
It needs ComposableRecurrences and LoweredDistributions loaded; continuous
leaves also need CensoredDistributions, which ComposableRecurrences uses to
censor them.

Each event's kernel is the chain of delays from the root origin to it:
each delay is censored on the lag grid on its own kernel length, and the
links are convolved, so the kernel is as long as the chain needs:

  - a [`Sequential`](@ref ComposedDistributions.Sequential) step extends
    the chain;
  - a [`Parallel`](@ref ComposedDistributions.Parallel) branch starts from
    the chain to the branch origin;
  - a [`Resolve`](@ref ComposedDistributions.Resolve) outcome scales the
    chain by the outcome probability; a
    [`NoEvent`](@ref ComposedDistributions.NoEvent) outcome has no event, and
    its mass is left out rather than renormalised;
  - a [`Compete`](@ref ComposedDistributions.Compete) cause adds its
    cause-resolved (defective) delay; a cause that is a chain races by its
    first step, and its later steps follow for the share that wins;
  - a step after a `Resolve` or `Compete` starts from whichever outcome
    happened, so it follows the node's own kernel, the sum over outcomes;
  - a `Resolve` or `Compete` at the root keys each outcome that is a tree by
    its terminal event, and an outcome with several endpoints, such as a
    `Parallel`, by the names of its own events.

With `max_delay`, every event's kernel has `1 + ceil(max_delay / width)`
lags from lag 0, whatever the delays' parameters, so a model can be laid out
before they are drawn, and the result's type is known when it compiles.
A delay that ends sooner is padded with zeros.
An event whose chain of delays puts more than `cutoff` of its mass past the
last lag is an error, which names a larger `max_delay` and `cutoff = nothing`
as the ways out.
With `cutoff = nothing` what lies past it is left out: pass that where the
delays are drawn at each step, and say what is left out.

Without it, each delay's kernel length comes from the delay itself, by
`ComposableRecurrences.delay_lags`:

  - by default it reaches the delay's `1 - cutoff` quantile, so it holds all
    but `cutoff` of the delay's mass (of the mass it holds, for a defective
    delay);
  - a delay with a finite upper bound, such as
    `truncated(d; upper = 20)`, uses that bound, which is how to set one
    delay's maximum.

This is the per-link model.
To censor a chain's collapsed total once instead, use
`ComposableRecurrences.delay_masses(observed_distribution(chain), lags)`, or
[`elapsed_between`](@ref ComposedDistributions.elapsed_between) for an
intermediate event.
A tree is also a ComposableRecurrences delay with a single output:
`ComposableRecurrences.delay_masses(tree, lags)` is the kernel of its
terminal event (summed over one_of outcomes; intermediate events are not
included), so `Convolution(tree; lags)` and `Recurrence(tree; lags)` take it.

A tree with an uncertain or varying leaf is rejected: pin it with
[`update`](@ref ComposedDistributions.update) or resolve it with
[`instantiate`](@ref ComposedDistributions.instantiate) first (per time,
inside a `ComposableRecurrences.TimeVarying`).
A [`Choose`](@ref ComposedDistributions.Choose) is rejected too, and so is a
chain step after a `Parallel`, since a `Parallel` has several endpoints.
A single delay is not a tree, so it has no `Expectation` lowering; use
`Convolution(d; lags)` for it.

# Arguments
- `tree`: a composed distribution from
  [`compose`](@ref ComposedDistributions.compose).

# Keyword Arguments
- `max_delay`: the last lag of every kernel, in the delays' own unit;
  `nothing` (the default) lets each delay take its own length.
- `cutoff`: the share of each delay's mass its kernel may leave out, or with
  `max_delay` the share of each event's mass past it; `1e-3` by default.
  `nothing`, only with `max_delay`, leaves out whatever lies past it.
- `width`: the width of a lag in the delays' own unit; `1` by default.

# Examples
```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions
using LoweredDistributions: lower, Expectation

chain = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
ops = lower(chain, Expectation; max_delay = 20)
infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
map(op -> op(infections), ops)  # (admit = [...], death = [...])
```

# See also
- [`observed_distribution`](@ref ComposedDistributions.observed_distribution):
  the collapsed total of a chain.
- [`event_names`](@ref ComposedDistributions.event_names): the event names the
  result is keyed by.
"""
function LoweredDistributions.lower(
        d::Union{Sequential, Parallel, AbstractOneOf, Choose},
        ::Type{Expectation}; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    return ComposedDistributions._event_convolutions(
        d; max_delay, cutoff, width
    )
end

@doc raw"""
    LoweredDistributions.lower(
        b::Branching, ::Type{Expectation}; max_delay = nothing,
        cutoff = 1e-3, width = 1
    )

Lower a branching process to its expected births and each individual's course.

The expected births follow the renewal equation, whose kernel is the mean
number of potential children times the masses of the child's `:birth`
outcome, a delay that may never happen.
The kernel's sum is the reproduction number.
The result is a `NamedTuple`: `birth`, a ComposableRecurrences `Recurrence`
with that kernel, `seeds`, the ancestors, then one `Convolution` per event of
an individual's course, as `lower(course, Expectation)` gives, or `course` for
a course that is a single delay.
In an outbreak, the births are infections and the course is a case's course.

The recurrence's input multiplies the birth rate, so `ones(T)` runs the
process as built.
Ancestors enter through its `add` input, as the expected number arriving on
each lag, and `seeds(n)` gives that number for the first `n` lags.
It counts the ancestor times that `branching` was given, or the one at time 0
that it puts there by default, and for a gap law it is the expected number of
arrivals.
A gap law that changes over time is refused; pass your own `add` instead.

Each lag is a window of `width`, and an individual born on a lag is taken as
spread evenly over it, as for every delay `lower(tree, Expectation)`
censors.
That holds for the births the recurrence makes, but an ancestor at an exact
time, such as the one at time 0 that `branching` puts there by default, is
not spread: on a grid of whole days the first days then run a few per cent
low.
For such an ancestor use a smaller `width`; the difference shrinks in
proportion.
`max_delay` and `cutoff` act as for `lower(tree, Expectation)`: the course
kernels have `1 + ceil(max_delay / width)` lags, and so does the birth kernel,
whose lag 0 is the recurrence's same-day weight, so the recurrence itself
holds one lag fewer.
A child can read the time of one event of its parent's course, through a
`parent_<event>` covariate, such as contacts blocked when the parent isolates.
Its birth kernel is then the average over that time.
It is most accurate when births start, or are blocked, a fixed time after the
event; when they follow it in another way, such as half as fast or only once it
is late enough, a lag can be out by up to about 0.007.
On ReverseDiff this is slow when the function that reads the event holds a
fitted number, and a compiled tape is an error; other backends are not slow.
A child that reads two events is refused, and so is a course that reads its
parent's course, as each generation then depends on the one before.

With `groups`, each group is a stratum: the recurrence takes and gives a row for
each, `seeds(n)` has a row for each, and the coupling is the chance that a child
is in each group by the group of its parent.
With `moves` the kernel is instead one for each pair of groups, and holds the
moves within a lag too.
ComposableRecurrences' `Moving` kernel moves people between lags alone, so on
daily lags it is an approximation of this, which improves with smaller steps.
A child that reads its parent's course is refused with `moves`.

# Examples
```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions
using LoweredDistributions: lower, Expectation

b = branching(Poisson(2.0), Gamma(2.0, 2.0),
    compete(:birth => Exponential(4.0), :blocked => Exponential(8.0)))
ops = lower(b, Expectation)
births = ops.birth(ones(30); history = [0.0], add = ops.seeds(30))
```
"""
function LoweredDistributions.lower(
        b::Union{Branching, GroupedBranching, MovingBranching},
        ::Type{Expectation};
        max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    ComposedDistributions._law_of(b, 1).child isa During && throw(
        ArgumentError(
            "a child born `during` a step has no expected-value lowering; " *
                "draw trees with `rand` and average them instead"
        )
    )
    return ComposedDistributions._branching_expectation(
        b; max_delay, cutoff, width
    )
end

end
