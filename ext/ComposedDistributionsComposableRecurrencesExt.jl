"""
    ComposedDistributionsComposableRecurrencesExt

Makes composed trees work inside ComposableRecurrences (CR) operators
(#396, design in #409).

  - `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay
    with a single output (its terminal event).
  - `event_convolutions(tree; lags, width)`, one CR `Convolution` per output
    event.

Both compile the tree to CR tuple chains: each event's kernel is the tuple of
delays from the root origin to it, so CR censors each link on the lag grid and
convolves the links. A `Resolve` outcome adds a one-element link `[p]`, which
scales the chain by the outcome probability. No convolution code lives here.

Leaves stay in the tuples, so CR dispatches to each leaf's own `delay_masses`:
a wrapper leaf from another package (e.g. ModifiedDistributions' `thin`) takes
part by giving its own type a method.
"""
module ComposedDistributionsComposableRecurrencesExt

using ComposedDistributions: ComposedDistributions, AbstractOneOf, Choose,
    Compete, NoEvent, Parallel, Resolve, Sequential, Shared, Uncertain,
    Varying, _HazardCauseDelay, _flat_event_names, _observed_leaves,
    has_uncertain, has_varying
using ComposableRecurrences: ComposableRecurrences, Convolution

# --- guards ------------------------------------------------------------------

# A tree with an uncertain or varying leaf has no fixed delays: its template
# or reference leaf would be censored as if it were the delay.
function _check_fixed(d)
    has_varying(d) && throw(
        ArgumentError(
            "a tree with a varying leaf has no fixed kernel; resolve it per " *
                "time with `instantiate(tree, Context(time = t))`, e.g. " *
                "inside `ComposableRecurrences.TimeVarying`"
        )
    )
    has_uncertain(d) && throw(
        ArgumentError(
            "a tree with an uncertain parameter has no fixed kernel; pin it " *
                "with `update(tree, params)` or a draw first"
        )
    )
    return nothing
end

@noinline function _no_masses(d, why)
    throw(
        ArgumentError(
            "$(nameof(typeof(d))) has no ComposableRecurrences kernel: $why"
        )
    )
end

# --- (i) a tree is a kernel --------------------------------------------------

# A chain is the tuple of its leaves, each censored on the grid. A one_of step
# is kept as one link (its `delay_masses` below), and a `Parallel` step is
# rejected by `_observed_leaves`.
function ComposableRecurrences.delay_masses(d::Sequential, lags; width = 1)
    _check_fixed(d)
    links = Tuple(_observed_leaves(d.components))
    return ComposableRecurrences.delay_masses(links, lags; width)
end

# The sum of the outcome kernels. For leaf outcomes this equals CR's own
# censoring of the marginal (censoring is linear in the CDF); with composite
# outcomes it keeps the per-link model of `event_convolutions`.
function ComposableRecurrences.delay_masses(d::Resolve, lags; width = 1)
    _check_fixed(d)
    masses = map(d.delays, d.branch_probs) do delay, p
        p .* _outcome_masses(delay, lags, width)
    end
    return reduce(+, masses)
end

_outcome_masses(delay, lags, width) =
    ComposableRecurrences.delay_masses(delay, lags; width)
function _outcome_masses(::NoEvent, lags, width)
    return zeros(lags)
end

function ComposableRecurrences.delay_masses(d::Shared, lags; width = 1)
    return ComposableRecurrences.delay_masses(d.dist, lags; width)
end

function ComposableRecurrences.delay_masses(
        d::Union{Parallel, Choose}, lags; width = 1
    )
    return _no_masses(
        d,
        "it has several endpoints; use `event_convolutions`, or select one " *
            "with `event(d, name)`"
    )
end

# These are continuous distributions, so without a method CR would censor a
# template, a reference leaf or a no-event marker as if it were the delay.
function ComposableRecurrences.delay_masses(d::Uncertain, lags; width = 1)
    return _no_masses(d, "pin its parameters with `update` or a draw first")
end
function ComposableRecurrences.delay_masses(d::Varying, lags; width = 1)
    return _no_masses(d, "resolve it with `instantiate` first")
end
function ComposableRecurrences.delay_masses(d::NoEvent, lags; width = 1)
    return _no_masses(d, "a no-event outcome has no delay")
end

# --- (ii) push a series through a tree --------------------------------------

function ComposedDistributions.event_convolutions(d; lags, width = 1)
    _check_fixed(d)
    names = _event_names(d)
    kernels = Any[]
    _kernels!(kernels, d, ())
    # A root one_of names its outcomes, not the events of an outcome tree.
    length(kernels) == length(names) || _no_masses(
        d,
        "a root one_of with tree outcomes has no flat event names; wrap it " *
            "with `compose` first"
    )
    keep = findall(!isnothing, kernels)
    ops = map(k -> Convolution(k; lags, width), kernels[keep])
    return NamedTuple{Tuple(names[keep])}(Tuple(ops))
end

# The non-origin events, in the order the walk below visits them.
_event_names(d) = collect(Base.tail(_flat_event_names(d)))
function _event_names(::Choose)
    throw(
        ArgumentError(
            "a Choose has a data-selected alternative, so no fixed set of " *
                "events; select one with `event(d, name)` first"
        )
    )
end

# Each `_kernels!` method pushes one kernel (a tuple of links) per event in
# `_flat_event_names` order, or `nothing` for an event with no delay (a
# `NoEvent` outcome), and returns the chain to its terminal event, or
# `nothing` when the node has no single terminal event.

_kernels!(out, d, prefix) = (push!(out, (prefix..., d)); (prefix..., d))

function _kernels!(out, d::Sequential, prefix)
    chain = prefix
    for (i, c) in enumerate(d.components)
        chain === nothing && _no_masses(
            d,
            "step $i follows a Parallel or one_of step, which has no " *
                "single terminal event to continue from"
        )
        chain = _kernels!(out, c, chain)
    end
    return chain
end

function _kernels!(out, d::Parallel, prefix)
    foreach(c -> _kernels!(out, c, prefix), d.components)
    return nothing
end

function _kernels!(out, d::Resolve, prefix)
    foreach(d.delays, d.branch_probs) do delay, p
        _outcome_kernels!(out, delay, (prefix..., [p]))
    end
    return nothing
end

function _kernels!(out, d::Compete, prefix)
    for (k, delay) in enumerate(d.delays)
        delay isa ComposedDistributions.AbstractComposedDistribution &&
            _no_masses(
            d,
            "cause $k is a tree, and the race is on its total time, so it " *
                "has no per-link kernel"
        )
        push!(out, (prefix..., _HazardCauseDelay(d, k)))
    end
    return nothing
end

function _kernels!(out, d::Choose, prefix)
    return _event_names(d)
end

# A one_of outcome: a leaf is one event, a tree contributes its own events
# anchored at the outcome's resolution (no extra slot), and `NoEvent` is an
# event with no delay.
_outcome_kernels!(out, delay, chain) = (push!(out, (chain..., delay)); nothing)
_outcome_kernels!(out, ::NoEvent, chain) = (push!(out, nothing); nothing)
function _outcome_kernels!(
        out, delay::Union{Sequential, Parallel, AbstractOneOf, Choose}, chain
    )
    _kernels!(out, delay, chain)
    return nothing
end

end # module ComposedDistributionsComposableRecurrencesExt
