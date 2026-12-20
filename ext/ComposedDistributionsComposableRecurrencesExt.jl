@doc raw"""
    ComposedDistributionsComposableRecurrencesExt

Makes composed trees work inside ComposableRecurrences (CR) operators.

  - `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay
    with a single output (its terminal event).
  - the per-event `Convolution` operators behind
    `LoweredDistributions.lower(tree, Expectation; max_delay, cutoff,
    width)`, which the LoweredDistributions extension exposes; each delay's
    kernel gets its own length.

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
    Varying, _HazardCauseDelay, _flat_event_names, has_uncertain,
    has_varying, primal, EpiAwareADTools
using ComposableRecurrences: ComposableRecurrences, Convolution
using Distributions: ContinuousUnivariateDistribution,
    DiscreteUnivariateDistribution, cdf, params

# --- guards ------------------------------------------------------------------

# A tree with an uncertain or varying leaf has no fixed delays: its template
# or reference leaf would be censored as if it were the delay.
function _check_fixed(d)
    has_varying(d) && throw(
        ArgumentError(
            "a tree with a varying leaf has no fixed kernel; resolve it per " *
                "time with `instantiate(tree; time = t)`, e.g. " *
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

# A chain is the tuple of its leaves, each censored on the grid; a nested
# chain is flattened into it. Built by recursion over the tuple so the link
# types, and so the result, are inferred.
function ComposableRecurrences.delay_masses(d::Sequential, lags; width = 1)
    _check_fixed(d)
    return ComposableRecurrences.delay_masses(_links(d), lags; width)
end

_links(d::Sequential) = _chain_links(d, d.components...)
_chain_links(::Sequential) = ()
_chain_links(d::Sequential, c) = _step_links(c)
function _chain_links(d::Sequential, c, cs...)
    # A one_of or Parallel step has no single terminal event to continue from,
    # the same rule as `lower(tree, Expectation)`.
    c isa Union{AbstractOneOf, Parallel} && _no_masses(
        d,
        "a step follows a Parallel or one_of step, which has no single " *
            "terminal event to continue from"
    )
    return (_step_links(c)..., _chain_links(d, cs...)...)
end
_step_links(c) = (c,)
_step_links(c::Sequential) = _links(c)
function _step_links(c::Parallel)
    return _no_masses(
        c,
        "a chain ending in a Parallel has several endpoints; use " *
            "`lower(tree, Expectation)`"
    )
end

# The sum of the outcome kernels. For leaf outcomes this equals CR's own
# censoring of the marginal (censoring is linear in the CDF); with composite
# outcomes it keeps the per-link model of `lower(tree, Expectation)`.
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

function ComposableRecurrences.delay_masses(d::Parallel, lags; width = 1)
    return _no_masses(
        d,
        "it has several endpoints; use `lower(tree, Expectation)`, or " *
            "select one with `event(d, name)`"
    )
end
function ComposableRecurrences.delay_masses(d::Choose, lags; width = 1)
    return _no_masses(d, _CHOOSE_WHY)
end

const _CHOOSE_WHY =
    "its alternative is data-selected; select one with `event(d, name)` first"

# A Compete's marginal takes CR's own continuous path, once its causes are
# checked: the race is defined on leaf causes only.
function ComposableRecurrences.delay_masses(d::Compete, lags; width = 1)
    _check_fixed(d)
    _check_leaf_causes(d)
    return invoke(
        ComposableRecurrences.delay_masses,
        Tuple{ContinuousUnivariateDistribution, Any}, d, lags; width
    )
end

function _check_leaf_causes(d::Compete)
    for (k, delay) in enumerate(d.delays)
        delay isa ComposedDistributions.AbstractComposedDistribution &&
            _no_masses(
            d,
            "cause $k is a tree, and the race is on its total time, so it " *
                "has no per-link kernel"
        )
        _loses_own_masses(delay) && _no_masses(
            d,
            "cause $k is a $(nameof(typeof(delay))), whose own " *
                "`delay_masses` differ from censoring its cdf; the race " *
                "reads only its cdf, so they would be lost. A defective " *
                "cause scales its cdf by its occurrence probability " *
                "instead; a scaling whose cdf still reaches one belongs " *
                "on the chain, not in the race"
        )
    end
    return nothing
end

# Whether a leaf's masses come from a method of its own rather than from
# censoring its cdf (CR's generic continuous or discrete path).
_has_own_masses(d::Shared) = _has_own_masses(d.dist)
function _has_own_masses(d::T) where {T}
    masses = ComposableRecurrences.delay_masses
    m = which(masses, Tuple{T, Int})
    return m !== which(masses, Tuple{ContinuousUnivariateDistribution, Int}) &&
        m !== which(masses, Tuple{DiscreteUnivariateDistribution, Int})
end

# A race cause with masses of its own is fine when they are just its censored
# cdf (a wrapper forwarding to CR's generic path, say). They are compared on a
# probe grid; any other masses (a series scaling) would be lost in the race.
# Whether a wrapper's masses are its censored cdf is a property of the wrapper,
# so the answer is cached per cause type: the probe runs once per type.
const _PROBE_LAGS = 64
const _LOSES_OWN_MASSES = Dict{DataType, Bool}()
const _LOSES_OWN_MASSES_LOCK = ReentrantLock()
_loses_own_masses(d::Shared) = _loses_own_masses(d.dist)
function _loses_own_masses(d)
    _has_own_masses(d) || return false
    T = typeof(d)
    cached = lock(_LOSES_OWN_MASSES_LOCK) do
        get(_LOSES_OWN_MASSES, T, nothing)
    end
    cached === nothing || return cached
    own = ComposableRecurrences.delay_masses(d, _PROBE_LAGS)
    loses = !isapprox(own, _generic_masses(d); rtol = 1.0e-6, atol = 1.0e-10)
    lock(_LOSES_OWN_MASSES_LOCK) do
        _LOSES_OWN_MASSES[T] = loses
    end
    return loses
end
function _generic_masses(d::ContinuousUnivariateDistribution)
    return invoke(
        ComposableRecurrences.delay_masses,
        Tuple{ContinuousUnivariateDistribution, Any}, d, _PROBE_LAGS
    )
end
function _generic_masses(d::DiscreteUnivariateDistribution)
    return invoke(
        ComposableRecurrences.delay_masses,
        Tuple{DiscreteUnivariateDistribution, Any}, d, _PROBE_LAGS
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

function ComposedDistributions._event_convolutions(
        d::Union{Sequential, Parallel, AbstractOneOf, Choose};
        max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    _check_fixed(d)
    _check_lengths(max_delay, cutoff, width)
    kernels = Any[]
    _kernels!(kernels, d, ())
    # The non-origin events, in the order the walk visits them.
    names = collect(Base.tail(_flat_event_names(d)))
    # A root one_of names its outcomes, not the events of an outcome tree.
    length(kernels) == length(names) || _no_masses(
        d,
        "a root one_of with tree outcomes has no flat event names; wrap it " *
            "with `compose` first"
    )
    keep = findall(!isnothing, kernels)
    # Each delay is the last link of its own event's kernel, which names it.
    owner = IdDict{Any, Symbol}()
    for i in keep
        get!(owner, last(kernels[i]), names[i])
    end
    ops = map(kernels[keep]) do k
        links = map(l -> _link_vector(l, owner, max_delay, cutoff, width), k)
        n = sum(length, links) - length(links) + 1
        return Convolution(ComposableRecurrences.delay_masses(links, n))
    end
    return NamedTuple{Tuple(names[keep])}(Tuple(ops))
end

function _check_lengths(max_delay, cutoff, width)
    0 < cutoff < 1 || throw(
        ArgumentError("`cutoff` must be in (0, 1), got $cutoff")
    )
    width > 0 || throw(ArgumentError("`width` must be positive, got $width"))
    max_delay === nothing || max_delay >= 0 || throw(
        ArgumentError("`max_delay` must be non-negative, got $max_delay")
    )
    return nothing
end

# --- per-delay kernel lengths -----------------------------------------------

# A link that is already masses (a one_of outcome's `[p]`) is kept as it is.
_link_vector(l::AbstractVector, owner, max_delay, cutoff, width) = l
function _link_vector(l, owner, max_delay, cutoff, width)
    name = get(owner, l, :unnamed)
    n = _delay_lags(l, name, max_delay, cutoff, width)
    return ComposableRecurrences.delay_masses(l, n; width)
end

# The number of lags a delay's kernel needs, from lag 0. A delay with a finite
# upper bound (e.g. `truncated(d; upper = 20)`) uses that bound; any other uses
# its `1 - cutoff` quantile of the mass it holds, so a defective delay is read
# against its own total. `max_delay`, if set, caps the length, and capping off
# more than `cutoff` of the mass is an error that names the delay's event.
# Lengths are read from primal values, so they do not depend on AD.
function _delay_lags(l, name, max_delay, cutoff, width)
    l = _length_view(l)
    total = Float64(primal(cdf(l, Inf)))
    total > 0 || return 1
    upper = Float64(primal(maximum(l)))
    steps = isfinite(upper) ? ceil(Int, upper / width) :
        _quantile_steps(l, (1 - cutoff) * total, width)
    max_delay === nothing && return steps + 1
    cap = floor(Int, max_delay / width)
    cap >= steps && return steps + 1
    lost = 1 - Float64(primal(cdf(l, max_delay))) / total
    lost > cutoff && throw(
        ArgumentError(
            "`max_delay = $max_delay` cuts off $(round(lost; sigdigits = 3)) " *
                "of the mass of the delay to event `$name`, more than " *
                "`cutoff = $cutoff`; it needs `max_delay >= " *
                "$(steps * width)`, or a truncated delay with that upper " *
                "bound"
        )
    )
    return cap + 1
end

# The delay rebuilt from AD-stripped parameters, so its `cdf` and `maximum`
# need no AD-safe method. A type with its own `primal_distribution` uses it;
# any other uses the generic rebuild when its `params` round-trip through its
# constructor, and is read as it is otherwise.
function _length_view(l)
    rebuild = EpiAwareADTools.primal_distribution
    which(rebuild, Tuple{typeof(l)}) === which(rebuild, Tuple{Any}) ||
        return rebuild(l)
    applicable(params, l) || return l
    D = Base.typename(typeof(l)).wrapper
    hasmethod(D, typeof(map(primal, params(l)))) || return l
    return rebuild(l)
end

# The smallest whole number of lags `n` with `cdf(l, n * width) >= target`:
# doubling to bracket it, then bisection over whole lags.
function _quantile_steps(l, target, width)
    reached(n) = Float64(primal(cdf(l, n * width))) >= target
    hi = 1
    while !reached(hi)
        hi > 2^40 && _no_masses(
            l, "its mass does not reach the cutoff quantile on a finite grid"
        )
        hi *= 2
    end
    lo = hi == 1 ? 0 : hi ÷ 2
    reached(lo) && return lo
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        reached(mid) ? (hi = mid) : (lo = mid)
    end
    return hi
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

# A leaf outcome is one event and a tree outcome adds its own events anchored
# at the outcome's resolution (no extra slot). A `NoEvent` outcome is an event
# with no delay; it is handled here, not as a leaf, so a bare `NoEvent` chain
# step still errors.
function _kernels!(out, d::Resolve, prefix)
    foreach(d.delays, d.branch_probs) do delay, p
        if delay isa NoEvent
            push!(out, nothing)
        else
            _kernels!(out, delay, (prefix..., [p]))
        end
    end
    return nothing
end

function _kernels!(out, d::Compete, prefix)
    _check_leaf_causes(d)
    for k in eachindex(d.delays)
        push!(out, (prefix..., _HazardCauseDelay(d, k)))
    end
    return nothing
end

_kernels!(out, d::Choose, prefix) = _no_masses(d, _CHOOSE_WHY)

end # module ComposedDistributionsComposableRecurrencesExt
