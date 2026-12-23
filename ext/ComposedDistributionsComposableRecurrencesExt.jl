@doc raw"""
    ComposedDistributionsComposableRecurrencesExt

Makes composed trees work inside ComposableRecurrences (CR) operators.

  - `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay
    with a single output (its terminal event).
  - the per-event `Convolution` operators behind
    `LoweredDistributions.lower(tree, Expectation; max_delay, cutoff,
    width)`, which the LoweredDistributions extension exposes; each delay's
    kernel gets its own length, or every kernel the lags to `max_delay`.

Both compile the tree to CR tuple chains: each event's kernel is the tuple of
delays from the root origin to it, so CR censors each link on the lag grid and
convolves the links. A `Resolve` outcome adds a one-element link `[p]`, which
scales the chain by the outcome probability. No convolution code lives here.

Leaves stay in the tuples, so CR dispatches to each leaf's own `delay_masses`:
a wrapper leaf from another package (e.g. ModifiedDistributions' `thin`) takes
part by giving its own type a method.
"""
module ComposedDistributionsComposableRecurrencesExt

using ComposedDistributions: ComposedDistributions, AbstractOneOf, Branching,
    EpiAwareADTools,
    Choose,
    Compete, NoEvent, Parallel, Resolve, Sequential, Shared, Uncertain,
    Varying, _HazardCauseDelay, _flat_event_names, component_names,
    has_uncertain, has_varying, observed_distribution
using ComposableRecurrences: ComposableRecurrences, Convolution, Recurrence,
    delay_lags
using Distributions: ContinuousUnivariateDistribution, mean,
    DiscreteUnivariateDistribution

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
    # A Parallel step has no single terminal event to continue from, the same
    # rule as `lower(tree, Expectation)`. A one_of step is one link: the next
    # step starts from whichever outcome happened, so it convolves with their
    # sum.
    c isa Parallel && _no_masses(d, _AFTER_PARALLEL)
    return (_step_links(c)..., _chain_links(d, cs...)...)
end

const _AFTER_PARALLEL =
    "a step follows a Parallel step, which has several endpoints, so the " *
    "step has no single start"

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
# checked and any tree cause is read as its total time.
function ComposableRecurrences.delay_masses(d::Compete, lags; width = 1)
    _check_fixed(d)
    race = _leaf_race(d)
    return invoke(
        ComposableRecurrences.delay_masses,
        Tuple{ContinuousUnivariateDistribution, Any}, race, lags; width
    )
end

# The race is on each cause's total time, so a tree cause takes part as the law
# of that time, and its kernels are censored once on the total. A cause whose
# total has no single law, such as a Parallel, is refused by
# `observed_distribution`.
function _leaf_race(d::Compete)
    any(_is_tree, d.delays) || return _check_leaf_causes(d)
    causes = map(_race_cause, d.delays)
    return _check_leaf_causes(Compete{component_names(d)}(causes))
end
_is_tree(c) = c isa ComposedDistributions.AbstractComposedDistribution
_race_cause(c) = _is_tree(c) ? observed_distribution(c) : c

function _check_leaf_causes(d::Compete)
    for (k, delay) in enumerate(d.delays)
        # Which method gives a cause's masses is found by reflection, which
        # the AD backends cannot follow; it decides only whether to throw.
        loses() = _loses_own_masses(delay)::Bool
        EpiAwareADTools.nondifferentiable(loses)() && _no_masses(
            d,
            "cause $k is a $(nameof(typeof(delay))), whose own " *
                "`delay_masses` differ from censoring its cdf; the race " *
                "reads only its cdf, so they would be lost. A defective " *
                "cause scales its cdf by its occurrence probability " *
                "instead; a scaling whose cdf still reaches one belongs " *
                "on the chain, not in the race"
        )
    end
    return d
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
    kernels = Any[]
    _kernels!(kernels, d, ())
    # The non-origin events, in the order the walk visits them.
    names = collect(Base.tail(_flat_event_names(d)))
    # A root one_of names its outcomes, not the events of an outcome tree:
    # each outcome is then keyed by its terminal event, as `delay_masses` of
    # the node sums them.
    length(kernels) == length(names) ||
        return _outcome_convolutions(d; max_delay, cutoff, width)
    keep = findall(!isnothing, kernels)
    ops = map(kernels[keep]) do k
        return Convolution(_chain_kernel(k; max_delay, cutoff, width))
    end
    return NamedTuple{Tuple(names[keep])}(Tuple(ops))
end

# Every kernel's number of lags, from lag 0, when `max_delay` is given: the
# same whatever the parameters, so a model can be laid out before they are
# drawn. What lies past it is left out. `nothing` without `max_delay`, when
# each delay takes its own length.
_fixed_lags(::Nothing, width) = nothing
function _fixed_lags(max_delay::Real, width)
    isinf(max_delay) && return nothing
    (max_delay >= 0 && width > 0) || throw(
        ArgumentError(
            "max_delay must be non-negative and width positive; got " *
                "max_delay = $max_delay and width = $width"
        )
    )
    return 1 + ceil(Int, max_delay / width)
end

# A delay's lags: the fixed number, or else its own length.
function _delay_lags(l; max_delay, cutoff, width)
    fixed = _fixed_lags(max_delay, width)
    return fixed === nothing ? delay_lags(l; cutoff, width) : fixed
end

function _outcome_convolutions(d::Resolve; kwargs...)
    names, ops = Symbol[], Convolution[]
    for (name, delay, p) in zip(component_names(d), d.delays, d.branch_probs)
        delay isa NoEvent && continue
        push!(names, name)
        push!(ops, Convolution(p .* _chain_vector(delay; kwargs...)))
    end
    return NamedTuple{Tuple(names)}(Tuple(ops))
end

# A link on its own length. One that is already masses (a one_of outcome's
# `[p]`) is kept as it is.
_link_vector(l::AbstractVector; kwargs...) = l

# A one_of node as a link is the sum of its outcome kernels, each on its own
# length: a split's outcomes scaled by their probabilities, a race's
# cause-resolved delays.
function _link_vector(l::Resolve; kwargs...)
    parts = map(l.delays, l.branch_probs) do delay, p
        delay isa NoEvent && return [zero(p)]
        return p .* _chain_vector(delay; kwargs...)
    end
    return _padded_sum(parts)
end
function _link_vector(l::Compete; kwargs...)
    race = _leaf_race(l)
    parts = map(eachindex(race.delays)) do k
        _link_vector(_HazardCauseDelay(race, k); kwargs...)
    end
    return _padded_sum(parts)
end

# A one_of outcome that is itself a tree: the kernel of its terminal event.
_chain_vector(d; kwargs...) = _link_vector(d; kwargs...)
function _chain_vector(d::Union{Sequential, Parallel, AbstractOneOf}; kwargs...)
    chain = _kernels!(Any[], d, ())
    chain === nothing && _no_masses(
        d,
        "it is a split outcome with several endpoints, so it has no single " *
            "event; make the split a chain step, where each branch keys " *
            "its own events"
    )
    return _chain_kernel(chain; kwargs...)
end

# The kernel of a chain of links: each on its own lags, then convolved, to
# the fixed number of lags when there is one.
function _chain_kernel(chain; max_delay, cutoff, width)
    links = map(l -> _link_vector(l; max_delay, cutoff, width), chain)
    fixed = _fixed_lags(max_delay, width)
    n = fixed === nothing ? sum(length, links) - length(links) + 1 : fixed
    return ComposableRecurrences.delay_masses(links, n)
end

function _padded_sum(parts)
    n = maximum(length, parts)
    return sum(p -> [get(p, i, zero(eltype(p))) for i in 1:n], parts)
end
function _link_vector(l; max_delay, cutoff, width)
    lags = _delay_lags(l; max_delay, cutoff, width)
    return ComposableRecurrences.delay_masses(l, lags; width)
end

# Each `_kernels!` method pushes one kernel (a tuple of links) per event in
# `_flat_event_names` order, or `nothing` for an event with no delay (a
# `NoEvent` outcome), and returns the chain to its terminal event, or
# `nothing` when the node has no single terminal event.

_kernels!(out, d, prefix) = (push!(out, (prefix..., d)); (prefix..., d))

function _kernels!(out, d::Sequential, prefix)
    chain = prefix
    for (i, c) in enumerate(d.components)
        chain === nothing && _no_masses(d, "step $i: " * _AFTER_PARALLEL)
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
# A one_of node is one link for a following step, which starts from whichever
# outcome happened: its masses are the sum of the outcome kernels, and a
# no-event outcome adds none.
function _kernels!(out, d::Resolve, prefix)
    foreach(d.delays, d.branch_probs) do delay, p
        if delay isa NoEvent
            push!(out, nothing)
        else
            _kernels!(out, delay, (prefix..., [p]))
        end
    end
    return (prefix..., d)
end

function _kernels!(out, d::Compete, prefix)
    race = _leaf_race(d)
    for k in eachindex(race.delays)
        push!(out, (prefix..., _HazardCauseDelay(race, k)))
    end
    return (prefix..., race)
end

_kernels!(out, d::Choose, prefix) = _no_masses(d, _CHOOSE_WHY)

# --- (iii) a branching process ---------------------------------------------

# The renewal equation of the expected births: kernel
# `E[offspring]` times the `:birth` masses, then each individual's course on
# the arrivals.
function ComposedDistributions._branching_expectation(
        b::Branching; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    b.seeds === nothing || throw(
        ArgumentError(
            "lower gives the operators only, so it cannot use `seeds`; " *
                "build the branching without them and pass the expected " *
                "ancestors on each lag to the recurrence's `add` input"
        )
    )
    _check_no_parent(b.child, "child")
    _check_no_parent(b.course, "course")
    masses = _birth_masses(b.child; max_delay, cutoff, width)
    k = mean(b.offspring) .* masses
    birth = _renewal(k)
    course = _course_convolutions(b.course; max_delay, cutoff, width)
    return (; birth, course...)
end

# A tree that reads its parent's course has varying leaves.
_check_no_parent(::Nothing, what) = nothing
function _check_no_parent(d, what)
    has_varying(d) && throw(
        ArgumentError(
            "a $what that reads its parent's course has no expected-value " *
                "lowering yet: its kernel is an average over that course"
        )
    )
    return nothing
end

# The masses, lag 0 first, of a birth through one potential child.
function _birth_masses(c; kwargs...)
    return _link_vector(c; kwargs...)
end
function _birth_masses(c::AbstractOneOf; kwargs...)
    ops = ComposedDistributions._event_convolutions(c; kwargs...)
    haskey(ops, :birth) || throw(
        ArgumentError(
            "a branching child needs a `:birth` outcome; got " *
                "$(keys(ops))"
        )
    )
    return ops.birth.kernel
end

# A recurrence runs from lag 1, with any lag-0 mass as its same-day weight.
function _renewal(k)
    length(k) > 1 || throw(
        ArgumentError("the transmission kernel holds no lag after lag 0")
    )
    rest = k[2:end]
    return iszero(k[1]) ? Recurrence(rest) : Recurrence(rest; same_day = k[1])
end

_course_convolutions(::Nothing; kwargs...) = (;)
function _course_convolutions(course; kwargs...)
    return (; course = Convolution(_link_vector(course; kwargs...)))
end
function _course_convolutions(
        course::Union{Sequential, Parallel, AbstractOneOf}; kwargs...
    )
    return ComposedDistributions._event_convolutions(course; kwargs...)
end

end # module ComposedDistributionsComposableRecurrencesExt
