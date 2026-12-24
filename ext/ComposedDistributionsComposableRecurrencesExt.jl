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
    links = map(l -> _with_fixed_time(l, lags, width), _links(d))
    return ComposableRecurrences.delay_masses(links, lags; width)
end

# A fixed time after a start spread over its lag ends in two lags, unless it is
# a whole number of them. ComposableRecurrences puts it all in the first.
function _with_fixed_time(l, lags, width)
    ComposedDistributions._point_mass(l) === nothing && return l
    w = float(width)
    return [
        ComposedDistributions._uniform_window_mass(l, w, (k + 1) * w, k * w)
            for k in 0:(lags - 1)
    ]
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
        # Reflection on method tables, which the AD backends cannot follow.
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
# A cause of a race on each lag, its start uniform on its own lag as for any
# censored delay, from the same window masses that score a race's dated
# records. Censoring the cause's cdf instead integrates once more for every
# point of that cdf, itself an integral over the race.
function ComposableRecurrences.delay_masses(
        d::_HazardCauseDelay, lags; width = 1
    )
    w = float(width)
    return [
        ComposedDistributions._uniform_window_mass(d, w, (l + 1) * w, l * w)
            for l in 0:(lags - 1)
    ]
end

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
    return _convolutions(d, _lag_rule(max_delay, cutoff, width))
end

function _convolutions(d, rule)
    _check_fixed(d)
    chains = first(_chains(d, ()))
    # The non-origin events, in the order the walk visits them. They come from
    # the tree's type, so the names of the result are known when it compiles.
    names = _event_names_val(d)
    # A root one_of names its outcomes, not the events of an outcome tree:
    # each outcome is then keyed by its terminal event, as `delay_masses` of
    # the node sums them.
    length(chains) == length(_names(names)) ||
        return _outcome_convolutions(d, rule)
    return _named_ops(names, map(c -> _op(c, rule), chains))
end
_names(::Val{N}) where {N} = N

# An event's operator, or `nothing` for an event with no delay.
_op(::Nothing, rule) = nothing
_op(chain::Tuple, rule) = Convolution(_chain_kernel(chain, rule))

# The non-origin event names, read from the tree's type when it compiles.
@generated function _event_names_val(d)
    return :(Val($(Base.tail(_type_event_names(d)))))
end
function _type_event_names(::Type{D}) where {D <: Union{Sequential, Parallel}}
    return ComposedDistributions._event_names_of(D)
end
function _type_event_names(::Type{D}) where {D <: Union{Resolve, Compete}}
    return (:origin, ComposedDistributions._node_names(D)...)
end
_type_event_names(::Type) = (:origin,)

# The operators keyed by event name, leaving out events with no delay. Which
# those are is known from the types, so the result's type is too.
@generated function _named_ops(::Val{N}, ops::T) where {N, T <: Tuple}
    keep = [i for i in 1:fieldcount(T) if fieldtype(T, i) !== Nothing]
    names = Tuple(N[i] for i in keep)
    return :(NamedTuple{$names}(($((:(ops[$i]) for i in keep)...),)))
end

# How long each kernel is: `fixed` lags from lag 0 when `max_delay` is given,
# the same whatever the parameters, so a model can be laid out before they are
# drawn; otherwise `nothing`, and each delay takes its own length. With
# `fixed`, an event whose delays put more than `cutoff` past it is an error;
# `cutoff = nothing` leaves that out on purpose.
struct _LagRule{F, C, W}
    fixed::F
    cutoff::C
    width::W
end
function _lag_rule(max_delay, cutoff, width)
    fixed = _fixed_lags(max_delay, width)
    cutoff === nothing && fixed === nothing && throw(
        ArgumentError(
            "cutoff = nothing leaves out what lies past max_delay, so it " *
                "needs a finite max_delay"
        )
    )
    return _LagRule(fixed, cutoff, width)
end

_fixed_lags(::Nothing, width) = nothing
function _fixed_lags(max_delay::Real, width)
    isinf(max_delay) && return nothing
    (max_delay >= 0 && width > 0) || throw(
        ArgumentError(
            "max_delay must be non-negative and width positive; got " *
                "max_delay = $max_delay and width = $width"
        )
    )
    # A ratio that is whole but for rounding, such as `1.1 / 0.1`, is whole.
    r = max_delay / width
    whole = round(r)
    lags = abs(r - whole) <= sqrt(eps()) * max(1.0, whole) ? whole : ceil(r)
    return 1 + Int(lags)
end

function _outcome_convolutions(d::Resolve, rule)
    ops = map(d.delays, d.branch_probs) do delay, p
        delay isa NoEvent && return nothing
        return Convolution(p .* _chain_vector(delay, rule))
    end
    return _named_ops(Val(component_names(d)), ops)
end

# A link's masses. One that is already masses (a one_of outcome's `[p]`) is
# kept as it is.
_link_vector(l::AbstractVector, rule) = l

# A one_of node as a link is the sum of its outcome kernels: a split's
# outcomes scaled by their probabilities, a race's cause-resolved delays.
function _link_vector(l::Resolve, rule)
    parts = map(l.delays, l.branch_probs) do delay, p
        delay isa NoEvent && return [zero(p)]
        return p .* _chain_vector(delay, rule)
    end
    return _padded_sum(parts)
end
function _link_vector(l::Compete, rule)
    race = _leaf_race(l)
    parts = map(eachindex(race.delays)) do k
        _link_vector(_HazardCauseDelay(race, k), rule)
    end
    return _padded_sum(parts)
end
function _link_vector(l, rule)
    lags = rule.fixed === nothing ? _own_lags(l, rule) : rule.fixed
    masses = _with_fixed_time(l, lags, rule.width)
    masses isa AbstractVector && return masses
    return ComposableRecurrences.delay_masses(l, lags; width = rule.width)
end
function _own_lags(l, rule)
    at = ComposedDistributions._point_mass(l)
    at === nothing &&
        return delay_lags(l; cutoff = rule.cutoff, width = rule.width)
    return 1 + ceil(Int, ComposedDistributions._break_value(at) / rule.width)
end

# The kernel of an outcome: of its terminal event when it is a tree.
_chain_vector(d, rule) = _chain_kernel((d,), rule)
function _chain_vector(d::Union{Sequential, Parallel, AbstractOneOf}, rule)
    chain = last(_chains(d, ()))
    chain === nothing && _no_masses(
        d,
        "it is a split outcome with several endpoints, so it has no single " *
            "event; make the split a chain step, where each branch keys " *
            "its own events"
    )
    return _chain_kernel(chain, rule)
end

# The kernel of a chain of links: each on its own lags, then convolved, to
# the fixed number of lags when there is one.
function _chain_kernel(chain, rule)
    links = map(l -> _link_vector(l, rule), chain)
    n = rule.fixed === nothing ? sum(length, links) - length(links) + 1 :
        rule.fixed
    kernel = ComposableRecurrences.delay_masses(links, n)
    _check_left_out(chain, kernel, rule)
    return kernel
end

# The share of a chain's mass past the fixed lags, against the chain on its
# own lags, each holding all but a tenth of `cutoff`. It decides only whether
# to throw, so it carries no derivative.
_check_left_out(chain, kernel, ::_LagRule{Nothing}) = nothing
_check_left_out(chain, kernel, ::_LagRule{Int, Nothing}) = nothing
function _check_left_out(chain, kernel, rule)
    share() = _left_out(chain, kernel, rule)::Float64
    lost = EpiAwareADTools.nondifferentiable(share)()
    lost > rule.cutoff && _throw_left_out(chain, lost, rule)
    return nothing
end
function _left_out(chain, kernel, rule)
    own = _LagRule(nothing, rule.cutoff / 10, rule.width)
    total = prod(l -> _plain_sum(_link_vector(l, own)), chain)
    total > 0 || return 0.0
    return max(0.0, 1 - _plain_sum(kernel) / total)
end
_plain_sum(masses) = sum(ComposedDistributions._break_value, masses)

@noinline function _throw_left_out(chain, lost, rule)
    throw(
        ArgumentError(
            "the kernel through $(_describe_chain(chain)) leaves out " *
                "$(round(lost; sigdigits = 3)) of its mass past lag " *
                "$(rule.fixed - 1), more than cutoff = $(rule.cutoff); give " *
                "a larger max_delay, or cutoff = nothing to leave out what " *
                "lies past it"
        )
    )
end
_describe_chain(chain) = join(map(_describe_link, chain), " then ")
_describe_link(l::AbstractVector) = "an outcome"
_describe_link(l) = sprint(show, l)

function _padded_sum(parts)
    n = maximum(length, parts)
    return sum(p -> [get(p, i, zero(eltype(p))) for i in 1:n], parts)
end

# The chain of links to each event, as a tuple in `_flat_event_names` order,
# with `nothing` for an event with no delay (a `NoEvent` outcome), and the
# chain to the node's terminal event, or `nothing` when it has none. Tuples,
# so the walk is known from the tree's type.

_chains(d, prefix) = (c = (prefix..., d); ((c,), c))

_chains(d::Sequential, prefix) = _step_chains(d, d.components, prefix, 1)
_step_chains(d, ::Tuple{}, chain, i) = ((), chain)
function _step_chains(d, steps::Tuple, chain, i)
    chain === nothing && _no_masses(d, "step $i: " * _AFTER_PARALLEL)
    out, next = _chains(first(steps), chain)
    rest, terminal = _step_chains(d, Base.tail(steps), next, i + 1)
    return ((out..., rest...), terminal)
end

function _chains(d::Parallel, prefix)
    outs = map(c -> first(_chains(c, prefix)), d.components)
    return (_concat(outs...), nothing)
end
_concat() = ()
_concat(a, rest...) = (a..., _concat(rest...)...)

# A leaf outcome is one event and a tree outcome adds its own events anchored
# at the outcome's resolution (no extra slot). A `NoEvent` outcome is an event
# with no delay; it is handled here, not as a leaf, so a bare `NoEvent` chain
# step still errors.
# A one_of node is one link for a following step, which starts from whichever
# outcome happened: its masses are the sum of the outcome kernels, and a
# no-event outcome adds none.
function _chains(d::Resolve, prefix)
    outs = map(d.delays, d.branch_probs) do delay, p
        delay isa NoEvent && return (nothing,)
        return first(_chains(delay, (prefix..., [p])))
    end
    return (_concat(outs...), (prefix..., d))
end

function _chains(d::Compete, prefix)
    race = _leaf_race(d)
    outs = ntuple(
        k -> (prefix..., _HazardCauseDelay(race, k)), Val(length(race.delays))
    )
    return (outs, (prefix..., race))
end

_chains(d::Choose, prefix) = _no_masses(d, _CHOOSE_WHY)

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
    rule = _lag_rule(max_delay, cutoff, width)
    masses = _birth_masses(b.child, rule)
    k = mean(b.offspring) .* masses
    birth = _renewal(k)
    course = _course_convolutions(b.course, rule)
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
_birth_masses(c, rule) = _chain_kernel((c,), rule)
function _birth_masses(c::AbstractOneOf, rule)
    ops = _convolutions(c, rule)
    haskey(ops, :birth) || throw(
        ArgumentError(
            "a branching child needs a `:birth` outcome; got " *
                "$(keys(ops))"
        )
    )
    return ops.birth.kernel
end

# A recurrence runs from lag 1, with the lag-0 mass as its same-day weight.
# The weight is always given, even when it is zero, so the recurrence has one
# type whatever the parameters.
function _renewal(k)
    length(k) > 1 || throw(
        ArgumentError("the transmission kernel holds no lag after lag 0")
    )
    return Recurrence(k[2:end]; same_day = k[1])
end

_course_convolutions(::Nothing, rule) = (;)
function _course_convolutions(course, rule)
    return (; course = Convolution(_chain_kernel((course,), rule)))
end
function _course_convolutions(
        course::Union{Sequential, Parallel, AbstractOneOf}, rule
    )
    return _convolutions(course, rule)
end

end # module ComposedDistributionsComposableRecurrencesExt
