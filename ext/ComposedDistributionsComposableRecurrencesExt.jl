@doc raw"""
    ComposedDistributionsComposableRecurrencesExt

Makes composed trees work inside ComposableRecurrences (CR) operators.

  - `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay
    with a single output (its terminal event).
  - the per-event `Convolution` operators behind
    `LoweredDistributions.lower(tree, Expectation; max_delay, cutoff,
    width)`, which the LoweredDistributions extension exposes; each delay's
    kernel gets its own length, or every kernel the lags to `max_delay`.

Both censor each delay of the tree on the lag grid with CR's `delay_masses` and
convolve the delays on the way to an event. `lower` walks down the tree, so a
delay that many events share is censored once. A `Resolve` outcome scales the
kernels past it by the outcome probability. No convolution code lives here.

CR dispatches to each leaf's own `delay_masses`: a wrapper leaf from another
package (e.g. ModifiedDistributions' `thin`) takes part by giving its own type
a method.
"""
module ComposedDistributionsComposableRecurrencesExt

using ComposedDistributions: ComposedDistributions, AbstractOneOf, Branching,
    EpiAwareADTools,
    Choose,
    Compete, NoEvent, Parallel, Resolve, Sequential, Shared, Uncertain,
    Varying, _HazardCauseDelay, _flat_event_names, component_names,
    has_uncertain, has_varying, observed_distribution, GroupedBranching,
    MovingBranching, _group_shares, _moving_kernels, _steps_differ
using ComposableRecurrences: ComposableRecurrences, Convolution, Depletion,
    Pairwise, PerStratum, Recurrence,
    delay_lags
using Distributions: ContinuousUnivariateDistribution, cdf, mean,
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
    return _link_masses(_links(d), lags, width)
end
function _link_masses(links, lags, width)
    fixed = map(l -> _with_fixed_time(l, lags, width), links)
    return ComposableRecurrences.delay_masses(fixed, lags; width)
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
    "a step follows a Parallel, which has several endpoints, so the step " *
    "has no single start"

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

# A race of single delays takes CR's own continuous path, once its causes are
# checked. With a chain as a cause it is the sum of the causes, each its win
# and then its later steps.
function ComposableRecurrences.delay_masses(d::Compete, lags; width = 1)
    _check_fixed(d)
    race = _first_race(d)
    any(c -> c isa Sequential, d.delays) || return invoke(
        ComposableRecurrences.delay_masses,
        Tuple{ContinuousUnivariateDistribution, Any}, race, lags; width
    )
    wins = ntuple(k -> _HazardCauseDelay(race, k), Val(length(d.delays)))
    masses = map(wins, d.delays) do won, cause
        _link_masses((won, _later_links(cause)...), lags, width)
    end
    return reduce(+, masses)
end
_later_links(c) = ()
_later_links(c::Sequential) =
    _chain_links(c, ComposedDistributions._later_steps(c)...)

# The race itself, which is between the causes' first steps. One that is a
# split of single delays, such as a delay that may not happen, takes part as
# the time to whichever happens.
function _first_race(d::Compete)
    any(_is_tree, d.delays) || return _check_leaf_causes(d)
    causes = map(_race_cause, ComposedDistributions._first_steps(d).delays)
    return _check_leaf_causes(Compete{component_names(d)}(causes))
end
_is_tree(c) = c isa ComposedDistributions.AbstractComposedDistribution
_race_cause(c) = c
function _race_cause(c::Union{Sequential, Parallel, Choose, AbstractOneOf})
    c isa AbstractOneOf && !any(_is_tree, c.delays) &&
        return observed_distribution(c)
    return _no_masses(
        c,
        "a cause of a race is a delay, or a chain that starts with one; " *
            "give each path as a cause of its own"
    )
end

function _check_leaf_causes(d::Compete)
    _check_causes(d, 1, d.delays...)
    return d
end
_check_causes(d, k) = nothing
function _check_causes(d, k, delay, rest...)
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
    return _check_causes(d, k + 1, rest...)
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
# censored delay. Its cdf is an integral over the race, so censoring that would
# integrate twice for every lag.
function ComposableRecurrences.delay_masses(
        d::_HazardCauseDelay, lags; width = 1
    )
    return ComposedDistributions._cause_masses(d, float(width), lags)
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
    events, _ = _checked_walk(d, _ORIGIN, rule)
    # The non-origin events, in the order the walk visits them. They come from
    # the tree's type, so the names of the result are known when it compiles.
    return _named_ops(_event_names_val(d), map(_op, events))
end

# A root split or race names its outcomes, not the events of an outcome tree:
# each is keyed by its last event, as `delay_masses` of the node sums them. An
# outcome with several endpoints has no last event, so it gives its own events.
function _convolutions(d::Resolve, rule)
    _check_fixed(d)
    outs = map(_outcome_names(d), d.delays, d.branch_probs) do name, delay, p
        delay isa NoEvent && return (;)
        walked = _checked_walk(delay, _thinned(_ORIGIN, p), rule)
        return _outcome_ops(name, delay, walked...)
    end
    return _merge_outcomes(outs)
end
function _convolutions(d::Compete, rule)
    _check_fixed(d)
    walked = _walk_causes(d, _ORIGIN, rule)
    _check_left_out(d, _ORIGIN, _concat(map(first, walked)...), rule)
    outs = map(_outcome_names(d), d.delays, walked) do name, delay, parts
        _outcome_ops(name, delay, parts...)
    end
    return _merge_outcomes(outs)
end
function _outcome_ops(name, delay, events, ends)
    ends === nothing &&
        return _named_ops(_event_names_val(delay), map(_op, events))
    return _named_ops(name, (_op(_single(ends, delay, _ORIGIN)),))
end
function _merge_outcomes(outs)
    ops = merge(outs...)
    length(ops) == sum(length, outs) || _throw_same_name(outs)
    return ops
end
@generated function _outcome_names(d::AbstractOneOf)
    names = ComposedDistributions._node_names(d)
    return :(($((:(Val(($(QuoteNode(n)),))) for n in names)...),))
end
@noinline function _throw_same_name(outs)
    names = [k for out in outs for k in keys(out)]
    twice = unique(filter(n -> count(==(n), names) > 1, names))
    throw(
        ArgumentError(
            "the outcomes of this node give more than one event named " *
                "$(join(repr.(twice), ", ")); rename them"
        )
    )
end

# An event's operator, or `nothing` for an event with no delay.
_op(::Nothing) = nothing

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
    length(N) == fieldcount(T) || return :(_throw_unnamed($N))
    keep = [i for i in 1:fieldcount(T) if fieldtype(T, i) !== Nothing]
    names = Tuple(N[i] for i in keep)
    return :(NamedTuple{$names}(($((:(ops[$i]) for i in keep)...),)))
end

@noinline function _throw_unnamed(names)
    throw(
        ArgumentError(
            "a cause of a race in this tree is a split, whose events " *
                "$(join(repr.(names), ", ")) have no kernel each; give the " *
                "cause as one delay, or a chain that starts with one"
        )
    )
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

# The masses of one delay on its lags.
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

# --- the walk ---------------------------------------------------------------

# Where a walk down the tree has got to: the delays passed since the origin
# and the kernel through them. Each delay is censored once, however many
# events lie past it.
struct _Reached{L <: Tuple, K}
    links::L
    kernel::K
end
const _ORIGIN = _Reached((), nothing)

_op(at::_Reached) = Convolution(at.kernel)

# The place one delay further on.
function _after(at::_Reached, l, rule)
    kernel = _convolved(at.kernel, _link_vector(l, rule), rule.fixed)
    return _Reached((at.links..., l), kernel)
end

# An outcome of probability `p`, whose kernels are all scaled by it.
function _thinned(at::_Reached, p)
    return _Reached((at.links..., nothing), _scaled(at.kernel, p))
end
_scaled(::Nothing, p) = p
_scaled(kernel, p) = p .* kernel

# The kernel of a delay after another, on the fixed number of lags when there
# is one. The first is `nothing` at the origin, and a number when only an
# outcome's probability has been met.
_convolved(::Nothing, masses, fixed) = masses
_convolved(p::Real, masses, fixed) = p .* masses
function _convolved(kernel, masses, fixed)
    lags = something(fixed, length(kernel) + length(masses) - 1)
    return ComposableRecurrences.delay_masses((kernel, masses), lags)
end

# --- the mass past the fixed lags -------------------------------------------

# Walk `d` to its events and ends, and throw when an event leaves out more
# than `cutoff` of its mass past the fixed lags.
function _checked_walk(d, at, rule)
    events, ends = _walk(d, at, rule)
    _check_left_out(d, at, events, rule)
    return events, ends
end

# The whole mass of each event comes from a second walk, whose kernels are
# single numbers: each delay's whole mass. It decides only whether to throw, so
# it carries no derivative.
struct _MassRule{R}
    own::R
end
function _after(at::_Reached, l, rule::_MassRule)
    mass = _whole_mass(l, rule.own)
    return _Reached((), something(at.kernel, 1.0) * mass)
end
# A delay's whole mass, from its distribution function at infinity when its
# masses are that function censored. Its masses on lags of its own would sum to
# the same, less at most a tenth of `cutoff`, but a wide delay has too many:
# LogNormal(5, 4) has 428,613,417. A point, or a leaf with masses of its own,
# sums its masses on its own lags, as its masses need not add up to its
# distribution function. The function is read on the law with plain parameters,
# as it may have no method for an AD number, and the value is only compared, so
# a gradient never sees it.
function _whole_mass(l, own)
    plain = ComposedDistributions._point_mass(l) === nothing &&
        !_has_own_masses(l)
    plain || return _plain_sum(_link_vector(l, own))
    law = EpiAwareADTools.primal_distribution(l)
    return Float64(ComposedDistributions._break_value(cdf(law, Inf)))
end
_whole_mass(l::Shared, own) = _whole_mass(l.dist, own)
# A cause of a race reaches the share of races it wins, its distribution
# function at infinity. That share is an integral of each cause's density, so a
# race with a cause that has none sums the masses as before.
function _whole_mass(l::_HazardCauseDelay, own)
    any(ComposedDistributions._has_no_density, l.node.delays) &&
        return _plain_sum(_link_vector(l, own))
    law = EpiAwareADTools.primal_distribution(l)
    return Float64(ComposedDistributions._break_value(cdf(law, Inf)))
end

_check_left_out(d, at, events, ::_LagRule{Nothing}) = nothing
_check_left_out(d, at, events, ::_LagRule{Int, Nothing}) = nothing
function _check_left_out(d, at, events, rule)
    own = _LagRule(nothing, rule.cutoff / 10, rule.width)
    function check()
        wholes, _ = _walk(d, at, _MassRule(own))
        return sum(map((e, whole) -> _left_out(e, whole, rule), events, wholes))
    end
    EpiAwareADTools.nondifferentiable(check)()
    return nothing
end
_left_out(::Nothing, ::Nothing, rule) = 0.0
function _left_out(event, whole, rule)
    total = Float64(ComposedDistributions._break_value(whole.kernel))
    total > 0 || return 0.0
    lost = max(0.0, 1 - _plain_sum(event.kernel) / total)
    lost > rule.cutoff && _throw_left_out(event.links, lost, rule)
    return lost
end
_plain_sum(masses) = sum(ComposedDistributions._break_value, masses)

@noinline function _throw_left_out(links, lost, rule)
    throw(
        ArgumentError(
            "the kernel through $(_describe_links(links)) leaves out " *
                "$(round(lost; sigdigits = 3)) of its mass past lag " *
                "$(rule.fixed - 1), more than cutoff = $(rule.cutoff); give " *
                "a larger max_delay, or cutoff = nothing to leave out what " *
                "lies past it"
        )
    )
end
_describe_links(links) = join(map(_describe_link, links), " then ")
_describe_link(::Nothing) = "an outcome"
_describe_link(l) = sprint(show, l)

_padded_sum(parts::Tuple{Vararg{Real}}) = sum(parts)
function _padded_sum(parts)
    n = maximum(length, parts)
    return sum(p -> [get(p, i, zero(eltype(p))) for i in 1:n], parts)
end

# The place of each event below `d`, as a tuple in `_flat_event_names` order,
# with `nothing` for an event with no delay (a `NoEvent` outcome), and the
# places a following step can start from: one per outcome of a one_of node, or
# `nothing` when there are several at once. Tuples, so the walk is known from
# the tree's type.
function _walk(d, at, rule)
    here = _after(at, d, rule)
    return (here,), (here,)
end

function _walk(d::Sequential, at, rule)
    return _walk_steps(d, d.components, at, rule, 1)
end
# Written out step by step, as a recursion is not inferred when a step is itself
# a race or split with a chain in it.
@generated function _walk_steps(d, steps::Tuple, at, rule, i)
    walked = map(1:fieldcount(steps)) do k
        onward = k == fieldcount(steps) ? :(return (out, ends)) : quote
                ends === nothing &&
                _no_masses(d, "step $(i + $k): " * _AFTER_PARALLEL)
                at = _single(ends, steps[$k], at)
            end
        return quote
            events, ends = _walk(steps[$k], at, rule)
            out = (out..., events...)
            $onward
        end
    end
    return quote
        out = ()
        $(walked...)
    end
end

function _walk(d::Parallel, at, rule)
    outs = map(c -> first(_walk(c, at, rule)), d.components)
    return _concat(outs...), nothing
end
_concat() = ()
_concat(a, rest...) = _joined(a, _concat(rest...))
_joined(a::Tuple, b::Tuple) = (a..., b...)
_joined(a, b) = nothing

# A leaf outcome is one event and a tree outcome adds its own events anchored
# at the outcome's resolution (no extra slot). A `NoEvent` outcome is an event
# with no delay; it is handled here, not as a leaf, so a bare `NoEvent` chain
# step still errors.
function _walk(d::Resolve, at, rule)
    parts = map(d.delays, d.branch_probs) do delay, p
        delay isa NoEvent && return (nothing,), ()
        return _walk(delay, _thinned(at, p), rule)
    end
    return _concat(map(first, parts)...), _concat(map(last, parts)...)
end

function _walk(d::Compete, at, rule)
    parts = _walk_causes(d, at, rule)
    return _concat(map(first, parts)...), _concat(map(last, parts)...)
end
# The events and ends of each cause: its win, and then its later steps.
# Written out for each cause, since what is returned differs in type by cause.
@generated function _walk_causes(d::Compete, at, rule)
    causes = eachindex(ComposedDistributions._node_names(d))
    walked = map(causes) do k
        won = :(_after(at, _HazardCauseDelay(race, $k), rule))
        return :(_walk_later(d.delays[$k], $won, rule))
    end
    return quote
        race = _first_race(d)
        return ($(walked...),)
    end
end
_walk_later(c, won, rule) = (won,), (won,)
function _walk_later(c::Sequential, won, rule)
    later = ComposedDistributions._later_steps(c)
    isempty(later) && return (won,), (won,)
    out, ends = _walk_steps(c, later, won, rule, 2)
    return (won, out...), ends
end

_walk(d::Choose, at, rule) = _no_masses(d, _CHOOSE_WHY)

# The start of the step after `d`: whichever outcome of a one_of node
# happened, so its kernel is the sum of theirs.
_single(ends::Tuple{_Reached}, d, at) = first(ends)
_single(::Tuple{}, d, at) = _Reached((at.links..., d), 0.0)
function _single(ends::Tuple, d, at)
    kernel = _padded_sum(map(e -> e.kernel, ends))
    return _Reached((at.links..., d), kernel)
end

# The kernel to the last event of a delay or tree.
function _kernel(d, rule)
    _, ends = _checked_walk(d, _ORIGIN, rule)
    ends === nothing &&
        _no_masses(d, "it has several endpoints, and one is needed here")
    return _single(ends, d, _ORIGIN).kernel
end

# --- (iii) a branching process ---------------------------------------------

# The renewal equation of the expected births: kernel
# `E[offspring]` times the `:birth` masses, then the ancestors, then each
# individual's course on the arrivals.
function ComposedDistributions._branching_expectation(
        b::Branching; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    rule = _lag_rule(max_delay, cutoff, width)
    return _with_course(
        (;
            birth = _renewal(_birth_kernel(b, rule)),
            seeds = _Ancestors(_seeds(b.seeds), width),
        ), _course_convolutions(b.course, rule)
    )
end
# With groups, a stratum for each: a kernel by the group of the parent, and
# the group of the child drawn by the coupling.
function ComposedDistributions._branching_expectation(
        b::GroupedBranching; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    rule = _lag_rule(max_delay, cutoff, width)
    kernels = map(law -> _birth_kernel(law, rule), b.laws)
    foreach(_check_length, kernels)
    courses = map(law -> _course_convolutions(law.course, rule), b.laws)
    rows(parts) = PerStratum(map(collect, parts))
    seeds = _Ancestors(_seeds(first(b.laws).seeds), width)
    names = keys(first(courses))
    return _with_course(
        (;
            birth = Recurrence(
                rows(map(k -> k[2:end], kernels));
                same_day = PerStratum(map(first, kernels)),
                coupling = _group_shares(b)[:, 1:(end - 1)],
                modifiers = b.sizes === nothing ? () :
                    (Depletion(PerStratum(b.sizes)),)
            ),
            seeds = n -> b.start .* transpose(seeds(n)),
        ), NamedTuple{names}(
            map(names) do name
                Convolution(rows(map(c -> c[name].kernel, courses)))
            end
        )
    )
end
# With moves too, a kernel for each pair of groups: the births in group `i` from
# a parent born in group `j` at each time after its birth, wherever it is then.
# The rest does not depend on where anyone goes.
function ComposedDistributions._branching_expectation(
        b::MovingBranching; max_delay = nothing, cutoff = 1.0e-3, width = 1
    )
    (; laws) = b.groups
    any(law -> has_varying(law.child), laws) && throw(
        ArgumentError(
            "a child that reads one of its parent's events has no " *
                "expected-value lowering with `moves`; draw trees with " *
                "`rand` and average them instead"
        )
    )
    _steps_differ(laws) && throw(
        ArgumentError(
            "a chain as the `course` of each group has no expected-value " *
                "lowering with `moves`, as each step depends on where its " *
                "individual is; draw trees with `rand` and average them " *
                "instead"
        )
    )
    rule = _lag_rule(max_delay, cutoff, width)
    ops = ComposedDistributions._branching_expectation(
        b.groups; max_delay, cutoff, width
    )
    lags = maximum(law -> length(_birth_kernel(law, rule)), laws)
    kernels = _moving_kernels(b, lags, float(width))
    pairs = [
        (kernels[:, i, j],)
            for i in axes(kernels, 2), j in axes(kernels, 3)
    ]
    return merge(ops, (; birth = Recurrence(Pairwise(pairs); lags)))
end
# `E[offspring]` times the masses of a birth.
function _birth_kernel(b, rule)
    _check_no_parent(b.course)
    masses = has_varying(b.child) ? _averaged_births(b, rule) :
        _birth_masses(b.child, rule)
    return mean(b.offspring) .* masses
end
function _with_course(ours, course)
    ops = merge(ours, course)
    length(ops) == length(ours) + length(course) || throw(
        ArgumentError(
            "`birth` and `seeds` name the births and the ancestors, so no " *
                "event of the course can have either name; got " *
                "$(keys(course))"
        )
    )
    return ops
end

# The expected number of ancestors on each of the first `n` lags.
struct _Ancestors{S, W}
    seeds::S
    width::W
end
_seeds(::Nothing) = [0.0]
_seeds(times::AbstractVector) = times
function _seeds(gap)
    has_varying(gap) && throw(
        ArgumentError(
            "a gap between ancestors that changes over time has no fixed " *
                "kernel; build the branching without `seeds` and pass the " *
                "expected ancestors on each lag to the recurrence's `add`"
        )
    )
    _check_fixed(gap)
    return gap
end

function (a::_Ancestors{<:AbstractVector})(n::Integer)
    lag(t) = floor(Int, ComposedDistributions._break_value(t) / a.width) + 1
    counts = zeros(n)
    for t in a.seeds
        t >= 0 || throw(ArgumentError("an ancestor arrives at $t, before 0"))
        lag(t) <= n && (counts[lag(t)] += 1)
    end
    return counts
end
# The first gap starts at exactly time 0, and each later one on the lag of the
# arrival before it.
function (a::_Ancestors)(n::Integer)
    w = float(a.width)
    first_gap = [
        ComposedDistributions._mass_in(a.seeds, i * w, (i + 1) * w)
            for i in 0:(n - 1)
    ]
    masses = _link_vector(a.seeds, _LagRule(max(n, 2), nothing, a.width))
    return _renewal(masses)(ones(n); history = [0.0], add = first_gap)
end

# When a course reads its parent's, no two generations are alike, so the births
# follow no one recurrence.
_check_no_parent(::Nothing) = nothing
function _check_no_parent(course)
    has_varying(course) && throw(
        ArgumentError(
            "a course that reads its parent's course has no expected-value " *
                "lowering: each generation's course depends on the one " *
                "before, so no single recurrence gives the births; draw " *
                "trees with `rand` and average them instead"
        )
    )
    return nothing
end

# The masses of a birth through a child that reads one of its parent's events.
function _averaged_births(b, rule)
    read = b.parent_events.child
    events = unique(values(read))
    length(read) == 1 || throw(
        ArgumentError(
            "a child that reads more than one of its parent's events has no " *
                "expected-value lowering, as it would be an average over " *
                "them together; got $(join(repr.(events), ", "))"
        )
    )
    event = only(values(read))
    place = _birth_place(b.child)
    race, later = _birth_race(b.child, place)
    function masses(lags)
        births = ComposedDistributions._parent_masses(
            race, place, b.course, event, float(rule.width), lags
        )
        isempty(later) && return births
        return _link_masses((births, later...), lags, rule.width)
    end
    enough() = Float64(_enough_lags(masses, rule))
    rule.fixed === nothing &&
        return masses(Int(EpiAwareADTools.nondifferentiable(enough)()))
    kernel = masses(rule.fixed)
    rule.cutoff === nothing && return kernel
    lost() = _lost_births(masses, kernel, rule)::Float64
    EpiAwareADTools.nondifferentiable(lost)()
    return kernel
end
# A race is between the causes' first steps. When the birth ends a chain its
# later steps follow the win, and are the same whatever the event.
_birth_race(c, place) = c, ()
function _birth_race(c::Compete, ::Val{i}) where {i}
    later = _later_links(c.delays[i])
    any(has_varying, later) && throw(
        ArgumentError(
            "a birth at the end of a chain whose later steps read an event " *
                "of the parent has no expected-value lowering; let the first " *
                "step read it, or draw trees with `rand` and average them"
        )
    )
    return ComposedDistributions._first_steps(c), later
end
# The birth's place among the outcomes, read from the type.
@generated function _birth_place(c::AbstractOneOf)
    i = findfirst(==(:birth), ComposedDistributions._node_names(c))
    i === nothing && return :(_throw_no_birth(component_names(c)))
    return :(Val($i))
end
_birth_place(c) = Val(1)

# The lags that hold all but `cutoff` of the births, from twice as many each
# time until the second half adds a tenth of that.
function _long_births(masses, cutoff)
    lags = 32
    while true
        values = map(ComposedDistributions._break_value, masses(2lags))
        total = sum(values)
        rest = sum(@view values[(lags + 1):end])
        rest <= cutoff / 10 * total && return values, total
        lags > 4096 && throw(
            ArgumentError(
                "the births of this child spread over more than $(2lags) " *
                    "lags; give a `max_delay`"
            )
        )
        lags *= 2
    end
    return
end
function _enough_lags(masses, rule)
    values, total = _long_births(masses, rule.cutoff)
    total > 0 || return 2
    held = cumsum(values)
    return max(2, findfirst(>=((1 - rule.cutoff) * total), held))
end
function _lost_births(masses, kernel, rule)
    _, total = _long_births(masses, rule.cutoff)
    total > 0 || return 0.0
    lost = max(0.0, 1 - _plain_sum(kernel) / total)
    lost > rule.cutoff && throw(
        ArgumentError(
            "the births leave out $(round(lost; sigdigits = 3)) of their " *
                "mass past lag $(rule.fixed - 1), more than cutoff = " *
                "$(rule.cutoff); give a larger max_delay, or cutoff = " *
                "nothing to leave out what lies past it"
        )
    )
    return lost
end

# The masses, lag 0 first, of a birth through one potential child.
_birth_masses(c, rule) = _kernel(c, rule)
function _birth_masses(c::AbstractOneOf, rule)
    ops = _convolutions(c, rule)
    haskey(ops, :birth) || _throw_no_birth(keys(ops))
    return ops.birth.kernel
end

@noinline function _throw_no_birth(outcomes)
    throw(
        ArgumentError(
            "a branching child needs a `:birth` outcome; got $outcomes"
        )
    )
end

# A recurrence runs from lag 1, with the lag-0 mass as its same-day weight.
# The weight is always given, even when it is zero, so the recurrence has one
# type whatever the parameters.
function _renewal(k)
    _check_length(k)
    return Recurrence(k[2:end]; same_day = k[1])
end

_check_length(k) = length(k) > 1 || throw(
    ArgumentError("the transmission kernel holds no lag after lag 0")
)

_course_convolutions(::Nothing, rule) = (;)
function _course_convolutions(course, rule)
    return (; course = Convolution(_kernel(course, rule)))
end
function _course_convolutions(
        course::Union{Sequential, Parallel, AbstractOneOf}, rule
    )
    return _convolutions(course, rule)
end

end # module ComposedDistributionsComposableRecurrencesExt
