# The law of a one-of node's outcome time, given that a named outcome happens.

# The time to outcome `cause` of a Resolve or Compete, given that this outcome
# happens. `law` is the outcome's sub-density on the node's time axis (its mass
# is `mass`, the probability that the outcome happens), so the conditional law
# is `law` divided by `mass`. For a tree `cause` numbers its events.
struct _OutcomeTime{N, L, P <: Real} <:
    UnivariateDistribution{Continuous}
    node::N
    cause::Int
    law::L
    mass::P
end

@doc """

The law of the time to a named outcome, given that it happens.

For a [`Compete`](@ref) race this is the law of the winning time given that
cause `name` wins: the cause's sub-density `f_name(t) ∏_{k ≠ name} S_k(t)`
divided by its winning probability `probs(node)[name]`. In a transmission
model racing transmission against isolation, it is the realised generation
time: the transmission times that happen before isolation.

For a [`Resolve`](@ref) node it is the outcome's own delay, given that the
outcome happens: a defective delay (one that may not occur) is divided by its
occurrence probability.

For a [`Sequential`](@ref) or [`Parallel`](@ref) tree it is the time from the
tree's first event, so it adds the steps before the node.

The result is a `UnivariateDistribution` with `pdf`, `logpdf`, `cdf`, `ccdf`,
`quantile` and `rand`. A draw from a race resolves the race until `name` wins.
For an outcome that is a chain it is the time to the end of the chain, or to one of its events.
A [`NoEvent`](@ref) outcome has no time, so asking for it is an error.

# Arguments
- `node`: a [`Compete`](@ref) or [`Resolve`](@ref) node, or a tree with one.
- `name`: the outcome's name, or an event of an outcome that is a chain.

# Examples
```jldoctest
using ComposedDistributions, Distributions

race = compete(:transmit => Gamma(2.5, 2.0), :isolate => Gamma(3.0, 1.0))
gt = outcome_time(race, :transmit)
round(cdf(gt, Inf); digits = 6)

# output

1.0
```

The time from onset to death, for those who die:

```jldoctest
using ComposedDistributions, Distributions

pathway = sequential(
    :onset_admit => Gamma(2.0, 1.0),
    :admit_outcome => resolve(
        :death => Gamma(3.0, 2.0), :discharge => Gamma(4.0, 2.0);
        share = (; death = 0.2)
    )
)
mean(outcome_time(pathway, :death))

# output

8.0
```

# See also
- `Distributions.probs`: the probability of each outcome.
- [`event`](@ref): an outcome's latent delay, before the race.
"""
@inline function outcome_time(node::AbstractOneOf, name::Symbol)
    k = findfirst(==(name), component_names(node))
    k === nothing || return _outcome_time(node, k)
    # The name of one event of an outcome that is a chain.
    event = findfirst(==(name), Base.tail(_flat_event_names(node)))
    place = event === nothing ? nothing : _outcome_step(typeof(node), event)
    place === nothing && throw(
        ArgumentError(
            "$(repr(name)) is not an outcome of this node; its outcomes are " *
                "$(collect(component_names(node)))"
        )
    )
    return _outcome_time(node, Val(first(place)), Val(last(place)))
end

# The time to one step of an outcome, as if it ended there.
@inline _outcome_time(c::AbstractOneOf, outcome::Val{k}, step::Val) where {k} =
    _outcome_time(_cut_short(c, outcome, step), k)
@generated function _cut_short(
        c::AbstractOneOf, ::Val{k}, ::Val{step}
    ) where {k, step}
    outcomes = _outcome_types(c)
    chain = outcomes[k]
    chain <: Sequential && step < length(_child_types(chain)) || return :c
    steps = [:(c.delays[$k].components[$i]) for i in 1:step]
    cut = :(Sequential{$(_node_names(chain)[1:step])}(($(steps...),)))
    delays = [i == k ? cut : :(c.delays[$i]) for i in eachindex(outcomes)]
    return :(_with_delays(c, ($(delays...),)))
end
_with_delays(::Compete{names}, delays) where {names} = Compete{names}(delays)
_with_delays(c::Resolve{names}, delays) where {names} =
    Resolve{names}(delays, c.share, nothing)

function _outcome_time(c::Compete, k::Int)
    if c.delays[k] isa Sequential
        # The race for its first step, and then the others.
        won = _outcome_time(_first_steps(c), k)
        later = _later_steps(c.delays[k])
        isempty(later) && return won
        law = convolved((won, later...))
        chain = Sequential(
            (_first_steps(c), later...), component_names(c.delays[k])
        )
        last_event = length(_flat_event_names(chain))
        return _OutcomeTime(chain, last_event, law, occurrence_probability(law))
    end
    _is_nonterminal(c) && return _outcome_time(_first_steps(c), k)
    _check_no_discrete_cause(c, "`outcome_time`")
    law = _HazardCauseDelay(c, k)
    return _OutcomeTime(c, k, law, occurrence_probability(law))
end

@inline function _outcome_time(c::Resolve, k::Int)
    d = observed_distribution(c.delays[k])
    _is_no_event(d) && throw(
        ArgumentError(
            "outcome $(repr(component_names(c)[k])) is a NoEvent, which " *
                "has no time"
        )
    )
    return _OutcomeTime(c, k, d, occurrence_probability(d))
end

# The outcome's node ends the path to it. A Resolve outcome's own delay is added
# to the steps before it, which keeps a closed form where the sum has one.
@inline outcome_time(tree::Union{Sequential, Parallel}, name::Symbol) =
    _tree_outcome_time(tree, Val(name))
function _tree_outcome_time(tree, name::Val)
    has_uncertain(tree) && throw(
        ArgumentError(
            "cannot read the time to an outcome of a tree with uncertain " *
                "leaves; set the parameters with `update(tree, params)` first"
        )
    )
    has_varying(tree) && _unresolved_varying_error(tree, outcome_time)
    place = _outcome_place(tree, name)
    place === nothing && _throw_not_an_outcome(tree, name)
    steps, outcome, step, k = place
    leaves = _tree_leaves(tree)
    last_step = _outcome_time(leaves[last(steps)], Val(outcome), Val(step))
    before = map(i -> leaves[i], Base.front(steps))
    isempty(before) && return last_step
    law = convolved((before..., _outcome_steps(last_step)...))
    return _OutcomeTime(tree, k, law, occurrence_probability(law))
end
# The numbers of the delays on the way to outcome `name`, its outcome and step
# in its node, and its place among the tree's events. Generated, as Mooncake
# does not run a walk of the type while it compiles.
@generated function _outcome_place(::T, ::Val{name}) where {T, name}
    path = _event_path(T, name)
    path isa _OutcomePath || return nothing
    event = findfirst(==(name), _event_names_of(T))
    return (path.steps, path.outcome, path.step, event)
end
_outcome_time(tree::Union{Sequential, Parallel}, k::Int) =
    outcome_time(tree, _flat_event_names(tree)[k])
# What an outcome's time adds to the steps before its node.
_outcome_steps(d::_OutcomeTime{<:Compete}) = (d,)
_outcome_steps(d::_OutcomeTime{<:Resolve}) = (d.law,)
_outcome_steps(d::_OutcomeTime{<:Sequential}) = Tuple(d.law.components)

@noinline function _throw_not_an_outcome(tree, ::Val{name}) where {name}
    paths = map(n -> n => _event_path(typeof(tree), n), event_names(tree))
    outcomes = [n for (n, path) in paths if path isa _OutcomePath]
    throw(
        ArgumentError(
            "$(repr(name)) is not an outcome of a `resolve` or `compete` " *
                "node that this tree reaches by plain steps; those are " *
                "$outcomes. For the time to any other event use " *
                "`elapsed_between(tree, name)`"
        )
    )
end

pdf(d::_OutcomeTime, x::Real) = exp(logpdf(d, x))
logpdf(d::_OutcomeTime, x::Real) = _step_logpdf(d.law, x) - log(d.mass)
cdf(d::_OutcomeTime, x::Real) = min(cdf_ad_safe(d.law, x) / d.mass, one(d.mass))
logcdf(d::_OutcomeTime, x::Real) = log(cdf(d, x))
ccdf(d::_OutcomeTime, x::Real) = exp(logccdf(d, x))
const _ByItsLaw = Union{Nothing, Resolve, Sequential, Parallel}
function logccdf(d::_OutcomeTime{<:_ByItsLaw}, x::Real)
    return _log_happens_after(d.law, x) - log(d.mass)
end
# The cause's sub-density over the times after `x`, on a window as wide as the
# race's own.
logccdf(d::_OutcomeTime{<:Compete}, x::Real) =
    _chosen_again(_outcome_logccdf, d, x)
function _outcome_logccdf(d::_OutcomeTime{<:Compete}, x::Real)
    c, k = d.node, d.cause
    cdf(d, x) < 0.5 && return log1p(-cdf(d, x))
    _point_mass(c.delays[k]) === nothing || return oftype(log(d.mass), -Inf)
    lo, hi = _hazard_window(c)
    top = min(max(hi, x + (hi - lo)), _hazard_support_ceiling(c))
    x < top || return oftype(log(d.mass), -Inf)
    after = _hazard_panelled_integrate(
        u -> exp(_hazard_cause_logpdf(c, k, u)), float(x), top, c,
        _hazard_starts(c)[k]
    )
    return log(after) - log(d.mass)
end
occurrence_probability(::_OutcomeTime) = 1.0
minimum(d::_OutcomeTime) = minimum(d.law)
maximum(d::_OutcomeTime) = maximum(d.law)
insupport(d::_OutcomeTime, x::Real) = minimum(d) <= x <= maximum(d)

# The mean and variance of the time, given that the outcome happens. A race
# integrates the cause's sub-density over the race's quadrature window; a
# point-mass cause wins only at its point.
mean(d::_OutcomeTime{<:Compete}) = _chosen_again(_outcome_mean, d)
var(d::_OutcomeTime{<:Compete}) = _chosen_again(_outcome_var, d)
function _outcome_mean(d::_OutcomeTime{<:Compete})
    point = _point_mass(d.node.delays[d.cause])
    point === nothing || return float(point)
    return _outcome_moment(identity, d)
end
function _outcome_var(d::_OutcomeTime{<:Compete})
    m = _outcome_mean(d)
    _point_mass(d.node.delays[d.cause]) === nothing || return zero(m)
    return _outcome_moment(u -> (u - m)^2, d)
end
function _outcome_moment(f::F, d::_OutcomeTime{<:Compete}) where {F}
    c, k = d.node, d.cause
    lo, hi = _hazard_window(c)
    total = _hazard_panelled_integrate(
        u -> f(u) * exp(_hazard_cause_logpdf(c, k, u)), lo, hi, c,
        _hazard_starts(c)[k]
    )
    return total / d.mass
end
# Those of a sum are from its parts, each given that it happens.
mean(d::_OutcomeTime{<:Union{Sequential, Parallel}}) =
    sum(p -> mean(_if_it_happens(p)), d.law.components)
var(d::_OutcomeTime{<:Union{Sequential, Parallel}}) =
    sum(p -> var(_if_it_happens(p)), d.law.components)
_if_it_happens(d) = _OutcomeTime(nothing, 1, d, occurrence_probability(d))
# A law that always happens keeps its own.
function mean(d::_OutcomeTime{<:_ByItsLaw})
    occurrence_probability(d.law) == 1 && return mean(d.law)
    return _chosen_again(_survival_mean, d)
end
function var(d::_OutcomeTime{<:_ByItsLaw})
    occurrence_probability(d.law) == 1 && return var(d.law)
    return _chosen_again(_survival_var, d)
end

# The mean of a law on `[lo, ∞)` from its survival, `lo + ∫ S(t) dt`, and the
# variance from `E[(T - lo)²] = 2 ∫ (t - lo) S(t) dt`.
_survival_mean(d) = float(minimum(d)) + _survival_moment(one, d)
_survival_var(d) =
    2 * _survival_moment(identity, d) - _survival_moment(one, d)^2
# `∫ f(t - lo) S(t) dt` over doubling panels until the survival is negligible.
function _survival_moment(f::F, d) where {F}
    lo = float(minimum(d))
    isfinite(lo) || throw(
        ArgumentError(
            "the moments of $(d) need a finite lower support bound"
        )
    )
    # The first panel is on the scale of the law, so short delays are resolved.
    width = one(lo)
    while ccdf(d, lo + width) < 0.5 && lo + width / 2 > lo
        width /= 2
    end
    total, a = zero(lo), lo
    for _ in 1:60
        total += integrate(
            _HAZARD_PANEL_GL, t -> f(t - lo) * ccdf(d, t), a, a + width
        )
        ccdf(d, a + width) < 1.0e-12 && break
        a, width = a + width, 2 * width
    end
    return total
end

# The quantile by bisection on the cdf: the upper bracket doubles until it holds
# the level, and so does the lower one for a law with no earliest time.
quantile(d::_OutcomeTime, p::Real) =
    _chosen_again(_searched_quantile, d, _outcome_quantile, p)
_mass_points(d::_OutcomeTime) = _mass_points(d.node)
function _outcome_quantile(d::_OutcomeTime, p::Real)
    0 <= p <= 1 || throw(DomainError(p, "a quantile level is in [0, 1]"))
    lo = float(minimum(d))
    p == 0 && return lo
    if !isfinite(lo)
        lo = -1.0
        while cdf(d, lo) > p && isfinite(lo)
            lo *= 2
        end
    end
    hi = lo + 1.0
    n = 0
    while cdf(d, hi) < p && n < 200
        hi = lo + 2 * (hi - lo)
        n += 1
    end
    for _ in 1:200
        mid = (lo + hi) / 2
        cdf(d, mid) < p ? (lo = mid) : (hi = mid)
        hi - lo <= 1.0e-10 * max(abs(lo), abs(hi)) && break
    end
    return (lo + hi) / 2
end

# A draw resolves the race until the named cause wins.
function Base.rand(rng::AbstractRNG, d::_OutcomeTime{<:Compete})
    name = component_names(d.node)[d.cause]
    while true
        won, t = _rand_outcome(rng, d.node)
        (won === name && t !== missing) && return t
    end
    return
end

# A draw of the law, redrawn when a defective delay does not occur.
function Base.rand(rng::AbstractRNG, d::_OutcomeTime{<:_ByItsLaw})
    while true
        t = rand(rng, d.law)
        t === missing || return t
    end
    return
end

function Base.show(io::IO, d::_OutcomeTime)
    names = d.node isa AbstractOneOf ? component_names(d.node) :
        _flat_event_names(d.node)
    name = names[d.cause]
    print(io, "outcome_time(", d.node, ", ", repr(name), ")")
    return nothing
end
