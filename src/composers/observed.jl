@doc """

The univariate scalar a downstream observation observes for a composer.

An observation model observes one quantity, so lowering a composer first reduces
it to that quantity:

- a `Convolved` or [`Resolve`](@ref) is already univariate (the
  observed sum, resp. the marginal time-to-resolution) and is returned
  unchanged;
- a [`Sequential`](@ref) chain's observed quantity is the total elapsed time
  from origin to the terminal event, the convolution of its steps, returned as
  a `Convolved`.

A chain step that may never fire (a [`Resolve`](@ref) with a no-event branch)
makes the total defective: its `cdf` rises to
[`occurrence_probability`](@ref)`(seq)`, the product of the steps' occurrence
probabilities, and the rest is mass that never arrives.
Ask `occurrence_probability(seq) < 1` to know this before collapsing.

A [`Parallel`](@ref) has several independent endpoints and so no single observed
scalar; it is not lowered here.

# Examples
```jldoctest
using ComposedDistributions, Distributions

seq = sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
od = observed_distribution(seq)
nameof(typeof(od)), length(od.components)

# output

(:Convolved, 2)
```

# See also
- `convolved`: the chain-step convolution
"""
observed_distribution(d) = d

function observed_distribution(d::Sequential)
    # Structural errors (a Parallel step) first: they name the real
    # obstruction, which realising would not remove.
    leaves = _observed_leaves(d.components)
    # An uncertain leaf's template density/cdf is not the marginal, so the lazy
    # convolved total it would feed is not the observed quantity; fail here with
    # guidance rather than silently convolving the template values.
    has_uncertain(d) && throw(
        ArgumentError(
            "cannot collapse a chain with uncertain leaves to its " *
                "observed convolved total; pin the parameters with " *
                "`update(tree, params)` to collapse each uncertain leaf to " *
                "its concrete template first"
        )
    )
    has_varying(d) && _unresolved_varying_error(d, observed_distribution)
    return length(leaves) == 1 ? only(leaves) : convolved(leaves)
end

# A `Parallel` has several independent observed endpoints and so no single
# observed scalar to lower to; name the branches as the way forward.
function observed_distribution(::Parallel)
    throw(
        ArgumentError(
            "a Parallel has several independent observed endpoints and " *
                "no single observed scalar; lower each branch, e.g. " *
                "`observed_distribution(event(d, name))`"
        )
    )
end

# A `Choose`'s observed quantity depends on the data-selected alternative, so it
# has no single lowering; direct the caller to the chosen alternative.
function observed_distribution(::Choose)
    throw(
        ArgumentError(
            "a Choose's observed quantity depends on the data-selected " *
                "alternative; lower the chosen alternative, e.g. " *
                "`observed_distribution(event(d, :index))`"
        )
    )
end

# A `Sequential` chain collapses to its observed convolved total, so `convolved`
# accepts the chain directly (the same collapse as `observed_distribution`,
# extending the ConvolvedDistributions verb to a composed stack).
function ConvolvedDistributions.convolved(d::Sequential)
    return observed_distribution(d)
end

# The time a chain takes in all.
for f in (:cdf, :logcdf, :ccdf, :logccdf)
    @eval $f(d::Sequential, x::Real) = $f(observed_distribution(d), x)
end
# The quantile of a chain is that of its total: the one leaf of a one-step
# chain, or a sum, whose cdf is inverted as a one_of node's is.
quantile(d::Sequential, p::Real) = _total_quantile(observed_distribution(d), p)
_total_quantile(d, p::Real) = quantile(d, p)
function _total_quantile(d::Convolved, p::Real)
    return _chosen_again(_searched_quantile, d, _one_of_quantile, p)
end

# Flatten a composer's components to the leaves whose sum is the chain's
# terminal time. A nested `Sequential` contributes its own steps; a nested
# `Parallel` has no single terminal time, so a chain step that is itself a
# `Parallel` cannot be collapsed and is rejected with a clear message. The
# accumulator is untyped so a duck-typed leaf (which need not subtype
# `UnivariateDistribution`) can be pushed, then `map(identity, ...)` narrows the
# element type on the way out: a chain of plain distributions must come back as
# a distribution vector to reach `convolved`'s
# `AbstractVector{<:UnivariateDistribution}` method.
# The chain's leaves in order, as a tuple, so the collapsed total keeps its
# concrete type.
_observed_leaves(components::Tuple) = _flat_leaves(components...)
_flat_leaves() = ()
_flat_leaves(c, rest...) = (_leaf_parts(c)..., _flat_leaves(rest...)...)
_leaf_parts(c) = (c,)
_leaf_parts(c::Sequential) = _observed_leaves(c.components)
function _leaf_parts(::Parallel)
    throw(
        ArgumentError(
            "cannot collapse a Sequential chain whose step is a Parallel " *
                "to a single observed time; censor the Parallel's branches " *
                "instead"
        )
    )
end

# --- occurrence probability of a tree ---------------------------------------
#
# `occurrence_probability` is ConvolvedDistributions' shared generic, whose
# fallback (1.0) is right for a plain delay but not for a tree holding a
# no-event outcome. A chain's terminal event occurs only if every step's does,
# so it is the product over the steps; a tree with several endpoints has no
# single one.
occurrence_probability(::NoEvent) = 0.0
function occurrence_probability(d::Sequential)
    return prod(occurrence_probability, d.components)
end
function occurrence_probability(d::Union{Parallel, Choose})
    throw(
        ArgumentError(
            "a $(nameof(typeof(d))) has several endpoints and no single " *
                "occurrence probability; ask each branch, e.g. " *
                "`occurrence_probability(event(d, name))`"
        )
    )
end

# --- the observed time a whole-tree censoring or truncation acts on -----------
#
# `truncated`, `censored`, `primary_censored` and `interval_censored` act on a
# single observed time. A tree has one when it has a single endpoint: a chain's
# total, or the time a `Resolve`/`Compete` resolves. The tree is lowered to that
# time and the verb is applied to it, so the outcome label and intermediate
# events are not kept. A tree that may end with no event lowers to a defective
# time, whose cdf tops out at its occurrence probability. A tree with an
# uncertain or varying leaf is kept as a tree, behind `_LoweredTime`, until it
# is resolved or instantiated.

# A Resolve or Compete's time to its outcome, as a plain univariate law. When
# the node may end with no event the law is defective and a draw is `missing`.
struct _OneOfTime{C <: AbstractOneOf} <: UnivariateDistribution{Continuous}
    node::C
end

for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf)
    @eval $f(d::_OneOfTime, x::Real) = $f(d.node, x)
end
quantile(d::_OneOfTime, p::Real) = quantile(d.node, p)
occurrence_probability(d::_OneOfTime) = occurrence_probability(d.node)
function minimum(d::_OneOfTime)
    return minimum(minimum(c) for c in d.node.delays if !_is_no_event(c))
end
function maximum(d::_OneOfTime)
    return maximum(maximum(c) for c in d.node.delays if !_is_no_event(c))
end
insupport(d::_OneOfTime, x::Real) = minimum(d) <= x <= maximum(d)
function Base.rand(rng::AbstractRNG, d::_OneOfTime)
    return _one_of_marginal_rand(rng, d.node)
end

# A chain's total time when a step may not occur. The law is the convolution of
# the steps; wrapping it lets a truncated or censored draw handle the `missing`
# a never-occurring step gives.
struct _DefectiveTime{D <: UnivariateDistribution} <:
    UnivariateDistribution{Continuous}
    law::D
end
for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile, :insupport)
    @eval $f(d::_DefectiveTime, x::Real) = $f(d.law, x)
end
minimum(d::_DefectiveTime) = minimum(d.law)
maximum(d::_DefectiveTime) = maximum(d.law)
occurrence_probability(d::_DefectiveTime) = occurrence_probability(d.law)
Base.rand(rng::AbstractRNG, d::_DefectiveTime) = rand(rng, d.law)

const _MayNotOccur = Union{_OneOfTime, _DefectiveTime}

# Truncation conditions on the event happening within the bounds, so it divides
# by the mass between them and leaves out an event that never happens.
function Distributions.truncated(
        d::_MayNotOccur, l::T, u::T
    ) where {T <: Real}
    l <= u || throw(ArgumentError("the lower bound $l is above the upper $u"))
    return _truncated_time(d, l, u)
end
function Distributions.truncated(d::_MayNotOccur, l::Real, ::Nothing)
    return _truncated_time(d, l, nothing)
end
function Distributions.truncated(d::_MayNotOccur, ::Nothing, u::Real)
    return _truncated_time(d, nothing, u)
end

function _truncated_time(d, l, u)
    total = log(occurrence_probability(d))
    below = l === nothing ? oftype(total, -Inf) : logcdf(d, l)
    upto = u === nothing ? total : logcdf(d, u)
    # Each difference is taken in the tail where its terms are small.
    mass = if l === nothing
        upto
    elseif below < total - log(2)
        logsubexp(upto, below)
    elseif u === nothing
        _log_happens_after(d, l)
    else
        logsubexp(_log_happens_after(d, l), _log_happens_after(d, u))
    end
    isfinite(mass) || throw(
        ArgumentError(
            "the event has no probability between the truncation bounds " *
                "$l and $u"
        )
    )
    fields = promote(below, exp(below), exp(upto), exp(mass), mass)
    T = promote_type(eltype(fields), map(_bound_type, (l, u))...)
    return Truncated(d, _bound(T, l), _bound(T, u), map(T, fields)...)
end
_bound_type(::Nothing) = Union{}
_bound_type(x) = typeof(x)
_bound(::Type, ::Nothing) = nothing
_bound(::Type{T}, x) where {T} = T(x)

# The log probability that the event happens, but later than `x`.
function _log_happens_after(d::_OneOfTime{<:Resolve}, x::Real)
    c = d.node
    logs = map(c.delays) do delay
        _is_no_event(delay) ? -Inf : _log_happens_after(delay, x)
    end
    return _log_weighted_sum(c.branch_probs, logs)
end
_log_happens_after(d::_OneOfTime, x::Real) = _log_happens_after(d.node, x)
function _log_happens_after(d, x::Real)
    never = 1 - occurrence_probability(d)
    later = logccdf_ad_safe(d, x)
    return never > 0 ? logsubexp(later, log(never)) : later
end

# A draw inverts the survival (or the cdf, below the median) between the
# bounds by bisection, so it works however far out the bounds are. It is not
# `cdf_bracket_quantile`, whose survival counts an event that never happens and
# so stops falling far out.
function Base.rand(rng::AbstractRNG, d::Truncated{<:_OneOfTime})
    v = log(rand(rng))
    law = d.untruncated
    # The log probability that the event happens after the draw, or before it.
    late = d.loglcdf > log(occurrence_probability(law)) - log(2)
    edge = late ? d.upper : d.lower
    rest = if edge === nothing
        -Inf
    else
        late ? _log_happens_after(law, edge) : d.loglcdf
    end
    target = logaddexp(v + d.logtp, rest)
    lo = something(d.lower, float(minimum(law)))
    hi = something(d.upper, float(maximum(law)))
    before = late ? x -> _log_happens_after(law, x) > target :
        x -> logcdf(law, x) < target
    if !isfinite(hi)
        step = one(lo)
        while before(lo + step)
            step *= 2
        end
        hi = lo + step
    end
    # Enough halvings to bring any finite bracket to adjacent floats.
    for _ in 1:100
        mid = (lo + hi) / 2
        lo < mid < hi || break
        before(mid) ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end
# A chain's draw is redrawn until its event happens within the bounds.
function Base.rand(rng::AbstractRNG, d::Truncated{<:_DefectiveTime})
    lo = something(d.lower, -Inf)
    hi = something(d.upper, Inf)
    while true
        x = rand(rng, d.untruncated)
        ismissing(x) && continue
        lo <= x <= hi && return x
    end
    return
end
# An event that never happens lies beyond every upper bound, so censoring
# reports it there (or as `missing` with none).
function Base.rand(rng::AbstractRNG, d::Distributions.Censored{<:_MayNotOccur})
    x = rand(rng, d.uncensored)
    ismissing(x) && return d.upper === nothing ? missing : d.upper
    lo = something(d.lower, -Inf)
    hi = something(d.upper, Inf)
    return clamp(x, lo, hi)
end

# The observed time of a concrete tree.
function _scalar_time(d::Sequential, ::String)
    law = observed_distribution(d)
    return occurrence_probability(d) < 1 ? _DefectiveTime(law) : law
end
_scalar_time(d::AbstractOneOf, ::String) = _OneOfTime(d)
function _scalar_time(d::AbstractComposedDistribution, verb::String)
    return _throw_no_single_time(d, verb)
end

# Whether a tree has a single observed time, by its shape alone.
function _check_single_time(d::Sequential, verb::String)
    _observed_leaves(d.components)
    return nothing
end
_check_single_time(::AbstractOneOf, ::String) = nothing
function _check_single_time(d::AbstractComposedDistribution, verb::String)
    return _throw_no_single_time(d, verb)
end

@noinline function _throw_no_single_time(d, verb::String)
    throw(
        ArgumentError(
            "$verb(...) acts on a single observed time, and a " *
                "$(nameof(typeof(d))) has several endpoints or a " *
                "data-selected one. Apply $verb to a leaf delay, to one " *
                "branch (`event(tree, name)`), or score event-time records " *
                "with `truncated(tree; on = event)` for a selection on one " *
                "event"
        )
    )
end

# Lower a tree to its observed time and apply `wrap` to it. A tree with an
# uncertain or varying leaf is kept as a tree until it is resolved.
function _lower(d::AbstractComposedDistribution, wrap, verb::String)
    _check_single_time(d, verb)
    if has_uncertain(d) || has_varying(d)
        return _LoweredTime(d, wrap, verb)
    end
    return wrap(_scalar_time(d, verb))
end

# A whole-tree censoring or truncation of a tree that still has an uncertain or
# varying leaf. Resolving the tree (`update`) or instantiating it at a context
# (`instantiate`) lowers it. A draw resolves the uncertain leaves afresh (with
# tied leaves drawn once), then draws the lowered time. Scoring it is an error,
# as for the leaf itself.
struct _LoweredTime{T, F} <: UnivariateDistribution{Continuous}
    tree::T
    wrap::F
    verb::String
end

has_uncertain(d::_LoweredTime) = has_uncertain(d.tree)
has_varying(d::_LoweredTime) = has_varying(d.tree)
function instantiate(d::_LoweredTime, ctx::AbstractContext)
    return _lower(instantiate(d.tree, ctx), d.wrap, d.verb)
end
function update(d::_LoweredTime, params::NamedTuple)
    return _lower(update(d.tree, params), d.wrap, d.verb)
end
function update(d::_LoweredTime, x::AbstractVector)
    return _lower(update(d.tree, x), d.wrap, d.verb)
end

# Truncating or censoring it again is applied after what is there already, once
# the tree is resolved. One method per Distributions signature, so that none is
# ambiguous with it.
function _lower(d::_LoweredTime, wrap, verb::String)
    return _LoweredTime(d.tree, x -> wrap(d.wrap(x)), verb)
end
for verb in (:truncated, :censored)
    name = String(verb)
    @eval function Distributions.$verb(
            d::_LoweredTime, l::T, u::T
        ) where {T <: Real}
        return _lower(d, x -> $verb(x, l, u), $name)
    end
    for (L, U) in (
            (Real, Real), (Nothing, Real), (Real, Nothing), (Nothing, Nothing),
        )
        @eval function Distributions.$verb(d::_LoweredTime, l::$L, u::$U)
            return _lower(d, x -> $verb(x, l, u), $name)
        end
    end
end

function _unresolved_time(d::_LoweredTime, f)
    has_varying(d.tree) && _unresolved_varying_error(d.tree, f)
    throw(
        ArgumentError(
            "$(d.verb)(...) of a tree with an uncertain leaf has no $f " *
                "until the leaf is resolved; resolve the tree with " *
                "`update(tree, params)`, then apply $(d.verb)"
        )
    )
end
for f in (:pdf, :logpdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile, :insupport)
    @eval $f(d::_LoweredTime, ::Real) = _unresolved_time(d, $f)
end
for f in (:mean, :var, :std, :minimum, :maximum)
    @eval $f(d::_LoweredTime) = _unresolved_time(d, $f)
end
function Base.rand(rng::AbstractRNG, d::_LoweredTime)
    has_varying(d.tree) && _unresolved_varying_error(d.tree, rand)
    tree = _draw_concrete(rng, d.tree, Dict{Symbol, Any}())
    return rand(rng, d.wrap(_scalar_time(tree, d.verb)))
end

@doc """

    draw_priors([rng], d)

The same tree, or law of a tree, with a draw from its prior in place of each
parameter that has one.

Each prior is drawn once, however many places a [`shared`](@ref) leaf or a
[`pool`](@ref) puts it in.
`rand(draw_priors(tree), 100)` is then 100 people with the same parameters, as
in one study, where `rand(tree, 100)` is 100 people who each have their own.

# Arguments
- `rng`: a random number generator.
- `d`: a tree, a delay or a [`branching`](@ref) law.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: draw_priors

tree = @uncertain sequential(
    :onset_admit => Normal(mu ~ Normal(20.0, 5.0), sigma = 0.1),
    :admit_death => Gamma(2.0, 4.0)
)
study = draw_priors(Xoshiro(1), tree)
spread(x) = maximum(x.onset_admit) - minimum(x.onset_admit)
spread(rand(Xoshiro(2), study, 100)) < 1 < spread(rand(Xoshiro(2), tree, 100))

# output

true
```

See also: [`uncertain`](@ref), [`has_uncertain`](@ref)
"""
draw_priors(d) = draw_priors(default_rng(), d)
function draw_priors(rng::AbstractRNG, d)
    drawn = _with_drawn_priors(rng, d)
    has_uncertain(drawn) && throw(
        ArgumentError(
            "a prior inside a `varying` leaf cannot be drawn before the leaf " *
                "is known; use `instantiate` first"
        )
    )
    return drawn
end

# What a draw of `d` comes from: its parameters are drawn first, by name, and
# then its events from them.
function _with_drawn_priors(rng::AbstractRNG, d)
    return has_uncertain(d) ? _draw_concrete(rng, d, Dict{Symbol, Any}()) : d
end

# One draw of a tree's uncertain parameters: each uncertain leaf (and each
# uncertain branch-probability simplex) is replaced by a concrete draw. A tied
# leaf, and the population of a pool, is drawn once for every place it appears;
# `memo` holds those by name.
function _draw_concrete(rng::AbstractRNG, d::AbstractComposedDistribution, memo)
    draw = c -> _draw_concrete(rng, c, memo)
    return node_rebuild(d, map(draw, node_children(d)))
end
function _draw_concrete(rng::AbstractRNG, c::Resolve, memo)
    _check_branch_probs_resolved(c)
    delays = map(x -> _draw_concrete(rng, x, memo), c.delays)
    prior = c.branch_prob_prior
    probs = prior === nothing ? c.branch_probs : Tuple(rand(rng, prior))
    return Resolve(component_names(c), delays, probs, nothing)
end
function _draw_concrete(rng::AbstractRNG, u::Uncertain, memo)
    _check_priors_chosen(u)
    return _uncertain_leaf(
        u.template, map(s -> _draw_parameter(rng, s, memo), u.specs)
    )
end
_draw_parameter(rng, prior, memo) = rand(rng, prior)
function _draw_parameter(rng, p::Pool{group}, memo) where {group}
    population = get!(memo, group) do
        return _draw_concrete(rng, p.population, memo)
    end
    return rand(rng, population)
end
function _draw_concrete(rng::AbstractRNG, d::Shared{tag}, memo) where {tag}
    return get!(() -> Shared{tag}(_draw_concrete(rng, d.dist, memo)), memo, tag)
end
_draw_concrete(::AbstractRNG, d, memo) = d
