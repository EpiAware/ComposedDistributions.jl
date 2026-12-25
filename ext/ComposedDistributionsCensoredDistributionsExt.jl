@doc raw"""
    ComposedDistributionsCensoredDistributionsExt

Makes CensoredDistributions' censoring wrappers (`PrimaryCensored`,
`IntervalCensored`) leaves of a composed tree, through ComposedDistributions'
leaf protocol (`get_dist`, `rewrap_leaf`, `node_attributes`, `from_table`,
`has_varying`, `instantiate`, `set_extra_leaf_params`, `leaf_mean`, `leaf_var`,
`leaf_detail_lines`).

Censoring an `Uncertain` or `Shared` leaf pushes that wrapper outside the
censoring, so the codec sees the estimated or tied parameters directly. The
primary event and solver method of a `PrimaryCensored`, and the boundaries of an
`IntervalCensored`, are static leaf metadata (table attributes).

It reads CensoredDistributions' public accessors only.
"""
module ComposedDistributionsCensoredDistributionsExt

using ComposedDistributions: ComposedDistributions,
    AbstractComposedDistribution, AbstractContext, Shared, Uncertain,
    has_uncertain, has_varying, shared_tag, _lower, _LoweredTime
using CensoredDistributions: CensoredDistributions, IntervalCensored,
    PrimaryCensored, get_dist, get_primary_event, interval_censored,
    interval_width, is_regular_intervals, primary_censored, solver_method,
    PrimaryConditional
using Distributions: support
using Statistics: mean, var

# A primary event is static metadata: it has no slot in the codec.
function _static_primary_event(d::PrimaryCensored)
    pe = get_primary_event(d)
    if has_uncertain(pe) || has_varying(pe) || shared_tag(pe) !== nothing
        throw(
            ArgumentError(
                "a PrimaryCensored leaf with an uncertain, varying or shared " *
                    "primary event is not supported; keep the primary event " *
                    "fixed"
            )
        )
    end
    return pe
end

_rebuild(d::PrimaryCensored, inner) =
    PrimaryCensored(inner, _static_primary_event(d), solver_method(d))
_rebuild(d::IntervalCensored, inner) = IntervalCensored(inner, _boundaries(d))

# The interval specification of an `IntervalCensored`: the width for regular
# intervals, otherwise the boundary vector (the law's support).
_boundaries(d::IntervalCensored) =
    is_regular_intervals(d) ? interval_width(d) : support(d)

const _Censoring = Union{PrimaryCensored, IntervalCensored}

# --- censoring a Composed wrapper pushes the wrapper outside -----------------

_push_in(f, d::Uncertain) = Uncertain(f(d.template), d.specs)
_push_in(f, d::Shared{tag}) where {tag} = Shared{tag}(f(d.dist))
const _Wrapper = Union{Uncertain, Shared}

function CensoredDistributions.primary_censored(
        d::_Wrapper, primary_event; kwargs...
    )
    return _push_in(x -> primary_censored(x, primary_event; kwargs...), d)
end
# One method per CensoredDistributions `interval_censored` method, so neither
# is ambiguous with it.
function CensoredDistributions.interval_censored(d::_Wrapper, interval::Real)
    return _push_in(x -> interval_censored(x, interval), d)
end
function CensoredDistributions.interval_censored(
        d::_Wrapper, boundaries::AbstractVector{<:Real}
    )
    return _push_in(x -> interval_censored(x, boundaries), d)
end

# --- censoring a whole tree censors its observed time ------------------------
#
# A tree with a single observed time (a chain's total, or the time a
# Resolve/Compete resolves) is lowered to it, and that time is censored; any
# other tree is refused with the reason.

# The same verbs apply again to a tree that waits for its parameters.
const _Tree = Union{AbstractComposedDistribution, _LoweredTime}

function CensoredDistributions.primary_censored(
        d::_Tree, primary_event; kwargs...
    )
    censor = x -> primary_censored(x, primary_event; kwargs...)
    return _lower(d, censor, "primary_censored")
end
function CensoredDistributions.interval_censored(
        d::_Tree, interval::Real
    )
    return _lower(d, x -> interval_censored(x, interval), "interval_censored")
end
function CensoredDistributions.interval_censored(
        d::_Tree, boundaries::AbstractVector{<:Real}
    )
    return _lower(
        d, x -> interval_censored(x, boundaries), "interval_censored"
    )
end

# --- records -----------------------------------------------------------------

ComposedDistributions._spreads_start(::PrimaryCensored) = true
ComposedDistributions._spreads_start(::PrimaryConditional) = true
ComposedDistributions._spreads_start(d::IntervalCensored) =
    ComposedDistributions._spreads_start(get_dist(d))

function ComposedDistributions._grid(d::IntervalCensored)
    is_regular_intervals(d) && return interval_width(d)
    return invoke(ComposedDistributions._grid, Tuple{Any}, d)
end

# --- leaf protocol -----------------------------------------------------------

# A primary-censored leaf peels only with a static primary event.
function ComposedDistributions._peel(d::PrimaryCensored)
    _static_primary_event(d)
    return get_dist(d)
end
# A conditional primary-censored law has no rebuild here, so it is a leaf.
ComposedDistributions._peel(d::PrimaryConditional) = d

function ComposedDistributions.rewrap_leaf(d::_Censoring, inner)
    return _rebuild(d, ComposedDistributions.rewrap_leaf(get_dist(d), inner))
end

# A censored delay on its own is fitted through the delay it censors, and the
# rebuilt delay is censored again in the same way.
function ComposedDistributions.flat_dimension(d::_Censoring)
    return ComposedDistributions.flat_dimension(get_dist(d))
end
function ComposedDistributions.reconstruct(d::_Censoring, x::AbstractVector)
    return _rebuild(d, ComposedDistributions.reconstruct(get_dist(d), x))
end

ComposedDistributions.set_extra_leaf_params(d::_Censoring, ::NamedTuple{()}) = d
function ComposedDistributions.set_extra_leaf_params(
        d::_Censoring, vals::NamedTuple
    )
    return _rebuild(
        d, ComposedDistributions.set_extra_leaf_params(get_dist(d), vals)
    )
end

function ComposedDistributions.has_varying(d::PrimaryCensored)
    _static_primary_event(d)
    return has_varying(get_dist(d))
end
function ComposedDistributions.has_varying(d::IntervalCensored)
    return has_varying(get_dist(d))
end

function ComposedDistributions.instantiate(d::_Censoring, ctx::AbstractContext)
    return _rebuild(d, ComposedDistributions.instantiate(get_dist(d), ctx))
end

function ComposedDistributions.node_attributes(d::PrimaryCensored)
    return (;
        primary_event = _static_primary_event(d), method = solver_method(d),
    )
end
function ComposedDistributions.node_attributes(d::IntervalCensored)
    return (; boundaries = _boundaries(d))
end

function ComposedDistributions.from_table(
        ::Type{<:PrimaryCensored}, inner, attrs::NamedTuple
    )
    return PrimaryCensored(inner, attrs.primary_event, attrs.method)
end
function ComposedDistributions.from_table(
        ::Type{<:IntervalCensored}, inner, attrs::NamedTuple
    )
    return IntervalCensored(inner, attrs.boundaries)
end

# The observed delay is the delay plus the primary event time.
function ComposedDistributions.leaf_mean(d::PrimaryCensored)
    return ComposedDistributions.leaf_mean(get_dist(d)) +
        mean(_static_primary_event(d))
end
function ComposedDistributions.leaf_var(d::PrimaryCensored)
    return ComposedDistributions.leaf_var(get_dist(d)) +
        var(_static_primary_event(d))
end
# Interval censoring moves the mean (a value is floored to its interval), so
# use CensoredDistributions' own moment when it has one. Where it does not, the
# inner delay's moment is reported, which is off by up to one interval.
function ComposedDistributions.leaf_mean(d::IntervalCensored)
    return _censored_moment(mean, ComposedDistributions.leaf_mean, d)
end
function ComposedDistributions.leaf_var(d::IntervalCensored)
    return _censored_moment(var, ComposedDistributions.leaf_var, d)
end
# CensoredDistributions has no moment for some censored leaves; the generic
# fallback then fails with a `MethodError`, and only that falls back to the
# inner leaf's moment. Any other error is a real failure and propagates.
function _censored_moment(f, inner_f, d)
    v = try
        f(d)
    catch err
        err isa MethodError || rethrow()
        nothing
    end
    v isa Real && isfinite(v) && return v
    return inner_f(get_dist(d))
end

function ComposedDistributions.leaf_detail_lines(d::_Censoring)
    return ComposedDistributions.leaf_detail_lines(get_dist(d))
end

end # module ComposedDistributionsCensoredDistributionsExt
