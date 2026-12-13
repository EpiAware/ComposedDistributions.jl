"""
    ComposedDistributionsCensoredDistributionsExt

Makes CensoredDistributions' censoring wrappers (`PrimaryCensored`,
`IntervalCensored`) leaves of a composed tree, through ComposedDistributions'
leaf protocol (`inner_dist`, `rewrap_leaf`, `node_attributes`, `from_table`,
`has_varying`, `instantiate`, `set_extra_leaf_params`, `leaf_mean`, `leaf_var`,
`leaf_detail_lines`).

Censoring an `Uncertain` or `Shared` leaf pushes that wrapper outside the
censoring, so the codec sees the estimated or tied parameters directly. The
primary event and solver method of a `PrimaryCensored`, and the boundaries of an
`IntervalCensored`, are static leaf metadata (table attributes).

Ported from CensoredDistributions.jl#951; it reads CensoredDistributions'
public accessors only.
"""
module ComposedDistributionsCensoredDistributionsExt

using ComposedDistributions: ComposedDistributions, AbstractContext, Shared,
    Uncertain, has_uncertain, has_varying, shared_tag
using CensoredDistributions: CensoredDistributions, IntervalCensored,
    PrimaryCensored, boundaries, get_dist, get_primary_event,
    interval_censored, primary_censored, solver_method
using Statistics: mean, var

# A primary event is static metadata: it has no slot in the codec.
function _static_primary_event(d::PrimaryCensored)
    pe = get_primary_event(d)
    if has_uncertain(pe) || has_varying(pe) || shared_tag(pe) !== nothing
        throw(
            ArgumentError(
                "a PrimaryCensored leaf with an uncertain, varying or shared " *
                    "primary event is not supported; keep the primary event fixed"
            )
        )
    end
    return pe
end

_rebuild(d::PrimaryCensored, inner) =
    PrimaryCensored(inner, _static_primary_event(d), solver_method(d))
_rebuild(d::IntervalCensored, inner) = IntervalCensored(inner, boundaries(d))

const _Censoring = Union{PrimaryCensored, IntervalCensored}

# --- censoring a Composed wrapper pushes the wrapper outside -----------------

function CensoredDistributions.primary_censored(
        d::Uncertain, primary_event; kwargs...
    )
    return Uncertain(
        primary_censored(d.template, primary_event; kwargs...), d.specs
    )
end
function CensoredDistributions.primary_censored(
        d::Shared{tag}, primary_event; kwargs...
    ) where {tag}
    return Shared{tag}(primary_censored(d.dist, primary_event; kwargs...))
end

# One method per `interval_censored` argument type, so neither is ambiguous
# with CensoredDistributions' own `(dist, ::Real)`/`(dist, ::AbstractVector)`.
for T in (Real, AbstractVector{<:Real})
    @eval function CensoredDistributions.interval_censored(
            d::Uncertain, interval::$T
        )
        return Uncertain(interval_censored(d.template, interval), d.specs)
    end
    @eval function CensoredDistributions.interval_censored(
            d::Shared{tag}, interval::$T
        ) where {tag}
        return Shared{tag}(interval_censored(d.dist, interval))
    end
end

# --- leaf protocol -------------------------------------------------------------

function ComposedDistributions.inner_dist(d::PrimaryCensored)
    _static_primary_event(d)
    return get_dist(d)
end
ComposedDistributions.inner_dist(d::IntervalCensored) = get_dist(d)

function ComposedDistributions.rewrap_leaf(d::_Censoring, inner)
    return _rebuild(d, ComposedDistributions.rewrap_leaf(get_dist(d), inner))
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
ComposedDistributions.has_varying(d::IntervalCensored) = has_varying(get_dist(d))

function ComposedDistributions.instantiate(d::_Censoring, ctx::AbstractContext)
    return _rebuild(d, ComposedDistributions.instantiate(get_dist(d), ctx))
end

function ComposedDistributions.node_attributes(d::PrimaryCensored)
    return (;
        primary_event = _static_primary_event(d), method = solver_method(d),
    )
end
function ComposedDistributions.node_attributes(d::IntervalCensored)
    return (; boundaries = boundaries(d))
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
function ComposedDistributions.leaf_mean(d::IntervalCensored)
    return ComposedDistributions.leaf_mean(get_dist(d))
end
function ComposedDistributions.leaf_var(d::IntervalCensored)
    return ComposedDistributions.leaf_var(get_dist(d))
end

function ComposedDistributions.leaf_detail_lines(d::_Censoring)
    return ComposedDistributions.leaf_detail_lines(get_dist(d))
end

end # module ComposedDistributionsCensoredDistributionsExt
