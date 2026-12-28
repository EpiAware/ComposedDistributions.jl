module ComposedDistributionsReverseDiffExt

import ComposedDistributions: _chosen_again_as, _chosen_again_on_as,
    _chosen_again_tuple_as, _gap_logpdf, _n_times, _score_groups,
    _step_logpdf_as, _sum_groups_as
using Distributions: Dirac, Exponential, Gamma, LogNormal, Weibull
using EpiAwareADTools: Constant, forward_differentiated, logpdf_ad_safe
using ReverseDiff: ReverseDiff, TrackedReal

# A tape of plain numbers. One inside another derivative, as for a Hessian, is
# recorded as usual: `forward_differentiated` works out only a first derivative.
const _Tracked = TrackedReal{<:AbstractFloat}

function _chosen_again_as(
        ::Type{<:_Tracked}, f::F, d, args::Vararg{Any, N}
    ) where {F, N}
    return forward_differentiated(f, d, args...)
end

# A choice made from numbers alone, which has no law to rebuild.
struct _OfNumbers{F} end
(::_OfNumbers{F})(_, xs...) where {F} = F.instance(xs...)
function _chosen_again_as(
        ::Type{<:_Tracked}, ::F, x::Real, args::Vararg{Real, N}
    ) where {F, N}
    return forward_differentiated(_OfNumbers{F}(), Dirac(0.0), x, args...)
end

# `forward_differentiated` takes a function that returns a vector, and arguments
# that are numbers. These hold no values, as a function that does is refused.
struct _Listed{F} end
(::_Listed{F})(d) where {F} = collect(F.instance(d))
function _chosen_again_tuple_as(
        ::Type{<:_Tracked}, f::F, d, ::Val{N}
    ) where {F, N}
    values = forward_differentiated(_Listed{F}(), d)
    return ntuple(i -> values[i], Val(N))
end

function _sum_groups_as(::Type{T}, tree, groups) where {T <: _Tracked}
    return forward_differentiated(_score_groups, tree, Constant(groups))
end

# A tape would keep whether the record could happen, and a zero derivative does
# no harm in this direction.
_n_times(n, score::_Tracked) = n * score
function _step_logpdf_as(::Type{<:_Tracked}, L, gap, density)
    _has_fitted_range(typeof(L)) || return logpdf_ad_safe(L, gap)
    return forward_differentiated(_gap_logpdf, L, gap)
end
# These start at zero, so at a time that is data there is no choice for a tape
# to keep, and it is shorter to replay without `logpdf_ad_safe`.
_step_logpdf_as(
    ::Type{<:_Tracked}, L::Union{Exponential, Gamma, LogNormal, Weibull},
    gap::AbstractFloat, density
) = _gap_logpdf(L, gap, density)
# Whether a parameter says when a step can end, as a shift does. The tape would
# keep whether it could end at `gap`.
_has_fitted_range(::Type{L}) where {L} =
    _may_be_tracked(Base.promote_op(minimum, L)) ||
    _may_be_tracked(Base.promote_op(maximum, L))
_may_be_tracked(::Type{T}) where {T} = typeintersect(T, TrackedReal) !== Union{}

struct _FromFields{F, K} end
(::_FromFields{F, K})(d, names, fields...) where {F, K} =
    F.instance(d, names, NamedTuple{K}(fields))
function _chosen_again_on_as(
        ::Type{<:_Tracked}, f::F, d, names, record::NamedTuple{K}
    ) where {F, K}
    return forward_differentiated(
        _FromFields{F, K}(), d, names, values(record)...
    )
end

end # module
