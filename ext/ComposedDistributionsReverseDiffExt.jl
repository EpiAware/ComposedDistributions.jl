module ComposedDistributionsReverseDiffExt

using ComposedDistributions: Branching, Varying, _PANEL_POINTS,
    _families_logpdf, _score_type
import ComposedDistributions: _add_families, _chosen_again_as,
    _chosen_again_on_as, _chosen_again_tuple_as, _gap_logpdf, _n_times,
    _score_groups, _step_logpdf_as, _sum_groups_as, _watch_points
using Distributions: Dirac, Exponential, Gamma, LogNormal, Weibull
using EpiAwareADTools: Constant, forward_differentiated, logccdf_ad_safe,
    logpdf_ad_safe, map_params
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

# The averages of a tree over events not seen. Their points come from the
# parameters, so all of them are worked out again as one call, unless a function
# in the law holds a fitted number, which would keep its recorded value.
function _add_families(
        ::Type{T}, b::Branching, table, index, births, total
    ) where {T <: _Tracked}
    if _may_capture(typeof(b)) || _may_hold(typeof(table))
        return _families_logpdf(T, b, table, index, births, total)
    end
    numbers = TrackedReal[]
    map_params(x -> (x isa TrackedReal && push!(numbers, x); x), b)
    return total + forward_differentiated(
        _families_from, Dirac(0.0), numbers, Constant((b, table, index, births))
    )
end
function _families_from(_, numbers, (b, table, index, births))
    used = Ref(0)
    law = map_params(x -> x isa TrackedReal ? numbers[used[] += 1] : x, b)
    T = _score_type(typeof(law))
    return _families_logpdf(T, law, table, index, births, zero(T))
end

# Whether a function that a law holds may hold a fitted number.
function _may_capture(::Type{T}) where {T}
    T <: Union{Number, AbstractArray{<:Number}} && return false
    T <: Function && return _may_hold(T)
    T <: Varying && return _may_hold(fieldtype(T, :f)) ||
        _may_capture(fieldtype(T, :reference))
    T <: AbstractArray && return _may_capture(eltype(T))
    return isstructtype(T) && isconcretetype(T) &&
        any(_may_capture, fieldtypes(T))
end
# Whether a value of type `T` may hold a fitted number.
function _may_hold(::Type{T}) where {T}
    T <: TrackedReal && return true
    T <: Union{Number, Symbol, AbstractString, Type, Nothing, Missing} &&
        return false
    T <: AbstractArray && return _may_hold(eltype(T))
    isconcretetype(T) || return true
    return any(_may_hold, fieldtypes(T))
end

# What a tape has to check on a replay where the points of an average are kept:
# that they still hold the chance of the event, and that what reads the event
# starts and ends where it did from there. It is one instruction, whose inputs
# are the follow-up, the chance left past it, the points' masses and the
# offsets.
struct _KeptPoints
    breaks::Vector{Float64}
    miss::Float64
    offsets::Vector{Float64}
end
function _watch_points(::Type{<:_Tracked}, after, offsets)
    (; breaks, masses, never) = after.times
    left = exp(logccdf_ad_safe(after.law, after.start)) - never
    inputs = (after.start, left, vec(masses), offsets...)
    tp = ReverseDiff.tape(inputs...)
    tp === ReverseDiff.NULL_TAPE && return nothing
    start, chance, _, at... = map(_plain_value, inputs)
    miss = abs(_mass_on_points(breaks, start, vec(masses)) - chance)
    ReverseDiff.record!(
        tp, ReverseDiff.SpecialInstruction,
        _KeptPoints(breaks, miss, Float64[at...]), inputs, nothing
    )
    return nothing
end
_plain_value(x::Real) = ReverseDiff.value(x)
_plain_value(xs) = xs
function _mass_on_points(breaks, start, masses)
    isempty(breaks) && return sum(ReverseDiff.value, masses; init = 0.0)
    ws, total = _PANEL_POINTS.weights, 0.0
    for p in 1:(length(breaks) - 1)
        half = (breaks[p + 1] - (p == 1 ? start : breaks[p])) / 2
        for (i, w) in pairs(ws)
            m = ReverseDiff.value(masses[(p - 1) * length(ws) + i])
            total += half * w * m
        end
    end
    return total
end
@noinline function ReverseDiff.special_forward_exec!(
        instruction::ReverseDiff.SpecialInstruction{_KeptPoints}
    )
    foreach(ReverseDiff.pull_value!, instruction.input)
    start, left, masses, at... = map(_plain_value, instruction.input)
    (; breaks, miss, offsets) = instruction.func
    found = _mass_on_points(breaks, start, masses)
    abs(found - left) <= 2 * miss + 1.0e-5 * left &&
        all(map(_is_same, at, Tuple(offsets))) && return nothing
    throw(
        ArgumentError(
            "a compiled ReverseDiff tape keeps the times at which `logpdf` \
            averages over a parent's event that was not seen, and they do not \
            serve at these parameters. They are chosen again when no function \
            in `varying` holds a fitted number. Otherwise use \
            `AutoReverseDiff(compile = false)`."
        )
    )
end
_is_same(a, b) = isequal(a, b) || isapprox(a, b; atol = 1.0e-9, rtol = 1.0e-9)
ReverseDiff.special_reverse_exec!(
    ::ReverseDiff.SpecialInstruction{_KeptPoints}
) = nothing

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
