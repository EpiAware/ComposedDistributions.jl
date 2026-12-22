@doc raw"""
    ComposedDistributionsEnzymeCoreExt

Marks for Enzyme the functions whose results carry no derivative: the window
and panel breaks a `Compete` race is integrated on, which outcome a record
saw, and records that are read as data. Enzyme then runs them as plain code. A
record can only be read as data when none of its times is fitted, so that is
checked first and is an error otherwise.
"""
module ComposedDistributionsEnzymeCoreExt

using ComposedDistributions: _hazard_bounds, _hazard_panel_breaks, _has_edge,
    _hazard_starts, _recorded_outcome, _recorded_outcomes, _recorded_times,
    _time_at, _contact_record, _course_record,
    _course_horizon, _course_times, _parent_covariates, _count_cutoff,
    _seed_times, _seed_horizon, _settle, _fitted, _score_type
using EnzymeCore: Active, Annotation, BatchDuplicated, Const, Duplicated,
    EnzymeRules

EnzymeRules.inactive(::typeof(_hazard_bounds), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_starts), args...) = nothing
EnzymeRules.inactive(::typeof(_has_edge), args...) = nothing

# Which outcome a record saw is an index.
EnzymeRules.inactive(::typeof(_recorded_outcome), args...) = nothing
EnzymeRules.inactive(::typeof(_recorded_outcomes), args...) = nothing

# A record whose fields may be `missing` is rebuilt as data, once `_fitted` has
# said that none of it is being fitted.
EnzymeRules.inactive(::typeof(_settle), args...) = nothing
EnzymeRules.inactive(::typeof(_recorded_times), args...) = nothing
EnzymeRules.inactive(::typeof(_time_at), args...) = nothing

# A number type is read off the types of the law and the record.
EnzymeRules.inactive(::typeof(_score_type), args...) = nothing

# Whether any argument is being fitted. Enzyme passes one that holds no
# parameter as constant, or with itself as its derivative.
_is_data(x::Const) = true
_is_data(x) = false
_is_data(x::Duplicated) = _no_derivative(x.val, x.dval)
_is_data(x::BatchDuplicated) = all(d -> _no_derivative(x.val, d), x.dval)
_no_derivative(val, dval) = val === dval
_no_derivative(val::Real, dval) = iszero(dval)
_any_fitted(xs) = all(_is_data, xs) ? 0.0 : 1.0
_zeros(config) = EnzymeRules.width(config) == 1 ? 0.0 :
    ntuple(_ -> 0.0, Val(EnzymeRules.width(config)))

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(_fitted)},
        ::Type{<:Annotation}, xs::Annotation...
    )
    EnzymeRules.needs_shadow(config) || return _any_fitted(xs)
    shadow = _zeros(config)
    EnzymeRules.needs_primal(config) || return shadow
    return shadow isa Tuple ? BatchDuplicated(_any_fitted(xs), shadow) :
        Duplicated(_any_fitted(xs), shadow)
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted)},
        ::Type{<:Annotation}, xs::Annotation...
    )
    primal = EnzymeRules.needs_primal(config) ? _any_fitted(xs) : nothing
    shadow = EnzymeRules.needs_shadow(config) ? _zeros(config) : nothing
    return EnzymeRules.AugmentedReturn(primal, shadow, nothing)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted)},
        ::Union{Type{<:Annotation}, Annotation}, tape, xs::Annotation...
    )
    return map(x -> x isa Active ? _zeros(config) : nothing, xs)
end

# A transmission tree's records and its infectors' event times are data too.
EnzymeRules.inactive(::typeof(_contact_record), args...) = nothing
EnzymeRules.inactive(::typeof(_course_record), args...) = nothing
EnzymeRules.inactive(::typeof(_course_horizon), args...) = nothing
EnzymeRules.inactive(::typeof(_course_times), args...) = nothing
EnzymeRules.inactive(::typeof(_parent_covariates), args...) = nothing

# Where a count sum stops is chosen from the parameters, like a node count.
EnzymeRules.inactive(::typeof(_count_cutoff), args...) = nothing
EnzymeRules.inactive(::typeof(_seed_times), args...) = nothing
EnzymeRules.inactive(::typeof(_seed_horizon), args...) = nothing

end
