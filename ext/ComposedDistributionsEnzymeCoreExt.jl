@doc raw"""
    ComposedDistributionsEnzymeCoreExt

Marks the quadrature-window helpers of a `Compete` race inactive for Enzyme.
The window and its panel breaks are points on the time axis chosen from the
causes' quantiles and supports; they carry no derivative, like a quadrature
node count. Enzyme then runs them as plain code and never traces into the
quantile inversions behind them, which it cannot differentiate. The gradient
still flows through the integrand evaluated on that window.
"""
module ComposedDistributionsEnzymeCoreExt

using ComposedDistributions: _hazard_window, _hazard_panel_breaks,
    _hazard_starts, _row_event_vector_by_name, _table_uses_event_windows,
    _table_event_vectors, _table_obs_times, _settle, _case_covariates,
    _contact_covariates, _course_record, _case_horizon, _contact_count,
    _contacts_of, _contact_time, _contact_record, _count_cutoff, _seed_times,
    _seed_horizon, _score_type, _tree_data, _fitted_rows
using EnzymeCore: Active, Annotation, BatchDuplicated, Const, Duplicated,
    EnzymeRules

EnzymeRules.inactive(::typeof(_hazard_window), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_starts), args...) = nothing

# A record's event times are read as data (converted to `Float64`), and so is a
# record whose fields may be `missing`.
EnzymeRules.inactive(::typeof(_settle), args...) = nothing
EnzymeRules.inactive(::typeof(_row_event_vector_by_name), args...) = nothing
EnzymeRules.inactive(::typeof(_table_uses_event_windows), args...) = nothing
EnzymeRules.inactive(::typeof(_table_event_vectors), args...) = nothing
EnzymeRules.inactive(::typeof(_table_obs_times), args...) = nothing

# So is everything read from the rows of a transmission tree, when none of its
# times is being fitted.
EnzymeRules.inactive(::typeof(_tree_data), args...) = nothing
EnzymeRules.inactive(::typeof(_case_covariates), b, ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_contact_covariates), b, ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_course_record), ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_case_horizon), ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_contact_count), args...) = nothing
EnzymeRules.inactive(::typeof(_contacts_of), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_time), ::Ref, j) = nothing
EnzymeRules.inactive(::typeof(_contact_record), names, ::Ref, i, j) = nothing
EnzymeRules.inactive(::typeof(_seed_times), ::Ref) = nothing
EnzymeRules.inactive(::typeof(_seed_horizon), ::Ref, prev) = nothing

# Whether a tree's times are being fitted. Enzyme passes rows that hold no
# parameter as constant, or with themselves as their derivative.
_is_data(x::Const) = true
_is_data(x) = false
_is_data(x::Duplicated) = _no_derivative(x.val, x.dval)
_is_data(x::BatchDuplicated) = all(d -> _no_derivative(x.val, d), x.dval)
_no_derivative(val, dval) = val === dval
_no_derivative(val::Real, dval) = iszero(dval)
_fitted(rows...) = all(_is_data, rows) ? 0.0 : 1.0

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(_fitted_rows)},
        ::Type{<:Annotation}, cases::Annotation, contacts::Annotation,
        obs_time::Annotation
    )
    fitted = _fitted(cases, contacts, obs_time)
    EnzymeRules.needs_shadow(config) || return fitted
    W = EnzymeRules.width(config)
    shadow = W == 1 ? 0.0 : ntuple(_ -> 0.0, Val(W))
    EnzymeRules.needs_primal(config) || return shadow
    return W == 1 ? Duplicated(fitted, shadow) :
        BatchDuplicated(fitted, shadow)
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted_rows)},
        ::Type{<:Annotation}, cases::Annotation, contacts::Annotation,
        obs_time::Annotation
    )
    fitted = EnzymeRules.needs_primal(config) ?
        _fitted(cases, contacts, obs_time) : nothing
    return EnzymeRules.AugmentedReturn(fitted, nothing, nothing)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted_rows)},
        ::Union{Type{<:Annotation}, Annotation}, tape, cases::Annotation,
        contacts::Annotation, obs_time::Annotation
    )
    zeros = EnzymeRules.width(config) == 1 ? 0.0 :
        ntuple(_ -> 0.0, Val(EnzymeRules.width(config)))
    return (nothing, nothing, obs_time isa Active ? zeros : nothing)
end

# Where a count sum stops is chosen from the parameters, like a node count, and
# a number type is read off the type of the law.
EnzymeRules.inactive(::typeof(_count_cutoff), args...) = nothing
EnzymeRules.inactive(::typeof(_score_type), args...) = nothing

end
