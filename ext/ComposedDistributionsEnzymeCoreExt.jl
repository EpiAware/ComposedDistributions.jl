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
    _hazard_marginal_bound, _law_scale, _is_steep, _needs_panels,
    _cut_window, _panel_edges, _deep_quantile, _far_quantile, _peak,
    _hazard_starts, _recorded_outcome, _recorded_outcomes, _recorded_times,
    _time_at, _settle, _fitted, _case_covariates, _contact_covariates,
    _course_record, _case_horizon, _contact_count, _tree_index,
    _contact_time, _contact_record, _count_cutoff, _seed_times,
    _seed_horizon, _score_type, _tree_data
using EnzymeCore: Active, Annotation, BatchDuplicated, Const, Duplicated,
    EnzymeRules

# A race is integrated between points chosen from its causes' quantiles and
# supports. One that sits where a density jumps takes its derivative back in
# `_follow_edge`.
EnzymeRules.inactive(::typeof(_hazard_bounds), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_marginal_bound), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_starts), args...) = nothing
EnzymeRules.inactive(::typeof(_has_edge), args...) = nothing

# So are the panels of a windowed or hidden event, whose edges take a delay's
# derivative back in `_panel_nodes`.
EnzymeRules.inactive(::typeof(_law_scale), args...) = nothing
EnzymeRules.inactive(::typeof(_is_steep), args...) = nothing
EnzymeRules.inactive(::typeof(_needs_panels), args...) = nothing
EnzymeRules.inactive(::typeof(_cut_window), args...) = nothing
EnzymeRules.inactive(::typeof(_panel_edges), args...) = nothing
EnzymeRules.inactive(::typeof(_deep_quantile), args...) = nothing
EnzymeRules.inactive(::typeof(_far_quantile), args...) = nothing
# The largest value of a message only scales it.
EnzymeRules.inactive(::typeof(_peak), args...) = nothing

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
# In reverse mode a number read from constant data can still be `Active`, so it
# is taken for data and its derivative is `NaN`: that goes nowhere if it is
# data, and shows in the gradient if it is not.
_is_data(x::Const) = true
_is_data(x::Active{<:Real}) = true
_is_data(x) = false
_is_data(x::Duplicated) = _no_derivative(x.val, x.dval)
_is_data(x::BatchDuplicated) = all(d -> _no_derivative(x.val, d), x.dval)
_no_derivative(val, dval) = val === dval
_no_derivative(val::Real, dval) = iszero(dval)
# In forward mode with runtime activity on, a constant held where its type is
# not known can be taken for its own derivative, so that case is told apart.
_any_fitted(config, xs) = all(_is_data, xs) ? 0.0 :
    EnzymeRules.runtime_activity(config) ? 2.0 : 1.0
_constants(config, x) = EnzymeRules.width(config) == 1 ? x :
    ntuple(_ -> x, Val(EnzymeRules.width(config)))

function EnzymeRules.forward(
        config::EnzymeRules.FwdConfig, ::Const{typeof(_fitted)},
        ::Type{<:Annotation}, xs::Annotation...
    )
    EnzymeRules.needs_shadow(config) || return _any_fitted(config, xs)
    shadow = _constants(config, 0.0)
    EnzymeRules.needs_primal(config) || return shadow
    return shadow isa Tuple ? BatchDuplicated(_any_fitted(config, xs), shadow) :
        Duplicated(_any_fitted(config, xs), shadow)
end
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted)},
        ::Type{<:Annotation}, xs::Annotation...
    )
    fitted = _any_fitted(config, xs)
    return EnzymeRules.AugmentedReturn(
        EnzymeRules.needs_primal(config) ? fitted : nothing,
        EnzymeRules.needs_shadow(config) ? _constants(config, 0.0) : nothing,
        fitted
    )
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(_fitted)},
        ::Union{Type{<:Annotation}, Annotation}, fitted, xs::Annotation...
    )
    unknown = _constants(config, iszero(fitted) ? NaN : 0.0)
    return map(x -> x isa Active ? unknown : nothing, xs)
end

# What is read from the rows of a transmission tree is data when the tree is in
# a `Ref`, which it is when none of its times is being fitted.
EnzymeRules.inactive(::typeof(_tree_data), args...) = nothing
EnzymeRules.inactive(::typeof(_case_covariates), b, ::Ref, index, i) = nothing
EnzymeRules.inactive(::typeof(_contact_covariates), b, ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_course_record), ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_case_horizon), ::Ref, i) = nothing
EnzymeRules.inactive(::typeof(_contact_count), args...) = nothing
EnzymeRules.inactive(::typeof(_tree_index), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_time), ::Ref, j) = nothing
EnzymeRules.inactive(::typeof(_contact_record), names, ::Ref, i, j) = nothing
EnzymeRules.inactive(::typeof(_seed_times), ::Ref) = nothing
EnzymeRules.inactive(::typeof(_seed_horizon), ::Ref, prev) = nothing

# Where a count sum stops is chosen from the parameters, like a node count.
EnzymeRules.inactive(::typeof(_count_cutoff), args...) = nothing

end
