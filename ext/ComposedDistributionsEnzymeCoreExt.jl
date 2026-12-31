@doc raw"""
    ComposedDistributionsEnzymeCoreExt

Marks for Enzyme the functions whose results carry no derivative: the window
and panel breaks a `Compete` race is integrated on, whether a time is too short
for its step, which outcome a record saw, and records that are read as data.
Enzyme then runs them as plain code. A record can only be read as data when none
of its times is fitted, so that is checked first and is an error otherwise.
"""
module ComposedDistributionsEnzymeCoreExt

using ComposedDistributions: _hazard_bounds, _hazard_panel_breaks, _has_edge,
    _hazard_marginal_bound, _law_scale, _is_steep, _cut_window, _panel_edges,
    _narrow_cuts, _own_points, _starts_as_power, _any_ends_as_power,
    _deep_quantile, _deep_start, _plain_quantile, _peak, _event_days,
    _event_breaks, _event_breaks_after, _moving_points, _hazard_starts,
    _recorded_outcome, _recorded_outcomes, _recorded_times, _time_at, _settle,
    _fitted, _tree_index, _parent_events, _data_table, _count_cutoff,
    _points_end, _days_of, _score_type, _DataTable, _TreeIndex, _CountTally,
    _Family, _TreeTable, _is_resolved, _is_too_short, _run_plan, _plan_gradient,
    _DatePlan, _DayRecords, _StepDays, _TreeGroups, _tree_groups, _TreePaths,
    _read_paths
using EnzymeCore: Active, Annotation, BatchDuplicated, Const, Duplicated,
    EnzymeRules

# A race is integrated between points chosen from its causes' quantiles and
# supports. One that sits where a density jumps takes its derivative back in
# `_follow_edge`.
EnzymeRules.inactive(::typeof(_hazard_bounds), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_marginal_bound), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_starts), args...) = nothing
EnzymeRules.inactive(::typeof(_days_of), args...) = nothing
EnzymeRules.inactive(::typeof(_has_edge), args...) = nothing

# Whether a time is too short for its step is a yes or no. Left to work this
# out, Enzyme reverse loses the gradient of a chain within a tree that is scored
# on a vector that can hold a missing value, with no error.
EnzymeRules.inactive(::typeof(_is_too_short), args...) = nothing

# So are the panels of a windowed or hidden event, whose edges take a delay's
# derivative back in `_panel_nodes`.
EnzymeRules.inactive(::typeof(_law_scale), args...) = nothing
EnzymeRules.inactive(::typeof(_is_steep), args...) = nothing
EnzymeRules.inactive(::typeof(_cut_window), args...) = nothing
EnzymeRules.inactive(::typeof(_panel_edges), args...) = nothing
EnzymeRules.inactive(::typeof(_narrow_cuts), args...) = nothing
EnzymeRules.inactive(::typeof(_own_points), args...) = nothing
EnzymeRules.inactive(::typeof(_starts_as_power), args...) = nothing
EnzymeRules.inactive(::typeof(_any_ends_as_power), args...) = nothing
EnzymeRules.inactive(::typeof(_deep_quantile), args...) = nothing
EnzymeRules.inactive(::typeof(_plain_quantile), args...) = nothing
EnzymeRules.inactive(::typeof(_deep_start), args...) = nothing
# Where a parent's event is looked for.
EnzymeRules.inactive(::typeof(_event_days), args...) = nothing
EnzymeRules.inactive(::typeof(_event_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(_event_breaks_after), args...) = nothing
EnzymeRules.inactive(::typeof(_moving_points), args...) = nothing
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
# parameter as constant, or with itself as its derivative. In forward mode it
# does that with runtime activity off too, so the setting is not asked for.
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

# Where the rows of a transmission tree are is an index, and what is read from
# them is data when none of its times is being fitted.
EnzymeRules.inactive(::typeof(_tree_index), args...) = nothing
EnzymeRules.inactive(::typeof(_data_table), args...) = nothing
EnzymeRules.inactive(::typeof(_tree_groups), args...) = nothing
EnzymeRules.inactive(::typeof(_read_paths), args...) = nothing
EnzymeRules.inactive(::typeof(_parent_events), args...) = nothing
# The rows of a drawn tree, a table read from them, its index and its tally
# of counts are data.
EnzymeRules.inactive_type(::Type{<:_DataTable}) = true
EnzymeRules.inactive_type(::Type{<:_TreeTable{<:Any, <:Any, <:Any, true}}) =
    true
EnzymeRules.inactive_type(::Type{_TreeIndex}) = true
EnzymeRules.inactive_type(::Type{_TreeGroups}) = true
EnzymeRules.inactive_type(::Type{_TreePaths}) = true
# Where an average over an unseen event is in a tree is data.
EnzymeRules.inactive_type(::Type{<:_Family}) = true
EnzymeRules.inactive_type(::Type{_CountTally}) = true

# Where a count sum stops is chosen from the parameters, like a node count.
EnzymeRules.inactive(::typeof(_count_cutoff), args...) = nothing
# So is where a count that races a cause stops summing its masses.
EnzymeRules.inactive(::typeof(_points_end), args...) = nothing

# Whether a law is scored from a plan is read from its support.
EnzymeRules.inactive(::typeof(_is_resolved), args...) = nothing

# A plan and the records it is of are data.
EnzymeRules.inactive_type(::Type{_DatePlan}) = true
EnzymeRules.inactive_type(::Type{_StepDays}) = true
EnzymeRules.inactive_type(::Type{<:_DayRecords}) = true

# The score of a plan, whose gradient is worked out by `_plan_gradient`.
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfig, ::Const{typeof(_run_plan)},
        ::Type{<:Annotation}, values::Annotation{<:Tuple}, plan::Annotation
    )
    # The slopes are multiplied as numbers, so for ForwardDiff's a second
    # derivative would be wrong.
    values.val isa Tuple{Vararg{Vector{<:AbstractFloat}}} || throw(
        ArgumentError(
            "Enzyme cannot take a second derivative of dated records that " *
                "are scored from a plan; use ForwardDiff alone for it"
        )
    )
    total, slopes = _plan_gradient(values.val, plan.val)
    primal = EnzymeRules.needs_primal(config) ? total : nothing
    return EnzymeRules.AugmentedReturn(primal, nothing, slopes)
end
function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::Const{typeof(_run_plan)}, dret,
        slopes, values::Annotation{<:Tuple}, plan::Annotation
    )
    values isa Const || dret isa Const || dret isa Type ||
        _add_slopes!(
        values.dval, dret.val, slopes,
        EnzymeRules.runtime_activity(config) ? values.val : map(_ -> (), slopes)
    )
    return (nothing, nothing)
end
# With runtime activity on, a vector that is its own derivative is constant, and
# is the user's own.
function _add_slopes!(
        back::Tuple{Vararg{AbstractVector}}, dy::Real, slopes, constant
    )
    foreach(back, slopes, constant) do b, slope, c
        b === c || (b .+= dy .* slope)
    end
    return nothing
end
# One of these for each of a batch of derivatives.
_add_slopes!(backs::Tuple{Vararg{Tuple}}, dys::Tuple, slopes, constant) =
    foreach((back, dy) -> _add_slopes!(back, dy, slopes, constant), backs, dys)

end
