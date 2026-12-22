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
    _seed_horizon, _score_type, _tree_data
using EnzymeCore: EnzymeRules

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

# So is everything read from the rows of a transmission tree.
EnzymeRules.inactive(::typeof(_tree_data), args...) = nothing
EnzymeRules.inactive(::typeof(_case_covariates), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_covariates), args...) = nothing
EnzymeRules.inactive(::typeof(_course_record), args...) = nothing
EnzymeRules.inactive(::typeof(_case_horizon), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_count), args...) = nothing
EnzymeRules.inactive(::typeof(_contacts_of), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_time), args...) = nothing
EnzymeRules.inactive(::typeof(_contact_record), args...) = nothing
EnzymeRules.inactive(::typeof(_seed_times), args...) = nothing
EnzymeRules.inactive(::typeof(_seed_horizon), args...) = nothing

# Where a count sum stops is chosen from the parameters, like a node count, and
# a number type is read off the type of the law.
EnzymeRules.inactive(::typeof(_count_cutoff), args...) = nothing
EnzymeRules.inactive(::typeof(_score_type), args...) = nothing

end
