"""
    ComposedDistributionsEnzymeCoreExt

Marks helpers that carry no derivative inactive for Enzyme.

The quadrature window of a `Compete` race and its panel breaks are points on
the time axis chosen from the causes' quantiles and supports, like a
quadrature node count. Enzyme then runs them as plain code and never traces
into the quantile inversions behind them, which it cannot differentiate. The
gradient still flows through the integrand evaluated on that window.

`named_value_vector` lays a step-keyed record's values out by name. Record
values are data, not parameters, and the layout stores a mix of numbers and
`missing` that Enzyme cannot type.
"""
module ComposedDistributionsEnzymeCoreExt

using ComposedDistributions: _hazard_window, _hazard_panel_breaks,
    named_value_vector
using EnzymeCore: EnzymeRules

EnzymeRules.inactive(::typeof(_hazard_window), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing
EnzymeRules.inactive(::typeof(named_value_vector), args...) = nothing

end
