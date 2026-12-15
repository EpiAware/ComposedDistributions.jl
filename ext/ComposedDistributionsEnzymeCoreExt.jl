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

using ComposedDistributions: _hazard_window, _hazard_panel_breaks
using EnzymeCore: EnzymeRules

EnzymeRules.inactive(::typeof(_hazard_window), args...) = nothing
EnzymeRules.inactive(::typeof(_hazard_panel_breaks), args...) = nothing

end
