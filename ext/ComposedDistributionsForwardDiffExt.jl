@doc raw"""
    ComposedDistributionsForwardDiffExt

Gives ForwardDiff the backward pass of a score of grouped records of dates, so
that its cost does not grow with the length of the plan for each number fitted.
"""
module ComposedDistributionsForwardDiffExt

import ComposedDistributions: _run_plan
using ComposedDistributions: _DatePlan, _plan_gradient
using ForwardDiff: Dual, Partials, partials, value

# A plain number inside: one of another derivative, as for a Hessian, goes
# through the plan as usual.
function _run_plan(
        values::Tuple{Vararg{Vector{Dual{T, V, N}}}}, plan::_DatePlan
    ) where {T, V <: AbstractFloat, N}
    plain = map(v -> Float64[value(x) for x in v], values)
    total, slopes = _plan_gradient(plain, plan)
    change = zero(Partials{N, Float64})
    for (v, slope) in zip(values, slopes), i in eachindex(v, slope)
        change += slope[i] * partials(v[i])
    end
    return Dual{T}(total, change)
end

end # module
