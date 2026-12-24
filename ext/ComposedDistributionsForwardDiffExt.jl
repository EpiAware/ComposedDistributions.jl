@doc raw"""
    ComposedDistributionsForwardDiffExt

Gives ForwardDiff the backward pass of a score of grouped records of dates, so
that its cost does not grow with the length of the plan for each number fitted.
"""
module ComposedDistributionsForwardDiffExt

import ComposedDistributions: _run_plan_as
using ComposedDistributions: _plan_gradient
using ForwardDiff: Dual, Partials, partials, value

# A plain number inside: one of another derivative, as for a Hessian, goes
# through the plan as usual.
function _run_plan_as(
        ::Type{Dual{T, V, N}}, values, plan
    ) where {T, V <: AbstractFloat, N}
    plain = map(v -> Float64[value(x) for x in v], values)
    total, slopes = _plan_gradient(plain, plan)
    change = zero(Partials{N, Float64})
    for (v, slope) in zip(values, slopes)
        change += _change(v, slope, zero(change))
    end
    return Dual{T}(total, change)
end
_change(v::AbstractVector{<:AbstractFloat}, slope, none) = none
function _change(v::AbstractVector{<:Dual}, slope, none)
    total = none
    for i in eachindex(v, slope)
        total += slope[i] * partials(v[i])
    end
    return total
end

end # module
