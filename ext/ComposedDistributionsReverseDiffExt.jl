module ComposedDistributionsReverseDiffExt

import ComposedDistributions: _chosen_again_as, _chosen_again_on_as,
    _chosen_again_tuple_as, _run_plan_as
using ComposedDistributions: _plan_gradient, _run_plan
using EpiAwareADTools: forward_differentiated
using ReverseDiff: ReverseDiff, TrackedReal

# A tape of plain numbers. One inside another derivative, as for a Hessian, is
# recorded as usual: `forward_differentiated` works out only a first derivative.
const _Tracked = TrackedReal{<:AbstractFloat}

function _chosen_again_as(
        ::Type{<:_Tracked}, f::F, d, args::Vararg{Any, N}
    ) where {F, N}
    return forward_differentiated(f, d, args...)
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

# The score of a plan as one node, whose gradient is worked out by
# `_plan_gradient` from the values of the time.
struct _PlanNode{P}
    plan::P
end
_plain_values(values) =
    map(v -> convert(Vector{Float64}, ReverseDiff.value(v)), values)

function _run_plan_as(::Type{<:_Tracked}, values, plan)
    output = ReverseDiff.track(
        _run_plan(_plain_values(values), plan), ReverseDiff.tape(values...)
    )
    ReverseDiff.record!(
        ReverseDiff.tape(values...), ReverseDiff.SpecialInstruction,
        _PlanNode(plan), values, output
    )
    return output
end
@noinline function ReverseDiff.special_forward_exec!(
        node::ReverseDiff.SpecialInstruction{<:_PlanNode}
    )
    foreach(ReverseDiff.pull_value!, node.input)
    values = _plain_values(node.input)
    ReverseDiff.value!(node.output, _run_plan(values, node.func.plan))
    return nothing
end
@noinline function ReverseDiff.special_reverse_exec!(
        node::ReverseDiff.SpecialInstruction{<:_PlanNode}
    )
    values = _plain_values(node.input)
    _, slopes = _plan_gradient(values, node.func.plan)
    seed = ReverseDiff.deriv(node.output)
    foreach(node.input, slopes) do v, slope
        ReverseDiff.istracked(v) &&
            ReverseDiff.increment_deriv!(v, seed .* slope)
    end
    ReverseDiff.unseed!(node.output)
    return nothing
end

end # module
