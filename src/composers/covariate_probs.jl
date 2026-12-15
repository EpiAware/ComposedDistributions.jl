# A branch probability given as a function of a covariate.
#
# `resolve(:death => (delay, age -> p(age)), :recover => delay; covariate =
# :age)` builds a `Varying` whose map is a `_CovariateProbs`: the callable
# probabilities sit beside the fixed ones, and `instantiate` evaluates them at
# the context's covariate and renormalises them to the simplex. Before that the
# probabilities are unknown, so `probs`, `mean` and `logpdf` throw; `rand`
# draws through the reference node, built at covariate `0.0`.

# The outcome payloads, some with callable probabilities.
struct _CovariateProbs{O}
    outcomes::O
end

function (f::_CovariateProbs)(x)
    names = map(first, f.outcomes)
    delays = map(o -> _payload_delay(o.second), f.outcomes)
    raw = map(o -> _raw_prob(o.second, x), f.outcomes)
    return Resolve(names, delays, _to_simplex(raw))
end

_payload_delay(payload::Tuple{Any, Any}) = payload[1]
_payload_delay(delay) = delay
_prob_at(p::Function, x) = p(x)
_prob_at(p, x) = p
_raw_prob(payload::Tuple{Any, Any}, x) = _prob_at(payload[2], x)
_raw_prob(payload, x) = nothing

# Fill a residual outcome (a bare delay) with `1 - sum(others)`, or else scale
# the probabilities to sum to one. The checks carry the same small tolerance
# as the branch-probability bounds, so a saturated probability under AD (a
# `Dual` of value one) is accepted.
function _to_simplex(raw::Tuple)
    tol = 1.0e-6
    given = filter(!isnothing, raw)
    all(p -> isfinite(p) && p >= -tol, given) || _throw_not_simplex(raw)
    total = sum(given)
    if length(given) < length(raw)
        total <= 1 + tol || _throw_not_simplex(raw)
        return map(p -> isnothing(p) ? 1 - total : p, raw)
    end
    total > tol || _throw_not_simplex(raw)
    return map(p -> p / total, raw)
end
@noinline function _throw_not_simplex(raw)
    throw(
        ArgumentError(
            "covariate branch probabilities $(raw) cannot be renormalised " *
                "to sum to one: each must be finite and non-negative, a " *
                "residual outcome needs the others to sum to at most one, " *
                "and otherwise they must not all be zero"
        )
    )
end

_has_callable_prob(payloads::Tuple) = any(_is_callable_payload, payloads)
_is_callable_payload(p::Tuple{Any, Function}) = true
_is_callable_payload(p) = false

function _covariate_resolve(outcomes::Tuple, covariate::Symbol)
    f = _CovariateProbs(outcomes)
    return Varying(f, covariate, f(0.0))
end

# Until it is instantiated the node has no probabilities to report or score.
const _CovariateNode = Varying{<:_CovariateProbs}
probs(d::_CovariateNode) = _throw_unresolved_probs(d)
mean(d::_CovariateNode) = _throw_unresolved_probs(d)
var(d::_CovariateNode) = _throw_unresolved_probs(d)
std(d::_CovariateNode) = _throw_unresolved_probs(d)
logpdf(d::_CovariateNode, ::Real) = _throw_unresolved_probs(d)
logpdf(d::_CovariateNode, ::NamedTuple) = _throw_unresolved_probs(d)

@noinline function _throw_unresolved_probs(d)
    throw(
        ArgumentError(
            "this one_of node's branch probabilities depend on the " *
                "covariate $(repr(d.covariate)); instantiate it first, e.g. " *
                "`instantiate(tree, Context($(d.covariate) = value))`"
        )
    )
end
