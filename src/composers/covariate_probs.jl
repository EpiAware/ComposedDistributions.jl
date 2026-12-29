# A branch probability given as a function of a covariate.
#
# `resolve(:death => (delay, age -> p(age)), :recover => delay; covariate =
# :age)` builds a `_CovariateResolve`: a one_of node whose outcome delays are
# ordinary children (so tables, updates and the codec see and fit them) and
# whose branch probabilities are kept as given, callables beside numbers.
# `instantiate` evaluates them at the context's covariate and renormalises them
# to the simplex, giving a plain `Resolve`. Before that the probabilities are
# unknown, so `probs`, `mean`, `logpdf` and `rand` throw. A callable is never
# tried at a value of our own: it may take only the values of a label.

struct _CovariateResolve{names, D <: Tuple, P <: Tuple, covariate} <:
    AbstractOneOf
    "Tuple of the outcome delays."
    delays::D
    "Tuple of the branch probabilities: a function of the covariate, a
    number, or `nothing` for a residual outcome."
    probs::P
end

function _covariate_node(names::Tuple, covariate::Symbol, delays, probs)
    D, P = typeof(delays), typeof(probs)
    return _CovariateResolve{names, D, P, covariate}(delays, probs)
end

_covariate_name(::_CovariateResolve{n, D, P, cov}) where {n, D, P, cov} = cov

_has_callable_prob(payloads::Tuple) = any(_is_callable_payload, payloads)
_is_callable_payload(p::Tuple{Any, Function}) = true
_is_callable_payload(p) = false

_payload_delay(payload::Tuple{Any, Any}) = _as_leaf(payload[1])
_payload_delay(delay) = delay
_payload_prob(payload::Tuple{Any, Any}) = payload[2]
_payload_prob(delay) = nothing

function _covariate_resolve(outcomes::Tuple, covariate::Symbol)
    names = map(first, outcomes)
    delays = map(o -> _payload_delay(o.second), outcomes)
    probs = map(o -> _payload_prob(o.second), outcomes)
    count(isnothing, probs) <= 1 || throw(
        ArgumentError(
            "only one outcome can leave its probability out, taking what " *
                "the others leave; got $(count(isnothing, probs))"
        )
    )
    # A plain node checks the names and the delays.
    Resolve(names, delays, map(_ -> 1 / length(names), names))
    return _covariate_node(names, covariate, delays, probs)
end

# The plain node at covariate value `x`.
function _resolve_at(c::_CovariateResolve, x)
    raw = map(p -> _prob_at(p, x), c.probs)
    return Resolve(component_names(c), c.delays, _to_simplex(raw))
end
_prob_at(p::Function, x) = p(x)
_prob_at(p, x) = p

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

# --- resolving against a context ---------------------------------------------

has_varying(::_CovariateResolve) = true
function instantiate(c::_CovariateResolve, ctx::AbstractContext)
    delays = map(d -> instantiate(d, ctx), c.delays)
    node = node_rebuild(c, delays)
    return _resolve_at(node, _covariate(ctx, _covariate_name(c)))
end
function _walk_covariates!(acc, c::_CovariateResolve, path)
    cov = _covariate_name(c)
    push!(get!(acc, cov, Symbol[]), _join_path((path..., :branch_probs)))
    for (name, delay) in zip(component_names(c), c.delays)
        _is_no_event(delay) && continue
        _walk_covariates!(acc, delay, (path..., name))
    end
    return nothing
end

# Until it is instantiated the node has no probabilities to report, score or
# draw with.
probs(c::_CovariateResolve) = _throw_unresolved_probs(c)
mean(c::_CovariateResolve) = _throw_unresolved_probs(c)
var(c::_CovariateResolve) = _throw_unresolved_probs(c)
std(c::_CovariateResolve) = _throw_unresolved_probs(c)
logpdf(c::_CovariateResolve, ::Real) = _throw_unresolved_probs(c)
logpdf(c::_CovariateResolve, ::NamedTuple) = _throw_unresolved_probs(c)
Base.rand(::AbstractRNG, c::_CovariateResolve; kwargs...) =
    _throw_unresolved_probs(c)
_check_resolved_node(c::_CovariateResolve) = _throw_unresolved_probs(c)
_outcome_time(c::_CovariateResolve, ::Int) = _throw_unresolved_probs(c)

@noinline function _throw_unresolved_probs(c)
    cov = _covariate_name(c)
    throw(
        ArgumentError(
            "this one_of node's branch probabilities depend on the " *
                "covariate $(repr(cov)); instantiate it first, e.g. " *
                "`instantiate(tree; $(cov) = value)`"
        )
    )
end

# --- the node protocol -------------------------------------------------------

function node_rebuild(c::_CovariateResolve, delays::Tuple)
    return _covariate_node(
        component_names(c), _covariate_name(c), delays, c.probs
    )
end
function node_attributes(c::_CovariateResolve)
    return (; covariate = _covariate_name(c), branch_probs = c.probs)
end
function from_table(
        ::Type{<:_CovariateResolve}, names::Tuple, children::Tuple,
        attrs::NamedTuple
    )
    return _covariate_node(names, attrs.covariate, children, attrs.branch_probs)
end
function _walk_rows!(sink, seen, c::_CovariateResolve, path)
    edge = _join_path(path)
    kind = node_kind(c)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(c))
    for (name, delay) in zip(component_names(c), c.delays)
        child_path = (path..., name)
        if _is_no_event(delay)
            _push_node!(sink, _join_path(child_path), node_kind(delay))
            continue
        end
        _walk_rows!(sink, seen, delay, child_path)
    end
    return nothing
end
function _update(c::_CovariateResolve, params::NamedTuple, shared, merge::Val)
    names = component_names(c)
    _check_child_keys(params, names, :Resolve, shared)
    delays = _update_children(c.delays, Val(names), params, shared, merge)
    return node_rebuild(c, delays)
end
_node_names(::Type{<:_CovariateResolve{n}}) where {n} = n
_node_header(c::_CovariateResolve) =
    "Resolve ($(_n_branches(c)) outcomes, by $(repr(_covariate_name(c))))"
function _named_children(c::_CovariateResolve)
    names = component_names(c)
    return ntuple(length(names)) do i
        (names[i], c.delays[i], "p($(_covariate_name(c)))")
    end
end
_child_params(c::_CovariateResolve) =
    NamedTuple{component_names(c)}(map(params, c.delays))

function Base.show(io::IO, c::_CovariateResolve)
    names = component_names(c)
    parts = ["$(names[k])~$(c.delays[k])" for k in eachindex(names)]
    print(
        io, "Resolve(", join(parts, " | "), "; covariate = ",
        repr(_covariate_name(c)), ")"
    )
    return nothing
end
