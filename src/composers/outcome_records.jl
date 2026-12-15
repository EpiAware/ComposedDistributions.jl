# --- nested outcome records ----------------------------------------------------
#
# A one_of node (a `Resolve` or `Compete`) nested in a `Parallel` or
# `Sequential` takes one value slot of the step-keyed record. A draw fills that
# slot with a nested record keyed by the node's outcomes: the winning outcome
# holds its time and the others are `missing`, as in the node's own event
# record without its origin. A record may give the slot either way: a nested
# record scores the time and the outcome jointly, and a plain time scores the
# time alone, marginal over the outcome.

# Whether a step-keyed record holds a nested outcome record anywhere.
_has_outcome_record(::Type{<:NamedTuple{K, T}}) where {K, T} = any(
    t -> t <: NamedTuple, fieldtypes(T)
)

# The one_of slots of a composer, as `value name => node` pairs in value order.
function _one_of_slots(d::Union{Sequential, Parallel})
    return _append_one_of_slots!(Pair{Symbol, Any}[], (), d)
end
function _append_one_of_slots!(out, path::Tuple, d::Union{Sequential, Parallel})
    names = component_names(d)
    for i in eachindex(d.components)
        _append_one_of_slots!(out, (path..., names[i]), d.components[i])
    end
    return out
end
function _append_one_of_slots!(out, path::Tuple, d::Varying)
    return _append_one_of_slots!(out, path, d.reference)
end
function _append_one_of_slots!(out, path::Tuple, c::AbstractOneOf)
    return push!(out, _join_value_path(path) => c)
end
_append_one_of_slots!(out, ::Tuple, ::Any) = out

# Whether a one_of node has a scalar marginal density. A `Resolve` with a
# no-event outcome does not: its observed-time mass is below one.
_has_scalar_marginal(c::Resolve) = !any(_is_no_event, c.delays)
_has_scalar_marginal(::AbstractOneOf) = true

@noinline function _throw_not_an_outcome_slot(k, slots)
    throw(
        ArgumentError(
            "record field $(repr(k)) holds a nested record, but only the " *
                "slot of a nested resolve or compete node does; those slots " *
                "are $(first.(slots))"
        )
    )
end

# The record with each nested outcome record replaced by its outcome's time, so
# the step-keyed scorer reads the slot as the node's marginal time. The slot is
# `missing` when no outcome is recorded, or when the node has no scalar
# marginal; the step-keyed scorer then marginalises it.
function _outcome_times(d, x::NamedTuple)
    slots = _one_of_slots(d)
    for k in keys(x)
        x[k] isa NamedTuple && !any(s -> s.first === k, slots) &&
            _throw_not_an_outcome_slot(k, slots)
    end
    all(s -> _has_scalar_marginal(s.second), slots) && return map(_slot_time, x)
    no_marginal = [s.first for s in slots if !_has_scalar_marginal(s.second)]
    slot(k, v) = v isa NamedTuple && k in no_marginal ? missing : _slot_time(v)
    return NamedTuple{keys(x)}(map(slot, keys(x), values(x)))
end
_slot_time(v) = v
_slot_time(v::NamedTuple) = coalesce(values(v)...)

# Score a step-keyed record holding nested outcome records. The step-keyed
# scorer reads each nested slot as the outcome's time, scoring the node's
# marginal density there. Each such term is then swapped for the node's own
# event-record score (the outcome's time and which outcome occurred, from an
# origin at zero). A one_of node ends its branch or chain, so its slot enters
# the step-keyed score as a term of its own.
function _outcome_record_logpdf(d::Union{Sequential, Parallel}, x::NamedTuple)
    marginal = logpdf(d, _outcome_times(d, x))
    return marginal + _outcome_terms(d.components, component_names(d), (), x)
end

_outcome_terms(::Tuple{}, ::Tuple{}, ::Tuple, x) = false
function _outcome_terms(cs::Tuple, ns::Tuple, path::Tuple, x)
    return _outcome_term(first(cs), (path..., first(ns)), x) +
        _outcome_terms(Base.tail(cs), Base.tail(ns), path, x)
end
function _outcome_term(d::Union{Sequential, Parallel}, path::Tuple, x)
    return _outcome_terms(d.components, component_names(d), path, x)
end
_outcome_term(d::Varying, path::Tuple, x) = _outcome_term(d.reference, path, x)
_outcome_term(::Any, ::Tuple, x) = false
function _outcome_term(c::AbstractOneOf, path::Tuple, x)
    k = _join_value_path(path)
    haskey(x, k) || return false
    return _nested_outcome_logpdf(c, x[k])
end
_nested_outcome_logpdf(::AbstractOneOf, ::Any) = false
# The swap for one nested slot: the joint score of the time and the outcome
# less the marginal density the step-keyed scorer gave the time. A slot with no
# outcome recorded was marginalised there and needs no swap. A node with no
# scalar marginal had its slot marginalised, so its joint score is added whole.
function _nested_outcome_logpdf(c::AbstractOneOf, v::NamedTuple)
    t = _slot_time(v)
    t === missing && return false
    origin = NamedTuple{(first(_flat_event_names(c)),)}((zero(t),))
    joint = logpdf(c, merge(origin, v))
    _has_scalar_marginal(c) || return joint
    return joint - logpdf(c, t)
end

# --- drawing nested outcome records --------------------------------------------

# Whether a composer has a one_of slot, so its draw carries nested records.
_has_one_of_slot(d::Union{Sequential, Parallel}) = any(_has_one_of_slot, d.components)
_has_one_of_slot(d::Varying) = _has_one_of_slot(d.reference)
_has_one_of_slot(::AbstractOneOf) = true
_has_one_of_slot(::Any) = false

# Draw a composer whose one_of slots record which outcome occurred. It follows
# the flat draw (`_composite_rand`): a chain stops once an event does not
# occur, and every other node draws its own flat values.
function _outcome_record_rand(rng::AbstractRNG, d::Union{Sequential, Parallel})
    vals = Any[]
    _outcome_rand!(vals, rng, d)
    return NamedTuple{_output_names(d)}(Tuple(vals))
end

function _outcome_rand!(vals, rng::AbstractRNG, d::Union{Sequential, Parallel})
    stopped = false
    for c in d.components
        if stopped
            _push_unrealised!(vals, c)
        else
            _outcome_rand!(vals, rng, c)
            d isa Sequential && !(c isa Parallel) && _unrealised(vals[end]) &&
                (stopped = true)
        end
    end
    return vals
end
_outcome_rand!(vals, rng::AbstractRNG, d::Varying) = _outcome_rand!(vals, rng, d.reference)
function _outcome_rand!(vals, rng::AbstractRNG, c::AbstractOneOf)
    _is_nonterminal(c) && _throw_nonterminal_nesting(c)
    push!(vals, Base.tail(rand(rng, c)))
    return vals
end
function _outcome_rand!(vals, rng::AbstractRNG, c)
    n = child_nleaves(c)
    buf = Vector{Union{Missing, Float64}}(undef, n)
    child_rand!(buf, 0, rng, c)
    append!(vals, buf)
    return vals
end

_unrealised(v) = v === missing
_unrealised(v::NamedTuple) = all(ismissing, v)

function _push_unrealised!(vals, d::Union{Sequential, Parallel})
    foreach(c -> _push_unrealised!(vals, c), d.components)
    return vals
end
_push_unrealised!(vals, d::Varying) = _push_unrealised!(vals, d.reference)
function _push_unrealised!(vals, c::AbstractOneOf)
    onames = Base.tail(_flat_event_names(c))
    push!(vals, NamedTuple{onames}(map(_ -> missing, onames)))
    return vals
end
function _push_unrealised!(vals, c)
    for _ in 1:child_nleaves(c)
        push!(vals, missing)
    end
    return vals
end
