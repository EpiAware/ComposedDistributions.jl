# --- nested outcome records
# ----------------------------------------------------
#
# A one_of node (a `Resolve` or `Compete`) nested in a `Parallel` or
# `Sequential` takes one value slot of the step-keyed record. A draw fills that
# slot with a nested record keyed by the node's outcomes: the winning outcome
# holds its time and the others are `missing`, as in the node's own event
# record without its origin. An outcome that is a chain has a time for each of
# its events, all from the start of the node. A record may give the slot either
# way: a nested record scores the time and the outcome jointly, and a plain time
# scores the time alone, marginal over the outcome.

# Whether a step-keyed record holds a nested outcome record anywhere.
_has_outcome_record(::Type{<:NamedTuple{K, T}}) where {K, T} = any(
    t -> t <: NamedTuple, fieldtypes(T)
)

# Score a step-keyed record slot by slot. The step-keyed score is a sum of one
# term per value slot: a leaf by its density at the value, a one_of node by its
# marginal density at a plain time or by its own event-record score for a
# nested record (the outcome's time and which outcome occurred, from an origin
# at zero). A `missing` slot adds nothing. Reading each slot on its own keeps
# numbers and `missing` out of one shared value vector, which Enzyme and
# Mooncake cannot differentiate through.
function _slot_record_logpdf(
        d::Union{Sequential, Parallel}, ::Val{V}, x::NamedTuple
    ) where {V}
    _check_record_slots(Val(V), x)
    return _slot_terms(d.components, Val(component_names(d)), Val(()), x)
end

# Whether a record goes slot by slot: it holds a nested outcome record, or
# every node of the tree is one the slot walk scores.
function _slot_scorable(d, x::NamedTuple)
    return _has_outcome_record(typeof(x)) || _slot_walkable(d)
end
function _slot_walkable(d::Union{Sequential, Parallel})
    return all(_slot_walkable, d.components)
end
_slot_walkable(d::Varying) = _slot_walkable(d.reference)
_slot_walkable(::AbstractOneOf) = true
_slot_walkable(::AbstractComposedDistribution) = false
_slot_walkable(::Any) = true

# The child names and the path to a slot are type parameters, so the slot's name
# is a compile-time constant rather than a string joined for every record.
_slot_terms(::Tuple{}, ::Val{()}, ::Val, x) = false
function _slot_terms(cs::Tuple, ::Val{N}, ::Val{path}, x) where {N, path}
    return _slot_term(first(cs), Val((path..., first(N))), x) +
        _slot_terms(Base.tail(cs), Val(Base.tail(N)), Val(path), x)
end
function _slot_term(d::Union{Sequential, Parallel}, path::Val, x)
    return _slot_terms(d.components, Val(component_names(d)), path, x)
end
function _slot_term(c::AbstractComposedDistribution, ::Val, x)
    return _throw_unsupported_outcome_slot(c)
end
_slot_term(c, path::Val, x) = _slot_value_term(c, path, x)
_slot_term(c::AbstractOneOf, path::Val, x) = _slot_value_term(c, path, x)
function _slot_value_term(c, path::Val, x)
    k = _slot_name(path)
    return _value_logpdf(c, k, x[k])
end
Base.@assume_effects :foldable _slot_name(::Val{path}) where {path} =
    _join_value_path(path)

_value_logpdf(c, k, ::Missing) = false
_value_logpdf(c, k, v::Real) = _step_logpdf(c, v)
_value_logpdf(c, k, ::NamedTuple) = _throw_not_an_outcome_slot(k)
function _value_logpdf(c::AbstractOneOf, k, v::NamedTuple)
    t = coalesce(values(v)...)
    t === missing && return false
    _is_nonterminal(c) && return _event_record_logpdf(c, v)
    names = component_names(c)
    (keys(v) === names || issetequal(keys(v), names)) &&
        count(!ismissing, values(v)) == 1 ||
        return _event_record_logpdf(c, v)
    j = findfirst(!ismissing, values(NamedTuple{names}(v)))
    return _outcome_logpdf(c, j, t)
end

# The joint density of outcome `j` occurring at time `t`, as the node's own
# record scorer computes it, without building the record's event vector.
_outcome_logpdf(c::Compete, j, t) =
    _hazard_cause_logpdf(c, j, t, _safe_step_logpdf)
function _outcome_logpdf(c::Resolve, j, t)
    _is_no_event(c.delays[j]) && return log(c.branch_probs[j])
    return _one_of_condition_logpdf(c.branch_probs, c.delays[j], t, j)
end

# A nested record the direct scorer does not take (other keys, or more than one
# outcome observed) goes through the node's own record scorer, which checks it.
function _event_record_logpdf(c::AbstractOneOf, v::NamedTuple, more = (;))
    t = coalesce(values(v)...)
    origin = NamedTuple{(first(_flat_event_names(c)),)}((zero(t),))
    return logpdf(c, merge(origin, v, more))
end

# The record's keys must be exactly the composer's value names.
_check_record_slots(::Val{V}, ::NamedTuple{V}) where {V} = nothing
function _check_record_slots(::Val{vnames}, x::NamedTuple) where {vnames}
    for k in keys(x)
        k in vnames || _throw_not_a_value_slot(k, vnames)
    end
    for k in vnames
        haskey(x, k) || _throw_missing_value_slot(k, vnames)
    end
    return nothing
end

@noinline function _throw_not_a_value_slot(k, vnames)
    throw(
        ArgumentError(
            "record field $(repr(k)) is not a value of this composer; " *
                "expected $(collect(vnames))"
        )
    )
end
@noinline function _throw_missing_value_slot(k, vnames)
    throw(
        ArgumentError(
            "record is missing the value $(repr(k)); expected " *
                "$(collect(vnames))"
        )
    )
end
@noinline function _throw_not_an_outcome_slot(k)
    throw(
        ArgumentError(
            "record field $(repr(k)) holds a nested record, but only the " *
                "slot of a nested resolve or compete node does"
        )
    )
end
@noinline function _throw_unsupported_outcome_slot(c)
    throw(
        ArgumentError(
            "a record with nested outcome records cannot score a nested " *
                "$(nameof(typeof(c))) node; give each outcome as a plain time"
        )
    )
end

# --- drawing nested outcome records
# --------------------------------------------

# Whether a composer has a one_of slot, so its draw carries nested records.
function _has_one_of_slot(d::Union{Sequential, Parallel})
    return any(_has_one_of_slot, d.components)
end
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
            d isa Sequential && !(c isa Parallel) &&
                !_has_ended(c, vals[end]) && (stopped = true)
        end
    end
    return vals
end
function _outcome_rand!(vals, rng::AbstractRNG, c::AbstractOneOf)
    push!(vals, _settle(Base.tail(rand(rng, c))))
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
# Whether a step reached its end, for the next step of a chain to start from.
_has_ended(c, v) = !_unrealised(v)
function _has_ended(c::AbstractOneOf, v::NamedTuple)
    _is_nonterminal(c) || return !_unrealised(v)
    ends = map(last, _outcome_blocks(typeof(c)))
    times = values(NamedTuple{Base.tail(_flat_event_names(c))}(v))
    return any(k -> times[k] !== missing, ends)
end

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
