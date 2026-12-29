# ============================================================================
# event_times / event_increments: per-step increments <-> absolute positions
# ============================================================================
#
# A draw from a composed tree (`rand`) is a record of per-step increments,
# keyed by the per-value leaf names (`_value_names`, the same keys `logpdf`
# consumes). `event_times` converts such a record into absolute positions
# measured from the tree's origin; `event_increments` is the exact inverse.
#
# The layout is the one the value-name walk already derives, so a caller never
# reconstructs the topology by hand: a `Sequential` threads a running position
# through its steps (chain accumulation), a `Parallel`'s branches each anchor on
# their shared parent position (the origin), and a chain continuing past a
# nested `Parallel` resumes from that parent, matching `_nested_terminal_name`.
# A `Choose` is a single value slot, one increment from its parent like any
# leaf. A `Resolve`/`Compete` slot holds one value per outcome (`missing` for
# those that did not occur), or one per step of an outcome that is a chain, each
# from the node's parent, and a chain continues from the outcome that occurred.
# Positions are unitless distance from the origin; calendar mapping belongs to
# the model layer.

# The record's time type: its numeric values promoted to one type (AD `Dual`s
# flow too), reading through a one_of slot's outcomes and past `missing`.
function _record_valtype(rec::NamedTuple)
    return promote_type(Float64, map(_value_type, values(rec))...)
end
_value_type(x) = nonmissingtype(typeof(x))
function _value_type(x::NamedTuple)
    return promote_type(Float64, map(_value_type, values(x))...)
end

# Walk the tree over its record's values `vals`, one per name of `_value_names`,
# from `base`, the time of the parent. `to` turns a value into what is kept, and
# `at` gives the position of the event it is for. The result is what was kept,
# the position the next step of a chain starts from, and the values left over.
# By recursion over tuples, so that it infers.
function _walk_times(to::F, at::G, d::Sequential, vals, base) where {F, G}
    return _walk_steps(to, at, d.components, vals, base)
end
_walk_steps(to, at, ::Tuple{}, vals, base) = (), base, vals
function _walk_steps(to::F, at::G, steps::Tuple, vals, base) where {F, G}
    kept, stop, rest = _walk_times(to, at, first(steps), vals, base)
    later, last_stop, left = _walk_steps(
        to, at, Base.tail(steps), rest, stop
    )
    return (kept..., later...), last_stop, left
end
# Parallel branches all start from `base`, and so does a step after them.
function _walk_times(to::F, at::G, d::Parallel, vals, base) where {F, G}
    kept, left = _walk_branches(to, at, d.components, vals, base)
    return kept, base, left
end
_walk_branches(to, at, ::Tuple{}, vals, base) = (), vals
function _walk_branches(to::F, at::G, branches::Tuple, vals, base) where {F, G}
    kept, _, rest = _walk_times(to, at, first(branches), vals, base)
    others, left = _walk_branches(to, at, Base.tail(branches), rest, base)
    return (kept..., others...), left
end
function _walk_times(
        to::F, at::G, ::AbstractOneOf, vals::Tuple{NamedTuple, Vararg}, base
    ) where {F, G}
    outcomes = first(vals)
    stop = at(base, _occurred(values(outcomes)))
    return (map(v -> to(base, v), outcomes),), stop, Base.tail(vals)
end
function _walk_times(to::F, at::G, ::Any, vals, base) where {F, G}
    v = first(vals)
    return (to(base, v),), at(base, v), Base.tail(vals)
end
# The value of the outcome that occurred, which is its last when it is a chain,
# or `missing` when none did.
_occurred(::Tuple{}) = missing
_occurred(vals::Tuple) = _occurred(last(vals), Base.front(vals))
_occurred(::Missing, before::Tuple) = _occurred(before)
_occurred(v, ::Tuple) = v

function _walk_record(to::F, at::G, d, rec) where {F, G}
    names = _value_names(d)
    vals = values(NamedTuple{names}(rec))
    kept, _, _ = _walk_times(to, at, d, vals, zero(_record_valtype(rec)))
    return NamedTuple{names}(kept)
end

@doc """
Convert a drawn record of per-step increments into absolute positions measured
from the composed tree's origin.

A draw from `d` (`rand(d)`) records each event as an increment from its
predecessor. `event_times` accumulates these into absolute positions: chain
steps sum along the chain, parallel branches each measure from the shared
origin, and a resolved/racing node reports the position of the outcome that
fired, which the next step of a chain starts from.
The result is keyed exactly like the input record and stays in unitless
distance from the origin.
[`event_increments`](@ref) is the inverse.

Pass a `Vector` of records for a batch; each row is transformed independently.

# Arguments
- `d`: the composed tree (a `Sequential` or `Parallel`) the record was drawn
  from; a bare leaf or one_of node errors, having no per-step chain.
- `record`: a single drawn record (`NamedTuple`) of per-step increments, or a
  `Vector` of such records for a batch.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    path = sequential(:step_a => LogNormal(0.5, 0.4),
        :step_b => Gamma(2.0, 1.0)),
    side = Gamma(1.5, 1.0)))
event_times(tree, (path_step_a = 1.0, path_step_b = 2.0, side = 3.0))

# output

(path_step_a = 1.0, path_step_b = 3.0, side = 3.0)
```

# See also
- [`event_increments`](@ref): the inverse transform.
- [`event_names`](@ref): the flat event layout this reuses.
"""
function event_times(d::Union{Sequential, Parallel}, rec::NamedTuple)
    return _walk_record(+, +, d, rec)
end
function event_times(d::Union{Sequential, Parallel}, table::AbstractVector)
    return [event_times(d, row) for row in table]
end
function event_times(d::UnivariateDistribution, ::Any)
    _throw_bare_record("event_times", d)
end

@doc """
Invert [`event_times`](@ref): convert a record of absolute positions back into
the per-step increments the scorer (`logpdf`) consumes.

`event_increments(d, event_times(d, record)) == record`. Pass a `Vector` of
records for a batch.

# Arguments
- `d`: the composed tree (a `Sequential` or `Parallel`) the record was drawn
  from; a bare leaf or one_of node errors, having no per-step chain.
- `record`: a single record (`NamedTuple`) of absolute positions, or a `Vector`
  of such records for a batch.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(:a => LogNormal(0.5, 0.4), :b => Gamma(2.0, 1.0))
event_increments(tree, (a = 1.0, b = 3.0))

# output

(a = 1.0, b = 2.0)
```

# See also
- [`event_times`](@ref): the forward transform.
"""
function event_increments(d::Union{Sequential, Parallel}, rec::NamedTuple)
    return _walk_record((base, t) -> t - base, (base, t) -> t, d, rec)
end
function event_increments(d::Union{Sequential, Parallel}, table::AbstractVector)
    return [event_increments(d, row) for row in table]
end
function event_increments(d::UnivariateDistribution, ::Any)
    _throw_bare_record("event_increments", d)
end

# A bare leaf / one_of at the top level has no per-step chain to accumulate;
# these transforms need a composed tree. A clear error beats a MethodError.
@noinline function _throw_bare_record(fn, d)
    throw(
        ArgumentError(
            "$(fn) needs a composed tree (a Sequential or Parallel); a " *
                "bare $(nameof(typeof(d))) leaf/one_of node has no per-step " *
                "record to transform"
        )
    )
end
