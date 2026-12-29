# Tree event names (edge name -> origin/target event names) and the by-name
# row -> event-vector mapping used by downstream scoring. See `event_names`'s
# docstring (introspection.jl) for the edge-name-vs-event-name distinction;
# this file derives event names from edge names and matches a NamedTuple row
# to the flat event vector by name.

# --- edge-name -> (origin, target) event names ------------------------------

# Whether `s` is `prefix` immediately followed by one or more ASCII digits and
# nothing else (the positional-default shape `prefix_1`, `prefix_2`, ...). Plain
# string scan, no `Regex`: a compiled `Regex` uses a try/catch that Mooncake
# reverse cannot differentiate, and this runs on the AD'd scoring path (it is
# reached from `_flat_event_names` inside the differentiated `logpdf`).
function _has_positional_suffix(s::AbstractString, prefix::AbstractString)
    startswith(s, prefix) || return false
    rest = SubString(s, ncodeunits(prefix) + 1)
    isempty(rest) && return false
    return all(c -> '0' <= c <= '9', rest)
end

# Whether an edge name is a positional default (`:step_i` / `:branch_i`),
# carrying no real event names to derive an origin/target split from.
function _is_positional_edge_name(name::Symbol)
    s = string(name)
    return _has_positional_suffix(s, "step_") ||
        _has_positional_suffix(s, "branch_")
end

# Split an underscore-joined edge name `:onset_admit` into its
# `(:onset, :admit)` origin/target event names, or `nothing` for a name that is
# not of that form. This is the underscored ("_" separator) event/value
# namespace, distinct from the dotted ("." separator) parameter-path namespace
# (`_join_path` / `_split_edge` in introspection.jl).
function _split_edge_name(name::Symbol)
    _is_positional_edge_name(name) && return nothing
    s = string(name)
    parts = split(s, '_')
    length(parts) == 2 || return nothing
    (isempty(parts[1]) || isempty(parts[2])) && return nothing
    return (Symbol(parts[1]), Symbol(parts[2]))
end

# The event a step ends in: `admit` for `:onset_admit`, the step's own name when
# it is not of that form, and a number for a default name.
function _target_event(edge_name::Symbol, counter)
    _is_positional_edge_name(edge_name) && return _next_event_name(counter)
    split = _split_edge_name(edge_name)
    return split === nothing ? edge_name : split[2]
end

# --- flat event-name layout for a tree --------------------------------------

@doc raw"""
    _flat_event_names(d)

The internal worker behind the public [`event_names`](@ref) (flat) accessor: the
tuple of event names matching the scored event vector `[E_0, E_1, ..., E_k]`,
the root origin event followed by one target event per edge in depth-first
order. Built by appending into a `Symbol[]` and freezing to a tuple, mirroring
the `composed_to_table` pre-order walk; edge names are read from the parent
composer's `names` field (a leaf edge does not store its own name), so each
child is visited paired with its edge name.

A step names the event it ends in: `:onset_admit` gives the origin `:onset` and
the target `:admit`, and any other name, such as `:report`, is the target
itself.
The origin is `:origin` when no step names it, and a step with a default name
(`:step_i` / `:branch_i`) ends in `:event_i`.
These event names key a data row (a linelist column is an event time), distinct
from the edge names ([`component_names`](@ref) / the parameter inventory).
"""
function _flat_event_names(d::Union{Sequential, Parallel})
    return _event_names_of(typeof(d))
end

# The walk reads only the tree's type, so the compiler folds the names of a
# concrete tree to a constant and `Val(_flat_event_names(d))` infers.
Base.@assume_effects :foldable function _event_names_of(::Type{T}) where {T}
    names = Symbol[]
    counter = Ref(0)
    origin = something(_root_origin_name(T), :origin)
    push!(names, origin)
    _walk_targets!(names, T, origin, counter)
    return Tuple(names)
end

# A one_of node on its own has no step to name its origin; nested, its outcomes
# anchor at the parent event (see `_walk_edge!` below).
_root_origin_name(::Type{<:AbstractOneOf}) = nothing
function _walk_targets!(
        names, ::Type{T}, origin::Symbol, counter
    ) where {T <: AbstractOneOf}
    _walk_edge!(names, origin, T, origin, counter)
    return nothing
end

# The names that two events of a tree share, which a record cannot tell apart.
function _repeated_events(names)
    return Tuple(unique(filter(e -> count(==(e), names) > 1, collect(names))))
end
@noinline function _throw_repeated_events(repeated)
    throw(
        ArgumentError(
            "more than one step of this tree ends in " *
                "$(join(repr.(repeated), ", ")), so a record of event times " *
                "cannot tell them apart; give each step a name of its own"
        )
    )
end
function _check_event_names(names)
    repeated = _repeated_events(names)
    isempty(repeated) || _throw_repeated_events(repeated)
    return names
end

# The type-level view of a node the walks read: its child names and the types
# of its children, outcomes, default alternative or reference.
_node_names(::Type{<:Union{Sequential{n}, Parallel{n}}}) where {n} = n
_node_names(::Type{<:Compete{n}}) where {n} = n
_node_names(::Type{<:Resolve{n}}) where {n} = n
_child_types(::Type{T}) where {T} = Tuple(fieldtype(T, :components).parameters)
_outcome_types(::Type{T}) where {T} = Tuple(fieldtype(T, :delays).parameters)
_default_alternative(::Type{T}) where {T <: Choose} =
    first(fieldtype(T, :alternatives).parameters)

# The root origin event name, from the first step of a chain or the first branch
# that names it, or `nothing`. A nested child recurses to its own first step.
function _root_origin_name(::Type{T}) where {T <: Sequential}
    return _edge_origin_pair(_node_names(T)[1], _child_types(T)[1])
end
function _root_origin_name(::Type{T}) where {T <: Parallel}
    for (name, C) in zip(_node_names(T), _child_types(T))
        origin = _edge_origin_pair(name, C)
        origin === nothing || return origin
    end
    return nothing
end

# The origin event name implied by an edge: the first half of a split edge name,
# recursing into a nested child's first edge. `nothing` when no name splits.
function _edge_origin_pair(edge_name::Symbol, ::Type)
    split = _split_edge_name(edge_name)
    return split === nothing ? nothing : split[1]
end
function _edge_origin_pair(
        edge_name::Symbol, ::Type{C}
    ) where {C <: Union{Sequential, Parallel}}
    return _root_origin_name(C)
end
# A nested `Choose` as a first edge derives its origin from the edge name split
# (a leaf alternative) or its default alternative's own first edge (a composer
# alternative); the alternatives share the slot layout, so the default names it.
function _edge_origin_pair(edge_name::Symbol, ::Type{C}) where {C <: Choose}
    return _edge_origin_pair(edge_name, _default_alternative(C))
end

# Append the target event(s) of each edge of composer `T` hanging off `origin`.
# A `Sequential` threads the terminal event forward step to step; a `Parallel`
# hangs every branch off the shared origin.
function _walk_targets!(
        names, ::Type{T}, origin::Symbol, counter
    ) where {T <: Sequential}
    prev = origin
    for (name, C) in zip(_node_names(T), _child_types(T))
        prev = _walk_edge!(names, name, C, prev, counter)
    end
    return nothing
end
function _walk_targets!(
        names, ::Type{T}, origin::Symbol, counter
    ) where {T <: Parallel}
    for (name, C) in zip(_node_names(T), _child_types(T))
        _walk_edge!(names, name, C, origin, counter)
    end
    return nothing
end

# Append one edge's target event(s) and return the edge's terminal event name
# (what a following chain step hangs off). A leaf edge pushes its single target;
# a nested composer recurses and returns its terminal (its last leaf for a
# chain, the shared origin for a parallel).
function _walk_edge!(
        names, edge_name::Symbol, ::Type, origin::Symbol, counter
    )
    target = _target_event(edge_name, counter)
    push!(names, target)
    return target
end
function _walk_edge!(
        names, edge_name::Symbol, ::Type{C}, origin::Symbol, counter
    ) where {C <: Union{Sequential, Parallel}}
    _walk_targets!(names, C, origin, counter)
    return _nested_terminal_name(C, names, origin)
end

# A nested `Resolve` edge contributes event name(s) per outcome, anchored at the
# parent `origin`. A leaf outcome (a plain delay) is one event slot named by the
# outcome: the death/discharge columns of a record are each their own slot, so
# the observed outcome is identified by which slot is present. A non-terminal
# outcome whose payload is a composer subtree instead emits the subtree's event
# names, anchored at the outcome's resolution event (the subtree origin),
# sharing that slot exactly like a nested-composer origin: the outcome's
# resolution is the subtree origin, so the subtree's `_walk_targets!` hangs off
# it rather than introducing a fresh origin slot. The edge/parameter names are
# unaffected (params still belong to the Resolve outcomes, see
# `composed_to_table`). A Resolve is a terminal node for a following chain step
# (the chain does not continue through a single outcome), so its terminal name
# is the shared origin it hangs off.
function _walk_edge!(
        names, edge_name::Symbol, ::Type{C}, origin::Symbol, counter
    ) where {C <: AbstractOneOf}
    for (oname, D) in zip(_node_names(C), _outcome_types(C))
        _walk_one_of_outcome!(names, oname, D, origin, counter)
    end
    return origin
end

# Append the event name(s) of one one_of outcome. A leaf outcome pushes its
# single name; a composer outcome walks its subtree anchored at the outcome's
# resolution event (the subtree origin). The outcome name itself is not pushed
# for a composer outcome: that name labels the resolution event, which is the
# parent anchor shared into the subtree (no extra slot), so the subtree's own
# target events fill the outcome's slice.
function _walk_one_of_outcome!(
        names, oname::Symbol, ::Type, origin::Symbol, counter
    )
    push!(names, oname)
    return nothing
end
function _walk_one_of_outcome!(
        names, oname::Symbol, ::Type{D}, origin::Symbol, counter
    ) where {D <: Union{Sequential, Parallel}}
    _walk_targets!(names, D, oname, counter)
    return nothing
end

# A `Choose` outcome routes to one alternative of a shared event-slot width; its
# default alternative names the slot(s), anchored at the outcome's resolution.
function _walk_one_of_outcome!(
        names, oname::Symbol, ::Type{D}, origin::Symbol, counter
    ) where {D <: Choose}
    return _walk_one_of_outcome!(
        names, oname, _default_alternative(D), origin, counter
    )
end

# A nested `Resolve` outcome (a one_of node as a one_of branch) recurses
# through the one_of walk, anchored at the outcome's resolution event.
function _walk_one_of_outcome!(
        names, oname::Symbol, ::Type{D}, origin::Symbol, counter
    ) where {D <: AbstractOneOf}
    _walk_edge!(names, oname, D, oname, counter)
    return nothing
end

# A nested `Choose` edge contributes the event name(s) of its default (first)
# alternative: the alternatives share one event-slot width, so the slot layout
# is the same whichever routes, and the default names it for `event_names` /
# `rand`. A leaf alternative pushes the split target of the edge name (so a
# `:admit_death` Choose edge still names its slot `:death`); a composer
# alternative recurses through its own walk.
function _walk_edge!(
        names, edge_name::Symbol, ::Type{C}, origin::Symbol, counter
    ) where {C <: Choose}
    return _walk_edge!(
        names, edge_name, _default_alternative(C), origin, counter
    )
end

_nested_terminal_name(::Type{<:Parallel}, names, origin::Symbol) = origin
_nested_terminal_name(::Type{<:Sequential}, names, origin::Symbol) = names[end]

# Generated, so that no backend meets the string work of the walk above, and
# after it, so that it is seen.
@generated function _flat_event_names(::T) where {T <: AbstractOneOf}
    return QuoteNode(_event_names_of(T))
end

# Allocate the next positional event name `:event_i`.
function _next_event_name(counter)
    counter[] += 1
    return Symbol(:event_, counter[])
end

# --- pure row -> event-vector / reserved-field parsing ----------------------
#
# These map a `NamedTuple` table row to the flat event vector and read the
# reserved (non-event) fields, so every record scorer matches rows by name the
# same way.

# Record fields that are not events. `reserved_record_fields` says what each is.
const _RESERVED_ROW_FIELDS = (:count, :obs_time, :obs_window, :interval)

# A record with a `count` stands for that many people with the same record, so
# its score is multiplied by it. No people score zero, even with a record that
# cannot happen.
function _counted_logpdf(d, x::NamedTuple)
    n = _checked_count(x.count)
    return _n_times(n, (n > 0) * logpdf(d, _without_count(x)))
end
function _checked_count(n)
    n isa Real && isfinite(n) && isinteger(n) && n >= 0 || _throw_count(n)
    return Int(n)
end
@noinline function _throw_count(n)
    throw(
        ArgumentError(
            "a record's `count` must be a whole number of people, zero or " *
                "more; got $(repr(n))"
        )
    )
end
@generated function _without_count(x::NamedTuple{K}) where {K}
    return :(NamedTuple{$(filter(!=(:count), K))}(x))
end

@doc raw"""
The reserved per-record field names in a scoring row.

A row passed to `logpdf(tree, row)` (or a table of such rows) is matched to the
tree's events by name; these reserved names are read for their own meaning
instead of being treated as events, and every other field must be an event of
the tree. Returned as a `Tuple` of `Symbol`s. Each reserved field, with its
owner, type, default and when it is read:

- `count` (every record scorer; a whole number; default `1`): how many people
  have this record. Its score is multiplied by it.
- `obs_time` (the record scorer; `Real`; default none): the record's follow-up
  time `D`. An event observed after it is an error, and a node with no outcome
  by `D` is right censored there: it scores the probability that no outcome has
  occurred by `D`. It does not condition the observed events on being seen by
  `D`; that selection is truncation. On a step-keyed `parallel` or
  `sequential` record, a missing step is right censored at `D` in the same way.
- `obs_window` (a [`TruncatedTree`](@ref); `Real`; default none): under
  `truncated(tree; on = event)`, narrows the selection to the event happening
  in `[obs_time - δ, obs_time]`.
- `interval` (the event-time scorer; `Real`; default none): the width of each
  exact event time's window, so a time `t` means the window `[t, t + interval)`
  (daily data has `interval = 1`).

The covariate context read by a [`Varying`](@ref) leaf is a separate namespace:
a single flat bag keyed by bare covariate name (`Context(time = 4.0)`), shared
across every leaf, so an observed covariate and a sampler-threaded latent
parameter share one channel. Covariate names are open (any `Symbol`), so they
are not validated against a fixed registry the way these reserved row fields
are. Instead `with_covariates` refuses a name the context already carries, and
`rebind_covariates` changes only names it carries, so a collision or a
misspelling is an error rather than a silent overwrite.

# Examples
```jldoctest
using ComposedDistributions

reserved_record_fields()

# output

(:count, :obs_time, :obs_window, :interval)
```

# See also
- [`event_names`](@ref): the event namespace a row is otherwise matched against.
- [`composed_to_table`](@ref): the parameter namespace (dotted node paths).
"""
reserved_record_fields() = _RESERVED_ROW_FIELDS

# Bounded Levenshtein distance, for suggesting a reserved field a row mis-typed.
function _edit_distance(a::AbstractString, b::AbstractString)
    d = collect(0:length(b))
    for (i, ca) in enumerate(a)
        prev, d[1] = d[1], i
        for (j, cb) in enumerate(b)
            prev, d[j + 1] = d[j + 1],
                min(d[j + 1] + 1, d[j] + 1, prev + (ca == cb ? 0 : 1))
        end
    end
    return d[end]
end

# The reserved field a row key looks like a misspelling of (edit distance <= 2),
# or `nothing`. Guards against silently treating `:obs_tim` as an event name.
function _reserved_near_miss(k::Symbol)
    ks = String(k)
    best, bestd = nothing, typemax(Int)
    for r in _RESERVED_ROW_FIELDS
        dd = _edit_distance(ks, String(r))
        dd < bestd && ((best, bestd) = (r, dd))
    end
    return bestd <= 2 ? best : nothing
end

# Check that every non-reserved row field is a known event, and that no event
# is left out.
function _check_event_fields(enames::Tuple, row::NamedTuple)
    for k in keys(row)
        k in _RESERVED_ROW_FIELDS && continue
        k in enames && continue
        near = _reserved_near_miss(k)
        throw(
            ArgumentError(
                "row field $(repr(k)) is not an event of this tree; " *
                    "expected events $(collect(enames)) (reordering is " *
                    "allowed; names are not)" *
                    (
                    near === nothing ? "" :
                        ". Did you mean the reserved field $(repr(near))? " *
                        "Reserved fields are " *
                        "$(collect(reserved_record_fields()))"
                )
            )
        )
    end
    for name in enames
        haskey(row, name) || throw(
            ArgumentError(
                "row is missing required event $(repr(name)); expected " *
                    "events $(collect(enames))"
            )
        )
    end
    return nothing
end

# A row's times of the events `E` as the number type `T`, so that they can be
# indexed, with `NaN` for an event not seen.
function _event_times(::Type{T}, ::Val{E}, row::NamedTuple) where {T, E}
    return map(v -> _time_or_nan(T, v), values(NamedTuple{E}(row)))
end
_time_or_nan(::Type{T}, v) where {T} = v === missing ? T(NaN) : T(v)

# The follow-up horizon `obs_time` carried by a row, or `nothing` when the row
# has none (or it is `missing`).
function _row_obs_time(row::NamedTuple)
    haskey(row, :obs_time) || return nothing
    D = row.obs_time
    return D === missing ? nothing : float(D)
end

# An observed event later than the record's follow-up horizon contradicts it.
function _check_within_follow_up(t::Real, D::Real, name)
    t <= D && return nothing
    throw(
        ArgumentError(
            "event $(repr(name)) is observed at $t, after the record's " *
                "obs_time $D; an event is only observed by its follow-up time"
        )
    )
end
