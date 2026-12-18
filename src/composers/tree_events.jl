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
# `(:onset, :admit)` origin/target event names. A name with no single internal
# split (or a positional default) has no derivable split and returns `nothing`,
# so the caller falls back to positional event names. This is the underscored
# ("_" separator) event/value namespace, distinct from the dotted ("."
# separator) parameter-path namespace (`_join_path` / `_split_edge` in
# introspection.jl).
function _split_edge_name(name::Symbol)
    _is_positional_edge_name(name) && return nothing
    s = string(name)
    parts = split(s, '_')
    length(parts) == 2 || return nothing
    (isempty(parts[1]) || isempty(parts[2])) && return nothing
    return (Symbol(parts[1]), Symbol(parts[2]))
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

Event names are derived from the composer's edge names (an edge
`:onset_admit` gives origin `:onset` and target `:admit`); an edge with a
positional default name (`:step_i` / `:branch_i`) contributes the positional
event name `:event_i` instead. These event names key a data row (a linelist
column is an event time), distinct from the edge names
([`component_names`](@ref) / the parameter inventory).
"""
function _flat_event_names(d::Union{Sequential, Parallel})
    return _event_names_of(typeof(d))
end

# The walk reads only the tree's type, so the compiler folds the names of a
# concrete tree to a constant and `Val(_flat_event_names(d))` infers.
Base.@assume_effects :foldable function _event_names_of(::Type{T}) where {T}
    names = Symbol[]
    counter = Ref(0)
    origin = _root_origin_name(T, counter)
    push!(names, origin)
    _walk_targets!(names, T, origin, counter)
    return Tuple(names)
end

# A standalone `Resolve` node has only a positional origin; its outcome event
# names anchor at the parent event when nested (see `_walk_edge!` below), so on
# its own it exposes the origin plus one slot per outcome named by its outcomes.
_flat_event_names(c::AbstractOneOf) = (:event_1, component_names(c)...)

# The type-level view of a node the walks read: its child names and the types
# of its children, outcomes, default alternative or reference.
_node_names(::Type{<:Union{Sequential{n}, Parallel{n}}}) where {n} = n
_node_names(::Type{<:Compete{n}}) where {n} = n
_node_names(::Type{<:Resolve{n}}) where {n} = n
_child_types(::Type{T}) where {T} = Tuple(fieldtype(T, :components).parameters)
_outcome_types(::Type{T}) where {T} = Tuple(fieldtype(T, :delays).parameters)
_default_alternative(::Type{T}) where {T <: Choose} =
    first(fieldtype(T, :alternatives).parameters)

# The root origin event name E_0: derived from the first edge's name split, else
# positional. For a `Sequential` the first edge is `components[1]`; for a
# `Parallel` it is the first branch. A nested first child recurses to its own
# first edge.
function _root_origin_name(
        ::Type{T}, counter
    ) where {T <: Union{Sequential, Parallel}}
    pair = _root_origin_name_or_nothing(T)
    pair === nothing && return _next_event_name(counter)
    return pair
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
    return _root_origin_name_or_nothing(C)
end
# A nested `Choose` as a first edge derives its origin from the edge name split
# (a leaf alternative) or its default alternative's own first edge (a composer
# alternative); the alternatives share the slot layout, so the default names it.
function _edge_origin_pair(edge_name::Symbol, ::Type{C}) where {C <: Choose}
    return _edge_origin_pair(edge_name, _default_alternative(C))
end
function _root_origin_name_or_nothing(
        ::Type{T}
    ) where {T <: Union{Sequential, Parallel}}
    return _edge_origin_pair(_node_names(T)[1], _child_types(T)[1])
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
# (what a following chain step hangs off). A leaf edge pushes its single target
# (the second half of its split name, else positional); a nested composer
# recurses and returns its terminal (its last leaf for a chain, the shared
# origin for a parallel, mirroring `_terminal_offset`).
function _walk_edge!(
        names, edge_name::Symbol, ::Type, origin::Symbol, counter
    )
    split = _split_edge_name(edge_name)
    target = split === nothing ? _next_event_name(counter) : split[2]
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

# Allocate the next positional event name `:event_i`.
function _next_event_name(counter)
    counter[] += 1
    return Symbol(:event_, counter[])
end

# Whether a tuple of event names is the all-positional default layout (so a row
# is matched positionally, the documented fallback rather than by name).
function _all_positional_event_names(enames::Tuple)
    return all(n -> _has_positional_suffix(string(n), "event_"), enames)
end

# --- pure row -> event-vector / reserved-field parsing ----------------------
#
# These map a `NamedTuple` table row to the flat event vector and read the
# reserved (non-event) fields, so every record scorer matches rows by name the
# same way.

# Reserved row fields that are not events: a multiplicity weight (`weight` /
# `count`), a per-record observation horizon (`obs_time`, the hanta
# right-truncation observation time D), a per-record δ-bounded
# observation-window width (`obs_window`, which adds a lower edge a width δ
# below the horizon, giving the finite window `[obs_time - δ, obs_time]`), and a
# per-record Resolve branch-probability override (`branch_probs`) that rides a
# nested-Resolve tree row and is excluded from by-name event matching.
const _RESERVED_ROW_FIELDS = (
    :weight, :count, :obs_time, :obs_window, :interval, :branch_probs,
    :branch_prob,
)

@doc raw"""
The reserved per-record field names in a scoring row.

A row passed to `logpdf(tree, row)` (or a table of such rows) is matched to the
tree's events by name; these reserved names are read for their own meaning
instead of being treated as events, and every other field must be an event of
the tree. Returned as a `Tuple` of `Symbol`s. Each reserved field, with its
owner, type, default and when it is read:

- `weight` / `count` (the scorer; `Real`; default `1`, unweighted): read when a
  row carries a multiplicity.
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
- `branch_probs` / `branch_prob` (a nested `Resolve`; probabilities; default the
  node's own): read when a row overrides a Resolve's branch split.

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

(:weight, :count, :obs_time, :obs_window, :interval, :branch_probs, :branch_prob)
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

# The event values of a row in field order, dropping the reserved weight/count
# fields, as a `Vector{Union{Missing, Float64}}` (one entry per event, `missing`
# admitted). The `Missing`-admitting element type keeps the censored composer
# `logpdf` specialisation selected even for an all-observed row. This is
# the positional fallback, used only when a composer carries no derivable event
# names (its edges are positional defaults).
function _row_event_vector(row::NamedTuple)
    ks = filter(k -> !(k in _RESERVED_ROW_FIELDS), keys(row))
    out = Vector{Union{Missing, Float64}}(undef, length(ks))
    for (i, k) in enumerate(ks)
        v = row[k]
        out[i] = v === missing ? missing : Float64(v)
    end
    return out
end

# The event vector for a composer `d` from a `row`, matched to the tree's flat
# event names by name: `row.onset, row.admit, row.death` land in their
# slots regardless of field order, `missing` fields drive the dispatch, and a
# reserved field is excluded. When the tree's event names are all positional
# defaults (`:event_i`), the row is matched positionally (the fallback).
function _row_event_vector(d::Union{Sequential, Parallel}, row::NamedTuple)
    enames = _flat_event_names(d)
    _all_positional_event_names(enames) && return _row_event_vector(row)
    return _row_event_vector_by_name(enames, row)
end

# Build the by-name event vector: validate every non-reserved row field is a
# known event, then place each event by name (a missing required event errors).
function _row_event_vector_by_name(enames::Tuple, row::NamedTuple)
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
    out = Vector{Union{Missing, Float64}}(undef, length(enames))
    for (i, name) in enumerate(enames)
        haskey(row, name) || throw(
            ArgumentError(
                "row is missing required event $(repr(name)); expected " *
                    "events $(collect(enames))"
            )
        )
        v = row[name]
        out[i] = v === missing ? missing : Float64(v)
    end
    return out
end

# The follow-up horizon `obs_time` carried by a row, or `nothing` when the row
# has none (or it is `missing`). Record data, so it is read as `Float64`.
function _row_obs_time(row::NamedTuple)
    haskey(row, :obs_time) || return nothing
    D = row.obs_time
    return D === missing ? nothing : Float64(D)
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
