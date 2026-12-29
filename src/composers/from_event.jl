@doc raw"""

A leaf timed from a named earlier event of the same record.

`FromEvent{name}` wraps a delay `dist` so its event happens `dist` after the
event `name`, not after the leaf's own origin in the tree.
The anchor is drawn and scored once.
Once the anchor's time is known the leaf is the delay shifted by the gap from
its own origin to the anchor, so it races, branches and chains like any other
delay.

It is built with [`from_event`](@ref); see there for what is supported.

# Fields
- the anchor event (`Symbol`) lives in the `name` type parameter.
- `dist`: the delay from the anchor event.

See also: [`from_event`](@ref)
"""
struct FromEvent{name, D} <: UnivariateDistribution{ValueSupport}
    "The delay from the anchor event."
    dist::D
end

FromEvent{name}(dist::D) where {name, D} = FromEvent{name, D}(dist)

@doc raw"""

Time a delay from a named earlier event of the same record.

`from_event(name, d)` is a leaf whose event happens `d` after the event `name`,
which is drawn and scored once.
Use it when two laws on different clocks meet in one case, for example a race
between a delay from onset and a delay from the root.
The anchor is an event name, as [`event_names`](@ref) lists them, drawn before
the leaf: an earlier sibling or step, or an event on the path to the leaf.
A leaf edge names its event with a split name, so `infection_onset` ends at
the event `onset`.

`rand` of the whole tree draws the anchor first and times the leaf from it, so
a race picks its winner on one clock.
An event-keyed record scores the leaf from the anchor's time; the anchor and
the leaf's own origin must be observed exactly.
A windowed or missing anchor, a step-keyed record and the leaf's marginal
`logpdf` throw an error.
An `Uncertain` delay stays uncertain: the wrapper goes inside it.

# Arguments
- `name`: the anchor event.
- `d`: the delay from the anchor.

# Examples
```jldoctest
using ComposedDistributions, Distributions

case = compose((
    infection_onset = LogNormal(1.5, 0.5),
    isolation = compete(
        :self => from_event(:onset, Exponential(2.0)),
        :traced => Gamma(4.0, 2.0),
    ),
))
record = (infection = 0.0, onset = 4.0, self = 5.0, traced = missing)
isfinite(logpdf(case, record))

# output

true
```

See also: [`FromEvent`](@ref)
"""
function from_event(name::Symbol, d)
    leaf = _as_leaf(d)
    return FromEvent{name, typeof(leaf)}(leaf)
end
# Both type parameters are given, so a literal anchor name stays in
# the inferred type.
from_event(name::Symbol, d::Uncertain) =
    Uncertain(from_event(name, d.template), d.specs)

_anchor_name(::FromEvent{name}) where {name} = name

# --- the leaf protocol --------------------------------------------------------

get_dist(d::FromEvent) = d.dist
function rewrap_leaf(d::FromEvent{name}, inner) where {name}
    return FromEvent{name}(rewrap_leaf(d.dist, inner))
end
node_attributes(::FromEvent{name}) where {name} = (; from_event = name)
function from_table(::Type{<:FromEvent}, inner, attrs::NamedTuple)
    return from_event(attrs.from_event, inner)
end
set_extra_leaf_params(d::FromEvent, ::NamedTuple{()}) = d
function set_extra_leaf_params(
        d::FromEvent{name}, vals::NamedTuple
    ) where {name}
    return FromEvent{name}(set_extra_leaf_params(d.dist, vals))
end
function instantiate(d::FromEvent{name}, ctx::AbstractContext) where {name}
    return FromEvent{name}(instantiate(d.dist, ctx))
end
has_varying(d::FromEvent) = has_varying(d.dist)
_estimated_varying(d::FromEvent) = _estimated_varying(d.dist)
_walk_covariates!(acc, d::FromEvent, path) =
    _walk_covariates!(acc, d.dist, path)
uncertain_specs(d::FromEvent) = uncertain_specs(d.dist)
function _draw_concrete(rng::AbstractRNG, d::FromEvent{name}, memo) where {name}
    return FromEvent{name}(_draw_concrete(rng, d.dist, memo))
end

Base.eltype(::Type{<:FromEvent{name, D}}) where {name, D} = eltype(D)
params(d::FromEvent) = params(d.dist)

function Base.show(io::IO, d::FromEvent{name}) where {name}
    print(io, "from_event(", repr(name), ", ", _leaf_label(d.dist), ")")
    return nothing
end

# On its own the leaf has no clock: its law depends on the anchor's time.
for f in (:logpdf, :pdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile)
    @eval $f(d::FromEvent, ::Real) = _throw_unanchored(d)
end
branch_logdensity(d::FromEvent, ::Real) = _throw_unanchored(d)
Base.rand(::AbstractRNG, d::FromEvent) = _throw_unanchored(d)
minimum(d::FromEvent) = _throw_unanchored(d)
maximum(d::FromEvent) = _throw_unanchored(d)

@noinline function _throw_unanchored(d::FromEvent)
    throw(
        ArgumentError(
            "$(repr(d)) is timed from the event $(repr(_anchor_name(d))), " *
                "so it has no law on its own. Draw the whole tree with " *
                "`rand`, or score it with an event-keyed record that " *
                "observes $(repr(_anchor_name(d))) exactly."
        )
    )
end

# --- anchoring a tree on known event times ------------------------------------

# Whether a node holds an anchored leaf anywhere below it.
_has_anchor(::FromEvent) = true
_has_anchor(d::Union{Sequential, Parallel}) = any(_has_anchor, d.components)
_has_anchor(c::AbstractOneOf) = any(_has_anchor, c.delays)
_has_anchor(d::Varying) = _has_anchor(d.reference)
_has_anchor(d::Choose) = any(_has_anchor, d.alternatives)
_has_anchor(::Any) = false

# The node with each anchored leaf directly under it replaced by its delay
# shifted from the node's origin, at time `t0`, to its anchor. `time(name)`
# gives an event's time.
_anchored(d, t0, time) = d
function _anchored(d::FromEvent, t0, time)
    return d.dist + (time(_anchor_name(d)) - t0)
end
function _anchored(c::Compete, t0, time)
    delays = map(k -> _anchored(k, t0, time), c.delays)
    return Compete(component_names(c), delays)
end
function _anchored(c::Resolve, t0, time)
    delays = map(k -> _anchored(k, t0, time), c.delays)
    return Resolve(
        component_names(c), delays, c.branch_probs, c.branch_prob_prior
    )
end

# --- anchoring an event-keyed record ------------------------------------------

# The time of each event a record observes exactly, looked up by name: an
# anchored leaf reads its anchor and its own origin from it.
struct _RecordClock{E, O}
    obs::O
end
function _record_clock(::Val{E}, obs::Tuple) where {E}
    return _RecordClock{E, typeof(obs)}(obs)
end

function (clock::_RecordClock{E})(name::Symbol) where {E}
    k = findfirst(==(name), E)
    k === nothing && _throw_unknown_anchor(name, E)
    return _exact_time(clock.obs[k], name)
end
_exact_time(o::_Exact, name) = o.t
_exact_time(o, name) = _throw_inexact_anchor(name)

@noinline function _throw_unknown_anchor(name, events)
    throw(
        ArgumentError(
            "from_event($(repr(name)), …) names no event of this tree; " *
                "events are $(collect(events))"
        )
    )
end
@noinline function _throw_inexact_anchor(name)
    throw(
        ArgumentError(
            "an anchored leaf is scored from exact event times, but event " *
                "$(repr(name)) is windowed or missing in this record"
        )
    )
end

# A chain with each anchored step shifted from its own origin, the event
# before it, to its anchor.
_anchor_chain(d::Sequential, obs, clock) =
    _anchor_branch(d, _record_events(clock), clock)

# The branches of a Parallel tree, each anchored step shifted from its own
# origin to its anchor.
function _anchor_parallel(d::Parallel, obs, clock)
    _has_anchor(d) || return d.components
    E = _record_events(clock)
    return _anchor_branches(d.components, E[1], Base.tail(E), clock)
end
_anchor_branches(::Tuple{}, origin, rest, clock) = ()
function _anchor_branches(branches::Tuple, origin, rest, clock)
    b = first(branches)
    block, others = _split_block(rest, Val(_branch_nevents(b)))
    head = _anchor_branch(b, (origin, block...), clock)
    tail = _anchor_branches(Base.tail(branches), origin, others, clock)
    return (head, tail...)
end
_anchor_branch(b, events, clock) =
    _has_anchor(b) ? _anchored(b, clock(first(events)), clock) : b
function _anchor_branch(b::Sequential, events, clock)
    _has_anchor(b) || return b
    steps = ntuple(Val(length(b.components))) do k
        c = b.components[k]
        _has_anchor(c) || return c
        c isa Parallel || return _anchored(c, clock(events[k]), clock)
        # Branches that end the chain start at the event before them.
        later = ntuple(i -> events[k + i], Val(_branch_nevents(c)))
        return Parallel(
            _anchor_branches(c.components, events[k], later, clock),
            component_names(c)
        )
    end
    return Sequential(steps, component_names(b))
end

_record_events(::_RecordClock{E}) where {E} = E

# --- drawing a tree with anchored leaves --------------------------------------

# Draw the tree in event order, keeping each event's time, so an anchored leaf
# is drawn from its anchor's time. Each value is the step's delay from its own
# origin, as for any other tree, so `event_times` reads the draw as usual. An
# event that does not happen is missing, and so is a leaf timed from it.
function _anchored_record_rand(rng::AbstractRNG, d::Union{Sequential, Parallel})
    E = _flat_event_names(d)
    times = Dict{Symbol, Union{Missing, Float64}}(E[1] => 0.0)
    vals = Any[]
    _anchored_rand!(vals, (times, E, Ref(2)), rng, d, 0.0)
    return NamedTuple{_output_names(d)}(Tuple(vals))
end

# Draw `d` from its origin time `t0`; returns the time a chain continues from.
function _anchored_rand!(vals, walk, rng, d::Parallel, t0)
    foreach(c -> _anchored_rand!(vals, walk, rng, c, t0), d.components)
    return t0
end
function _anchored_rand!(vals, walk, rng, d::Sequential, t0)
    t = t0
    for c in d.components
        t = _anchored_rand!(vals, walk, rng, c, t)
    end
    return t
end
function _anchored_rand!(vals, walk, rng, c::AbstractOneOf, t0)
    _is_nonterminal(c) && _throw_nonterminal_nesting(c)
    rec = _one_of_draw(rng, c, t0, walk)
    push!(vals, rec)
    foreach(v -> _next_event!(walk, _offset(t0, v)), values(rec))
    return t0
end
function _anchored_rand!(vals, walk, rng, c, t0)
    c isa AbstractComposedDistribution && _throw_anchored_tree(c)
    v = _leaf_draw(rng, c, t0, walk)
    push!(vals, v)
    return _next_event!(walk, _offset(t0, v))
end

_leaf_draw(rng, c, ::Missing, walk) = missing
_leaf_draw(rng, c, t0::Real, walk) = rand(rng, c)
function _leaf_draw(rng, c::FromEvent, t0::Real, walk)
    ta = _drawn_time(walk, _anchor_name(c))
    ta === missing && return missing
    return rand(rng, c.dist) + (ta - t0)
end

function _one_of_draw(rng, c, ::Missing, walk)
    names = component_names(c)
    return NamedTuple{names}(map(_ -> missing, names))
end
function _one_of_draw(rng, c, t0::Real, walk)
    node = _anchored(c, t0, name -> _occurred_time(walk, name))
    return Base.tail(rand(rng, node))
end

_offset(t0, v) = t0 + v
_offset(t0, ::Missing) = missing
_offset(::Missing, v) = missing
_offset(::Missing, ::Missing) = missing

function _next_event!(walk, t)
    times, E, k = walk
    times[E[k[]]] = t
    k[] += 1
    return t
end

function _drawn_time(walk, name)
    times = first(walk)
    haskey(times, name) || _throw_undrawn_anchor(name)
    return times[name]
end
function _occurred_time(walk, name)
    t = _drawn_time(walk, name)
    t === missing && _throw_unoccurred_anchor(name)
    return t
end

@noinline function _throw_undrawn_anchor(name)
    throw(
        ArgumentError(
            "from_event($(repr(name)), …) needs the event $(repr(name)) " *
                "drawn first: anchor a leaf to an earlier sibling or step, " *
                "or to an event on its path"
        )
    )
end
@noinline function _throw_unoccurred_anchor(name)
    throw(
        ArgumentError(
            "a one_of outcome is timed from the event $(repr(name)), which " *
                "did not happen in this draw"
        )
    )
end
@noinline function _throw_anchored_tree(c)
    throw(
        ArgumentError(
            "a tree with anchored leaves is drawn from leaves, chains, " *
                "parallel nodes and one_of nodes; it has a " *
                "$(nameof(typeof(c))) node"
        )
    )
end
