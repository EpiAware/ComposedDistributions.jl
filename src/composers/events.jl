# A pathway: the events of one person and how they follow each other, with no
# delays. `@events` (events_macro.jl) draws one, and `uncertain(pathway; ...)`
# gives each event its delay and builds the tree with `Sequential`, `Parallel`,
# `resolve` and `compete`. The names are in the types, so the type of a tree
# filled inside a differentiated function is known from those of its delays.

abstract type _Drawn end

# One event, which needs a delay.
struct _DrawnEvent{name} <: _Drawn end
# Events in turn (`a --> b`), outcomes with shares (`a | b`), causes that race
# (`compete(a, b)`) and branches that all happen (`a & b`). Each has the name of
# its step in the tree.
struct _DrawnChain{name, T <: Tuple} <: _Drawn
    parts::T
end
struct _DrawnSplit{name, T <: Tuple} <: _Drawn
    parts::T
end
struct _DrawnRace{name, T <: Tuple} <: _Drawn
    parts::T
end
struct _DrawnFork{name, T <: Tuple} <: _Drawn
    parts::T
end
const _DrawnGroup{name} = Union{
    _DrawnChain{name}, _DrawnSplit{name}, _DrawnRace{name}, _DrawnFork{name},
}

@doc """

The events of one person and how they follow each other, with no delays yet.

[`@events`](@ref) draws a pathway.
[`@uncertain`](@ref) or [`uncertain`](@ref) then gives each event its delay and
returns the tree, so one drawing serves several diseases or settings.

# Fields
- `start`: the name of the event at time zero.
- `next`: the events after it.

# Examples
```jldoctest
using ComposedDistributions

@events infection --> onset --> (death | discharge)

# output

infection --> onset --> (death | discharge)
```

# See also
- [`@events`](@ref): draws a pathway.
- [`@uncertain`](@ref): gives its events their delays.
"""
struct Pathway{T <: _Drawn}
    "The name of the event at time zero."
    start::Symbol
    "The events after it."
    next::T
end

# --- names -------------------------------------------------------------------

_drawn_name(::_DrawnEvent{name}) where {name} = name
_drawn_name(::_DrawnGroup{name}) where {name} = name
# The name of a group that is not given one: a chain has that of its last event.
_joined_name(::Type{_DrawnChain}, parts) = _drawn_name(last(parts))
_joined_name(::Type{_DrawnFork}, parts) = _join_names(parts, "_and_")
_joined_name(::Type, parts) = _join_names(parts, "_or_")
_join_names(parts, word) = Symbol(join(map(_drawn_name, parts), word))
_drawn_type(::_DrawnChain) = _DrawnChain
_drawn_type(::_DrawnSplit) = _DrawnSplit
_drawn_type(::_DrawnRace) = _DrawnRace
_drawn_type(::_DrawnFork) = _DrawnFork
_has_own_name(::_DrawnEvent) = false
_has_own_name(g::_DrawnGroup) =
    _drawn_name(g) !== _joined_name(_drawn_type(g), g.parts)

# The names that need a delay.
_events_in(::_DrawnEvent{name}) where {name} = (name,)
_events_in(g::_DrawnGroup) = _events_in(g.parts)
_events_in(::Tuple{}) = ()
_events_in(parts::Tuple) =
    (_events_in(first(parts))..., _events_in(Base.tail(parts))...)

# The names that can have a share: a split, for all its outcomes at once, and
# each of them, which for a chain with no name is the event it starts with.
_shares_in(::_DrawnEvent) = ()
_shares_in(g::_DrawnGroup) = _shares_in(g.parts)
_shares_in(g::_DrawnSplit) =
    (_drawn_name(g), map(_share_name, g.parts)..., _shares_in(g.parts)...)
_shares_in(::Tuple{}) = ()
_shares_in(parts::Tuple) =
    (_shares_in(first(parts))..., _shares_in(Base.tail(parts))...)
_share_name(part) = _drawn_name(part)
_share_name(c::_DrawnChain) =
    _has_own_name(c) ? _drawn_name(c) : _share_name(first(c.parts))

# --- printing ----------------------------------------------------------------

function Base.show(io::IO, p::Pathway)
    print(io, p.start, " --> ", _drawing(p.next, p.next isa _DrawnChain))
    _show_named(io, p.next)
    return nothing
end
# The drawing of a part, where a group with a name of its own is that name.
_drawing(e::_DrawnEvent, open = false) = string(_drawn_name(e))
function _drawing(g::_DrawnGroup, open = false)
    open || !_has_own_name(g) || return string(_drawn_name(g))
    parts = map(_drawing, g.parts)
    g isa _DrawnRace && return "compete(" * join(parts, ", ") * ")"
    sign = g isa _DrawnChain ? " --> " : g isa _DrawnSplit ? " | " : " & "
    drawn = join(parts, sign)
    return open ? drawn : "(" * drawn * ")"
end
_show_named(io, ::_DrawnEvent) = nothing
function _show_named(io, g::_DrawnGroup)
    _has_own_name(g) &&
        print(io, "\n", _drawn_name(g), " = ", _drawing(g, true))
    foreach(part -> _show_named(io, part), g.parts)
    return nothing
end

# --- filling in --------------------------------------------------------------

@doc """

Give the events of a [`Pathway`](@ref) their delays, and return the tree.

Each keyword is the name of an event and the delay to it from the one before.
A delay is anything that is one in a tree: a distribution, one with unknown
parameters, a plain number, [`no_event`](@ref)`()` or another tree.
[`@uncertain`](@ref) does the same with a line for each.

# Arguments
- `pathway`: what [`@events`](@ref) draws.

# Keyword Arguments
- `share`: the chance of each outcome of `a | b`, by name, as for
  [`resolve`](@ref). One outcome of each split has none and takes the rest.
  An outcome that is a chain goes by its first event. The name of the split
  gives those of all its outcomes, such as a `Dirichlet` prior.
- `delays...`: the delay of each event.

# Examples
```jldoctest
using ComposedDistributions, Distributions

pathway = @events infection --> onset --> (death | discharge)
uncertain(
    pathway; onset = Gamma(2.0, 1.0), death = Gamma(1.5, 1.0),
    discharge = Gamma(2.0, 1.5), share = (; death = 0.3)
)

# output

Sequential (2 steps)
├─ onset: Gamma(2.0, 1.0)
└─ death_or_discharge: Resolve (2 outcomes)
   ├─ death (p = 0.3): Gamma(1.5, 1.0)
   └─ discharge (p = 0.7): Gamma(2.0, 1.5)
```
"""
function uncertain(pathway::Pathway; share::NamedTuple = (;), delays...)
    given = values(delays)
    events, shares = _events_in(pathway.next), _shares_in(pathway.next)
    all(name -> haskey(given, name), events) &&
        all(in(events), keys(given)) && all(in(shares), keys(share)) ||
        _throw_not_filled(pathway, events, shares, keys(given), keys(share))
    tree = _filled(pathway.next, given, share)
    # One event is a tree of one step, which keeps its name.
    pathway.next isa _DrawnEvent || return tree
    return Sequential{events}((tree,))
end

# The lines of `@uncertain pathway begin ... end`: a path to a law for `~`, and
# to a `Known` or a number for `=`.
function uncertain(pathway::Pathway, line::Pair, lines::Pair...)
    delays, shares = Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    for (path, given) in (line, lines...)
        steps = path isa Symbol ? (path,) : path
        known = given isa Union{Real, InferenceAdapters.Known}
        value = given isa InferenceAdapters.Known ? given.value : given
        if steps isa Tuple{Symbol}
            known || _throw_not_a_prior(only(steps))
            push!(delays, only(steps) => value)
        elseif steps isa Tuple{Symbol, Symbol} && last(steps) === :share
            value isa Distribution && known && _throw_known_share(first(steps))
            push!(shares, first(steps) => value)
        else
            _throw_not_a_line(steps)
        end
    end
    _check_once(first.(delays), "")
    _check_once(first.(shares), ".share")
    return uncertain(pathway; share = (; shares...), delays...)
end
function _check_once(names, word)
    i = findfirst(i -> names[i] in names[1:(i - 1)], eachindex(names))
    i === nothing || throw(
        ArgumentError("`$(names[i])$word` is given on more than one line")
    )
    return nothing
end
@noinline _throw_not_a_line(steps) = throw(
    ArgumentError(
        "a line is a delay, `onset = Gamma(2.0, 1.0)`, or a share, " *
            "`death.share = 0.3` or `death.share ~ Beta(3, 7)`; got " *
            "`$(join(steps, "."))`"
    )
)
@noinline _throw_not_a_prior(name) = throw(
    ArgumentError(
        "a delay is given by `=`, as in `$name = Gamma(2.0, 1.0)`; `~` marks " *
            "a parameter inside it, or a share"
    )
)
@noinline _throw_known_share(name) = throw(
    ArgumentError(
        "the prior of a share is given by `~`, as in " *
            "`$name.share ~ Beta(3, 7)`; `=` gives a share that is known"
    )
)

_filled(::_DrawnEvent{name}, delays, shares) where {name} = delays[name]
_filled(g::_DrawnChain, delays, shares) =
    Sequential{map(_drawn_name, g.parts)}(_filled_parts(g, delays, shares))
_filled(g::_DrawnFork, delays, shares) =
    Parallel{map(_drawn_name, g.parts)}(_filled_parts(g, delays, shares))
_filled(g::_DrawnRace, delays, shares) =
    compete(_filled_named(g, delays, shares))
function _filled(g::_DrawnSplit{name}, delays, shares) where {name}
    outcomes = _filled_named(g, delays, shares)
    haskey(shares, name) && return resolve(outcomes; share = shares[name])
    given = map(part -> get(shares, _share_name(part), nothing), g.parts)
    count(isnothing, given) <= 1 || _throw_no_shares(g)
    names = map(_drawn_name, g.parts)
    return resolve(outcomes; share = NamedTuple{names}(given))
end
_filled_parts(g, delays, shares) =
    map(part -> _filled(part, delays, shares), g.parts)
_filled_named(g, delays, shares) =
    NamedTuple{map(_drawn_name, g.parts)}(_filled_parts(g, delays, shares))

@noinline function _throw_no_shares(split)
    names = map(_share_name, split.parts)
    throw(
        ArgumentError(
            "each outcome of `$(_drawing(split, true))` but one needs a " *
                "share, as in `$(first(names)).share = 0.3`. If the first to " *
                "happen wins, draw " *
                "`compete($(join(map(_drawing, split.parts), ", ")))`"
        )
    )
end
@noinline function _throw_not_filled(pathway, events, shares, given, shared)
    list(names) = join(map(n -> "`$n`", names), ", ")
    pathway.start in given && throw(
        ArgumentError(
            "`$(pathway.start)` is at time zero and has no delay; the events " *
                "with one are $(list(events))"
        )
    )
    missed = filter(!in(given), collect(events))
    extra = filter(!in(events), collect(given))
    isempty(extra) || throw(
        ArgumentError(
            "$(list(extra)): not an event with a delay; those are " *
                "$(list(events))"
        )
    )
    isempty(missed) ||
        throw(ArgumentError("no delay is given for $(list(missed))"))
    wrong = filter(!in(shares), collect(shared))
    throw(
        ArgumentError(
            "$(list(wrong)): not an outcome with a share; " * (
                isempty(shares) ? "nothing in this pathway has one" :
                    "those are $(list(unique(shares)))"
            )
        )
    )
end
