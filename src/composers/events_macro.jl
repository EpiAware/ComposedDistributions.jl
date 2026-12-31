# The `@events` macro: a diagram of event names as a `Pathway` (events.jl). It
# reads names only, so the pathway is made while the macro expands.

_is_tilde(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === :~

const _EVENTS_EXAMPLE =
    "`infection --> onset --> admission --> (death | discharge)`"

# The parts of the macro body: its one diagram, and the group of each line
# `name = group`.
function _events_parts(body)
    lines = body isa Expr && body.head === :block ?
        filter(a -> !(a isa LineNumberNode), body.args) : Any[body]
    is_named(line) = line isa Expr && line.head === :(=)
    for line in lines
        _is_tilde(line) && error(
            "@events: a diagram has no delays; give them in " *
                "`@uncertain pathway begin ... end`, got `$line`"
        )
        is_named(line) && !(line.args[1] isa Symbol) && error(
            "@events: a line names a group, as in " *
                "`outcome = death | discharge`; got `$line`"
        )
    end
    any(line -> occursin("→", string(line)), lines) &&
        error("@events: the arrow is `-->`, as in $_EVENTS_EXAMPLE")
    diagrams = filter(!is_named, lines)
    length(diagrams) == 1 || error(
        "@events: write one diagram, such as $_EVENTS_EXAMPLE; got " *
            "$(length(diagrams))"
    )
    groups = Dict{Symbol, Any}(line.args for line in filter(is_named, lines))
    length(groups) == length(lines) - 1 ||
        error("@events: a group is named on more than one line")
    return only(diagrams), groups
end

# The kind of group an expression is, or `nothing` for anything else.
function _drawn_kind(ex)
    ex isa Expr || return nothing
    ex.head === :--> && return _DrawnChain
    ex.head === :call && length(ex.args) > 2 || return nothing
    return get(
        Dict(:| => _DrawnSplit, :& => _DrawnFork, :compete => _DrawnRace),
        ex.args[1], nothing
    )
end
_operands(ex) = ex.head === :--> ? ex.args : ex.args[2:end]

# The parts of a group in order. `a --> b --> c` nests, as do `a | b | c` and
# `a & b & c`.
function _drawn_parts(ex, kind)
    _drawn_kind(ex) === kind && return reduce(
        vcat, (_drawn_parts(x, kind) for x in _operands(ex)); init = Any[]
    )
    return Any[ex]
end

# What an expression draws. `used` holds every name met so far, and `groups`
# those lines not used yet.
function _drawn(ex, groups, used, name = nothing)
    if ex isa Symbol
        haskey(groups, ex) &&
            return _drawn(pop!(groups, ex), groups, _use!(used, ex), ex)
        ex === :share && error(
            "@events: an event cannot be named `share`, which gives the " *
                "chances of outcomes"
        )
        _use!(used, ex)
        return _DrawnEvent{ex}()
    end
    kind = _drawn_kind(ex)
    kind === nothing && _throw_not_drawn(ex)
    operands = kind === _DrawnRace ? _operands(ex) : _drawn_parts(ex, kind)
    parts = Tuple([_drawn(x, groups, used) for x in operands])
    name = something(name, _joined_name(kind, parts))
    return kind{name, typeof(parts)}(parts)
end
function _use!(used, name)
    name in used && error(
        "@events: `$name` is in the diagram twice. Two events need two " *
            "names; for someone who can go back to a place use " *
            "`branching`, with `groups` by name"
    )
    return push!(used, name)
end
function _throw_not_drawn(ex)
    return error(
        "@events: cannot read `$ex`; join the names of events with " *
            "`-->` (then), `|` (one of, with shares), `compete(a, b)` (the " *
            "first to happen) and `&` (all), as in $_EVENTS_EXAMPLE"
    )
end

function _pathway(body)
    diagram, groups = _events_parts(body)
    steps = _drawn_parts(diagram, _DrawnChain)
    length(steps) > 1 && first(steps) isa Symbol || error(
        "@events: a diagram starts with the event at time zero, as in " *
            "$_EVENTS_EXAMPLE; got `$diagram`"
    )
    start, used = first(steps), Set{Symbol}()
    _use!(used, start)
    haskey(groups, start) &&
        error("@events: `$start` is at time zero, so it is one event")
    rest = steps[2:end]
    next = _drawn(
        length(rest) == 1 ? only(rest) : Expr(:-->, rest...), groups, used
    )
    isempty(groups) || error(
        "@events: $(join(map(n -> "`$n`", collect(keys(groups))), ", ")) is " *
            "named on a line and is not in the diagram"
    )
    return Pathway(start, next)
end

@doc """

Draw the events of one person as a [`Pathway`](@ref), with no delays.

The first event is at time zero.
The names after it are joined by

- `-->` for events in turn;
- `|` for outcomes of which one happens, with a share each, as in
  [`resolve`](@ref);
- `compete(a, b)` for causes of which the first to happen wins, as in
  [`compete`](@ref);
- `&` for branches that all happen, as in [`parallel`](@ref).

Brackets group, and an outcome or a branch can be a chain,
`(icu --> death) | discharge`.
A line `name = group` names a group, which is then a step of that name in the
tree.
Without one its name is that of its parts, such as `death_or_discharge`.

[`@uncertain`](@ref) gives the events their delays, and
[`uncertain`](@ref) does the same as a function.
In a record of the tree the first event is `origin`.
For someone who can go back to a place, such as a ward, use
[`branching`](@ref) with `groups` by name.

# Arguments
- `body`: a diagram, or a `begin ... end` block with one and the lines that name
  its groups.

# Examples
```jldoctest
using ComposedDistributions, Distributions

pathway = @events begin
    infection --> onset --> admission --> outcome
    outcome = death | discharge
end

@uncertain pathway begin
    onset = Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission = LogNormal(0.5, 0.4)
    death = Gamma(1.5, 1.0)
    death.share = 0.3
    discharge = Gamma(2.0, 1.5)
end

# output

Sequential (3 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
├─ admission: LogNormal(0.5, 0.4)
└─ outcome: Resolve (2 outcomes)
   ├─ death (p = 0.3): Gamma(1.5, 1.0)
   └─ discharge (p = 0.7): Gamma(2.0, 1.5)
```

# See also
- [`@uncertain`](@ref): gives the events their delays.
- [`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
  [`compete`](@ref): the functions that build the same tree.
"""
macro events(body)
    return _pathway(body)
end
