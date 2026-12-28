# The `@events` macro: a syntax front-end that lowers an operator-diagram of
# event names to an `EventSkeleton` (events.jl). It rewrites syntax only. The
# body is walked as pure `Expr` and a constructor call is emitted, with every
# structural type interpolated as its own object (so the emitted code is
# hygienic and needs no name resolution in the caller's scope). Lines
# `name ~ delay` are the keywords of `fill_events`, which fills the skeleton.
#
# Operator mapping (parentheses group for precedence):
#   →  (\to)  chains events into a `Sequential`; a nested `→` chain flattens
#             into one sequential of all operands.
#   |         branches into a one_of outcome (a `Resolve`/`Compete` placeholder
#             the fill resolves).
#   &         runs branches in `Parallel`.
# A bare identifier is an event name and becomes a named hole (the fill key).

# The parts of the macro body: its one diagram, and the `name => delay` of each
# `name ~ delay` line.
function _events_parts(body)
    lines = body isa Expr && body.head === :block ?
        filter(a -> !(a isa LineNumberNode), body.args) : Any[body]
    diagrams = filter(!_is_tilde, lines)
    length(diagrams) == 1 || error(
        "@events: write one diagram, and a line `name ~ delay` for each of " *
            "its events or for none; got $(length(diagrams)) diagrams"
    )
    fills = map(filter(_is_tilde, lines)) do line
        name, delay = line.args[2], line.args[3]
        name isa Symbol || error(
            "@events: `~` follows the name of an event, as in " *
                "`onset ~ Gamma(2.0, 1.0)`; got `$line`"
        )
        name => delay
    end
    allunique(map(first, fills)) || error(
        "@events: an event has more than one delay; got " *
            "$(join(map(first, fills), ", "))"
    )
    return only(diagrams), fills
end

# Flatten a chain of one infix operator `op` into its operand expressions,
# splicing nested same-operator calls (so `a → b → c`, whatever the parse
# associativity, yields the flat operand list `[a, b, c]`). A non-`op` node
# stops the flatten and is returned as a single operand (lowered separately,
# possibly recursing into a different operator).
function _events_flatten(ex, op::Symbol)
    if ex isa Expr && ex.head === :call && !isempty(ex.args) &&
            ex.args[1] === op
        return reduce(
            vcat,
            (_events_flatten(a, op) for a in ex.args[2:end]); init = Any[]
        )
    end
    return Any[ex]
end

# Lower one diagram expression to an `Expr` that builds its spec node. A bare
# Symbol builds a `_Hole`; a `→` / `|` / `&` call builds a `_SeqSpec` /
# `_OneOfSpec` / `_ParSpec` over its flattened, recursively lowered operands.
# The structural types are interpolated as objects, so the emitted call resolves
# them without reference to the caller's scope.
function _events_lower(ex)
    if ex isa Symbol
        return Expr(:call, _Hole, QuoteNode(ex))
    elseif ex isa Expr && ex.head === :call && !isempty(ex.args)
        op = ex.args[1]
        if op === :→
            return _events_group(_SeqSpec, _events_flatten(ex, :→))
        elseif op === :|
            return _events_group(_OneOfSpec, _events_flatten(ex, :|))
        elseif op === :&
            return _events_group(_ParSpec, _events_flatten(ex, :&))
        end
    end
    return _events_bad(ex)
end

# Build the `T((lowered_children...,))` constructor call for a group node.
function _events_group(T, children)
    return Expr(:call, T, Expr(:tuple, map(_events_lower, children)...))
end

function _events_bad(ex)
    error(
        "@events: unsupported expression `$(ex)`; write event names " *
            "joined by → (chain), | (one_of) and & (parallel), grouped with " *
            "parentheses, e.g. `onset → admission → (death | discharge)`"
    )
end

@doc """

Build an event tree from a diagram of its events and their delays.

A diagram joins the names of the events.
Each line `name ~ delay` below it gives the delay of the step to that event, and
`@events` returns the tree.
With no such lines it returns an [`EventSkeleton`](@ref), a diagram to fill with
[`fill_events`](@ref)`(skeleton; name = delay, ...)`, so one diagram serves
several diseases or settings.

A delay is anything [`fill_events`](@ref) takes: a distribution, a plain number,
a `(delay, probability)` pair, [`no_event`](@ref)`()` or another tree.
Inside it, `name ~ prior` marks an unknown parameter, as in
[`@uncertain`](@ref).
Every event needs a delay, or none has one.

The operators (parentheses group for precedence):

- `→` (`\\to`, typed `\\to<tab>`) chains events into a [`Sequential`](@ref); a
  nested `→` chain flattens into one sequential of all events.
- `|` branches into a one_of outcome. Whether the node becomes a
  fixed-probability [`Resolve`](@ref) or a racing-hazard [`Compete`](@ref) is
  decided at fill time by the fill value type (see [`fill_events`](@ref)), so
  `|` stays one syntax.
- `&` runs branches in [`Parallel`](@ref).

A bare identifier is an event name and becomes a named hole, the key the fill
substitutes. A nested one_of or parallel group inside a `→` chain is named
deterministically from its branches (`_or_` for one_of, `_and_` for parallel,
e.g. `death | discharge` names its enclosing step `death_or_discharge`); a fill
names only the branch holes, never the group.

# Arguments
- `body`: a diagram, or a `begin ... end` block with one diagram and the delays.

# Examples
```jldoctest
using ComposedDistributions, Distributions

@events begin
    onset → admission → (death | discharge)
    onset ~ Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission ~ LogNormal(0.5, 0.4)
    death ~ (Gamma(1.5, 1.0), 0.3)
    discharge ~ Gamma(2.0, 1.5)
end

# output

Sequential (3 steps)
├─ onset: uncertain(Gamma(1.0, 1.0); alpha = LogNormal(0.7, 0.2))
├─ admission: LogNormal(0.5, 0.4)
└─ death_or_discharge: Resolve (2 outcomes)
   ├─ death (p = 0.3): Gamma(1.5, 1.0)
   └─ discharge (p = 0.7): Gamma(2.0, 1.5)
```

```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: fill_events

skeleton = @events onset → admission
tree = fill_events(
    skeleton; onset = Gamma(2.0, 1.0), admission = LogNormal(0.5, 0.4)
)
event_names(tree)

# output

(:origin, :onset, :admission)
```

# See also
- [`EventSkeleton`](@ref): the topology type this builds.
- [`fill_events`](@ref): fill the holes to build the concrete tree.
- [`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
  [`compete`](@ref): the verbs the fill lowers to.
"""
macro events(body)
    diagram, fills = _events_parts(body)
    skeleton = Expr(:call, EventSkeleton, _events_lower(diagram))
    isempty(fills) && return skeleton
    delays = [Expr(:kw, n, esc(_mark_priors(d))) for (n, d) in fills]
    return Expr(
        :call, fill_events, Expr(:parameters, delays...), skeleton
    )
end
