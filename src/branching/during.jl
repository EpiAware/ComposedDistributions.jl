# --- births during one step of a parent's course ------------------------------
#
# Children come at a constant rate while their parent is in a step of its
# course. Given the course, a parent's births are those of a potential child
# whose time has a flat density over that stretch, one over the average stay, so
# that a stay twice as long has twice the children. Everything else is as for
# any other `child`, with births alone seen.

@doc """

    during(from; until = nothing)

A `child` for [`branching`](@ref) that is born only while its parent is in one
step of its course.

The step starts at the event `from` of the parent's course and lasts to the
next event, or to `until`.
Births come at a constant rate within it, and the `offspring` law has to be
`Poisson`.
Its mean is the mean number of children of a person whose stay is of average
length.
The rate per day is that number over the average stay, so someone who stays
twice as long has twice as many on average.
With 4.8 days infectious on average, `Poisson(2.0)` is a rate of 2.0 / 4.8 a
day, and 4.0 children on average for someone infectious for 9.6 days:

```julia
person = sequential(:infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6))
branching(Poisson(2.0), person, during(:infectious))
```

The course is a [`sequential`](@ref) or [`parallel`](@ref) tree, and its events
are named as in [`event_names`](@ref).
`during(:birth)` starts at the start of the course.
A stay can end in a `resolve` or `compete` step, at whichever outcome happens.
When one of its outcomes is a chain, `until` has to name the step, and the stay lasts to the end of the chain.
`until` names such a step, and not one of its outcomes.
The steps of the stay have to be certain to end.

A tree of such a law is a record of births alone (`observed = :births`), as the
children still to come from someone whose stay has not ended are not known.
`logpdf` counts the stay up to `obs_time`, whether it ends after that or not.
`during` goes with `groups` and `sizes`, but not with `moves`, a forecast from
`given`, or `lower`.

# Arguments
- `from`: the event of the parent's course that starts the stay.

# Keyword Arguments
- `until`: the event that ends it, or the name of a `resolve` or `compete` step
  that does (default: the next event).

# Examples
An infectious person passes the infection on until they recover:

```jldoctest
using ComposedDistributions, Distributions, Random

person = sequential(
    :infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6)
)
outbreak = branching(Poisson(2.0), person, during(:infectious))
tree = rand(Xoshiro(4), outbreak; max_time = 20.0)
(length(tree.individuals) > 1, isfinite(logpdf(outbreak, tree)))

# output

(true, true)
```

A yeast cell buds only while it is mature:

```jldoctest
using ComposedDistributions, Distributions, Random

cell = sequential(:mature => Gamma(4.0, 0.5), :old => Gamma(8.0, 2.0))
budding = branching(Poisson(9.0), cell, during(:mature))
tree = rand(Xoshiro(1), budding; max_time = 5.0)
isfinite(logpdf(budding, tree))

# output

true
```

# See also
- [`branching`](@ref): the law it is a part of.
"""
Base.@constprop :aggressive during(
    from::Symbol; until::Union{Symbol, Nothing} = nothing
) = During{from, until}(nothing)

@doc """

    During{from, until}

A child born during one step of its parent's course, built with
[`during`](@ref).

The events that start and end the stay are its type parameters, with `until`
`nothing` for the next event.

# Fields
- `mean_stay`: the average length of the stay once it is the `child` of a
  [`Branching`](@ref), whose births then come at the rate
  `mean(offspring) / mean_stay`, and `nothing` before, or while a parameter of
  the course has a prior.

# See also
- [`during`](@ref): the constructor.
"""
struct During{from, until, M}
    "The average length of the stay, or `nothing` outside a law."
    mean_stay::M
end
During{from, until}(mean_stay::M) where {from, until, M} =
    During{from, until, M}(mean_stay)
function Base.show(io::IO, ::During{from, until}) where {from, until}
    print(io, "during(", repr(from))
    until === nothing || print(io, "; until = ", repr(until))
    return print(io, ")")
end
map_params(g, ::During{from, until}) where {from, until} =
    During{from, until}(nothing)

# The child as a law holds it.
_child_in(child, offspring, course) = child
function _child_in(
        ::During{from, until}, offspring, course
    ) where {from, until}
    free_leaf(offspring) isa Distributions.Poisson ||
        _throw_not_poisson(offspring)
    stay = _stay_in(course, during(from; until))
    # With priors in the course there is an average stay once they are drawn.
    has_uncertain(course) && return During{from, until}(nothing)
    return During{from, until}(_mean_stay(_steps_within(course, stay)))
end
# The steps of `course` that a stay is, or an error that says why it is none.
function _stay_in(course, ::During{from, until}) where {from, until}
    course isa Union{Sequential, Parallel} || _throw_no_steps(course)
    stay = _stay_of(typeof(course), Val(from), Val(until))
    stay isa _StaySteps || _throw_no_stay(stay, course, from, until)
    until === nothing && _check_one_end(course, stay.stop, from)
    return stay
end
# An outcome that is a chain has an event before its end, so which of the two a
# stay lasts to has to be said.
function _check_one_end(course, stop, from)
    step = _tree_leaves(course)[stop]
    step isa AbstractOneOf && _is_nonterminal(step) || return nothing
    name = repr(_value_names(course)[stop])
    throw(
        ArgumentError(
            "`during($(repr(from)))`: the step after it, $name, has an " *
                "outcome that is a chain. Say `until = $name` for a stay to " *
                "the end of whichever outcome happens"
        )
    )
end
# The names of the steps whose ends start and end it, as `_course_times` keys
# them. One that starts at birth has no `from`.
function _stay_ends(course, child::During)
    stay, names = _stay_in(course, child), _value_names(course)
    ends = (until = names[stay.stop],)
    return stay.start == 0 ? ends : merge(ends, (from = names[stay.start],))
end
@noinline function _throw_not_poisson(offspring)
    throw(
        ArgumentError(
            "children born `during` a step come at a constant rate, so their " *
                "number needs a `Poisson` offspring law; got $offspring"
        )
    )
end
@noinline function _throw_no_steps(course)
    throw(
        ArgumentError(
            "`during` names an event of a course that is a `sequential` or " *
                "`parallel` tree; got $(something(course, "no course"))"
        )
    )
end

# Where a stay is in a course: the number of the step whose end starts it (zero
# for birth), of the one whose end ends it, and those of the steps in it.
struct _StaySteps{within}
    start::Int
    stop::Int
end
# It follows from the type of the course, so a law's type is known.
@generated function _stay_of(
        ::Type{T}, ::Val{from}, ::Val{until}
    ) where {T, from, until}
    return QuoteNode(_find_stay(T, from, until))
end
# A stay, or what is wrong.
function _find_stay(::Type{T}, from, until) where {T}
    events, slots = collect(_event_names_of(T)), _value_names_of(T)
    # The start of a course is `:birth`, beside a name that its steps give it.
    events[1] === :origin && (events[1] = :birth)
    from === :birth && (from = events[1])
    count(==(from), events) == 1 || return :no_start
    before, step_of = _steps_before(T), _event_steps(T)
    start = step_of[findfirst(==(from), events)]
    start === nothing && return :start_is_outcome
    if until === nothing
        next = findall(==(start), before)
        isempty(next) && return :no_end
        length(next) == 1 || return :several_ends
        stop = only(next)
    elseif count(==(until), events) == 1
        stop = step_of[findfirst(==(until), events)]
        stop === nothing && return :end_is_outcome
    else
        count(==(until), slots) == 1 || return :no_until
        stop = something(findfirst(==(until), slots))
    end
    within, at = Int[], stop
    while at != start
        at > 0 || return :not_after
        pushfirst!(within, at)
        at = before[at]
    end
    isempty(within) && return :not_after
    return _StaySteps{Tuple(within)}(start, stop)
end
# For each step of a tree, the one it starts at the end of, or zero for birth.
function _steps_before(::Type{T}) where {T}
    before = Int[]
    _push_steps!(before, T, 0)
    return before
end
function _push_steps!(before, ::Type{T}, from) where {T <: Sequential}
    foreach(C -> from = _push_steps!(before, C, from), _child_types(T))
    return from
end
function _push_steps!(before, ::Type{T}, from) where {T <: Parallel}
    foreach(C -> _push_steps!(before, C, from), _child_types(T))
    return from
end
function _push_steps!(before, ::Type, from)
    push!(before, from)
    return length(before)
end
# For each event, the step that ends in it, or `nothing` for an outcome.
function _event_steps(::Type{T}) where {T}
    steps = Union{Int, Nothing}[0]
    _push_ends!(steps, Ref(0), T)
    return steps
end
function _push_ends!(
        steps, count, ::Type{T}
    ) where {T <: Union{Sequential, Parallel}}
    foreach(C -> _push_ends!(steps, count, C), _child_types(T))
    return nothing
end
function _push_ends!(steps, count, ::Type{T}) where {T}
    count[] += 1
    events = Symbol[]
    _walk_edge!(events, :step, T, :origin, Ref(0))
    outcomes = T <: Union{AbstractOneOf, Choose}
    append!(steps, fill(outcomes ? nothing : count[], length(events)))
    return nothing
end
@noinline function _throw_no_stay(why, course, from, until)
    first_event, later = Iterators.peel(event_names(course))
    first_event === :origin && (first_event = :birth)
    events, name = join(repr.((first_event, later...)), ", "), repr(from)
    what = why === :no_start ? "$name is not one event of the course" :
        why === :start_is_outcome ? "$name is one outcome of a step, " *
        "and no step follows it alone" :
        why === :no_end ? "no step follows $name" :
        why === :several_ends ? "more than one step starts at $name; say " *
        "which event ends the stay with `until`" :
        why === :end_is_outcome ? "$(repr(until)) is one outcome of a step " *
        "and may not happen; give `until` the name of the step, which " *
        "ends at any of them" :
        why === :no_until ? "$(repr(until)) is not one event or step of the " *
        "course" : "$(repr(until)) does not come after $name"
    throw(ArgumentError("`during`: $what. The events in order are $events"))
end

# The average length of a stay, over the steps in it.
function _steps_within(course, ::_StaySteps{within}) where {within}
    steps = _tree_leaves(course)
    return map(k -> steps[k], within)
end
_mean_stay(steps::Tuple{Any}) = _mean_step(first(steps))
_mean_stay(steps::Tuple) =
    _mean_step(first(steps)) + _mean_stay(Base.tail(steps))
function _mean_step(step)
    isempty(required_covariates(step)) || throw(
        ArgumentError(
            "`during` needs the average length of the stay, and a step of " *
                "it depends on $(join(keys(required_covariates(step)), ", "))"
        )
    )
    occurrence_probability(step) ≈ 1 || throw(
        ArgumentError(
            "`during`: a step of the stay may never end, so there is no " *
                "average stay to spread the births over"
        )
    )
    average = _mean_to_end(step)
    0 < _break_value(average) < Inf || throw(
        ArgumentError(
            "`during` spreads the mean number of children over the average " *
                "stay, which has to be positive and finite; a step of the " *
                "stay has an average of $average"
        )
    )
    return average
end

# The average time to the end of a step. One with outcomes that are chains ends
# with the last event of the outcome that happened.
_mean_to_end(step) = mean(step)
function _mean_to_end(c::AbstractOneOf)
    _is_nonterminal(c) || return mean(c)
    means = ntuple(k -> mean(_outcome_time(c, k)), length(c.delays))
    return sum(map(*, values(probs(c)), means))
end

# The two times that a stay is read from, among a parent's course times.
_parent_events(child::During, course) = _stay_ends(course, child)
_instantiate_at(d::During, covs::NamedTuple) =
    _Stay(get(covs, :from, 0.0), covs.until, _known_stay(d.mean_stay))
_known_stay(average) = average
@noinline _known_stay(::Nothing) = throw(
    ArgumentError(
        "a parameter of the course has a prior, so the average stay of a " *
            "`during` child is not known; give the parameter a value first"
    )
)

# One parent's stay, from its birth, as the law of the time of a potential
# child: of density `1 / mean_stay` while it lasts. A stay not seen to end has
# no end.
struct _Stay{M}
    from::Float64
    until::Float64
    mean_stay::M
end
_birth_law(s::_Stay) = s
function _born_by(s::_Stay, h)
    h > s.from || return zero(1 / s.mean_stay)
    stayed = min(s.until, h) - s.from
    isfinite(stayed) || throw(
        ArgumentError(
            "a stay that is not seen to end, in a tree with no `obs_time`, " *
                "does not say for how long there were no more births"
        )
    )
    return stayed / s.mean_stay
end
function _safe_step_logpdf(s::_Stay, t)
    s.from <= t <= s.until && return -log(s.mean_stay)
    return oftype(log(s.mean_stay), -Inf)
end

# How many children a parent has, and one of them.
_draw_count(rng, offspring, child) = rand(rng, offspring)
function _draw_count(rng, offspring, s::_Stay)
    isfinite(s.from) || return 0
    share = (s.until - s.from) / _break_value(s.mean_stay)
    return rand(rng, Distributions.Poisson(mean(offspring) * share))
end
_draw_child(rng::AbstractRNG, s::_Stay) =
    (:birth, s.from + rand(rng) * (s.until - s.from))

# A law whose trees are records of births alone.
_shows_births(b) = _is_sized(b) || _law_of(b, 1).child isa During
_check_shows_births(child, tree) = nothing
function _check_shows_births(::During, tree)
    _observed(tree) === :births && return nothing
    throw(
        ArgumentError(
            "`branching` with a `during` child scores a record of births " *
                "alone, `observed = :births`, as those still to come are not " *
                "known"
        )
    )
end
