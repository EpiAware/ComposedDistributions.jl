# ============================================================================
# A closed group in which every event is seen, scored by pairs of people
# ============================================================================
#
# Each person goes round a course: they are caught by someone who is passing it
# on, go through the timed stays of the course and, when the call says so,
# become able to be caught again. The chance that person `j` catches person `i`
# is a law of the time since `j` started passing it on, the contact interval of
# Kenah et al. (2008), counted only while `i` can be caught and both are in
# groups that meet. Scored pair by pair, a fully seen history of the group
# needs no event-by-event walk.

@doc """

    GroupHistory

The variate form of a [`ClosedGroup`](@ref ComposedDistributions.ClosedGroup)
distribution: the history of one group, drawn and scored as
`(; start, events, obs_time)`.
"""
struct GroupHistory <: VariateForm end

is_composable(::Distribution{GroupHistory}) = false

@doc """

    ClosedGroup{P, C, G, D, X, B}

A distribution over the histories of a closed group in which every event is
seen, built with
[`closed_group`](@ref ComposedDistributions.closed_group).

# Fields
- `pair`: the contact interval, from when a person starts passing it on to
  when they would catch another.
- `course`: the timed stays of a person's course, as a `sequential` tree.
- `passing`: which stay of the course passes it on, counted from the stay
  that starts when a person is caught.
- `returns`: whether the last stay ends with the person susceptible again.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`.
- `moves`: the rate of moving to group `i` from group `j`.
- `by_date`: the factor on every pair rate by date, or `nothing`.
- `exits`: the other ways out of susceptible, each a law of the time since
  a person became susceptible, by the name of its event.
- `by_type`: the factor on the pair rate from a person of each type, or
  `nothing`.
"""
struct ClosedGroup{P, C, G, D, X <: NamedTuple, B} <:
    Distribution{GroupHistory, Continuous}
    "The contact interval law."
    pair::P
    "The timed stays of a person's course."
    course::C
    "Which stay passes it on, counted from the one that starts when caught."
    passing::Int
    "Whether the last stay ends with the person susceptible again."
    returns::Bool
    "The pair rate factor to group `i` from group `j`."
    groups::Matrix{G}
    "The rate of moving to group `i` from group `j`."
    moves::Matrix{G}
    "The factor on every pair rate by date, or `nothing`."
    by_date::D
    "The other ways out of susceptible, by the name of their event."
    exits::X
    "The factor on the pair rate from a person of each type, or `nothing`."
    by_type::B
end

# A factor on the pair rate from a person by their type, which is seen and
# does not change: `passes_on[k]` for a person of type `k`.
struct _ByType{M}
    passes_on::Vector{M}
end

# A factor on every pair rate that is constant between dates: `multipliers[k]`
# from `breaks[k - 1]` to `breaks[k]`, the first before `breaks[1]` and the
# last after the last break.
struct _ByDate{M}
    breaks::Vector{Float64}
    multipliers::Vector{M}
end

# `groups` and `moves` hold numbers that can be fitted, so they are mapped too.
function map_params(g::F, d::ClosedGroup) where {F}
    G, Q = map(g, d.groups), map(g, d.moves)
    T = promote_type(eltype(G), eltype(Q))
    return ClosedGroup(
        map_params(g, d.pair), map_params(g, d.course), d.passing, d.returns,
        convert(Matrix{T}, G), convert(Matrix{T}, Q),
        _map_by_date(g, d.by_date), map(l -> map_params(g, l), d.exits),
        _map_by_type(g, d.by_type)
    )
end
_map_by_date(g, ::Nothing) = nothing
_map_by_date(g, d::_ByDate) = _ByDate(d.breaks, map(g, d.multipliers))
_map_by_type(g, ::Nothing) = nothing
_map_by_type(g, d::_ByType) = _ByType(map(g, d.passes_on))

# The event that starts a course, before the events the course names, as in
# `branching`'s records.
const _BIRTH = :birth

@doc """

    closed_group(pair, course, stay; returns = false, groups = nothing,
        moves = nothing, by_date = nothing, exits = (), by_type = nothing)

Build a [`ClosedGroup`](@ref ComposedDistributions.ClosedGroup) distribution
over the histories of a closed group seen from time 0 to its `obs_time`, in
which every event is seen.

Each person is caught, then goes through the timed stays of `course`.
`course` is a `sequential` tree of delays, and its names are the events that
end each stay, as everywhere in ComposedDistributions.
In

```julia
sequential(
    :infectious => Gamma(3.0, 1.0), :recovered => Gamma(2.0, 2.0),
    :waned => Gamma(5.0, 4.0)
)
```

a person caught at time 0 has a latent stay of `Gamma(3.0, 1.0)` that ends
when they become `:infectious`, an infectious stay of `Gamma(2.0, 2.0)` that
ends when they have `:recovered`, and an immune stay of `Gamma(5.0, 4.0)`
that ends when their immunity has `:waned`.
With `returns = true` the last stay ends with the person susceptible again,
so they can be caught again; with `returns = false`, the default, the course
happens once and the person stays as they are after its last event.
`stay` is the stay that passes it on, given as a [`during`](@ref) child, here
`during(:infectious)` for the infectious stay.
Being caught is the event `:birth`, as in the records of
[`branching`](@ref), so `during(:birth)` is the stay that starts when a person
is caught.
`during` says only when a person passes it on, and the stay is one stay of
the course.

`pair` is the contact interval of Kenah et al. (2008): the time from when
person `j` starts passing it on to when `j` would catch person `i`.
Its hazard is the rate per unit of time, such as per day, at which `j`
catches `i`.
With [`branching`](@ref), `during` takes a `Poisson` offspring law whose mean
is for a person whose stay is of average length; here there is no offspring
law and nothing is spread over an average stay.
It is counted only while `i` can be caught and `j` is passing it on, so nobody
is charged for contact while they cannot be caught, and its clock runs from
when `j` started passing it on, whatever happens to `i`.

With `groups`, each person is in a group, such as a place.
`groups[i, j]` multiplies the rate at which a person in group `j` catches one
in group `i`; the identity matrix is contact only within a group.
With `moves` as well, people move between groups at constant rates:
`moves[i, j]` is the rate of moving to group `i` from group `j`, and each
column adds up to zero, as for [`branching`](@ref).
A move does not restart a stay.

With `by_date = (; breaks, multipliers)`, every pair rate is multiplied by a
factor that changes with the date, such as for a lockdown or a school
holiday, as in `piecewise_effect` of ModifiedDistributions.
The factor is `multipliers[1]` before `breaks[1]`, `multipliers[k + 1]` from
`breaks[k]`, and the last one after the last break, so there is one more
multiplier than break.
Dates are on the same clock as the history, from time 0, while the contact
interval runs from when each person started passing it on:

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    by_date = (breaks = [20.0, 50.0], multipliers = [1.0, 0.3, 0.8])
)
```

is contact as usual up to day 20, at 0.3 of that from day 20 to day 50, and
at 0.8 of it after.

`exits` says how else a person stops being susceptible, and leaving that way
is final.
Each exit is an `event => law` pair, with `law` the time from when the person
became susceptible to when they would leave that way: from time 0 for someone
susceptible at the start, and from when their immunity wanes with
`returns = true`.
The exits compete with being caught and with each other.
A person who leaves has that event, is not caught again and does not start
the course, so

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    exits = (; vaccinated = Exponential(60.0))
)
```

is a group in which susceptible people are vaccinated after a mean of 60
days, and a vaccinated person can no longer be caught.
An exit takes no factor by date or group.

`by_type` says how much more some people pass it on than others, for a
reason that is seen.
Each person has a type, a whole number from 1 given as `type` in their row
of `start`, which does not change.
With `by_type = (; passes_on)`, `passes_on[k]` multiplies the pair rate from
a person of type `k`, along with the factors by group and date, so

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    by_type = (; passes_on = [1.0, 4.0])
)
```

is a group in which people of type 2 pass it on at four times the rate of
people of type 1.
The type of each person is seen: a type that is not seen would mix over the
types each person could have, and the log of the summed hazards at each
catch would tie people together, so the score would no longer go pair by
pair.

A history is `(; start, events, obs_time)`:

- `start`: for each person, `(; state, group)` at time 0, and their `type`
  with `by_type`. `state` is `:susceptible`, `:birth`, an event of the course
  or an exit, the last one they had; a stay that is under way at time 0 is
  taken to start then.
- `events`: rows `(; time, id, event, group)`: the person `id`, numbered as
  the rows of `start`, has `event` at `time`. `event` is `:birth`, an event of
  the course, an exit or `:moved`, and `group` is the person's group after
  it.
- `obs_time`: the end of follow-up. A stay not seen to end by then counts up
  to it.

Times are continuous: someone is caught only by a person who started passing
it on strictly before.
Records in whole days have ties, such as someone caught on the day their only
source became infectious, and a tie of that kind is an error.
Place each event within its day so that their order is right, for example a
catch half a day after the start of the stay that passed it on, and the score
treats those as exact times.

`rand(rng, d; start, obs_time)` draws one.

The score is exact when everyone mixes as `groups` says. It is not a good
model when some people pass it on far more than others for reasons it does
not include; `by_type` includes a reason that is seen, but not one that is
not. Events that are not seen, and people caught from outside the
group, are errors.

# Arguments
- `pair`: the contact interval, a univariate distribution.
- `course`: the timed stays of a person's course, a `sequential` tree of
  delays.
- `stay`: the stay that passes it on, `during(from)` with `from` the event
  that starts it or `:birth`.

# Keyword Arguments
- `returns`: whether the last stay ends with the person susceptible again.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`, or `nothing` for one group.
- `moves`: the rate of moving to group `i` from group `j`, or `nothing` when
  nobody moves.
- `by_date`: `(; breaks, multipliers)`, the factor on every pair rate by
  date, or `nothing` for none.
- `exits`: the other ways out of susceptible, as a named tuple of laws by
  event, such as `(; vaccinated = Exponential(θ))`, or `()` for none. Use a
  named tuple for a fit: it keeps the names in the law's type however it is
  passed, including through another function's keywords. `event => law`
  pairs, alone, in a tuple or in a vector, give the same law, but keep the
  names in its type only when written in the call to `closed_group`;
  otherwise Enzyme can refuse the gradient with an error.
- `by_type`: `(; passes_on)`, the factor on the pair rate from a person of
  each type, or `nothing` for none.

# Examples

```jldoctest
julia> using Distributions, Random

julia> course = sequential(
           :infectious => Gamma(3.0, 1.0), :recovered => Gamma(2.0, 2.0),
           :waned => Gamma(5.0, 4.0)
       );

julia> d = ComposedDistributions.closed_group(
           Exponential(2.0), course, during(:infectious); returns = true
       );

julia> start = [(state = i == 1 ? :infectious : :susceptible, group = 1)
           for i in 1:4];

julia> x = rand(Xoshiro(1), d; start, obs_time = 10.0);

julia> [(round(e.time; digits = 2), e.id, e.event) for e in x.events[1:3]]
3-element Vector{Tuple{Float64, Int64, Symbol}}:
 (2.65, 2, :birth)
 (3.15, 1, :recovered)
 (5.77, 2, :infectious)

julia> round(logpdf(d, x); digits = 3)
-14.828
```

Person 2 is caught at 2.65 by person 1, who then recovers, and becomes
infectious at 5.77.

# References
Kenah E, Lipsitch M, Robins JM (2008). Generation interval contraction and
epidemic data analysis. Mathematical Biosciences 213(1):71-79.

# See also
- [`branching`](@ref): the same contact interval with an open group, as a
  branching process.
"""
function closed_group(
        pair::UnivariateDistribution, course::Sequential, stay::During;
        returns::Bool = false, groups = nothing, moves = nothing,
        by_date = nothing, exits = (), by_type = nothing
    )
    # The exits' names reach the law's type from a literal at the call
    # through constant propagation, which a body this size would otherwise
    # not get. The hint sits in the body so the docstring stays attached.
    Base.@constprop :aggressive
    _is_plain_chain(course) &&
        all(c -> c isa UnivariateDistribution, course.components) ||
        throw(
        ArgumentError(
            "`course` is a `sequential` tree of delays, one for each stay"
        )
    )
    passing = _passing_stay(course, stay)
    G = _check_pair_groups(groups)
    Q = moves === nothing ? zeros(eltype(G), size(G)) :
        _check_moves(moves, size(G, 1))
    T = promote_type(eltype(G), eltype(Q))
    return ClosedGroup(
        pair, course, passing, returns, convert(Matrix{T}, G),
        convert(Matrix{T}, Q), _check_by_date(by_date),
        _check_exits(exits, course), _check_by_type(by_type)
    )
end
function closed_group(pair, course, stay = nothing; kwargs...)
    pair isa UnivariateDistribution || throw(
        ArgumentError(
            "`pair` is a univariate distribution; got $(typeof(pair))"
        )
    )
    course isa Sequential || throw(
        ArgumentError(
            "`course` is a `sequential` tree of delays; got $(typeof(course))"
        )
    )
    throw(
        ArgumentError(
            "the stay that passes it on is given as `during(from)`, such as " *
                "`during(:infectious)`; got $(something(stay, "none"))"
        )
    )
end

# The stay that passes it on: stay 1 starts when a person is caught and stay
# `k + 1` with the `k`th event of the course. `during` finds it, and it is one
# stay.
function _passing_stay(course::Sequential, child::During)
    stay = _stay_in(course, child)
    stay.stop == stay.start + 1 || throw(
        ArgumentError(
            "`closed_group` passes it on during one stay of the course; " *
                "$child runs over $(stay.stop - stay.start) stays"
        )
    )
    return stay.stop
end

_check_by_date(::Nothing) = nothing
function _check_by_date(x)
    x isa NamedTuple && issetequal(keys(x), (:breaks, :multipliers)) ||
        _throw_by_date("got $(repr(x))")
    breaks, multipliers = Float64.(collect(x.breaks)), collect(x.multipliers)
    all(isfinite, breaks) && all(>(0), diff(breaks)) || _throw_by_date(
        "`breaks` are finite dates in increasing order; got $(x.breaks)"
    )
    length(multipliers) == length(breaks) + 1 || _throw_by_date(
        "there is one more multiplier than break; got " *
            "$(length(multipliers)) for $(length(breaks))"
    )
    all(m -> 0 <= _break_value(m) < Inf, multipliers) || _throw_by_date(
        "`multipliers` are finite and not negative; got $(x.multipliers)"
    )
    return _ByDate(breaks, multipliers)
end
_check_by_type(::Nothing) = nothing
function _check_by_type(x)
    x isa NamedTuple && keys(x) == (:passes_on,) ||
        _throw_by_type("got $(repr(x))")
    passes_on = collect(x.passes_on)
    !isempty(passes_on) && all(m -> 0 <= _break_value(m) < Inf, passes_on) ||
        _throw_by_type(
        "`passes_on` has a factor for each type, finite and not negative; " *
            "got $(x.passes_on)"
    )
    return _ByType(passes_on)
end
@noinline _throw_by_type(why) = throw(
    ArgumentError(
        "`by_type` is `(; passes_on)`, a factor on the pair rate from a " *
            "person of each type; $why"
    )
)

# The type of each person, read from `start` with `by_type`; without it no
# type is read.
_person_types(::Nothing, start) = nothing
function _person_types(d::_ByType, start)
    k = length(d.passes_on)
    return map(enumerate(start)) do (i, s)
        hasproperty(s, :type) || throw(
            ArgumentError(
                "with `by_type` each row of `start` has a `type`; person $i " *
                    "has none"
            )
        )
        s.type isa Integer && 1 <= s.type <= k || throw(
            ArgumentError(
                "a type is a whole number from 1 to $k; person $i has " *
                    "$(repr(s.type))"
            )
        )
        Int(s.type)
    end
end

# The factor on the pair rate from person `j`, of type `types[j]`.
_type_factor(::Nothing, types, j) = true
_type_factor(d::_ByType, types, j) = d.passes_on[types[j]]

# The exits as a named tuple of laws, by the names of their events, which are
# not those of anything else in a history. The names are read from a tuple or
# named tuple with `map`, so that they are part of the law's type; from a
# vector they can only be values, so the law's type is not known in advance.
Base.@constprop :aggressive _check_exits(x::Pair, course) =
    _check_exits((x,), course)
function _check_exits(x::NamedTuple, course)
    all(l -> l isa UnivariateDistribution, values(x)) ||
        _throw_exits("got $(repr(x))")
    _check_exit_names(keys(x), course)
    return x
end
Base.@constprop :aggressive function _check_exits(x::Tuple, course)
    all(_is_exit, x) || _throw_exits("got $(repr(x))")
    names = map(first, x)
    _check_exit_names(names, course)
    return NamedTuple{names}(map(last, x))
end
function _check_exits(x::AbstractVector, course)
    all(_is_exit, x) || _throw_exits("got $(repr(x))")
    names = Tuple(first.(x))
    _check_exit_names(names, course)
    return NamedTuple{names}(Tuple(last.(x)))
end
_check_exits(x, course) = _throw_exits("got $(repr(x))")
function _check_exit_names(names, course)
    taken = (:susceptible, _BIRTH, :moved, _value_names(course)...)
    for name in names
        name in taken && _throw_exits(
            "`:$name` is already the name of a state or event; the names " *
                "taken are $taken"
        )
    end
    allunique(names) || _throw_exits("each exit has its own name; got $names")
    return nothing
end
_is_exit(p) = p isa Pair{Symbol} && p.second isa UnivariateDistribution
@noinline _throw_exits(why) = throw(
    ArgumentError(
        "`exits` are `event => law` pairs, the other ways out of " *
            "susceptible; $why"
    )
)

@noinline _throw_by_date(why) = throw(
    ArgumentError(
        "`by_date` is `(; breaks, multipliers)`, a factor on every pair rate " *
            "by date; $why"
    )
)

_check_pair_groups(::Nothing) = ones(1, 1)
function _check_pair_groups(K::AbstractMatrix{<:Real})
    n, m = size(K)
    n == m && n > 0 && all(k -> 0 <= _break_value(k) < Inf, K) || throw(
        ArgumentError(
            "`groups` is a square matrix of factors on the pair rate, finite " *
                "and not negative, a row for the group of the person caught " *
                "and a column for that of the one passing it on; got a $n by " *
                "$m matrix"
        )
    )
    return convert(Matrix, float.(K))
end
_check_pair_groups(K) =
    throw(ArgumentError("`groups` is a square matrix; got $(typeof(K))"))

# The names of the states a person can be in: susceptible, caught, then each
# event of the course.
_stay_names(d::ClosedGroup) =
    (:susceptible, _BIRTH, _value_names(d.course)..., keys(d.exits)...)
