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

    ClosedGroup{P, C, G}

A distribution over the histories of a closed group in which every event is
seen, built with
[`closed_group`](@ref ComposedDistributions.closed_group).

# Fields
- `pair`: the contact interval, from when a person starts passing it on to
  when they would catch another.
- `course`: the timed stays of a person's course, as a `sequential` tree.
- `passing`: which stay of the course passes it on, counted from the stay
  that starts when a person is caught.
- `returns`: whether a person can be caught again when the course ends.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`.
- `moves`: the rate of moving to group `i` from group `j`.
"""
struct ClosedGroup{P, C, G} <: Distribution{GroupHistory, Continuous}
    "The contact interval law."
    pair::P
    "The timed stays of a person's course."
    course::C
    "Which stay passes it on, counted from the one that starts when caught."
    passing::Int
    "Whether a person can be caught again when the course ends."
    returns::Bool
    "The pair rate factor to group `i` from group `j`."
    groups::Matrix{G}
    "The rate of moving to group `i` from group `j`."
    moves::Matrix{G}
end

map_params(g::F, d::ClosedGroup) where {F} = ClosedGroup(
    map_params(g, d.pair), map_params(g, d.course), d.passing, d.returns,
    d.groups, d.moves
)

# The event that starts a course, before the events the course names.
const _CAUGHT = :caught

@doc """

    closed_group(pair, course; during, returns, groups = nothing,
        moves = nothing)

Build a [`ClosedGroup`](@ref ComposedDistributions.ClosedGroup) distribution
over the histories of a closed group seen from time 0 to its `obs_time`, in
which every event is seen.

Each person is caught, goes through the timed stays of `course` and, with
`returns = true`, can be caught again when it ends.
`course` is a `sequential` tree of delays, and its names are the events that
end each stay, as everywhere in ComposedDistributions: in
`sequential(:infectious => Gamma(3.0, 1.0), :recovered => Gamma(2.0, 2.0))`
a person caught at time 0 becomes infectious after a `Gamma(3.0, 1.0)` delay
and recovers a `Gamma(2.0, 2.0)` delay after that.
`during` names the event that starts the stay that passes it on, here
`:infectious`; `during = :caught` is the stay that starts when a person is
caught.

`pair` is the contact interval of Kenah et al. (2008): the time from when
person `j` starts passing it on to when `j` would catch person `i`, whose
hazard is the rate at which `j` catches `i`.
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

A history is `(; start, events, obs_time)`:

- `start`: for each person, `(; state, group)` at time 0. `state` is
  `:susceptible`, `:caught` or an event of the course, the last one they had;
  a stay that is under way at time 0 is taken to start then.
- `events`: rows `(; time, person, event, group)`, where `event` is `:caught`,
  an event of the course or `:moved`, and `group` is the person's group after
  it.
- `obs_time`: the end of follow-up.

`rand(rng, d; start, obs_time)` draws one.

The score is exact when everyone mixes as `groups` says. It is not a good
model when some people pass it on far more than others for reasons it does
not include. Events that are not seen, and people caught from outside the
group, are errors.

# Arguments
- `pair`: the contact interval, a univariate distribution.
- `course`: the timed stays of a person's course, a `sequential` tree of
  delays.
- `during`: the event that starts the stay that passes it on, or `:caught`.
- `returns`: whether a person can be caught again when the course ends.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`, or `nothing` for one group.
- `moves`: the rate of moving to group `i` from group `j`, or `nothing` when
  nobody moves.

# Examples

```jldoctest
julia> using Distributions, Random

julia> course = sequential(:infectious => Gamma(2.0, 1.0),
           :recovered => Gamma(2.0, 2.0));

julia> d = ComposedDistributions.closed_group(
           Exponential(4.0), course; during = :infectious, returns = false);

julia> start = [(state = i == 1 ? :infectious : :susceptible, group = 1)
           for i in 1:4];

julia> x = rand(Xoshiro(1), d; start, obs_time = 10.0);

julia> logpdf(d, x) isa Float64
true
```

# References
Kenah E, Lipsitch M, Robins JM (2008). Generation interval contraction and
epidemic data analysis. Mathematical Biosciences 213(1):71-79.

# See also
- [`branching`](@ref): the same contact interval with an open group, as a
  branching process.
"""
function closed_group(
        pair::UnivariateDistribution, course::Sequential; during::Symbol,
        returns::Bool, groups = nothing, moves = nothing
    )
    _is_plain_chain(course) &&
        all(c -> c isa UnivariateDistribution, course.components) ||
        throw(
        ArgumentError(
            "`course` is a `sequential` tree of delays, one for each stay"
        )
    )
    passing = _passing_stay(course, during)
    G = _check_pair_groups(groups)
    Q = moves === nothing ? zeros(eltype(G), size(G)) :
        _check_moves(moves, size(G, 1))
    T = promote_type(eltype(G), eltype(Q))
    return ClosedGroup(
        pair, course, passing, returns, convert(Matrix{T}, G),
        convert(Matrix{T}, Q)
    )
end
function closed_group(pair, course; kwargs...)
    pair isa UnivariateDistribution || throw(
        ArgumentError(
            "`pair` is a univariate distribution; got $(typeof(pair))"
        )
    )
    throw(
        ArgumentError(
            "`course` is a `sequential` tree of delays; got $(typeof(course))"
        )
    )
end

# The stay that passes it on: stay 1 starts when a person is caught and stay
# `k + 1` with the `k`th event of the course.
function _passing_stay(course::Sequential, during::Symbol)
    during === _CAUGHT && return 1
    names = _value_names(course)
    k = findfirst(==(during), names)
    k === nothing && throw(
        ArgumentError(
            "`during` is `:caught` or an event of the course, $(names); got " *
                "`:$during`"
        )
    )
    k == length(names) && throw(
        ArgumentError(
            "`during = :$during` names the last event of the course, after " *
                "which there is no timed stay"
        )
    )
    return k + 1
end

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
_stay_names(d::ClosedGroup) = (:susceptible, _CAUGHT, _value_names(d.course)...)
