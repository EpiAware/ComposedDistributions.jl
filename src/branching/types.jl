# ============================================================================
# Branching: a distribution over branching trees
# ============================================================================
#
# Each individual draws a number of potential children from an offspring law,
# and each potential child is resolved by a per-child tree whose `:birth`
# outcome is the time from the parent's birth and whose other outcomes are
# blockers. An individual's own course (onset, isolation, ...) is a second
# tree, drawn once per individual, so a blocker shared by all of an
# individual's children is drawn once. A child's trees read the parent's
# course through covariates named `parent_<event>`.
#
# The composer defines the tree law only. The observation window is the
# record's `obs_time` (right-censoring, as for every Composed record), and
# `truncated(b; on = :birth, upper)` is the law a draw comes from.

@doc """

    BranchingTree

The variate form of a [`Branching`](@ref) distribution: one branching tree,
drawn and scored as `(; individuals, children, obs_time)`.
"""
struct BranchingTree <: VariateForm end

# A tree of individuals is not the time of an event, so it is no part of one.
is_composable(::Distribution{BranchingTree}) = false

# The parent events of a law, by covariate name. Their names are values, so
# this type does not depend on them and the type of `branching(...)` is known.
# They are names, so they carry no derivative (see the AD extensions).
struct _ParentEvents
    events::NamedTuple
end
Base.getproperty(e::_ParentEvents, name::Symbol) =
    getproperty(getfield(e, :events), name)

@doc """

    Branching{O, C, K, S}

A distribution over branching trees, built with [`branching`](@ref).

`rand` draws a tree as `(; individuals, children, obs_time)`, and `logpdf`
scores an observed tree with right-censoring at its `obs_time`.

# Fields
- `offspring`: the number of potential children per individual.
- `course`: an individual's own course from its birth, or `nothing`.
- `child`: one potential child's resolution from its parent's birth.
- `seeds`: how ancestors arrive: `nothing` (one at time 0), their times, or
  the law of the gap between arrivals.
- `parent_events`: internal; the events of the parent's course that the
  course and the child read, found once when the law is built.

# See also
- [`branching`](@ref): the constructor.
"""
struct Branching{O, C, K, S} <: Distribution{BranchingTree, Continuous}
    "The number of potential children per individual."
    offspring::O
    "An individual's own course from its birth, or `nothing`."
    course::C
    "One potential child's resolution from its parent's birth."
    child::K
    "How ancestors arrive: `nothing`, their times, or the gap law."
    seeds::S
    "The parent events the course and the child read, found once."
    parent_events::_ParentEvents
    # The events depend only on the laws, so they are found here rather than
    # for every tree scored.
    function Branching(
            offspring::O, course::C, child, seeds::S
        ) where {O, C, S}
        _check_course(course)
        own = _child_in(child, offspring, course)
        events = _ParentEvents(
            (
                course = _parent_events(course, course),
                child = _parent_events(own, course),
            )
        )
        return new{O, C, typeof(own), S}(offspring, course, own, seeds, events)
    end
end
# The events of an individual are followed one step at a time, and an outcome
# that is a chain would be several.
_check_course(d::Union{Sequential, Parallel}) =
    foreach(_check_course, d.components)
_check_course(d) = nothing
function _check_course(d::AbstractOneOf)
    _is_nonterminal(d) || return nothing
    throw(
        ArgumentError(
            "a `course` of `branching` cannot have a `resolve` or `compete` " *
                "step whose outcome is a chain or another tree"
        )
    )
end
map_params(g::G, b::Branching) where {G} = Branching(
    map_params(g, b.offspring), _map_law(g, b.course), map_params(g, b.child),
    _map_law(g, b.seeds)
)
_map_law(g::G, law::Distribution) where {G} = map_params(g, law)
_map_law(g, other) = other

const _Offspring = Distributions.DiscreteUnivariateDistribution

@doc """

    branching(offspring, course, child; seeds = nothing)
    branching(offspring, child; seeds = nothing)
    branching(
        offspring, course, child;
        groups, start = 1, moves = nothing, sizes = nothing, seeds = nothing
    )
    branching(
        offspring, child;
        groups, start = 1, moves = nothing, sizes = nothing, seeds = nothing
    )

Build a [`Branching`](@ref) distribution over branching trees.

The name comes from the branching process.
Every other composer describes the events of one individual.
`branching` repeats such trees individual by individual: each potential child
that ends in `:birth` starts a new individual, with its own course and
children.
In an outbreak an individual is a case, a birth is an infection and a child's
delay is the generation time; for dividing cells a birth is a division.

Each individual draws `n ~ offspring` potential children.
Each potential child is resolved by the `child` tree, measured from its
parent's birth: its `:birth` outcome starts a new individual at that time, and
any other outcome blocks it.
A plain distribution as `child` is a child that is always born.
With [`during`](@ref) as `child`, children are born at a constant rate while
their parent is in one step of its course.
Each individual's own course is one draw of the `course` tree, measured from
its birth; the two-argument form has no course.

A child's trees read its parent's course through covariates named
`parent_<event>`, with [`varying`](@ref) leaves: the parent's event times from
the parent's birth for `child`, and from the child's birth for `course`.
A course that is a single delay is the event `course`.
A parent's event that did not happen is `Inf`.
One not seen by a record's `obs_time` is read as `Inf` by a cut-off at it,
`varying(Dirac; covariate = :parent_<event>, reference = Dirac(Inf))`, which
acts the same before `obs_time` whether the event comes later or never.
For any other read, `logpdf` averages the parent's score over when the event
happens past `obs_time`, jointly with every child and child's course that reads
it, plus the chance that it never happens.
It does so for one such event of a course that is a single delay, or a chain
whose earlier steps were seen; two such events, an event after a step not seen,
a race or split as the course, or an average inside another, are errors.
Any other covariate is an error.

Ancestors (individuals with no parent) arrive by `seeds`: one at time 0 by
default, at given times when `seeds` is a vector, or, when `seeds` is a
distribution, at the sums of independent gaps drawn from it, starting from
time 0.
A gap law with a `time` covariate (a [`varying`](@ref) leaf) is resolved at the
previous arrival, which gives a rate that changes over time.
`logpdf` scores the arrival gaps and the chance that no further ancestor had
arrived by `obs_time`.
A draw with a gap law needs a budget (`max_time`, `max_individuals` or
`max_generations`), since arrivals do not stop on their own.

With `groups`, each individual is in a group, such as an age band or a place.
`groups[i, j]` is for the potential children in group `i` of one individual in
group `j`, as for the `coupling` of a ComposableRecurrences `Recurrence`.
Each potential child's group is drawn from the shares of its parent's column.
`offspring`, `course` and `child` are each one law for every group, or a vector
with a law for each: `offspring[j]` and `child[j]` are for a parent in group
`j`, and `course[j]` for an individual in it.
How many children a parent has comes from one of two places:

- `offspring` is a function of the mean, such as `Poisson` or
  `R -> NegativeBinomial(k, k / (k + R))`: column `j` of `groups` holds expected
  numbers, and adds up to the mean for group `j`.
- `offspring` is a distribution, or a vector of them: it has its own mean, and
  each column of `groups` adds up to 1, or to that mean.

Groups can have names, with
`groups = (ward = (icu = 0.2, home = 0.8), icu = (ward = 1.0,))` for what each
gives to others; one not said is zero.
Laws for each group are then by name, as in `(ward = ..., icu = ...)`, and so
are `start`, `moves` (rates of leaving, `(ward = (icu = 0.1,),)`) and `sizes`.
A group that is only ever given to, such as `home`, has no children and needs
no law for them.
The groups of a drawn tree, and of a tree to score, are then names.

The offspring laws can be of different families.
Give them as a tuple when their parameters are fitted, so that the type of the
result is known.
A `course` or a `child` has the same shape and families in every group.
Every individual of a drawn tree has a `group`, and `logpdf` averages over each
one that is `missing`.
The average over a parent's event not seen by `obs_time` is not available with
groups.

With `moves` as well, individuals move between the groups at constant rates:
`moves[i, j]` is the rate of moving to group `i` from group `j`, and each column
adds up to zero, as `move_rates` of ComposableStructure gives.
A child's group comes from the column of the group its parent is in at that
birth.
A parent's mean number of potential children is the mean of the column totals
over where it goes, weighted by the density of the delay to a birth, and the
times of births are weighted in the same way.
The `group` of an individual is the one it is born in, and is the one that
`child` is for.
Each step of a `course` has the law of the group the individual is in when that
step starts.
`offspring` is one law, or one function of the mean, for every group.
Every individual of a drawn tree has `moves`, a vector of the `time` from its
birth and the `group` of each, and `logpdf` scores them.

What an individual does after `obs_time` then matters when the columns of
`groups` have different totals, so `logpdf` takes a tree with one of:

- columns of `groups` with the same total;
- births alone (`observed = :births`), with a `Poisson` offspring law;
- `moves_until`, the time that the moves in the record go up to, after which an
  individual stays where it is. A tree drawn with no end of follow-up has it.

Any other is an error, as are moves or groups that are `missing`.

With `sizes`, only so many can ever be born into each group, as when a case can
be infected once.
A potential child of group `i` is born with the chance `left / sizes[i]`, where
`left` is how many of the `sizes[i]` have not been born, and is not seen
otherwise.
An ancestor counts towards the size of its group.
`sizes[i]` is how many can be infected, and row `i` of `groups` is for a group
where all of them still can be.
With 30 of a group's 300 immune at the start, `sizes[i]` is 270, and row `i` is
0.9 times what it is with no immunity, as one contact in ten is with someone
immune.
A tree of such a law is a record of births alone (`observed = :births`), with
every group known.
`sizes` does not go with `moves`, nor with a forecast from `given`.
`lower` draws from a pool of each size, which is what a large group does on
average; the ancestors passed as `add` are drawn from it too.

The composer is the tree law only.
Right-censoring at an observation time is the tree record's `obs_time`, and
`truncated(b; on = :birth, upper = T)` is the law of a tree observed to `T`.

# Arguments
- `offspring`: a discrete distribution of potential children per individual, or,
  with `groups`, a function that gives one from its mean.
- `course`: a composed tree, or a plain distribution, for an individual's
  course.
- `child`: a [`compete`](@ref) or [`resolve`](@ref) node with a `:birth`
  outcome, a plain distribution of the time from the parent's birth, or
  [`during`](@ref) a step of the parent's course.
  With `groups`, each of these three can be a vector with one for each group,
  or a named tuple when the groups have names.

# Keyword Arguments
- `seeds`: `nothing`, a vector of ancestor times, or the distribution of the
  gap between ancestor arrivals.
- `groups`: a square matrix of how the potential children of one individual of
  each group (columns) are spread over the groups (rows), or the same by name.
- `start`: with `groups`, the group of an ancestor (default 1), or the chance of
  each group.
- `moves`: with `groups`, a square matrix of the rates of moving to each group
  (rows) from each (columns), or `nothing` when nobody moves.
- `sizes`: with `groups`, a vector of how many can ever be born into each, or
  `nothing` for no limit.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(0.8), Exponential(5.0))
tree = rand(MersenneTwister(1), b)
(length(tree.individuals) >= 1, isfinite(logpdf(b, tree)))

# output

(true, true)
```

Children and adults, whose delays differ:

```jldoctest
using ComposedDistributions, Distributions, Random

outbreak = branching(
    Poisson, [Gamma(2.0, 1.5), Gamma(2.0, 2.0)], Gamma(2.0, 2.5);
    groups = [1.0 0.3; 0.4 0.7], start = 1
)
tree = rand(Xoshiro(1), outbreak; max_time = 15.0)
(tree.individuals[1].group, isfinite(logpdf(outbreak, tree)))

# output

(1, true)
```

A patient who goes between a ward and an intensive care unit until they leave,
with a delay from each place.
Each stay is an individual with one child, the next stay:

```jldoctest
using ComposedDistributions, Distributions, Random

stays = branching(
    Bernoulli, (ward = Gamma(2.0, 3.0), icu = Gamma(3.0, 2.0));
    groups = (
        ward = (icu = 0.2, home = 0.7, died = 0.1),
        icu = (ward = 0.9, died = 0.1),
    ), start = :ward
)
patient = rand(Xoshiro(6), stays)
[stay.group for stay in patient.individuals]

# output

6-element Vector{Symbol}:
 :ward
 :icu
 :ward
 :icu
 :ward
 :home
```

A household of four, each infected at most once:

```jldoctest
using ComposedDistributions, Distributions, Random

contacts = [i == j ? 0.0 : 0.5 for i in 1:4, j in 1:4]
household = branching(
    Poisson, Gamma(2.0, 1.5); groups = contacts, sizes = ones(4)
)
tree = rand(Xoshiro(1), household)
(length(tree.individuals) <= 4, isfinite(logpdf(household, tree)))

# output

(true, true)
```

# See also
- [`Branching`](@ref): the distribution type.
- [`GroupedBranching`](@ref ComposedDistributions.GroupedBranching) and
  [`MovingBranching`](@ref ComposedDistributions.MovingBranching): the types
  with `groups` and with `moves`.
- [`open_individuals`](@ref ComposedDistributions.open_individuals):
  individuals whose children are not fully seen.
"""
function branching(
        offspring, course, child; groups = nothing, start = nothing,
        moves = nothing, sizes = nothing, seeds = nothing
    )
    if groups !== nothing
        build = groups isa NamedTuple ? _named_branching : _grouped_branching
        return build(
            _as_law_of_mean(offspring), course, child, seeds;
            groups, start = something(start, 1), moves, sizes
        )
    end
    all(isnothing, (start, moves, sizes)) && offspring isa _Offspring ||
        _throw_no_groups(start, moves, sizes)
    return Branching(
        offspring, _as_leaf(course), _as_leaf(child), _check_seeds(seeds)
    )
end
branching(offspring, child; keywords...) =
    branching(offspring, nothing, child; keywords...)
# A type, such as `Poisson`, is called by a function, so that what it gives is
# inferred.
_as_law_of_mean(::Type{T}) where {T} = R -> T(R)
# The chances of a parent with one child at most can add up to just over one by
# rounding, which `Bernoulli` refuses.
function _as_law_of_mean(::Type{T}) where {T <: Bernoulli}
    return function (R)
        total = _break_value(R)
        total <= 1 + 1.0e-8 || throw(
            ArgumentError(
                "a `Bernoulli` parent has one child at most, so the chances " *
                    "of its groups add up to one or less; got $total"
            )
        )
        return T(min(R, one(R)))
    end
end
_as_law_of_mean(law) = law
@noinline function _throw_no_groups(start, moves, sizes)
    sizes === nothing || throw(
        ArgumentError("`sizes` is of each group, and needs `groups`")
    )
    moves === nothing || throw(
        ArgumentError("`moves` is between groups, and needs `groups`")
    )
    start === nothing || throw(
        ArgumentError("`start` is the group of an ancestor, and needs `groups`")
    )
    throw(
        ArgumentError(
            "`branching` needs a discrete distribution of the number of " *
                "children. A function of their mean, or a vector of laws, " *
                "goes with `groups`"
        )
    )
end

_check_seeds(::Nothing) = nothing
_check_seeds(seeds::UnivariateDistribution) = seeds
function _check_seeds(seeds::AbstractVector{<:Real})
    isempty(seeds) && throw(ArgumentError("`seeds` needs at least one time"))
    return sort(float.(seeds))
end
function _check_seeds(seeds)
    throw(
        ArgumentError(
            "`seeds` is `nothing`, a vector of ancestor times, or the " *
                "distribution of the gap between arrivals; got $(typeof(seeds))"
        )
    )
end

# The rows of a tree drawn by `rand`, which are data. They read, print and
# convert as the vector they hold, and cannot be changed in place, so a time
# put into a drawn tree goes into a new, ordinary table.
struct _DataTable{R, V <: AbstractVector{R}} <: AbstractVector{R}
    rows::V
end
_DataTable(rows::_DataTable) = rows
Base.size(t::_DataTable) = size(t.rows)
Base.IndexStyle(::Type{<:_DataTable}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(t::_DataTable, i::Int) = t.rows[i]
Base.showarg(io::IO, t::_DataTable, top::Bool) = Base.showarg(io, t.rows, top)
Base.setindex!(::_DataTable, v, ::Int) = _throw_data_rows()
Base.push!(::_DataTable, x) = _throw_data_rows()
Base.append!(::_DataTable, x) = _throw_data_rows()
Base.resize!(::_DataTable, ::Integer) = _throw_data_rows()
Base.deleteat!(::_DataTable, i) = _throw_data_rows()
Base.empty!(::_DataTable) = _throw_data_rows()
@noinline function _throw_data_rows()
    throw(
        ArgumentError(
            "the rows of a drawn tree are data and cannot be changed in " *
                "place; `collect` them first"
        )
    )
end
