# --- drawing a tree -----------------------------------------------------------

@doc """

    rand(rng, b::Branching; given = nothing, max_individuals = Inf,
         max_generations = Inf, max_time = Inf, observed = :children)

Draw one branching tree from `b`, as `(; individuals, children, obs_time)`.

A parameter with a prior is one number for the whole tree, drawn first.

The keywords are sampling budgets, not part of the law: a draw stops at the
first one reached, and reports where it stopped as right-censoring that
`logpdf` reads.
`max_time` and `max_individuals` stop at an observation time, the `max_time`
or the birth time of the `max_individuals`-th individual, returned as
`obs_time`: potential children not resolved by then are censored.
`max_generations` leaves the children of the last generation undrawn
(`n_children` is `missing`).

With `given`, an observed tree of a law without `moves`, the draw is a forecast
that continues it: the
observed individuals and children are kept, what each individual had not
shown by the observed `obs_time` is drawn given that it happens after it, the
children of individuals whose children were not observed are drawn afresh,
and the tree then grows as above.
`max_time` must not be before the observed `obs_time`.

`individuals` has one row per individual: `id`, `parent` (`missing` for an
ancestor), `generation` (0 for an ancestor), `birth_time`, `n_children` (the
number of potential children), `open` and `course` (the individual's course,
steps not seen by `obs_time` `missing`), and `group` and `moves` when
the law has them.
A tree with `moves` and no `obs_time` also has `moves_until`, the time that its
moves are drawn to.
`children` has one row per potential child: `parent`, `child` (`missing`
unless it was born), `outcome` and `time` (from the parent's birth; both
`missing` when not resolved by `obs_time`).
Both are tables of data, which read and convert as vectors of named tuples
but cannot be changed in place: `collect` one to change it, for example to put
fitted times in, and keep fitted times in fields that are never `missing`.

With `observed = :births` the record keeps only the children that were born,
as when only born individuals are seen, and `n_children` counts those.
It carries `observed = :births` so that `logpdf` scores it that way.
It is the only record of a law with `sizes` or a [`during`](@ref) child, and
its default.

# See also
- [`branching`](@ref),
  [`open_individuals`](@ref ComposedDistributions.open_individuals)
"""
function Base.rand(
        rng::AbstractRNG, b::_TreeLaw; given = nothing,
        max_individuals::Real = Inf, max_generations::Real = Inf,
        max_time::Real = Inf,
        observed::Symbol = _shows_births(b) ? :births : :children
    )
    observed in (:children, :births) || throw(
        ArgumentError(
            "`observed` is `:children` or `:births`; got `:$(observed)`"
        )
    )
    _shows_births(b) && (
        observed === :births && given === nothing || throw(
            ArgumentError(
                "with `sizes` or a `during` child a tree is a record of " *
                    "births alone, `observed = :births`, and has no forecast " *
                    "from `given`"
            )
        )
    )
    b = _with_drawn_parameters(rng, b)
    tree = if given === nothing
        _rand_tree(rng, b, max_individuals, max_generations, float(max_time))
    else
        _observed(given) === :children || throw(
            ArgumentError(
                "a forecast continues the children of an observed tree, so " *
                    "it needs a tree observed with `observed = :children`"
            )
        )
        _forecast_tree(
            rng, b, given, max_individuals, max_generations, float(max_time)
        )
    end
    return _with_group_names(b, _observe(tree, observed))
end

# What a tree's record shows of the children: every potential child
# (`:children`), or only those that were born (`:births`).
_observed(tree::NamedTuple) = get(tree, :observed, :children)

function _observe(tree, observed::Symbol)
    observed === :children && return tree
    rows = [c for c in tree.children if c.outcome === :birth]
    # An individual's potential children that were not born are not seen, so
    # they are not counted either.
    born = zeros(Int, length(tree.individuals))
    foreach(c -> born[c.parent] += 1, rows)
    individuals = map(tree.individuals, born) do c, n
        merge(c, (n_children = c.n_children isa Missing ? missing : n,))
    end
    individuals = _individual_rows(
        individuals, hasfield(eltype(tree.individuals), :group),
        hasfield(eltype(tree.individuals), :moves)
    )
    rows = _child_rows(rows)
    return merge(
        tree, (individuals = individuals, children = rows, observed = :births)
    )
end

Base.rand(b::_TreeLaw; kwargs...) = rand(default_rng(), b; kwargs...)

# The law with each parameter that has a prior drawn, once for the whole tree.
# Shared leaves and pools are drawn once across its parts, by their names.
function _with_drawn_parameters(rng, b::Branching, memo = Dict{Symbol, Any}())
    parts = (b.offspring, b.course, b.child, b.seeds)
    any(_has_priors, parts) || return b
    return Branching(map(part -> _draw_part(rng, part, memo), parts)...)
end
# A course or a child that is one law for every group has one draw for them all.
function _with_drawn_parameters(rng, b::GroupedBranching)
    any(b.laws) do law
        return any(_has_priors, (law.course, law.child, law.seeds))
    end || return b
    memo, first_law = Dict{Symbol, Any}(), first(b.laws)
    one(alike, part) = alike ? _draw_part(rng, part, memo) : nothing
    course = one(b.alike.course, first_law.course)
    child = one(b.alike.child, first_law.child)
    seeds = _draw_part(rng, first_law.seeds, memo)
    laws = map(b.laws) do law
        return Branching(
            law.offspring,
            b.alike.course ? course : _draw_part(rng, law.course, memo),
            b.alike.child ? child : _draw_part(rng, law.child, memo), seeds
        )
    end
    return GroupedBranching(
        laws, b.groups, b.start, b.sizes, b.alike, b.names
    )
end
_with_drawn_parameters(rng, b::MovingBranching) =
    MovingBranching(_with_drawn_parameters(rng, b.groups), b.offspring, b.moves)
_has_priors(part) = false
_has_priors(part::Distribution) = has_uncertain(part)
function _draw_part(rng, part, memo)
    _has_priors(part) || return part
    drawn = _draw_concrete(rng, part, memo)
    has_uncertain(drawn) && throw(
        ArgumentError(
            "a parameter of `branching` with a prior is drawn once for a " *
                "tree, and one inside a `varying` or wrapped leaf cannot be: " *
                "$part"
        )
    )
    return drawn
end

function _rand_tree(
        rng, b::_TreeLaw, max_individuals, max_generations, horizon
    )
    seeds = _law_of(b, 1).seeds
    _check_budget(seeds, max_individuals, max_generations, horizon)
    birth = Float64[]
    parent = Union{Int, Missing}[]
    generation = Int[]
    courses = Any[]
    n_children = Union{Int, Missing}[]
    children = NamedTuple[]
    # Births waiting to happen, kept sorted by absolute time. An ancestor waits
    # with parent 0.
    pending = Tuple{Float64, Int, Int}[]
    _enqueue_seeds!(rng, pending, seeds, -Inf)
    return _grow_tree(
        rng, b, birth, parent, generation, Int[], courses, n_children,
        children, pending, max_individuals, max_generations, horizon
    )
end

function _check_budget(
        ::UnivariateDistribution, max_individuals, max_generations,
        horizon
    )
    isinf(max_individuals) && isinf(max_generations) && isinf(horizon) &&
        throw(
        ArgumentError(
            "ancestors arriving by a gap law do not stop on their own; " *
                "give `max_time`, `max_individuals` or `max_generations`"
        )
    )
    return nothing
end
_check_budget(seeds, max_individuals, max_generations, horizon) = nothing

# Queue the ancestors: one at time 0, the given times, or (for a gap law) the
# next arrival after `from` (time 0 at the start), which queues the one after
# it when it happens.
function _enqueue_seeds!(rng, pending, ::Nothing, from)
    return _enqueue!(pending, (0.0, 0, 0))
end
function _enqueue_seeds!(rng, pending, seeds::AbstractVector, from)
    for t in seeds
        t > from && _enqueue!(pending, (Float64(t), 0, 0))
    end
    return pending
end
function _enqueue_seeds!(rng, pending, seeds::UnivariateDistribution, from)
    start = isfinite(from) ? from : 0.0
    gap = _gap_law(seeds, start)
    return _enqueue!(pending, (Float64(start + rand(rng, gap)), 0, 0))
end

# The gap after an arrival at `t`: a gap law with covariates is resolved at the
# time of the arrival it follows.
function _gap_law(seeds, t)
    isempty(required_covariates(seeds)) && return seeds
    return instantiate(seeds; time = t)
end

# Give birth to the waiting individuals in time order, drawing each new
# individual's course and children, until none is left or a budget is
# reached.
function _grow_tree(
        rng, b, birth, parent, generation, groups, courses, n_children,
        children, pending, max_individuals, max_generations, horizon
    )
    obs_time = horizon
    paths = _Path[]
    while !isempty(pending)
        t, from, row = popfirst!(pending)
        t > obs_time && break
        at = from == 0 ? 0 :
            _group_now(b, groups[from], paths, from, t - birth[from])
        group = _draw_group(rng, b, at)
        if _is_refused(rng, b, group, groups, from)
            children[row] = merge(children[row], (outcome = :refused,))
            continue
        end
        push!(birth, t)
        push!(groups, group)
        law = _law_of(b, groups[end])
        _start_path!(rng, b, paths, groups[end])
        if from == 0
            push!(parent, missing)
            push!(generation, 0)
            push!(
                courses,
                _draw_course_of(rng, b, law, paths, length(birth), (;), 0.0)
            )
            law.seeds isa UnivariateDistribution &&
                _enqueue_seeds!(rng, pending, law.seeds, t)
        else
            push!(parent, from)
            push!(generation, generation[from] + 1)
            course = _draw_course_of(
                rng, b, law, paths, length(birth),
                _course_times(law.course, courses[from]), t - birth[from]
            )
            push!(courses, course)
        end
        push!(n_children, missing)
        id = length(birth)
        from == 0 ||
            (children[row] = merge(children[row], (child = id,)))
        if id >= max_individuals
            obs_time = t
            break
        end
        rest = (
            id, birth, generation, courses, n_children, children, pending,
            max_generations,
        )
        b isa MovingBranching ?
            _draw_children!(rng, b, law, paths[id], rest...) :
            _draw_children!(rng, law, rest...)
    end
    tree = _censored_tree(
        b, birth, parent, generation, groups, courses,
        n_children, children, obs_time
    )
    return _with_paths(rng, b, tree, paths)
end
# Only a law with moves keeps where each individual goes (see `moves.jl`).
_group_now(b, group, paths, i, age) = group
_start_path!(rng, b, paths, group) = nothing
_with_paths(rng, b, tree, paths) = tree
_draw_course_of(rng, b, law, paths, id, times, shift) =
    _draw_course(rng, _course_at(law, times, shift))

function _draw_children!(
        rng, b, id, birth, generation, courses,
        n_children, children, pending, max_generations
    )
    generation[id] >= max_generations && return nothing
    child = _child_at(
        b, _course_times(b.course, courses[id]), 0.0
    )
    n = _draw_count(rng, b.offspring, child)
    n_children[id] = n
    for _ in 1:n
        outcome, time = _draw_child(rng, child)
        _push_child!(children, pending, id, birth[id], outcome, time)
    end
    return nothing
end
function _push_child!(children, pending, id, birth, outcome, time)
    push!(
        children,
        (parent = id, child = missing, outcome = outcome, time = time)
    )
    if outcome === :birth && isfinite(time)
        row = (Float64(birth + time), id, length(children))
        _enqueue!(pending, row)
    end
    return nothing
end

# Keep the waiting births sorted by absolute time.
function _enqueue!(pending::Vector{Tuple{Float64, Int, Int}}, row)
    insert!(pending, searchsortedfirst(pending, row), row)
    return pending
end

# Apply the observation time: hide each course step and each child's outcome
# not seen by `obs_time`, and flag the individuals whose children are not fully
# seen.
function _censored_tree(
        b, birth, parent, generation, groups, courses, n_children,
        children, obs_time
    )
    rows = map(children) do c
        # A birth at the time `max_individuals` stopped the tree, after the
        # last individual, is not in the tree, so it is not seen.
        seen = isfinite(c.time) && birth[c.parent] + c.time <= obs_time &&
            !(c.outcome === :birth && c.child isa Missing)
        return seen ? c : merge(c, (outcome = missing, time = missing))
    end
    unresolved = Set(c.parent for c in rows if c.time isa Missing)
    individuals = map(eachindex(birth)) do i
        horizon = obs_time - birth[i]
        row = (
            id = i, parent = parent[i], generation = generation[i],
            birth_time = birth[i], n_children = n_children[i],
            open = n_children[i] isa Missing || i in unresolved,
            course = _censor_course(
                _law_of(b, groups[i]).course, courses[i], horizon
            ),
        )
        return b isa Branching ? row : merge(row, (group = groups[i],))
    end
    return (;
        individuals = _individual_rows(individuals, !(b isa Branching)),
        children = _child_rows(rows), obs_time,
    )
end

# Every tree of a law has one type, whatever it holds: a field that can be
# `missing` always admits it, so that trees can share a vector, and a tree of
# one individual has the same type as a larger one.
function _individual_rows(rows::AbstractVector, grouped::Bool, moved = false)
    course = _open_type([row.course for row in rows])
    names = (
        :id, :parent, :generation, :birth_time, :n_children, :open, :course,
    )
    types = (
        Int, Union{Missing, Int}, Int, Float64, Union{Missing, Int}, Bool,
        course,
    )
    R = grouped ?
        NamedTuple{
            (names..., :group), Tuple{types..., Union{Missing, Int}},
        } : NamedTuple{names, Tuple{types...}}
    moved && (R = _moved_row(R))
    return _DataTable(R[R(row) for row in rows])
end
const _ChildRow = NamedTuple{
    (:parent, :child, :outcome, :time),
    Tuple{
        Int, Union{Missing, Int}, Union{Missing, Symbol},
        Union{Missing, Float64},
    },
}
function _child_rows(rows::AbstractVector)
    return _DataTable(_ChildRow[_ChildRow(row) for row in rows])
end

# The type of a field of the rows that admits `missing`: a time when no row
# has one, and a record of such fields for a course that is a record, which
# is itself never `missing`.
function _open_type(values::AbstractVector)
    seen = [v for v in values if !(v isa Missing)]
    isempty(seen) && return Union{Missing, Float64}
    all(v -> v isa Nothing, seen) && return Nothing
    if all(v -> v isa NamedTuple, seen)
        K = keys(first(seen))
        fields = map(k -> _open_type([getfield(v, k) for v in seen]), K)
        R = NamedTuple{K, Tuple{fields...}}
        return length(seen) == length(values) ? R : Union{Missing, R}
    end
    return Union{Missing, mapreduce(typeof, promote_type, seen)}
end

# --- continuing an observed tree ---------------------------------------------

# A forecast keeps every observed individual and child, draws what each
# individual had not shown by the observed `obs_time` conditional on that (its
# unseen course steps and unresolved children happen after it), draws afresh
# the children of individuals whose children were not observed, and then grows
# the tree as `rand` does.
function _forecast_tree(
        rng, b, given, max_individuals, max_generations, horizon
    )
    seen = given.obs_time
    horizon >= seen || throw(
        ArgumentError(
            "a forecast runs past the observed tree's obs_time $(seen); " *
                "got max_time = $(horizon)"
        )
    )
    individuals = given.individuals
    all(i -> individuals[i].id == i, eachindex(individuals)) || throw(
        ArgumentError(
            "a forecast needs the individuals of the observed tree numbered " *
                "1, 2, ... in the order of their rows"
        )
    )
    groups = _seen_groups(b, individuals)
    index = _tree_index(_law_of(b, 1), given)
    birth = Float64[c.birth_time for c in individuals]
    parent = Union{Int, Missing}[c.parent for c in individuals]
    generation = Int[c.generation for c in individuals]
    n_children = Union{Int, Missing}[c.n_children for c in individuals]
    courses = Any[]
    for (i, c) in enumerate(individuals)
        k, law = index.parents[i], _law_of(b, groups[i])
        course = k == 0 ? _course_at(law, (;), 0.0) :
            _course_at(
                law, _course_times(law.course, individuals[k].course),
                birth[i] - birth[k]
            )
        push!(
            courses, _continue_course(
                rng, course, c.course, seen - c.birth_time
            )
        )
    end
    children = NamedTuple[]
    pending = Tuple{Float64, Int, Int}[]
    for row in given.children
        i = row.parent
        if row.time isa Missing
            law = _law_of(b, groups[i])
            child = _child_at(
                law, _course_times(law.course, courses[i]), 0.0
            )
            outcome, time = _draw_child_beyond(rng, child, seen - birth[i])
            row = merge(row, (outcome = outcome, time = time))
            push!(children, row)
            if outcome === :birth && isfinite(time)
                _enqueue!(
                    pending, (Float64(birth[i] + time), i, length(children))
                )
            end
        else
            push!(children, row)
        end
    end
    for i in eachindex(individuals)
        n_children[i] isa Missing || continue
        _draw_children!(
            rng, _law_of(b, groups[i]), i, birth, generation, courses,
            n_children,
            children, pending, max_generations
        )
    end
    seeds = _law_of(b, 1).seeds
    _check_budget(seeds, max_individuals, max_generations, horizon)
    _continue_seeds!(rng, pending, seeds, _seed_times(birth, index), seen)
    return _grow_tree(
        rng, b, birth, parent, generation, groups, courses, n_children,
        children, pending, max_individuals, max_generations, horizon
    )
end

# The ancestors still to arrive after the observed `obs_time`: the given times
# after it, or the next arrival from a gap law, given that none had arrived
# between the last observed one and `obs_time`.
_continue_seeds!(rng, pending, ::Nothing, arrivals, seen) = pending
function _continue_seeds!(rng, pending, seeds::AbstractVector, arrivals, seen)
    return _enqueue_seeds!(rng, pending, seeds, seen)
end
function _continue_seeds!(
        rng, pending, seeds::UnivariateDistribution, arrivals, seen
    )
    last = isempty(arrivals) ? 0.0 : maximum(arrivals)
    gap = _draw_beyond(rng, _gap_law(seeds, last), seen - last)
    return _enqueue!(pending, (Float64(last + gap), 0, 0))
end

# Continue an observed course: keep the steps seen, and draw the unseen ones
# given that they had not ended by `horizon` (the observed `obs_time` from the
# individual's birth). In a chain only the first unseen step is conditioned;
# the steps after it follow it.
_continue_course(rng, ::Nothing, ::Nothing, horizon) = nothing
function _continue_course(
        rng, law::Union{Sequential, Parallel}, course::NamedTuple, horizon
    )
    names = _value_names(law)
    vals = map(n -> getproperty(course, n), names)
    kept, _ = _continue_steps(rng, law, vals, (0.0, false), horizon)
    return NamedTuple{names}(kept)
end
# The values kept or drawn, where the walk has got to, and the values left. The
# place is the time since birth and whether an unseen step has been drawn.
function _continue_steps(rng, law::Sequential, vals, place, horizon)
    kept = ()
    for step in law.components
        more, place, vals = _continue_steps(rng, step, vals, place, horizon)
        kept = (kept..., more...)
    end
    return kept, place, vals
end
# The branches start together, and so does a step after them.
function _continue_steps(rng, law::Parallel, vals, place, horizon)
    kept = ()
    for branch in law.components
        more, _, vals = _continue_steps(rng, branch, vals, place, horizon)
        kept = (kept..., more...)
    end
    return kept, place, vals
end
function _continue_steps(rng, step, vals, (elapsed, conditioned), horizon)
    v = first(vals)
    if elapsed == Inf
        # An earlier step never happens, so this one does not either.
        v = _hide(_draw_step(rng, step))
    elseif _slot_time(v) == Inf
        v = conditioned ? _draw_step(rng, step) :
            _draw_beyond(rng, step, horizon - elapsed)
        conditioned = true
    elseif _is_part_way(step, v)
        v = _finish_slot(rng, step, v, horizon - elapsed)
        conditioned = true
    end
    return (v,), (elapsed + _slot_time(v), conditioned), Base.tail(vals)
end
function _continue_course(
        rng, law::AbstractOneOf, course::NamedTuple, horizon
    )
    outcomes = Base.tail(course)
    _slot_time(outcomes) < Inf && return course
    return merge(course, _draw_beyond(rng, law, horizon))
end
function _continue_course(rng, law, course::Real, horizon)
    return course
end
function _continue_course(rng, law, ::Missing, horizon)
    return _draw_beyond(rng, law, horizon)
end

# A draw of one step, as a tree's draw holds it: a one_of node's outcomes
# without its origin.
_draw_step(rng, d) = rand(rng, d)
_draw_step(rng, c::AbstractOneOf) = _settle(Base.tail(rand(rng, c)))

# A draw of a step given that it had not happened by `h`.
_draw_beyond(rng, d, h) = _draw_after(rng, d, h)
function _draw_beyond(rng, c::AbstractOneOf, h)
    h <= 0 && return _draw_step(rng, c)
    return _finish_slot(rng, c, nothing, h)
end
# What a node with outcomes holds once it has ended, with nothing more than what
# is in `v` seen by `h`.
function _finish_slot(rng, c::AbstractOneOf, v, h)
    names = _split_events(c)
    seen = map(names) do n
        t = v === nothing ? missing : v[n]
        return t === missing ? _Unseen() : _Exact(float(t))
    end
    times, _, _ = _finish(rng, c, 0.0, seen, h)
    return _settle(NamedTuple{names}(times))
end
_is_part_way(step, v) = false
_is_part_way(c::AbstractOneOf, v::NamedTuple) =
    _any_real(v) && !_has_ended(c, v)

function _draw_child_beyond(rng, c, h)
    h <= 0 && return _draw_child(rng, c)
    k, time = c isa AbstractOneOf ? _draw_outcome_after(rng, c, h) :
        (0, _draw_after(rng, c, h))
    outcome = k == 0 ? :birth : component_names(c)[k]
    return (outcome, coalesce(time, Inf))
end

@doc """

    open_individuals(tree)

The ids of the individuals in a drawn or observed branching tree whose
children are not fully seen: their children were not drawn, or some were not
resolved by the tree's `obs_time`.

# Arguments
- `tree`: a branching tree, `(; individuals, children, obs_time)`, from
  `rand` of a [`Branching`](@ref) or built from data.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: open_individuals

b = branching(Poisson(0.5), Exponential(5.0))
tree = rand(MersenneTwister(2), b)
open_individuals(tree)

# output

Int64[]
```

# See also
- [`branching`](@ref)
"""
open_individuals(tree) = [c.id for c in tree.individuals if c.open]
