# ============================================================================
# Branching: a distribution over transmission trees
# ============================================================================
#
# Each case draws a number of potential contacts from an offspring law, and each
# contact is resolved by a per-contact tree whose `:transmit` outcome is the
# generation time and whose other outcomes are blockers. A case's own course
# (onset, isolation, ...) is a second tree, drawn once per case, so a blocker
# shared by all of a case's contacts is drawn once. A child's trees read the
# parent's course through covariates named `parent_<event>`.
#
# The composer defines the tree law only. The observation window is the
# record's `obs_time` (right-censoring, as for every Composed record), and
# `truncated(b; on = :infection, upper)` is the law a draw comes from.

@doc """

    TransmissionTree

The variate form of a [`Branching`](@ref) distribution: one transmission tree,
drawn and scored as `(; cases, contacts, obs_time)`.
"""
struct TransmissionTree <: VariateForm end

@doc """

    Branching{O, C, K, S}

A distribution over transmission trees, built with [`branching`](@ref).

`rand` draws a tree as `(; cases, contacts, obs_time)`, and `logpdf` scores an
observed tree with right-censoring at its `obs_time`.

# Fields
- `offspring`: the number of potential contacts per case.
- `case`: a case's own course from its infection, or `nothing`.
- `contact`: one potential contact's resolution from its infector's
  infection.
- `seeds`: how index cases arrive: `nothing` (one at time 0), their times,
  or the law of the gap between arrivals.

# See also
- [`branching`](@ref): the constructor.
"""
struct Branching{O, C, K, S} <: Distribution{TransmissionTree, Continuous}
    "The number of potential contacts per case."
    offspring::O
    "A case's own course from its infection, or `nothing`."
    case::C
    "One potential contact's resolution from its infector's infection."
    contact::K
    "How index cases arrive: `nothing`, their times, or the gap law."
    seeds::S
end

const _Offspring = Distributions.DiscreteUnivariateDistribution

@doc """

    branching(offspring, case, contact; seeds = nothing)
    branching(offspring, contact; seeds = nothing)

Build a [`Branching`](@ref) distribution over transmission trees.

The name comes from the branching process.
Every other composer describes the events of one person.
`branching` repeats such trees case by case: each contact that ends in
`:transmit` starts a new case, with its own course and contacts.

Each case draws `n ~ offspring` potential contacts.
Each contact is resolved by the `contact` tree, measured from its infector's
infection: its `:transmit` outcome infects a new case at that time, and any
other outcome blocks it.
A plain distribution as `contact` is a contact that always transmits.
Each case's own course is one draw of the `case` tree, measured from its
infection; the two-argument form has no case course.

A child's trees read its infector's course through covariates named
`parent_<event>`, with [`varying`](@ref) leaves: the infector's event times
from the infector's infection for `contact`, and from the child's infection for
`case`.
An infector event that did not happen, or was not seen, is `Inf`.

Index cases (cases with no infector) arrive by `seeds`: one at time 0 by
default, at given times when `seeds` is a vector, or, when `seeds` is a
distribution, at the sums of independent gaps drawn from it, starting from
time 0.
A gap law with a `time` covariate (a [`varying`](@ref) leaf) is resolved at the
previous arrival, which gives a rate that changes over time.
`logpdf` scores the arrival gaps and the chance that no further index case had
arrived by `obs_time`.
A draw with a gap law needs a budget (`max_time`, `max_cases` or
`max_generations`), since arrivals do not stop on their own.

The composer is the tree law only.
Right-censoring at an observation time is the tree record's `obs_time`, and
`truncated(b; on = :infection, upper = T)` is the law of a tree observed to
`T`.

# Arguments
- `offspring`: a discrete distribution of potential contacts per case.
- `case`: a composed tree, or a plain distribution, for a case's course.
- `contact`: a [`compete`](@ref) or [`resolve`](@ref) node with a `:transmit`
  outcome, or a plain distribution of the generation time.
- `seeds`: `nothing`, a vector of index-case times, or the distribution of
  the gap between index-case arrivals.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(0.8), Exponential(5.0))
tree = rand(MersenneTwister(1), b)
(length(tree.cases) >= 1, isfinite(logpdf(b, tree)))

# output

(true, true)
```

# See also
- [`Branching`](@ref): the distribution type.
- [`open_cases`](@ref ComposedDistributions.open_cases): cases whose onward
  transmission is not fully seen.
"""
function branching(offspring::_Offspring, case, contact; seeds = nothing)
    return Branching(offspring, case, contact, _check_seeds(seeds))
end
function branching(offspring::_Offspring, contact; seeds = nothing)
    return branching(offspring, nothing, contact; seeds)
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
            "`seeds` is `nothing`, a vector of index-case times, or the " *
                "distribution of the gap between arrivals; got $(typeof(seeds))"
        )
    )
end

# --- parent covariates --------------------------------------------------------

# Event times of a case's course from its infection, keyed by step: a chain's
# step ends at the sum of the steps so far, every other node's step from the
# origin. A nested outcome record contributes the time of the outcome that
# occurred. A step not seen, or not occurred, is `Inf`.
_course_times(::Nothing, ::Nothing) = NamedTuple()
function _course_times(case::Sequential, draw::NamedTuple)
    names = component_names(case)
    steps = map(n -> _slot_time(getproperty(draw, n)), names)
    return NamedTuple{names}(_cumulative(0.0, steps))
end
function _course_times(case, draw::NamedTuple)
    return map(_slot_time, draw)
end
_course_times(case, draw::Real) = (case = float(draw),)
_course_times(case, ::Missing) = (case = Inf,)

_cumulative(t, ::Tuple{}) = ()
function _cumulative(t, steps::Tuple)
    next = t + first(steps)
    return (next, _cumulative(next, Base.tail(steps))...)
end

_slot_time(x::Real) = float(x)
_slot_time(::Missing) = Inf
function _slot_time(x::NamedTuple)
    for v in values(x)
        v isa Real && return float(v)
    end
    return Inf
end

# The covariates `tree` requires, read from the course of its infector:
# `parent_<event>` is the time of that event from the origin of `tree`, `shift`
# after the infector's infection. One the course does not supply (an index case
# has no infector) is `Inf`: that event never happened.
_covariates_at(tree, times::NamedTuple, shift) =
    _covariates_at(_parent_events(tree), times, shift)
function _covariates_at(events::NamedTuple, times::NamedTuple, shift)
    return map(e -> _data_float(get(times, e, Inf) - shift), events)
end

# The event of its infector that each covariate of a tree is the time of.
_parent_events(::Nothing) = NamedTuple()
function _parent_events(tree)
    names = Tuple(keys(required_covariates(tree)))
    return NamedTuple{names}(map(_parent_event, names))
end
function _parent_event(name::Symbol)
    s = String(name)
    return startswith(s, "parent_") ? Symbol(chopprefix(s, "parent_")) : :_
end

function _instantiate_at(tree, covs::NamedTuple)
    return isempty(covs) ? tree : instantiate(tree; covs...)
end
function _instantiate_with_parent(tree, times::NamedTuple, shift)
    return _instantiate_at(tree, _covariates_at(tree, times, shift))
end

# --- one contact --------------------------------------------------------------

# Draw a contact's outcome and its time from the infector's infection.
# One that never happens is an outcome at `Inf`.
function _draw_contact(rng::AbstractRNG, c::AbstractOneOf)
    outcome, time = rand(rng, c; outcome = true)
    return (outcome, time isa Missing ? Inf : time)
end
function _draw_contact(rng::AbstractRNG, c)
    time = rand(rng, c)
    return (:transmit, time isa Missing ? Inf : float(time))
end

# --- one case course ----------------------------------------------------------

_draw_course(::AbstractRNG, ::Nothing) = nothing
_draw_course(rng::AbstractRNG, case) = rand(rng, case)

# Hide the steps of a drawn course not seen by `horizon` (the observation time
# from the case's infection): a chain hides every step from the first one that
# ends after it, any other node each step that ends after it.
_censor_course(::Nothing, ::Nothing, horizon) = nothing
function _censor_course(case::Sequential, draw::NamedTuple, horizon)
    times = _course_times(case, draw)
    cut = false
    vals = map(keys(draw), values(draw)) do n, v
        cut = cut || getproperty(times, n) > horizon
        return cut ? _hide(v) : v
    end
    return NamedTuple{keys(draw)}(vals)
end
function _censor_course(case, draw::NamedTuple, horizon)
    return map(v -> _slot_time(v) > horizon ? _hide(v) : v, draw)
end
_censor_course(case, draw::Real, horizon) = draw > horizon ? missing : draw
_censor_course(case, ::Missing, horizon) = missing

_hide(::Real) = missing
_hide(::Missing) = missing
_hide(x::NamedTuple) = map(_ -> missing, x)

# --- drawing a tree -----------------------------------------------------------

@doc """

    rand(rng, b::Branching; given = nothing, max_cases = Inf,
         max_generations = Inf, max_time = Inf, observed = :contacts)

Draw one transmission tree from `b`, as `(; cases, contacts, obs_time)`.

The keywords are sampling budgets, not part of the law: a draw stops at the
first one reached, and reports where it stopped as right-censoring that
`logpdf` reads.
`max_time` and `max_cases` stop at an observation time, the `max_time` or the
infection time of the `max_cases`-th case, returned as `obs_time`: contacts
not resolved by then are censored.
`max_generations` leaves the contacts of the last generation undrawn
(`n_contacts` is `missing`).

With `given`, an observed tree, the draw is a forecast that continues it: the
observed cases and contacts are kept, what each case had not shown by the
observed `obs_time` is drawn given that it happens after it, the contacts of
cases whose contacts were not observed are drawn afresh, and the tree then
grows as above. `max_time` must not be before the observed `obs_time`.

`cases` has one row per case: `id`, `parent` (`missing` for the index case),
`generation` (0 for the index case), `infection_time`, `n_contacts`, `open`
and `course` (the case's course, steps not seen by `obs_time` `missing`).
`contacts` has one row per potential contact: `infector`, `infectee`
(`missing` unless it transmitted), `outcome` and `time` (from the infector's
infection; both `missing` when not resolved by `obs_time`).

With `observed = :infections` the record keeps only the contacts that infected
someone, as when only infected cases are seen, and `n_contacts` counts those.
It carries `observed = :infections` so that `logpdf` scores it that way.

# See also
- [`branching`](@ref), [`open_cases`](@ref ComposedDistributions.open_cases)
"""
function Base.rand(
        rng::AbstractRNG, b::Branching; given = nothing,
        max_cases::Real = Inf, max_generations::Real = Inf,
        max_time::Real = Inf, observed::Symbol = :contacts
    )
    observed in (:contacts, :infections) || throw(
        ArgumentError(
            "`observed` is `:contacts` or `:infections`; got `:$(observed)`"
        )
    )
    tree = if given === nothing
        _rand_tree(rng, b, max_cases, max_generations, float(max_time))
    else
        _observed(given) === :contacts || throw(
            ArgumentError(
                "a forecast continues the contacts of an observed tree, so " *
                    "it needs a tree observed with `observed = :contacts`"
            )
        )
        _forecast_tree(
            rng, b, given, max_cases, max_generations, float(max_time)
        )
    end
    return _observe(tree, observed)
end

# What a tree's record shows of the contacts: every potential contact
# (`:contacts`), or only those that infected someone (`:infections`).
_observed(tree::NamedTuple) = get(tree, :observed, :contacts)

function _observe(tree, observed::Symbol)
    observed === :contacts && return tree
    rows = [c for c in tree.contacts if c.outcome === :transmit]
    # A case's contacts that infected nobody are not seen, so they are not
    # counted either.
    infected = zeros(Int, length(tree.cases))
    foreach(c -> infected[c.infector] += 1, rows)
    cases = map(tree.cases, infected) do c, n
        merge(c, (n_contacts = c.n_contacts isa Missing ? missing : n,))
    end
    return merge(
        tree, (cases = cases, contacts = rows, observed = :infections)
    )
end

Base.rand(b::Branching; kwargs...) = rand(default_rng(), b; kwargs...)

function _rand_tree(rng, b::Branching, max_cases, max_generations, horizon)
    _check_budget(b.seeds, max_cases, max_generations, horizon)
    infection = Float64[]
    parent = Union{Int, Missing}[]
    generation = Int[]
    courses = Any[]
    n_contacts = Union{Int, Missing}[]
    contacts = NamedTuple[]
    # Infections waiting to happen, kept sorted by absolute time. An index
    # case waits with infector 0.
    pending = Tuple{Float64, Int, Int}[]
    _enqueue_seeds!(rng, pending, b.seeds, -Inf)
    return _grow_tree(
        rng, b, infection, parent, generation, courses, n_contacts,
        contacts, pending, max_cases, max_generations, horizon
    )
end

function _check_budget(
        ::UnivariateDistribution, max_cases, max_generations,
        horizon
    )
    isinf(max_cases) && isinf(max_generations) && isinf(horizon) && throw(
        ArgumentError(
            "index cases arriving by a gap law do not stop on their own; " *
                "give `max_time`, `max_cases` or `max_generations`"
        )
    )
    return nothing
end
_check_budget(seeds, max_cases, max_generations, horizon) = nothing

# Queue the index cases: one at time 0, the given times, or (for a gap law)
# the next arrival after `from` (time 0 at the start), which queues the one
# after it when it happens.
_enqueue_seeds!(rng, pending, ::Nothing, from) = _enqueue!(pending, (0.0, 0, 0))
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

# Infect the waiting infections in time order, drawing each new case's
# course and contacts, until none is left or a budget is reached.
function _grow_tree(
        rng, b, infection, parent, generation, courses, n_contacts,
        contacts, pending, max_cases, max_generations, horizon
    )
    obs_time = horizon
    while !isempty(pending)
        t, infector, row = popfirst!(pending)
        t > obs_time && break
        push!(infection, t)
        if infector == 0
            push!(parent, missing)
            push!(generation, 0)
            push!(
                courses, _draw_course(
                    rng, _instantiate_with_parent(b.case, (;), 0.0)
                )
            )
            b.seeds isa UnivariateDistribution &&
                _enqueue_seeds!(rng, pending, b.seeds, t)
        else
            push!(parent, infector)
            push!(generation, generation[infector] + 1)
            child_case = _instantiate_with_parent(
                b.case, _course_times(b.case, courses[infector]),
                t - infection[infector]
            )
            push!(courses, _draw_course(rng, child_case))
        end
        push!(n_contacts, missing)
        id = length(infection)
        infector == 0 ||
            (contacts[row] = merge(contacts[row], (infectee = id,)))
        if id >= max_cases
            obs_time = t
            break
        end
        _draw_contacts!(
            rng, b, id, infection, generation, courses,
            n_contacts, contacts, pending, max_generations
        )
    end
    return _censored_tree(
        b, infection, parent, generation, courses,
        n_contacts, contacts, obs_time
    )
end

function _draw_contacts!(
        rng, b, id, infection, generation, courses,
        n_contacts, contacts, pending, max_generations
    )
    generation[id] >= max_generations && return nothing
    n = rand(rng, b.offspring)
    n_contacts[id] = n
    contact = _instantiate_with_parent(
        b.contact, _course_times(b.case, courses[id]), 0.0
    )
    for _ in 1:n
        outcome, time = _draw_contact(rng, contact)
        push!(
            contacts, (
                infector = id, infectee = missing,
                outcome = outcome, time = time,
            )
        )
        if outcome === :transmit && isfinite(time)
            row = (Float64(infection[id] + time), id, length(contacts))
            _enqueue!(pending, row)
        end
    end
    return nothing
end

# Keep the waiting transmissions sorted by absolute time.
function _enqueue!(pending::Vector{Tuple{Float64, Int, Int}}, row)
    insert!(pending, searchsortedfirst(pending, row), row)
    return pending
end

# Apply the observation time: hide each course step and each contact outcome
# not seen by `obs_time`, and flag the cases whose onward transmission is not
# fully seen.
function _censored_tree(
        b, infection, parent, generation, courses, n_contacts,
        contacts, obs_time
    )
    rows = map(contacts) do c
        seen = isfinite(c.time) && infection[c.infector] + c.time <= obs_time
        return seen ? c : merge(c, (outcome = missing, time = missing))
    end
    unresolved = Set(c.infector for c in rows if c.time isa Missing)
    cases = map(eachindex(infection)) do i
        horizon = obs_time - infection[i]
        return (
            id = i, parent = parent[i], generation = generation[i],
            infection_time = infection[i], n_contacts = n_contacts[i],
            open = n_contacts[i] isa Missing || i in unresolved,
            course = _censor_course(b.case, courses[i], horizon),
        )
    end
    return (;
        cases = _one_row_type(cases), contacts = _one_row_type(rows), obs_time,
    )
end

# Rows whose fields differ in type only by `missing`, as one row type, so that a
# tree is read quickly.
function _one_row_type(rows::AbstractVector)
    (isempty(rows) || isconcretetype(eltype(rows))) && return rows
    columns = map(keys(first(rows))) do n
        [getfield(row, n) for row in rows]
    end
    R = NamedTuple{keys(first(rows)), Tuple{map(eltype, columns)...}}
    return R[R(row) for row in map(tuple, columns...)]
end

# --- continuing an observed tree ---------------------------------------------

# A forecast keeps every observed case and contact, draws what each case had
# not shown by the observed `obs_time` conditional on that (its unseen course
# steps and unresolved contacts happen after it), draws afresh the contacts of
# cases whose contacts were not observed, and then grows the tree as `rand`
# does.
function _forecast_tree(rng, b, given, max_cases, max_generations, horizon)
    seen = given.obs_time
    horizon >= seen || throw(
        ArgumentError(
            "a forecast runs past the observed tree's obs_time $(seen); " *
                "got max_time = $(horizon)"
        )
    )
    cases = given.cases
    all(i -> cases[i].id == i, eachindex(cases)) || throw(
        ArgumentError(
            "a forecast needs the cases of the observed tree numbered 1, 2, " *
                "... in the order of their rows"
        )
    )
    index = _tree_index(b, given)
    infection = Float64[c.infection_time for c in cases]
    parent = Union{Int, Missing}[c.parent for c in cases]
    generation = Int[c.generation for c in cases]
    n_contacts = Union{Int, Missing}[c.n_contacts for c in cases]
    courses = Any[]
    for (i, c) in enumerate(cases)
        k = index.parents[i]
        case_tree = k == 0 ? _instantiate_with_parent(b.case, (;), 0.0) :
            _instantiate_with_parent(
                b.case, _course_times(b.case, cases[k].course),
                infection[i] - infection[k]
            )
        push!(
            courses, _continue_course(
                rng, case_tree, c.course,
                seen - c.infection_time
            )
        )
    end
    contacts = NamedTuple[]
    pending = Tuple{Float64, Int, Int}[]
    for row in given.contacts
        i = row.infector
        if row.time isa Missing
            contact = _instantiate_with_parent(
                b.contact, _course_times(b.case, courses[i]), 0.0
            )
            outcome, time = _draw_contact_beyond(
                rng, contact, seen - infection[i]
            )
            row = merge(row, (outcome = outcome, time = time))
            push!(contacts, row)
            if outcome === :transmit && isfinite(time)
                _enqueue!(
                    pending,
                    (Float64(infection[i] + time), i, length(contacts))
                )
            end
        else
            push!(contacts, row)
        end
    end
    for i in eachindex(cases)
        n_contacts[i] isa Missing || continue
        _draw_contacts!(
            rng, b, i, infection, generation, courses, n_contacts,
            contacts, pending, max_generations
        )
    end
    _check_budget(b.seeds, max_cases, max_generations, horizon)
    _continue_seeds!(
        rng, pending, b.seeds, _seed_times(infection, index), seen
    )
    return _grow_tree(
        rng, b, infection, parent, generation, courses, n_contacts,
        contacts, pending, max_cases, max_generations, horizon
    )
end

# The index cases still to arrive after the observed `obs_time`: the given
# times after it, or the next arrival from a gap law, given that none had
# arrived between the last observed one and `obs_time`.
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
# case's infection). In a chain only the first unseen step is conditioned;
# the steps after it follow it.
_continue_course(rng, ::Nothing, ::Nothing, horizon) = nothing
function _continue_course(rng, case::Sequential, course::NamedTuple, horizon)
    names = component_names(case)
    vals = Any[]
    elapsed = 0.0
    conditioned = false
    for (n, step) in zip(names, case.components)
        v = getproperty(course, n)
        if elapsed == Inf
            # An earlier step never happens, so this one does not either.
            v = _hide(_draw_step(rng, step))
        elseif _slot_time(v) == Inf
            v = conditioned ? _draw_step(rng, step) :
                _draw_beyond(rng, step, horizon - elapsed)
            conditioned = true
        end
        elapsed += _slot_time(v)
        push!(vals, v)
    end
    return NamedTuple{names}(Tuple(vals))
end
function _continue_course(
        rng, case::AbstractOneOf, course::NamedTuple, horizon
    )
    outcomes = Base.tail(course)
    _slot_time(outcomes) < Inf && return course
    return merge(course, _draw_beyond(rng, case, horizon))
end
function _continue_course(rng, case, course::NamedTuple, horizon)
    names = keys(course)
    vals = map(names, values(node_children(case))) do n, branch
        v = getproperty(course, n)
        _slot_time(v) < Inf && return v
        return _draw_beyond(rng, branch, horizon)
    end
    return NamedTuple{names}(vals)
end
function _continue_course(rng, case, course::Real, horizon)
    return course
end
function _continue_course(rng, case, ::Missing, horizon)
    return _draw_beyond(rng, case, horizon)
end

# A draw of one step, as a tree's draw holds it: a one_of node's outcomes
# without its origin.
_draw_step(rng, d) = rand(rng, d)
_draw_step(rng, c::AbstractOneOf) = _settle(Base.tail(rand(rng, c)))

# A draw of `d` given that it had not happened by `h`, by rejection.
const _MAX_REJECTIONS = 100_000

function _draw_beyond(rng, d, h)
    h <= 0 && return _draw_step(rng, d)
    for _ in 1:_MAX_REJECTIONS
        x = _draw_step(rng, d)
        _slot_time(x) > h && return x
    end
    return _rejection_error(h)
end

function _draw_contact_beyond(rng, c, h)
    h <= 0 && return _draw_contact(rng, c)
    for _ in 1:_MAX_REJECTIONS
        outcome, time = _draw_contact(rng, c)
        time > h && return (outcome, time)
    end
    return _rejection_error(h)
end

function _rejection_error(h)
    throw(
        ArgumentError(
            "could not draw an event after $(h) from the infection in " *
                "$(_MAX_REJECTIONS) tries: the chance it had not happened by " *
                "then is too small"
        )
    )
end

@doc """

    open_cases(tree)

The ids of the cases in a drawn or observed transmission tree whose onward
transmission is not fully seen: their contacts were not drawn, or some were
not resolved by the tree's `obs_time`.

# Arguments
- `tree`: a transmission tree, `(; cases, contacts, obs_time)`, from
  `rand` of a [`Branching`](@ref) or built from data.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: open_cases

b = branching(Poisson(0.5), Exponential(5.0))
tree = rand(MersenneTwister(2), b)
open_cases(tree)

# output

Int64[]
```

# See also
- [`branching`](@ref)
"""
open_cases(tree) = [c.id for c in tree.cases if c.open]

# --- scoring a tree -----------------------------------------------------------

@doc """

    logpdf(b::Branching, tree)

The log-likelihood of an observed transmission tree, right-censored at its
`obs_time`.

Each case contributes its course, scored with the case tree instantiated at its
infector's course, and, when its contacts are known (`n_contacts` not
`missing`), the offspring term and one term per contact.
A contact resolved by `obs_time` scores its outcome at its time; one not
resolved scores the probability that no outcome had happened by then.
A case course step not seen by `obs_time` scores its survival, as for any
Composed record.
An infector's course event not seen enters its children's trees as `Inf`.

Case ids can be any distinct values, and the rows can be in any order.
A case's `n_contacts` is the number of its contact rows, or `missing` when its
contacts were not followed.
Then only its course is scored, and the case says nothing about transmission.
A case that was followed and infected nobody has `n_contacts = 0`.
A tree that contradicts itself is an error: an infection time that its contact
does not give, an outcome the contact does not have, or index cases that
`seeds` does not allow.

# See also
- [`branching`](@ref)
"""
function logpdf(b::Branching, record::NamedTuple)
    T = _score_type(typeof(b))
    (; cases, contacts, obs_time) = record
    fitted = _fitted(cases, contacts, obs_time)
    fitted > 1 && throw(
        ArgumentError(
            "Enzyme cannot differentiate a fitted time in a transmission " *
                "tree with runtime activity on; turn it off, or, if the tree " *
                "is data, build it outside the differentiated function"
        )
    )
    index = _tree_index(b, record)
    infections = Val(_observed(record) === :infections)
    # Two calls rather than one on either table, so that Enzyme knows whether
    # the table is data.
    score = iszero(fitted) ?
        _tree_logpdf(T, b, _data_table(b, record, index), index, infections) :
        _tree_logpdf(T, b, _tree_table(b, record, index), index, infections)
    return _score_term(T, score)
end

function _tree_logpdf(
        ::Type{T}, b::Branching, table, index, infections::Val
    ) where {T}
    total = _score_term(T, _seeds_logpdf(b.seeds, table, index))
    for i in eachindex(table.infection)
        case = _instantiate_at(b.case, table.case_covariates[i])
        horizon = table.horizon[i]
        total += _course_logpdf(T, case, table.courses[i], horizon)
        index.followed[i] || continue
        contact = _instantiate_at(b.contact, table.contact_covariates[i])
        total += _contacts_logpdf(
            T, b.offspring, contact, table.times, index, i, horizon, infections
        )
    end
    return total
end

# A case's contacts: the offspring count and each contact.
function _contacts_logpdf(
        ::Type{T}, offspring, contact, times, index, i::Int, horizon,
        ::Val{false}
    ) where {T}
    rows = index.contacts[i]
    total = _score_term(T, logpdf(offspring, length(rows)))
    for j in rows
        term = _contact_logpdf(contact, index.outcomes[j], times[j], horizon)
        total += _score_term(T, term)
    end
    return total
end

# A case's contacts when only infections are seen: the density of each
# infection it caused and the chance of its count of infections by the tree's
# `obs_time`. With `n` potential contacts, each infecting by then with
# probability `p`, `m` labelled infections have weight `n! / (n - m)!` and the
# rest none by then, so the count term is
# `Σ_n P(n) n! / (n - m)! (1 - p)^(n - m)`.
function _contacts_logpdf(
        ::Type{T}, offspring, contact, times, index, i::Int, horizon,
        ::Val{true}
    ) where {T}
    rows = index.contacts[i]
    law = _transmit_law(contact)
    total = _score_term(
        T, _thinned_count_logweight(
            offspring, length(rows), _infected_by(law, horizon)
        )
    )
    for j in rows
        total += _score_term(T, logpdf(law, times[j]))
    end
    return total
end
# The chance of having infected by `h`.
_infected_by(law, h) = isinf(h) ? occurrence_probability(law) :
    cdf_ad_safe(law, h)

# A case's course, or its survival to `obs_time` when none of it was seen.
function _course_logpdf(::Type{T}, case, course, horizon) where {T}
    case === nothing && return zero(T)
    course === missing && return _score_term(T, logccdf_ad_safe(case, horizon))
    return _score_term(T, logpdf(case, course))
end

# A contact that had outcome `k` at `time` or, when `k` is zero, no outcome by
# `horizon`, each from its infector's infection.
function _contact_logpdf(c::AbstractOneOf, k::Int, time, horizon)
    _is_nonterminal(c) && _nonterminal_marginal_error("logpdf")
    return _one_of_times_logpdf(c, k, 0.0, time, horizon)
end
function _contact_logpdf(c, k::Int, time, horizon)
    return k == 0 ? logccdf_ad_safe(c, horizon) : logpdf(c, time)
end

# --- reading a tree's data ----------------------------------------------------
#
# A row's type is only known at run time, because a field not seen is
# `missing`. So the rows are read once, into columns whose types are known.

# The times of a tree: those of each case, with what its trees read from the
# course of its infector and from its own, and the time of each contact from
# its infector's infection. It is one pointer, which Enzyme can follow as
# constant.
mutable struct _TreeTable{C, P, K}
    const obs_time::Float64
    const infection::Vector{Float64}
    const horizon::Vector{Float64}
    const courses::Vector{C}
    const case_covariates::Vector{P}
    const contact_covariates::Vector{K}
    const times::Vector{Float64}
end
function _tree_table(b::Branching, tree, index)
    return _tree_table(
        b.case, _parent_events(b.case), _parent_events(b.contact), tree, index
    )
end
function _tree_table(
        case, case_events::NamedTuple, contact_events::NamedTuple, tree, index
    )
    (; cases, contacts, obs_time) = tree
    infection = Float64[_data_float(c.infection_time) for c in cases]
    horizon = Float64[_data_float(obs_time - t) for t in infection]
    times = [_course_times(case, c.course) for c in cases]
    case_covariates = map(eachindex(cases)) do i
        k = index.parents[i]
        k == 0 ? _covariates_at(case_events, NamedTuple(), 0.0) :
            _covariates_at(case_events, times[k], infection[i] - infection[k])
    end
    return _TreeTable(
        _data_float(obs_time), infection, horizon,
        [_with_horizon(c.course, h) for (c, h) in zip(cases, horizon)],
        case_covariates,
        [_covariates_at(contact_events, t, 0.0) for t in times],
        Float64[_data_float(_slot_time(c.time)) for c in contacts]
    )
end
# The same for a tree that is data, which is how Enzyme is told so.
_data_table(b::Branching, tree, index) = _tree_table(b, tree, index)

_with_horizon(course, horizon) = course
_with_horizon(course::NamedTuple, horizon) =
    merge(course, (obs_time = horizon,))

# Where each case's infector is among the rows (`0` for an index case) and which
# contact rows are its own, whether its contacts were followed, and which
# outcome each contact had (`0` for none seen). It is found once for the whole
# tree, which is checked on the way.
struct _TreeIndex
    parents::Vector{Int}
    contacts::Vector{Vector{Int}}
    followed::Vector{Bool}
    outcomes::Vector{Int}
end
function _tree_index(b::Branching, tree)
    (; cases, contacts, obs_time) = tree
    row_of = _rows_by_id([c.id for c in cases])
    parents = Int[
        c.parent isa Missing ? 0 :
            _row(row_of, c.parent, "the infector of case ", c.id) for c in cases
    ]
    mine = [Int[] for _ in cases]
    infected_by = zeros(Int, length(cases))
    for (j, c) in enumerate(contacts)
        i = _row(row_of, c.infector, "the infector of contact row ", j)
        push!(mine[i], j)
        _check_contact(b.contact, c, cases[i], obs_time)
        c.infectee isa Missing && continue
        child = _row(row_of, c.infectee, "the infectee of contact row ", j)
        infected_by[child] == 0 ||
            _throw_tree("case $(c.infectee) was infected by two contacts")
        infected_by[child] = j
        _check_infection(cases[child], parents[child], c, cases[i], i)
    end
    for (i, c) in enumerate(cases)
        n, rows = c.n_contacts, length(mine[i])
        rows == (n isa Missing ? 0 : n) || _throw_tree(
            "case $(c.id) has $rows contact rows and `n_contacts` $n, which " *
                "is the number of its rows, or `missing` when its contacts " *
                "were not followed"
        )
        k = parents[i]
        k == 0 || infected_by[i] > 0 || cases[k].n_contacts isa Missing ||
            _throw_tree("no contact row infects case $(c.id)")
    end
    index_cases = [c for (c, k) in zip(cases, parents) if k == 0]
    _check_seeds(b.seeds, index_cases, obs_time)
    followed = Bool[!(c.n_contacts isa Missing) for c in cases]
    names = _contact_outcomes(b.contact)
    outcomes = Int[
        something(findfirst(n -> n === c.outcome, names), 0) for c in contacts
    ]
    return _TreeIndex(parents, mine, followed, outcomes)
end

# The row of each case by its id. Ids that number the rows are their own lookup,
# as in a tree from `rand`.
function _rows_by_id(ids)
    isequal(ids, eachindex(ids)) && return ids
    row_of = Dict{eltype(ids), Int}()
    for (i, id) in enumerate(ids)
        haskey(row_of, id) && _throw_tree("two cases have the id $id")
        row_of[id] = i
    end
    return row_of
end
function _row(row_of, id, what, whose)::Int
    row = get(row_of, id, 0)
    row == 0 && _throw_tree("$what$whose is $id, who is not among the cases")
    return row
end

# Times are compared with room for the rounding of a sum.
_no_later(a, b) = _break_value(a) <= _break_value(b) + _time_slack(b)
_same_time(a, b) = _no_later(a, b) && _no_later(b, a)
_time_slack(t) = isfinite(_break_value(t)) ?
    1.0e-9 * max(1.0, abs(_break_value(t))) : 0.0

function _check_contact(law, c, infector, obs_time)
    (c.time isa Missing) == (c.outcome isa Missing) || _throw_tree(
        "a contact of case $(c.infector) has a time or an outcome but not both"
    )
    c.time isa Missing && return nothing
    c.outcome in _contact_outcomes(law) || _throw_tree(
        "a contact of case $(c.infector) has outcome $(repr(c.outcome)); the " *
            "outcomes of this contact are $(_contact_outcomes(law))"
    )
    _no_later(infector.infection_time + c.time, obs_time) || _throw_tree(
        "a contact of case $(c.infector) is seen at " *
            "$(infector.infection_time + c.time), after obs_time $obs_time"
    )
    return nothing
end
_contact_outcomes(law) = (:transmit,)
_contact_outcomes(law::AbstractOneOf) = component_names(law)

function _check_infection(child, parent::Int, c, infector, i::Int)
    c.outcome === :transmit || _throw_tree(
        "case $(child.id) was infected by a contact that did not transmit"
    )
    parent == i || _throw_tree(
        "case $(child.id) has parent $(child.parent), and a contact of case " *
            "$(infector.id) infected it"
    )
    _same_time(child.infection_time, infector.infection_time + c.time) ||
        _throw_tree(
        "case $(child.id) was infected at $(child.infection_time), and its " *
            "contact says $(infector.infection_time + c.time)"
    )
    return nothing
end

# The index cases the law allows: one, those at the given times, or any number
# for a gap law.
_check_seeds(::UnivariateDistribution, index_cases, obs_time) = nothing
function _check_seeds(::Nothing, index_cases, obs_time)
    length(index_cases) == 1 || _throw_tree(
        "it has $(length(index_cases)) index cases (no parent), and " *
            "`branching` without `seeds` starts from one"
    )
    return nothing
end
function _check_seeds(seeds::AbstractVector, index_cases, obs_time)
    due = sort!([t for t in seeds if _no_later(t, obs_time)])
    seen = sort!([_break_value(c.infection_time) for c in index_cases])
    length(due) == length(seen) && all(map(_same_time, seen, due)) ||
        _throw_tree(
        "its index cases are infected at $seen, and `seeds` by obs_time are " *
            "$due"
    )
    return nothing
end

@noinline function _throw_tree(what)
    throw(ArgumentError("the transmission tree contradicts itself: $what"))
end

# The sub-law of a contact's `:transmit` outcome: its density is that of
# infecting at `t`, and its cdf rises to the chance of ever infecting.
_transmit_law(c) = c
function _transmit_law(c::AbstractOneOf)
    i = findfirst(==(:transmit), component_names(c))
    i === nothing && throw(
        ArgumentError(
            "a branching contact needs a `:transmit` outcome; got " *
                "$(component_names(c))"
        )
    )
    return _outcome_sublaw(c, Val(i))
end

# `log Σ_n P(n) n! / (n - m)! q^(n - m)` with `q = 1 - p`: the offspring law's
# `m`-th factorial moment generating function at `q`.
function _thinned_count_logweight(
        offspring::Distributions.Poisson, m::Int, p
    )
    λ = mean(offspring)
    return m * log(λ) - λ * p
end
function _thinned_count_logweight(
        offspring::Distributions.NegativeBinomial, m::Int, p
    )
    r, s = params(offspring)
    rising = sum(k -> log(r + k), 0:(m - 1); init = zero(log(r)))
    return rising + m * log1p(-s) + r * log(s) -
        (r + m) * log(s + (1 - s) * p)
end
function _thinned_count_logweight(offspring, m::Int, p)
    logff = 0.0
    for k in 1:m
        logff += log(k)
    end
    acc = logpdf(offspring, m) + logff
    # With `p` at one, every contact has infected, so there are `m` of them.
    p < 1 || return acc
    logq = log1p(-p)
    top = min(_count_cutoff(offspring), _last_count(offspring))
    n = m
    while n < _last_count(offspring)
        n += 1
        logff += log(n) - log(n - m)
        term = logpdf(offspring, n) + logff + (n - m) * logq
        acc = logaddexp(acc, term)
        n > top && _is_negligible(term, acc) && break
    end
    return acc
end
function _last_count(offspring)
    hi = maximum(offspring)
    return isfinite(hi) ? Int(hi) : typemax(Int)
end
_is_negligible(term, acc) = _break_value(term) < _break_value(acc) - 40

# A count past which the offspring law has little mass, before which the count
# sum does not stop. Like a quadrature node count, it is chosen from the
# parameters and carries no derivative.
function _count_cutoff(offspring)
    law = EpiAwareADTools.primal_distribution(offspring)
    return Int(_break_value(quantile(law, 1 - 1.0e-12)))
end

# The arrival term of the index cases: none for a fixed start, and for a gap
# law the density of each gap from time 0 and the chance that no further index
# case had arrived by `obs_time`.
_seeds_logpdf(::Union{Nothing, AbstractVector}, table, index) = 0.0
function _seeds_logpdf(seeds::UnivariateDistribution, table, index)
    prev = 0.0
    total = 0.0
    for t in _seed_times(table.infection, index)
        total += logpdf(_gap_law(seeds, prev), t - prev)
        prev = t
    end
    gap = _gap_law(seeds, prev)
    return total + logccdf_ad_safe(gap, table.obs_time - prev)
end

# The infection times of the index cases, in order.
function _seed_times(infection, index)
    return sort(infection[findall(iszero, index.parents)])
end

# The type of a tree's log-likelihood: the promoted number type of every
# parameter the law holds (an AD number when it is being differentiated). The
# rows of a tree are only known at run time, so the score is accumulated in this
# type to keep its type known.
Base.@assume_effects :foldable function _score_type(::Type{B}) where {B}
    R = _promoted_real(B, 0)
    return R === Union{} ? Float64 : float(promote_type(R, Float64))
end

Base.@assume_effects :foldable function _promoted_real(
        T::Type, depth::Int
    )
    T = Missing <: T ? nonmissingtype(T) : T
    T <: Real && return T
    depth > 16 && return Union{}
    T <: AbstractArray && return _promoted_real(eltype(T), depth + 1)
    isconcretetype(T) || return Union{}
    R = Union{}
    for F in fieldtypes(T)
        S = _promoted_real(F, depth + 1)
        R = S === Union{} ? R : R === Union{} ? S : promote_type(R, S)
    end
    return R
end

# --- the law of a tree observed to a horizon ----------------------------------

@doc """

    truncated(b::Branching; on = :infection, upper)

The law of a transmission tree observed to time `upper`: only infections by
`upper` are in the tree, and its record is right-censored at `obs_time =
upper`.

`rand` draws to `upper`.
For one outbreak observed to `upper`, the censoring at `obs_time` is already its
likelihood, so `logpdf` is that of `b` on a tree whose `obs_time` is at most
`upper`.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(1.5), Exponential(5.0))
seen = truncated(b; on = :infection, upper = 10.0)
tree = rand(MersenneTwister(3), seen)
(tree.obs_time, all(c -> c.infection_time <= 10.0, tree.cases))

# output

(10.0, true)
```
"""
function Distributions.truncated(
        b::Branching; on::Symbol = :infection, upper::Real
    )
    on === :infection || throw(
        ArgumentError(
            "a transmission tree is truncated on `:infection`, the time each " *
                "case is infected; got `on = :$(on)`"
        )
    )
    return TruncatedBranching(b, float(upper))
end

@doc """

    TruncatedBranching

A [`Branching`](@ref) observed to a horizon, from
`truncated(b; on = :infection, upper)`.

# Fields
- `tree`: the tree law.
- `upper`: the observation horizon.
"""
struct TruncatedBranching{B <: Branching} <:
    Distribution{TransmissionTree, Continuous}
    "The tree law."
    tree::B
    "The observation horizon."
    upper::Float64
end

function Base.rand(
        rng::AbstractRNG, d::TruncatedBranching; max_cases::Real = Inf,
        max_generations::Real = Inf
    )
    return rand(rng, d.tree; max_cases, max_generations, max_time = d.upper)
end

function Base.rand(d::TruncatedBranching; kwargs...)
    return rand(default_rng(), d; kwargs...)
end

function logpdf(d::TruncatedBranching, tree::NamedTuple)
    tree.obs_time <= d.upper || throw(
        ArgumentError(
            "the tree's obs_time $(tree.obs_time) is after the horizon " *
                "$(d.upper)"
        )
    )
    return logpdf(d.tree, tree)
end
