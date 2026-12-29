# --- scoring a tree -----------------------------------------------------------

@doc """

    logpdf(b::Branching, tree)

The log-likelihood of an observed branching tree, right-censored at its
`obs_time`.

Each individual contributes its course, scored with the course tree
instantiated at its parent's course, and, when its children are known
(`n_children` not `missing`), the offspring term and one term per potential
child.
A potential child resolved by `obs_time` scores its outcome at its time; one
not resolved scores the probability that no outcome had happened by then.
A course step not seen by `obs_time` scores its survival, as for any Composed
record.
A parent's course event not seen enters its children's trees as `Inf` when
they read it only as a cut-off, `varying(Dirac; ...)`.
Otherwise the parent's score is averaged over when the event happens past
`obs_time`, with its children and the courses of theirs that read it (see
[`branching`](@ref)).

Individual ids can be any distinct values, and the rows can be in any order.
An individual's `n_children` is the number of its rows in `children`, or
`missing` when its children were not followed.
Then only its course is scored, and the individual says nothing about births.
An individual that was followed and had no potential children has
`n_children = 0`.
A tree that contradicts itself is an error: a birth time that its child row
does not give, an outcome the child does not have, or ancestors that `seeds`
does not allow.

When the law has groups, each individual has a `group`, and each one that is
`missing` is averaged over.

# See also
- [`branching`](@ref)
"""
function logpdf(b::Branching, record::NamedTuple)
    T = _score_type(typeof(b))
    fitted = _fitted_times(record)
    index = _tree_index(b, record)
    births = Val(_observed(record) === :births)
    # A tree with an average over an event not seen builds its own table, so
    # that the table of every other tree never meets the law elsewhere and
    # Enzyme keeps it as data. The record itself is not passed on, as Enzyme
    # would take its rows as stored beside the law.
    if _has_families(index)
        iszero(fitted) && return _score_term(
            T, _averaged_tree_logpdf(
                T, b, _data_table(b, record, index), index, births, true
            )
        )
        return _score_term(
            T, _averaged_tree_logpdf(
                T, b, _tree_table(b, record, index), index, births, true
            )
        )
    end
    # Two calls rather than one on either table, so that Enzyme knows whether
    # the table is data.
    score = iszero(fitted) ?
        _tree_logpdf(T, b, _data_table(b, record, index), index, births) :
        _tree_logpdf(T, b, _tree_table(b, record, index), index, births)
    return _score_term(T, score)
end

# Whether a time of a tree is being fitted.
function _fitted_times(record)
    (; individuals, children, obs_time) = record
    fitted = _fitted(individuals, children, obs_time)
    fitted > 1 && throw(
        ArgumentError(
            "Enzyme cannot differentiate a fitted time in a branching " *
                "tree with runtime activity on; turn it off, or, if the tree " *
                "is data, build it outside the differentiated function"
        )
    )
    return fitted
end

# A tree read and checked once, as `group_records` keeps it.
function _read_tree(b::Branching, tree::NamedTuple)
    (; individuals, children, obs_time) = tree
    iszero(_fitted(individuals, children, obs_time)) || _throw_read_fitted()
    tree = merge(
        tree, (
            individuals = _DataTable(individuals),
            children = _DataTable(children),
        )
    )
    index = _tree_index(b, tree)
    table = _data_table(b, tree, index)
    # Whether the tree has an average is in its type, so that it is grouped
    # apart and a group without one is scored as before.
    return (;
        table, index, births = Val(_observed(tree) === :births),
        averaged = Val(_has_families(index)),
    )
end
@noinline function _throw_read_fitted()
    throw(
        ArgumentError(
            "`group_records` reads the times of a tree as data, so a fitted " *
                "time is scored with `logpdf(b, tree)` instead"
        )
    )
end

@doc """

    group_records(b::Branching, trees)

The trees read and checked once, for `logpdf(b, groups)`.

`logpdf(b, group_records(b, trees))` is the sum of `logpdf(b, tree)` over
`trees`, up to rounding.
Reading each tree once, before a model is fitted, leaves each score and
gradient only the arithmetic of the law.
The times of a tree are data: a tree whose times are fitted is scored with
`logpdf(b, tree)` instead, and reading one here is an error.
Mooncake cannot tell data from a fitted time, so it does not follow
`group_records`: call it outside the differentiated function.
Trees of different types are kept in one group for each type, so every
automatic differentiation backend can take them.
The law's parameters may change between scores, but its structure (its
events, outcomes and covariates) must be that of `b`.

# Arguments
- `b`: the branching law whose structure reads the trees.
- `trees`: a vector of trees, each as `rand(b)` returns.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(0.8), Exponential(5.0))
trees = [rand(Xoshiro(s), b; max_individuals = 20) for s in 1:5]
groups = ComposedDistributions.group_records(b, trees)
logpdf(b, groups) ≈ sum(t -> logpdf(b, t), trees)

# output

true
```

# See also
- [`branching`](@ref), [`RecordGroups`](@ref)
"""
function group_records(b::Branching, trees::AbstractVector)
    read = [_read_tree(b, tree) for tree in _trees_as_data(trees)]
    types = unique(map(typeof, read))
    groups = map(types) do R
        rows = R[r for r in read if r isa R]
        births = first(rows).births
        tally = _count_tally([r.index for r in rows], births)
        return (; rows, counts = ones(Int, length(rows)), tally)
    end
    return RecordGroups(Tuple(groups))
end
function group_records(b::Branching, trees::AbstractVector{<:NamedTuple})
    return invoke(group_records, Tuple{Branching, AbstractVector}, b, trees)
end
# The trees, which a backend that cannot tell data from a fitted time refuses
# to follow (see the Mooncake extension).
_trees_as_data(trees) = trees

function logpdf(b::_TreeLaw, records::RecordGroups)
    isempty(records.groups) && return 0.0
    return _sum_tree_groups(b, records.groups)
end
_sum_tree_groups(b, groups::Tuple{Any}) = _sum_tree_group(b, only(groups))
function _sum_tree_groups(b, groups::Tuple)
    return _sum_tree_group(b, first(groups)) +
        _sum_tree_groups(b, Base.tail(groups))
end
function _sum_tree_group(b::Branching, group)
    T = _score_type(typeof(b))
    rows, counts = group.rows, group.counts
    total = _offspring_logpdf(T, b.offspring, group.tally)
    for k in eachindex(rows)
        r = rows[k]
        total += counts[k] *
            _score_read_tree(T, b, r.table, r.index, r.births, r.averaged)
    end
    return total
end

# How many followed individuals had each number of potential children, so
# that the offspring law is scored once for each number. When only births are
# seen, the count term of each individual depends on its follow-up, so it is
# scored with its children instead.
struct _CountTally
    counts::Vector{Int}
    times::Vector{Int}
end
_count_tally(indexes, ::Val{true}) = _CountTally(Int[], Int[])
function _count_tally(indexes, ::Val{false})
    ns = Int[]
    for index in indexes, i in eachindex(index.followed)
        index.followed[i] && push!(ns, _n_child_rows(index, i))
    end
    sort!(ns)
    counts, times = Int[], Int[]
    for n in ns
        if !isempty(counts) && last(counts) == n
            times[end] += 1
        else
            push!(counts, n)
            push!(times, 1)
        end
    end
    return _CountTally(counts, times)
end
_tally_size(t::_CountTally) = length(t.counts)
_tally_count(t::_CountTally, k::Int) = t.counts[k]
_tally_times(t::_CountTally, k::Int) = t.times[k]

# None at all from a `Poisson` whose mean is zero has a derivative too, which
# its `logpdf` gives as `NaN` in some backends.
_count_logpdf(offspring, n::Int) = logpdf(offspring, n)
_count_logpdf(offspring::Distributions.Poisson, n::Int) =
    n == 0 ? -mean(offspring) : logpdf(offspring, n)
function _offspring_logpdf(::Type{T}, offspring, tally) where {T}
    total = zero(T)
    for k in 1:_tally_size(tally)
        m = _tally_times(tally, k)
        m == 0 && continue
        term = _count_logpdf(offspring, _tally_count(tally, k))
        total += m * _score_term(T, term)
    end
    return total
end

# With `each_count`, each followed individual's number of potential children
# is scored with it; a group scores them from its tally instead.
function _tree_logpdf(
        ::Type{T}, b::Branching, table, index, births::Val,
        each_count::Bool = true
    ) where {T}
    total = _score_term(T, _seeds_logpdf(b.seeds, table, index))
    total = _courses_logpdf(T, b.course, table, Val(1), total)
    for i in 1:_tree_size(table)
        horizon = _horizon(table, i)
        _is_followed(index, i) || continue
        child = _instantiate_at(b.child, _child_covariates(table, i))
        total = _children_logpdf(
            T, total, b.offspring, child, table, index, i, horizon, births
        )
        if each_count && births isa Val{false}
            n = _n_child_rows(index, i)
            total += _score_term(T, _count_logpdf(b.offspring, n))
        end
    end
    return total
end

# Each individual's course, a group of records of one type at a time, so that
# no record's type is only known at run time.
function _courses_logpdf(::Type{T}, law, table, ::Val{g}, total) where {T, g}
    g > _n_course_groups(table) && return total
    for k in 1:_course_group_size(table, Val(g))
        i = _course_group_index(table, Val(g), k)
        course = _instantiate_at(law, _course_covariates(table, i))
        record = _course_group_record(table, Val(g), k)
        total += _course_logpdf(T, course, record, _horizon(table, i))
    end
    return _courses_logpdf(T, law, table, Val(g + 1), total)
end

# A tree read once is scored by its own scorer, chosen by its type: one with no
# average by the scorer of every tree, so that a reverse pass records no more
# for it than before.
function _score_read_tree(
        ::Type{T}, b::Branching, table, index, births::Val, ::Val{false}
    ) where {T}
    return _tree_logpdf(T, b, table, index, births, false)
end
function _score_read_tree(
        ::Type{T}, b::Branching, table, index, births::Val, ::Val{true}
    ) where {T}
    return _averaged_tree_logpdf(T, b, table, index, births, false)
end
@noinline function _averaged_tree_logpdf(
        ::Type{T}, b::Branching, table, index, births::Val, each_count::Bool
    ) where {T}
    total = _score_term(T, _seeds_logpdf(b.seeds, table, index))
    total = _averaged_courses_logpdf(T, b.course, table, index, Val(1), total)
    for i in 1:_tree_size(table)
        horizon = _horizon(table, i)
        _is_followed(index, i) || continue
        # The children of an individual whose event is averaged over are
        # scored in its average; a child in its parent's average has only its
        # course there.
        if _family(index, i) <= 0
            child = _instantiate_at(b.child, _child_covariates(table, i))
            total = _children_logpdf(
                T, total, b.offspring, child, table, index, i, horizon, births
            )
        end
        if each_count && births isa Val{false}
            n = _n_child_rows(index, i)
            total += _score_term(T, _count_logpdf(b.offspring, n))
        end
    end
    return _add_families(T, b, table, index, births, total)
end
# The courses, but those in an average, which are scored there.
function _averaged_courses_logpdf(
        ::Type{T}, law, table, index, ::Val{g}, total
    ) where {T, g}
    g > _n_course_groups(table) && return total
    for k in 1:_course_group_size(table, Val(g))
        i = _course_group_index(table, Val(g), k)
        _family(index, i) == 0 || continue
        course = _instantiate_at(law, _course_covariates(table, i))
        record = _course_group_record(table, Val(g), k)
        total += _course_logpdf(T, course, record, _horizon(table, i))
    end
    return _averaged_courses_logpdf(T, law, table, index, Val(g + 1), total)
end

# An individual's potential children, each scored by its outcome. Their
# number is scored with the tree's tally of counts.
# Each adds to the running `total`, so that no sum starts from zero.
@inline function _children_logpdf(
        ::Type{T}, total, offspring, child, table, index, i::Int, horizon,
        ::Val{false}
    ) where {T}
    for k in 1:_n_child_rows(index, i)
        j = _child_row(index, i, k)
        term = _child_logpdf(
            child, _outcome(index, j), _child_time(table, j), horizon
        )
        total += _score_term(T, term)
    end
    return total
end

# An individual's children when only births are seen: the density of each
# birth and the chance of its count of births by the tree's `obs_time`. With
# `n` potential children, each born by then with probability `p`, `m` labelled
# births have weight `n! / (n - m)!` and the rest none by then, so the count
# term is `Σ_n P(n) n! / (n - m)! (1 - p)^(n - m)`.
@inline function _children_logpdf(
        ::Type{T}, total, offspring, child, table, index, i::Int, horizon,
        ::Val{true}
    ) where {T}
    n = _n_child_rows(index, i)
    law = _birth_law(child)
    total += _score_term(
        T, _thinned_count_logweight(offspring, n, _born_by(law, horizon))
    )
    for k in 1:n
        j = _child_row(index, i, k)
        total += _score_term(T, _safe_step_logpdf(law, _child_time(table, j)))
    end
    return total
end
# The chance of having been born by `h`.
_born_by(law, h) = isinf(h) ? occurrence_probability(law) :
    cdf_ad_safe(law, h)

# An individual's course, or its survival to `obs_time` when none of it was
# seen.
@inline function _course_logpdf(::Type{T}, law, course, horizon) where {T}
    law === nothing && return zero(T)
    course === missing && return _score_term(T, logccdf_ad_safe(law, horizon))
    return _score_term(T, _course_density(law, course))
end
_course_density(law, course) = logpdf(law, course)
_course_density(law, time::Real) = _step_logpdf(law, time)

# A potential child that had outcome `k` at `time` or, when `k` is zero, no
# outcome by `horizon`, each from its parent's birth.
@inline function _child_logpdf(c::AbstractOneOf, k::Int, time, horizon)
    _is_nonterminal(c) && _nonterminal_marginal_error("logpdf")
    return k == 0 ? _unresolved_logpdf(c, horizon) :
        _one_of_times_logpdf(c, k, 0.0, time, horizon)
end
@inline function _child_logpdf(c, k::Int, time, horizon)
    return k == 0 ? _unresolved_logpdf(c, horizon) :
        _safe_step_logpdf(c, time)
end
# Calls of their own, which the compiler cannot run ahead of the test above.
# With no end of follow-up their derivative can be infinite, and Enzyme would
# multiply it by the zero of the score that is not used.
@noinline function _unresolved_logpdf(c, horizon)
    return logccdf_ad_safe(c, horizon)
end
@noinline function _unresolved_logpdf(c::AbstractOneOf, horizon)
    return _one_of_times_logpdf(c, 0, 0.0, NaN, horizon)
end

# --- reading a tree's data ----------------------------------------------------
#
# A row's type is only known at run time, because a field not seen is
# `missing`. So the rows are read once, into columns whose types are known.

# The times of a tree: those of each individual, with what its trees read from
# the course of its parent and from its own, and the time of each potential
# child from its parent's birth. It is one pointer, which Enzyme can follow as
# constant.
# `D` is whether the table was read from rows that are data.
mutable struct _TreeTable{C, P, K, D}
    const obs_time::Float64
    const birth::Vector{Float64}
    const horizon::Vector{Float64}
    const courses::C
    const course_covariates::Vector{P}
    const child_covariates::Vector{K}
    const times::Vector{Float64}
end
function _tree_table(b::Branching, tree, index)
    events = b.parent_events
    tree.individuals isa _DataTable && return _rows_table(
        b.course, events.course, events.child, tree, index
    )
    _has_open_times(typeof(tree)) && return _open_table(
        b.course, events.course, events.child, tree, index
    )
    return _tree_table(b.course, events.course, events.child, tree, index)
end
# A tree whose rows are data, as from `rand`, and a table a user built whose
# rows have a time field that may be `missing`, each read by its own call:
# Mooncake reads the first as data and cannot follow the second (see its
# extension).
_rows_table(args...) = _tree_table(args...)
_open_table(args...) = _tree_table(args...)
_has_open_times(::Type) = false
Base.@assume_effects :foldable function _has_open_times(
        ::Type{<:NamedTuple{K, V}}
    ) where {K, V}
    return any(fieldtypes(V)) do F
        F <: AbstractVector && _open_float_fields(eltype(F))
    end
end
Base.@assume_effects :foldable function _open_float_fields(::Type{R}) where {R}
    R <: NamedTuple && isconcretetype(R) || return false
    return any(fieldtypes(R)) do F
        F isa Union && F !== Missing && nonmissingtype(F) <: AbstractFloat ||
            F <: NamedTuple && _open_float_fields(F)
    end
end
function _tree_table(
        law, course_events::NamedTuple, child_events::NamedTuple, tree, index
    )
    (; individuals, children, obs_time) = tree
    birth = Float64[_data_float(c.birth_time) for c in individuals]
    horizon = Float64[_data_float(obs_time - t) for t in birth]
    times = [_course_times(law, c.course) for c in individuals]
    course_covariates = map(eachindex(individuals)) do i
        k = index.parents[i]
        k == 0 ? _covariates_at(course_events, NamedTuple(), 0.0) :
            _covariates_at(course_events, times[k], birth[i] - birth[k])
    end
    courses = _course_groups(
        _read_courses(law, course_covariates, individuals, horizon)
    )
    child_covariates = [_covariates_at(child_events, t, 0.0) for t in times]
    D = individuals isa _DataTable
    T = _TreeTable{
        typeof(courses), eltype(course_covariates), eltype(child_covariates), D,
    }
    return T(
        _data_float(obs_time), birth, horizon, courses, course_covariates,
        child_covariates,
        Float64[_data_float(_slot_time(c.time)) for c in children]
    )
end
# The same for a tree that is data, which is how Enzyme is told so.
_data_table(b::Branching, tree, index) = _tree_table(b, tree, index)

_with_horizon(course, horizon) = course
_with_horizon(course::NamedTuple, horizon) =
    merge(course, (obs_time = horizon,))

# A course record of a chain of leaf steps, keyed by step and followed up to
# `follow_up`, read once: the time of each step, of which the first `seen` were
# seen. It is scored by the density of each step seen and the survival of the
# next one to the follow-up, as the record would be, with its checks done.
struct _SeenSteps{N}
    times::NTuple{N, Float64}
    seen::Int
    follow_up::Float64
end
_step_starts(course, record::_SeenSteps) =
    (0.0, _sums(0.0, Base.front(record.times))...)
_sums(from, ::Tuple{}) = ()
_sums(from, times::Tuple) = (
    from + first(times), _sums(from + first(times), Base.tail(times))...,
)

# Each individual's course record, read once into seen steps when the course
# is such a chain and the record is keyed by its steps, and as it is
# otherwise. Which it is follows from the types of the law and the records;
# a `varying` step is read as the leaf it gives.
function _read_courses(law, covariates, individuals, horizon)
    R = _course_type(eltype(individuals))
    if !_reads_as_seen_steps(typeof(law), R)
        # Drawn rows are data, so each record is given the types of its
        # values once here, not at each score.
        individuals isa _DataTable && return Any[
            _settled_record(_with_horizon(c.course, h))
                for (c, h) in zip(individuals, horizon)
        ]
        return [
            _with_horizon(c.course, h) for (c, h) in zip(individuals, horizon)
        ]
    end
    courses = Vector{_SeenSteps{_n_steps(law)}}(undef, length(individuals))
    isempty(courses) && return courses
    # The records are keyed by the steps, as the types show; a `varying` step
    # must still give a leaf.
    _has_varying_step(typeof(law)) && any(
        c -> c isa AbstractComposedDistribution,
        _instantiate_at(law, first(covariates)).components
    ) && throw(
        ArgumentError(
            "a course whose step is `varying` must give a leaf delay to " *
                "be scored from a step-keyed record"
        )
    )
    for i in eachindex(courses)
        courses[i] = _seen_steps(law, individuals[i].course, horizon[i])
    end
    return courses
end
_course_type(::Type) = Any
_course_type(::Type{R}) where {R <: NamedTuple} =
    hasfield(R, :course) ? fieldtype(R, :course) : Any
_has_varying_step(::Type{<:Sequential{N, C}}) where {N, C} =
    any(S -> S <: Varying, fieldtypes(C))
_n_steps(::Sequential{N}) where {N} = length(N)
# The course records in groups of one type, each with the individuals it holds,
# as `group_records` sorts records.
function _course_groups(records::AbstractVector)
    isconcretetype(eltype(records)) &&
        return ((; index = collect(eachindex(records)), records),)
    return Tuple(
        map(unique(map(typeof, records))) do R
            index = findall(r -> r isa R, records)
            return (; index, records = R[records[i] for i in index])
        end
    )
end
# A record with the type of each of its values, built a field at a time so
# that every branch is known when it is compiled.
_settled_record(v) = v
_settled_record(x::NamedTuple) = _settle_from(x, Val(1), ())
function _settle_from(x::NamedTuple{K}, ::Val{i}, done) where {K, i}
    i > length(K) && return NamedTuple{K}(done)
    return _settle_push(x, Val(i), done, _settled_record(getfield(x, i)))
end
function _settle_push(x, ::Val{i}, done, v) where {i}
    return _settle_from(x, Val(i + 1), (done..., v))
end
_reads_as_seen_steps(::Type, ::Type) = false
Base.@assume_effects :foldable function _reads_as_seen_steps(
        ::Type{<:Sequential{N, C}}, ::Type{NamedTuple{K, V}}
    ) where {N, C, K, V}
    length(K) == length(N) && all(k -> k in N, K) || return false
    all(F -> F <: Union{Missing, Real}, fieldtypes(V)) || return false
    return all(fieldtypes(C)) do S
        S <: UnivariateDistribution && !(S <: AbstractComposedDistribution) &&
            !(S <: FromEvent)
    end
end
function _seen_steps(::Sequential{N}, course::NamedTuple, follow_up) where {N}
    times = map(n -> _step_time_or_nan(getfield(course, n)), N)
    seen, spent, ended = 0, 0.0, false
    for t in times
        if isnan(t)
            ended = true
        else
            ended && throw(
                ArgumentError(
                    "a course record has a step not seen before one seen; " *
                        "the steps of a chain are seen in order"
                )
            )
            seen += 1
            spent += t
        end
    end
    spent <= follow_up || throw(
        ArgumentError(
            "a course record's steps end at $spent, after its follow-up " *
                "$follow_up"
        )
    )
    return _SeenSteps(times, seen, follow_up)
end
# A step's time, or `NaN` when it was not seen.
_step_time_or_nan(::Missing) = NaN
function _step_time_or_nan(v::Real)
    t = _data_float(v)
    isnan(t) && throw(ArgumentError("a course record has a step time NaN"))
    return t
end

@inline function _course_logpdf(
        ::Type{T}, law, course::_SeenSteps, horizon
    ) where {T}
    terms = _seen_terms(
        Tuple(law.components), course.times, course.seen,
        course.follow_up, 0.0
    )
    return _score_term(T, terms)
end
_seen_terms(::Tuple{}, ::Tuple{}, seen::Int, D, spent) = false
@inline function _seen_terms(steps::Tuple, times::Tuple, seen::Int, D, spent)
    seen == 0 && return logccdf_ad_safe(first(steps), D - spent)
    t = first(times)
    return _step_logpdf(first(steps), t) + _seen_terms(
        Base.tail(steps), Base.tail(times), seen - 1, D, spent + t
    )
end

# The scorer reads a tree's table and index one number at a time, so that a
# backend that follows them never builds a derivative for a whole vector of
# data.
_tree_size(table::_TreeTable) = length(table.birth)
_horizon(table::_TreeTable, i::Int) = table.horizon[i]
_birth_time(table::_TreeTable, i::Int) = table.birth[i]
_n_course_groups(::_TreeTable{C}) where {C} = fieldcount(C)
_course_group_size(t::_TreeTable, ::Val{g}) where {g} =
    length(t.courses[g].records)
_course_group_index(t::_TreeTable, ::Val{g}, k::Int) where {g} =
    t.courses[g].index[k]
_course_group_record(t::_TreeTable, ::Val{g}, k::Int) where {g} =
    t.courses[g].records[k]
_course_covariates(table::_TreeTable, i::Int) = table.course_covariates[i]
_child_covariates(table::_TreeTable, i::Int) = table.child_covariates[i]
_child_time(table::_TreeTable, j::Int) = table.times[j]
_obs_time(table::_TreeTable) = table.obs_time

# Each individual's child rows, as one vector and where each individual's
# rows start in it, so that a tree's index is a few vectors rather than one
# per individual. `rows[i]` is a view of individual `i`'s rows, in order.
struct _ChildRows
    rows::Vector{Int}
    starts::Vector{Int}
end
Base.getindex(c::_ChildRows, i::Int) =
    view(c.rows, c.starts[i]:(c.starts[i + 1] - 1))
function _child_rows(parent_rows::Vector{Int}, n::Int)
    starts = zeros(Int, n + 1)
    starts[1] = 1
    for i in parent_rows
        starts[i + 1] += 1
    end
    cumsum!(starts, starts)
    next = starts[1:n]
    rows = Vector{Int}(undef, length(parent_rows))
    for (j, i) in enumerate(parent_rows)
        rows[next[i]] = j
        next[i] += 1
    end
    return _ChildRows(rows, starts)
end

# Where each individual's parent is among the rows (`0` for an ancestor) and
# which rows of `children` are its own, whether its children were followed,
# and which outcome each potential child had (`0` for none seen). It is found
# once for the whole tree, which is checked on the way.
struct _TreeIndex
    parents::Vector{Int}
    children::_ChildRows
    followed::Vector{Bool}
    outcomes::Vector{Int}
    family::Vector{Int}
end
_is_followed(index::_TreeIndex, i::Int) = index.followed[i]
_family(index::_TreeIndex, i::Int) =
    isempty(index.family) ? 0 : index.family[i]
_has_families(index::_TreeIndex) = !isempty(index.family)
_outcome(index::_TreeIndex, j::Int) = index.outcomes[j]
function _n_child_rows(index::_TreeIndex, i::Int)
    starts = index.children.starts
    return starts[i + 1] - starts[i]
end
function _child_row(index::_TreeIndex, i::Int, k::Int)
    c = index.children
    return c.rows[c.starts[i] + k - 1]
end

function _tree_index(b::Branching, tree)
    _check_shows_births(b.child, tree)
    (; individuals, children, obs_time) = tree
    row_of = _rows_by_id([c.id for c in individuals])
    parents = Int[
        c.parent isa Missing ? 0 :
            _row(row_of, c.parent, "the parent of individual ", c.id)
            for c in individuals
    ]
    parent_rows = Vector{Int}(undef, length(children))
    born_of = zeros(Int, length(individuals))
    for (j, c) in enumerate(children)
        i = _row(row_of, c.parent, "the parent of child row ", j)
        parent_rows[j] = i
        _check_child(b.child, c, individuals[i], obs_time)
        c.child isa Missing && continue
        child = _row(row_of, c.child, "the child of child row ", j)
        born_of[child] == 0 ||
            _throw_tree("individual $(c.child) was born of two child rows")
        born_of[child] = j
        _check_birth(individuals[child], parents[child], c, individuals[i], i)
    end
    mine = _child_rows(parent_rows, length(individuals))
    for (i, c) in enumerate(individuals)
        n, rows = c.n_children, length(mine[i])
        rows == (n isa Missing ? 0 : n) || _throw_tree(
            "individual $(c.id) has $rows child rows and `n_children` $n, " *
                "which is the number of its rows, or `missing` when its " *
                "children were not followed"
        )
        k = parents[i]
        k == 0 || born_of[i] > 0 || individuals[k].n_children isa Missing ||
            _throw_tree("no child row gives birth to individual $(c.id)")
    end
    ancestors = [c for (c, k) in zip(individuals, parents) if k == 0]
    _check_seeds(b.seeds, ancestors, obs_time)
    followed = Bool[!(c.n_children isa Missing) for c in individuals]
    family = _families(b, tree, parents, mine, followed)
    names = _child_outcomes(b.child)
    outcomes = Int[
        something(findfirst(n -> n === c.outcome, names), 0) for c in children
    ]
    return _TreeIndex(parents, mine, followed, outcomes, family)
end

# A parent's event not seen by `obs_time` may still happen after it. When
# something reads it other than as a cut-off, the individual's score averages
# over when it happens, jointly with every term that reads it: its children,
# and the courses of its children that read it. `family[k]` is the step of
# `k`'s course to average over, `-1` for a child whose course is in its
# parent's average, and `0` otherwise. A tree with nothing to average over gives
# an empty vector, read as all zeros.
function _families(b::Branching, tree, parents, mine, followed)
    events = b.parent_events
    open = (
        course = _open_parent_reads(b.course, events.course),
        child = _open_parent_reads(b.child, events.child),
    )
    isempty(open.course) && isempty(open.child) && return Int[]
    (; individuals, obs_time) = tree
    births = _observed(tree) === :births
    unseen = [
        _unseen_events(
            b.course, c.course, _break_value(obs_time - c.birth_time)
        ) for c in individuals
    ]
    family = zeros(Int, length(individuals))
    folded = falses(length(individuals))
    for (k, c) in enumerate(individuals)
        read = Symbol[]
        if followed[k] && (births || !isempty(mine[k]))
            _push_unseen!(read, open.child, events.child, unseen[k])
        end
        for i in eachindex(individuals)
            parents[i] == k &&
                _push_unseen!(read, open.course, events.course, unseen[k])
        end
        unique!(read)
        isempty(read) && continue
        length(read) > 1 && _throw_two_unseen(c.id, read)
        e = only(read)
        family[k] = _average_step(b.course, c.course, e, c.id)
        e in values(events.course) || continue
        for i in eachindex(individuals)
            parents[i] == k && (folded[i] = true)
        end
    end
    for (i, c) in enumerate(individuals)
        folded[i] || continue
        family[i] > 0 && _throw_nested(c.id)
        family[i] = -1
    end
    return any(!iszero, family) ? family : Int[]
end
function _push_unseen!(read, names, events, unseen)
    for n in names
        e = events[n]
        get(unseen, e, false) && push!(read, e)
    end
    return read
end
# The step of the course whose time is the event `e`, which has to be the first
# step not seen, so that the average is over that one step.
function _average_step(law, course, e::Symbol, id)
    events = _course_events(law)
    e in events || _throw_average_shape(id, e)
    law isa Sequential || law isa Union{Parallel, AbstractOneOf} &&
        _throw_average_shape(id, e)
    law isa Sequential || return 1
    # `events` is not sliced: on Julia 1.12 Enzyme can crash as it compiles a
    # range of a constant tuple.
    for n in events
        n === e && break
        getfield(course, n) isa Missing && _throw_average_shape(id, e)
    end
    return findfirst(==(e), events)
end
@noinline function _throw_two_unseen(id, read)
    throw(
        ArgumentError(
            "individual $id has events $(join(repr.(read), " and ")) not " *
                "seen by `obs_time` that its children or their courses read; " *
                "`branching` averages over one such event of a course, not " *
                "more. A child or a course that only stops at an event can " *
                "read it as `varying(Dirac; ...)`, which needs no average"
        )
    )
end
@noinline function _throw_average_shape(id, e)
    throw(
        ArgumentError(
            "individual $id has the event $(repr(e)) not seen by `obs_time`, " *
                "which its children or their courses read; `branching` " *
                "averages over it only when the course is a single delay or " *
                "a chain whose earlier steps were all seen. A child or a " *
                "course that only stops at the event can read it as " *
                "`varying(Dirac; ...)`, which needs no average"
        )
    )
end
@noinline function _throw_nested(id)
    throw(
        ArgumentError(
            "individual $id's course reads an event of its parent's that " *
                "was not seen by `obs_time`, and its own children read one " *
                "of its own; `branching` does not average over both"
        )
    )
end

# The row of each individual by its id. Ids that number the rows are their own
# lookup, as in a tree from `rand`.
function _rows_by_id(ids)
    isequal(ids, eachindex(ids)) && return ids
    row_of = Dict{eltype(ids), Int}()
    for (i, id) in enumerate(ids)
        haskey(row_of, id) && _throw_tree("two individuals have the id $id")
        row_of[id] = i
    end
    return row_of
end
function _row(row_of, id, what, whose)::Int
    row = get(row_of, id, 0)
    row == 0 &&
        _throw_tree("$what$whose is $id, who is not among the individuals")
    return row
end

# Times are compared with room for the rounding of a sum.
_no_later(a, b) = _break_value(a) <= _break_value(b) + _time_slack(b)
_same_time(a, b) = _no_later(a, b) && _no_later(b, a)
_time_slack(t) = isfinite(_break_value(t)) ?
    1.0e-9 * max(1.0, abs(_break_value(t))) : 0.0

function _check_child(law, c, parent, obs_time)
    (c.time isa Missing) == (c.outcome isa Missing) || _throw_tree(
        "a child of individual $(c.parent) has a time or an outcome but not " *
            "both"
    )
    c.time isa Missing && return nothing
    c.outcome in _child_outcomes(law) || _throw_tree(
        "a child of individual $(c.parent) has outcome $(repr(c.outcome)); " *
            "the outcomes of a child are $(_child_outcomes(law))"
    )
    _no_later(parent.birth_time + c.time, obs_time) || _throw_tree(
        "a child of individual $(c.parent) is seen at " *
            "$(parent.birth_time + c.time), after obs_time $obs_time"
    )
    return nothing
end
_child_outcomes(law) = (:birth,)
_child_outcomes(law::AbstractOneOf) = component_names(law)
_child_outcomes(law::Varying) = _child_outcomes(law.reference)

function _check_birth(child, row::Int, c, parent, i::Int)
    c.outcome === :birth || _throw_tree(
        "individual $(child.id) is the child of a row whose outcome is not " *
            "`:birth`"
    )
    row == i || _throw_tree(
        "individual $(child.id) has parent $(child.parent), and a child " *
            "row of individual $(parent.id) gives birth to it"
    )
    _same_time(child.birth_time, parent.birth_time + c.time) ||
        _throw_tree(
        "individual $(child.id) was born at $(child.birth_time), and its " *
            "child row says $(parent.birth_time + c.time)"
    )
    return nothing
end

# The ancestors the law allows: one, those at the given times, or any number
# for a gap law.
_check_seeds(::UnivariateDistribution, ancestors, obs_time) = nothing
function _check_seeds(::Nothing, ancestors, obs_time)
    length(ancestors) == 1 || _throw_tree(
        "it has $(length(ancestors)) ancestors (no parent), and " *
            "`branching` without `seeds` starts from one"
    )
    return nothing
end
function _check_seeds(seeds::AbstractVector, ancestors, obs_time)
    due = sort!([t for t in seeds if _no_later(t, obs_time)])
    seen = sort!([_break_value(c.birth_time) for c in ancestors])
    length(due) == length(seen) && all(map(_same_time, seen, due)) ||
        _throw_tree(
        "its ancestors are born at $seen, and `seeds` by obs_time are $due"
    )
    return nothing
end

@noinline function _throw_tree(what)
    throw(ArgumentError("the branching tree contradicts itself: $what"))
end

# The sub-law of a potential child's `:birth` outcome: its density is that of
# being born at `t`, and its cdf rises to the chance of ever being born.
_birth_law(c) = c
function _birth_law(c::AbstractOneOf)
    i = findfirst(==(:birth), component_names(c))
    i === nothing && throw(
        ArgumentError(
            "a branching child needs a `:birth` outcome; got " *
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
    return _times_log(m, λ) - λ * p
end
# `m * log(p)`, which is zero without a birth, even where none can happen.
_times_log(m::Int, p) = m == 0 ? zero(p) : m * _log_chance_of(p)
function _thinned_count_logweight(
        offspring::Distributions.NegativeBinomial, m::Int, p
    )
    r, s = params(offspring)
    rising = sum(k -> log(r + k), 0:(m - 1); init = zero(log(r)))
    return rising + _times_log(m, 1 - s) + r * log(s) -
        (r + m) * log(s + (1 - s) * p)
end
function _thinned_count_logweight(offspring, m::Int, p)
    logff = 0.0
    for k in 1:m
        logff += log(k)
    end
    acc = logpdf(offspring, m) + logff
    # With `p` at one, every potential child has been born, so there are `m`.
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

# The arrival term of the ancestors: none for a fixed start, and for a gap law
# the density of each gap from time 0 and the chance that no further ancestor
# had arrived by `obs_time`.
_seeds_logpdf(::Union{Nothing, AbstractVector}, table, index) = 0.0
function _seeds_logpdf(
        seeds::UnivariateDistribution, table::_TreeTable,
        index
    )
    prev = 0.0
    total = 0.0
    for t in _seed_times(table, index)
        total += logpdf(_gap_law(seeds, prev), t - prev)
        prev = t
    end
    gap = _gap_law(seeds, prev)
    return total + logccdf_ad_safe(gap, _obs_time(table) - prev)
end

# The birth times of the ancestors, in order.
_seed_times(table::_TreeTable, index) = _seed_times(table.birth, index)
function _seed_times(birth::AbstractVector, index)
    return sort(birth[findall(iszero, index.parents)])
end

# --- an average over an event not seen ---------------------------------------

# Each individual whose event not seen by `obs_time` is read: its course, with
# the step that ends in the event averaged over its time past the follow-up,
# jointly with its children and the courses of theirs that read it.
_add_families(::Type{T}, b, table, index, births, total) where {T} =
    _families_logpdf(T, b, table, index, births, total)
function _families_logpdf(::Type{T}, b, table, index, births, total) where {T}
    for k in 1:_tree_size(table)
        step = _family(index, k)
        step > 0 || continue
        # Its type is asserted, so that `_tree_logpdf` keeps one return type
        # for trees with no average.
        total += _score_term(
            T, _family_logpdf(T, b, table, index, births, k, step)
        )
    end
    return total
end
function _family_logpdf(::Type{T}, b, table, index, births, k, step) where {T}
    e = _course_events(b.course)[step]
    family = _Family(index, births, k, e, _folded_children(index, k))
    return _with_course_record(
        _family_from_record, table, Val(1), k, T, b, table, family, step
    )
end
# Where an average is in the tree, held together so that each call takes a few
# arguments, none held in a closure, and apart from the table, which can hold
# a fitted time: Enzyme can then tell what is data from what is fitted.
struct _Family{I, B}
    index::I
    births::B
    k::Int
    event::Symbol
    kids::Vector{Int}
end
function _family_from_record(
        record, ::Type{T}, b, table, family::_Family, step
    ) where {T}
    law = _instantiate_at(b.course, _course_covariates(table, family.k))
    return _with_seen(
        _family_after_seen, T, law, record, step, b, table, family
    )
end
function _family_after_seen(
        seen, spent, wait, ::Type{T}, b, table, family::_Family
    ) where {T}
    (; index, births, k, event) = family
    after = _event_times_after(wait, _horizon(table, k) - spent)
    cuts = _family_cuts(T, b, table, index, births, k, event, spent, after)
    average = _log_average(
        _family_terms_after, after, cuts, T, b, table, family, spent
    )
    return seen + _score_term(T, average)
end
function _family_terms_after(
        s, ::Type{T}, b, table, family::_Family, spent
    ) where {T}
    (; index, births, k, event, kids) = family
    return _family_terms(T, b, table, index, births, k, event, spent + s, kids)
end
# Call `f` with the terms of a course before the step to average over, the
# time they take, and that step's law. The steps are walked one by one, so
# that each has its own type.
@inline function _with_seen(
        f::F, ::Type{T}, law, ::Missing, step, args::Vararg{Any, N}
    ) where {F, T, N}
    return f(zero(T), false, law, T, args...)
end
@inline function _with_seen(
        f::F, ::Type{T}, law, course::_SeenSteps, step, args::Vararg{Any, N}
    ) where {F, T, N}
    return _seen_steps_then(
        f, T, Tuple(law.components), course.times, step, zero(T), false,
        args...
    )
end
# A record keyed by the steps of a chain, as a user built it.
@inline function _with_seen(
        f::F, ::Type{T}, law::Sequential{N}, course::NamedTuple, step,
        args::Vararg{Any, M}
    ) where {F, T, N, M}
    times = map(n -> getfield(course, n), N)
    return _seen_steps_then(
        f, T, Tuple(law.components), times, step, zero(T), false, args...
    )
end
@inline function _with_seen(
        f::F, ::Type{T}, law, course, step, args::Vararg{Any, N}
    ) where {F, T, N}
    throw(
        ArgumentError(
            "a course whose event is averaged over needs a record of a " *
                "single delay, or of a chain keyed by its steps"
        )
    )
end
@inline function _seen_steps_then(
        f::F, ::Type{T}, steps::Tuple, times::Tuple, step, seen, spent,
        args::Vararg{Any, N}
    ) where {F, T, N}
    step == 1 && return f(seen, spent, first(steps), T, args...)
    t = first(times)
    t isa Missing && _throw_average_order()
    return _seen_steps_then(
        f, T, Base.tail(steps), Base.tail(times), step - 1,
        seen + _score_term(T, _step_logpdf(first(steps), t)), spent + t,
        args...
    )
end
@inline function _seen_steps_then(
        f, ::Type, ::Tuple{}, ::Tuple{}, step, seen, spent, args...
    )
    return _throw_average_order()
end
@noinline function _throw_average_order()
    throw(
        ArgumentError(
            "a course whose event is averaged over needs every step before " *
                "it seen"
        )
    )
end

# What reads the event when it is at `t` from the parent's birth.
function _family_terms(
        ::Type{T}, b, table, index, births, k, e, t, kids
    ) where {T}
    total = zero(T) + zero(t)
    if _is_followed(index, k)
        covs = _at_event(
            _child_covariates(table, k), b.parent_events.child, e, t
        )
        child = _instantiate_at(b.child, covs)
        total = _children_logpdf(
            T, total, b.offspring, child, table, index, k,
            _horizon(table, k), births
        )
    end
    for i in kids
        shift = _birth_time(table, i) - _birth_time(table, k)
        covs = _at_event(
            _course_covariates(table, i), b.parent_events.course, e, t - shift
        )
        law = _instantiate_at(b.course, covs)
        total += _with_course_record(
            _course_term, table, Val(1), i, T, law, _horizon(table, i)
        )
    end
    return total
end
# The covariates with those that are the time of event `e` at `t`.
_at_event(covs::NamedTuple, events::NamedTuple, e, t) =
    map((v, ev) -> ev === e ? t : oftype(t, v), covs, events)

# The children of `k` whose courses are in its average.
function _folded_children(index, k)
    return [
        i for i in eachindex(index.parents)
            if index.parents[i] == k && _family(index, i) == -1
    ]
end

# Where a child's law changes as the event moves: an edge of its birth law that
# moves one for one with the event, at the time of each child row.
function _family_cuts(
        ::Type{T}, b, table, index, births, k, e, spent, after
    ) where {T}
    cuts = Float64[]
    # A stay `during` which children are born is seen only up to the follow-up,
    # whenever the event comes after it.
    if !_is_followed(index, k) || b.child isa During
        _watch_points(T, after, ())
        return cuts
    end
    covs = _child_covariates(table, k)
    events = b.parent_events.child
    c = _break_value(spent) + _break_value(after.start) + 1.0
    d = c + max(1.0, abs(c))
    low = _birth_law(_instantiate_at(b.child, _at_event(covs, events, e, c)))
    high = _birth_law(_instantiate_at(b.child, _at_event(covs, events, e, d)))
    offsets = (
        _offset(_shortest, low, high, c, d), _offset(_longest, low, high, c, d),
    )
    _watch_points(T, after, offsets)
    narrow = _moving_points(low, high, c, d, after.law)
    horizon = _break_value(_horizon(table, k))
    for o in map(_break_value, (offsets..., narrow...))
        isfinite(o) || continue
        push!(cuts, horizon - o - _break_value(spent))
        for r in 1:_n_child_rows(index, k)
            j = _child_row(index, k, r)
            births isa Val{false} && _outcome(index, j) == 0 && continue
            y = _break_value(_child_time(table, j))
            push!(cuts, y - o - _break_value(spent))
        end
    end
    return cuts
end

_course_term(record, ::Type{T}, law, horizon) where {T} =
    _course_logpdf(T, law, record, horizon)

# Apply `f` to the course record of individual `i`, in whichever group holds
# it, so that its type is known, and to `args`.
@inline function _with_course_record(
        f::F, table, ::Val{g}, i, args::Vararg{Any, N}
    ) where {F, g, N}
    g > _n_course_groups(table) &&
        throw(ArgumentError("no course record for individual $i"))
    for k in 1:_course_group_size(table, Val(g))
        _course_group_index(table, Val(g), k) == i &&
            return f(_course_group_record(table, Val(g), k), args...)
    end
    return _with_course_record(f, table, Val(g + 1), i, args...)
end
