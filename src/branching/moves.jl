# --- branching with groups that individuals move between ----------------------
#
# An individual moves between groups at constant rates, and the group of a child
# comes from the column of the group its parent is in at that birth. The number
# of children comes from the mean of the column totals over the parent's path,
# weighted by the density of the delay to a birth.

@doc """

    MovingBranching{B, F, Q}

A [`GroupedBranching`](@ref) whose individuals move between the groups, built
with [`branching`](@ref) and its `groups` and `moves` keywords.

# Fields
- `groups`: the law of the individuals, by the group they are born in.
- `offspring`: the function that gives the offspring law from its mean, or the
  law itself.
- `moves`: the rates of moving to each group (rows) from each (columns).

# See also
- [`branching`](@ref): the constructor.
"""
struct MovingBranching{B <: GroupedBranching, F, Q} <:
    Distribution{BranchingTree, Continuous}
    "The law of the individuals, by the group they are born in."
    groups::B
    "The function that gives the offspring law from its mean."
    offspring::F
    "The rates of moving to each group (rows) from each (columns)."
    moves::Matrix{Q}
end

const _TreeLaw = Union{Branching, GroupedBranching, MovingBranching}

_with_moves(b, offspring, ::Nothing) = b
_with_moves(
    b, offspring::Union{AbstractVector, Tuple}, ::AbstractMatrix{<:Real}
) = throw(
    ArgumentError(
        "with `moves`, `offspring` is one law, or one function of the mean " *
            "such as `Poisson`, for every group. The columns of `groups` " *
            "hold the mean of each"
    )
)
# A law keeps its mean wherever its individual goes, so each column adds up to
# it.
function _with_moves(b, offspring::_Offspring, Q::AbstractMatrix{<:Real})
    scale = [
        _share_of(mean(offspring), sum(column)) for column in eachcol(b.groups)
    ]
    # Not a broadcast, which gives an array of ReverseDiff's own.
    n = length(scale)
    K = [b.groups[i, j] * scale[j] for i in 1:n, j in 1:n]
    grouped = GroupedBranching(
        b.laws, K, b.start, b.sizes, b.alike, b.names
    )
    return _with_moves(grouped, _Always(offspring), Q)
end
struct _Always{L}
    law::L
end
(f::_Always)(R) = f.law
# The rates of moving between `n` groups, shared by `branching` and
# `closed_group`.
function _check_moves(Q::AbstractMatrix{<:Real}, n)
    plain = map(_break_value, Q)
    off(i, j) = i == j || 0 <= plain[i, j] < Inf
    total(j) = abs(sum(@view plain[:, j]))
    size(Q) == (n, n) && all(I -> off(Tuple(I)...), CartesianIndices(plain)) &&
        all(j -> total(j) <= 1.0e-8 * (1 + abs(plain[j, j])), 1:n) || throw(
        ArgumentError(
            "`moves` is a $n by $n matrix of rates: `moves[i, j]` is the " *
                "rate of moving to group i from group j, and each " *
                "column adds up to zero"
        )
    )
    return convert(Matrix, float.(Q))
end
_check_moves(Q, n) =
    throw(ArgumentError("`moves` is a matrix of rates; got $(typeof(Q))"))

function _with_moves(b, offspring, Q::AbstractMatrix{<:Real})
    n = length(b.laws)
    _check_moves(Q, n)
    for j in 1:n
        R = _break_value(sum(@view b.groups[:, j]))
        isapprox(_break_value(mean(b.laws[j].offspring)), R; rtol = 1.0e-8) ||
            throw(
            ArgumentError(
                "with `moves` the offspring law has to have the mean it is " *
                    "given; for a mean of $R it has a mean of " *
                    "$(_break_value(mean(b.laws[j].offspring)))"
            )
        )
    end
    _is_sized(b) && throw(
        ArgumentError("`branching` takes `sizes` or `moves`, and not both")
    )
    first(b.laws).child isa During && throw(
        ArgumentError(
            "`branching` with `moves` does not take a `during` child"
        )
    )
    _check_steps(b.laws)
    return MovingBranching(b, offspring, convert(Matrix, float.(Q)))
end
function _with_moves(b, offspring, Q)
    throw(ArgumentError("`moves` is a matrix of rates; got $(typeof(Q))"))
end

# --- the group a step of a course starts in -----------------------------------

# Each step of a course has the law of the group its individual is in when the
# step starts. All but the later steps of a chain start at the birth.
_is_plain_chain(d::Sequential) =
    length(_value_names(d)) == length(d.components)
_is_plain_chain(d) = false
_has_chain(d::Sequential) = true
_has_chain(d::Parallel) = any(_has_chain, d.components)
_has_chain(d) = false
# Whether some step has another law in another group and starts after the birth.
_steps_differ(laws) = _has_chain(first(laws).course) &&
    !all(law -> law.course === first(laws).course, laws)
function _check_steps(laws)
    _is_plain_chain(first(laws).course) || !_steps_differ(laws) || throw(
        ArgumentError(
            "with `moves`, a `course` for each group is a delay, a race, a " *
                "split or a chain of these, as each step of it is read from " *
                "the group its individual is in when the step starts. Give " *
                "one `course` for every group to nest a chain in it"
        )
    )
    return nothing
end

function _course_of(laws, g, paths, i, record, covs)
    own = _instantiate_at(laws[g].course, covs)
    return _course_on(own, laws, paths, i, record, covs)
end
_course_on(own, laws, paths, i, record, covs) = own
function _course_on(own::Sequential, laws, paths, i, record, covs)
    _is_plain_chain(own) || return own
    steps = _steps_on(
        laws, paths, i, _step_starts(own, record), covs, Val(1)
    )
    return node_rebuild(own, steps)
end
_steps_on(laws, paths, i, ::Tuple{}, covs, ::Val) = ()
function _steps_on(laws, paths, i, starts::Tuple, covs, ::Val{k}) where {k}
    g = _group_at(paths, i, first(starts))
    step = _instantiate_at(laws[g].course, covs).components[k]
    return (
        step,
        _steps_on(laws, paths, i, Base.tail(starts), covs, Val(k + 1))...,
    )
end
# When each step starts, from the birth. After one not seen it does not matter.
# (`logpdf.jl` has the method for the steps of a chain read once.)
function _step_starts(course, record)
    times = _course_times(course, record)
    return (0.0, map(_data_float, Base.front(values(times)))...)
end

# A course is drawn as in the group of the birth, and what is left of it again
# whenever a step starts in another group.
function _draw_course_of(
        rng, b::MovingBranching, law, paths, id, times, shift
    )
    draw = _draw_course(rng, _course_at(law, times, shift))
    _is_plain_chain(law.course) || return draw
    path, own = paths[id], first(paths[id].groups)
    for k in 2:length(law.course.components)
        start = _course_times(law.course, draw)[k - 1]
        isfinite(start) || break
        g = _group_then(_follow!(rng, b, path, start), start)
        g == own && continue
        own = g
        left = rand(rng, _course_at(b.groups.laws[g], times, shift))
        draw = merge(draw, NamedTuple{keys(draw)[k:end]}(left))
    end
    return draw
end

_law_of(b::MovingBranching, g::Int) = b.groups.laws[g]
_groups_of(b::MovingBranching) = b.groups
_groups_named(b::MovingBranching) = b.groups.names

# The delay to a birth that the time of a potential child comes from, before
# anything else can happen to it.
_birth_delay(child) = child
function _birth_delay(c::AbstractOneOf)
    return c.delays[findfirst(==(:birth), component_names(c))]
end

# --- a drawn path -------------------------------------------------------------

# The groups an individual is in, from its birth, and until when they are drawn.
mutable struct _Path
    const times::Vector{Float64}
    const groups::Vector{Int}
    until::Float64
    next::Float64
end

function _new_path(rng, b::MovingBranching, g::Int)
    path = _Path([0.0], [g], 0.0, 0.0)
    path.next = _draw_stay(rng, b, g)
    return path
end
function _draw_stay(rng, b, g)
    rate = -b.moves[g, g]
    return rate > 0 ? randexp(rng) / rate : Inf
end
# Draw the moves up to `t`.
function _follow!(rng, b, path::_Path, t)
    while path.next <= t
        from = path.groups[end]
        rates = [
            i == from ? 0.0 : b.moves[i, from] for i in axes(b.moves, 1)
        ]
        to = _draw_index(rng, rates)
        push!(path.times, path.next)
        push!(path.groups, to)
        path.next += _draw_stay(rng, b, to)
    end
    path.until = max(path.until, t)
    return path
end
# Draw the moves until no birth is left, but for one in 10^12.
function _follow_births!(rng, b, path, delay)
    left = _break_value(ccdf(delay, Inf))
    t = 1.0
    while path.next < Inf && ccdf(delay, t) - left > 1.0e-12
        t *= 2
    end
    return _follow!(rng, b, path, path.next < Inf ? t : path.until)
end
_group_then(path::_Path, t) = path.groups[searchsortedlast(path.times, t)]

function _draw_children!(
        rng, b::MovingBranching, law, path, id, birth, generation, courses,
        n_children, children, pending, max_generations
    )
    generation[id] >= max_generations && return nothing
    child = _child_at(law, _course_times(law.course, courses[id]), 0.0)
    delay = _birth_delay(child)
    _follow_births!(rng, b, path, delay)
    totals = vec(sum(b.groups.groups; dims = 1))
    stays = _tree_paths([path], [Inf])
    n = rand(rng, b.offspring(_mean_total(delay, totals, stays, 1)))
    n_children[id] = n
    for _ in 1:n
        outcome, time = _draw_moved(rng, child, delay, totals, path)
        _push_child!(
            children, pending, id, birth[id], outcome, time
        )
    end
    return nothing
end
# A potential child whose time to a birth is more likely where its parent gives
# rise to more.
_draw_moved(rng, child, delay, totals, path) =
    (:birth, _draw_weighted(rng, delay, totals, path))
function _draw_moved(rng, c::Compete, delay, totals, path)
    names = component_names(c)
    times = map(names, c.delays) do name, d
        name === :birth && return _draw_weighted(rng, d, totals, path)
        t = _is_no_event(d) ? Inf : rand(rng, d)
        return t isa Missing ? Inf : float(t)
    end
    time, k = findmin(times)
    return names[k], time
end
function _draw_moved(rng, c::Resolve, delay, totals, path)
    outcome, time = _draw_child(rng, c)
    outcome === :birth && isfinite(time) || return outcome, time
    return outcome, _draw_weighted(rng, delay, totals, path, true)
end
# By rejection, once it is known to happen at all.
function _draw_weighted(rng, delay, totals, path, happens = false)
    top = maximum(totals)
    while true
        t = rand(rng, delay)
        if t isa Missing || t == Inf
            happens || return Inf
            continue
        end
        happens = true
        rand(rng) * top <= totals[_group_then(path, t)] && return float(t)
    end
    return
end

_group_now(::MovingBranching, group, paths, i, age) =
    _group_then(paths[i], age)
_start_path!(rng, b::MovingBranching, paths, group) =
    push!(paths, _new_path(rng, b, group))
_draw_group(rng, b::MovingBranching, from::Int) =
    _draw_group(rng, b.groups, from)
function _seen_groups(::MovingBranching, individuals)
    throw(
        ArgumentError(
            "a forecast of an observed tree is not available with `moves`"
        )
    )
end

# The rows of a tree with the moves of each individual up to `obs_time`. With no
# end of follow-up they are given for as long as births can happen.
const _Move = @NamedTuple{time::Float64, group::Int}
_moved_row(::Type{NamedTuple{K, V}}) where {K, V} = NamedTuple{
    (K..., :moves), Tuple{fieldtypes(V)..., Union{Missing, Vector{_Move}}},
}
function _with_paths(rng, b::MovingBranching, tree, paths)
    born = [c.birth_time for c in tree.individuals]
    until = tree.obs_time
    until < Inf || (until = maximum(map((t, p) -> t + p.until, born, paths)))
    rows = map(collect(tree.individuals), born, paths) do c, t, path
        _follow!(rng, b, path, until - t)
        moves = _Move[
            (time, group) for (time, group) in
                zip(path.times[2:end], path.groups[2:end]) if time <= until - t
        ]
        return merge(c, (; moves))
    end
    tree = merge(tree, (individuals = _individual_rows(rows, true, true),))
    return tree.obs_time < Inf ? tree : merge(tree, (moves_until = until,))
end

# --- the moves of an observed tree --------------------------------------------

# Where each individual was, stay by stay: the first stay of each, the time from
# its birth at which each stay starts and its group, and until when the moves
# were seen.
struct _TreePaths
    first::Vector{Int}
    times::Vector{Float64}
    groups::Vector{Int}
    until::Vector{Float64}
end
function _tree_paths(paths::Vector{_Path}, until)
    first = cumsum([1; [length(p.times) for p in paths]])
    return _TreePaths(
        first, reduce(vcat, [p.times for p in paths]),
        reduce(vcat, [p.groups for p in paths]), until
    )
end
_stays(p::_TreePaths, i::Int) = p.first[i]
_last_stay(p::_TreePaths, i::Int) = p.first[i + 1] - 1
_stay_group(p::_TreePaths, k::Int) = p.groups[k]
_stay_start(p::_TreePaths, k::Int) = p.times[k]
# When stay `k` of individual `i` ends, or `Inf` for the last.
_stay_end(p::_TreePaths, i::Int, k::Int) =
    k == _last_stay(p, i) ? Inf : p.times[k + 1]
_seen_until(p::_TreePaths, i::Int) = p.until[i]
function _group_at(p::_TreePaths, i::Int, t::Float64)
    k = _last_stay(p, i)
    while k > p.first[i] && p.times[k] > t
        k -= 1
    end
    return p.groups[k]
end

function _read_paths(b::MovingBranching, record, who)
    (; individuals, obs_time) = record
    n = length(b.groups.laws)
    seen = _data_float(get(record, :moves_until, obs_time))
    seen < Inf || throw(
        ArgumentError(
            "a tree with moves and no end of follow-up needs `moves_until`, " *
                "the time until which its moves were seen"
        )
    )
    paths = map(enumerate(individuals)) do (i, c)
        g = who.groups[i]
        g == 0 && throw(
            ArgumentError(
                "individual $(c.id) has no known `group`; `branching` with " *
                    "`moves` does not average over groups that were not seen"
            )
        )
        moves = hasproperty(c, :moves) ? c.moves : missing
        moves isa Missing && throw(
            ArgumentError(
                "individual $(c.id) has no known `moves`; `branching` does " *
                    "not average over moves that were not seen. Give the " *
                    "(time, group) of each, and none for one who did not move"
            )
        )
        times, groups = [0.0], [g]
        for (t, group) in moves
            to = _group_number(group, n, b.groups.names)
            last(times) <= t && to > 0 && to != last(groups) || _throw_tree(
                "individual $(c.id) has a move to group $group at $t after " *
                    "being in group $(last(groups)) from $(last(times))"
            )
            push!(times, _data_float(t))
            push!(groups, to)
        end
        until = seen - _data_float(c.birth_time)
        _no_later(last(times), until) || _throw_tree(
            "individual $(c.id) moves at $(last(times)) from its birth, " *
                "after its moves were last seen at $until"
        )
        return _Path(times, groups, until, Inf)
    end
    return _tree_paths(collect(_Path, paths), Float64[p.until for p in paths])
end

# --- scoring ------------------------------------------------------------------

function logpdf(b::MovingBranching, record::NamedTuple)
    T, law = _score_type(typeof(b)), first(b.groups.laws)
    fitted = _fitted_times(record)
    index = _grouped_index(law, record)
    who = _tree_groups(b.groups, record.individuals, index)
    paths = _read_paths(b, record, who)
    births = Val(_observed(record) === :births)
    whole = haskey(record, :moves_until)
    score = iszero(fitted) ? _moving_logpdf(
            T, b, _data_table(law, record, index), index, who, paths, births,
            whole
        ) : _moving_logpdf(
            T, b, _tree_table(law, record, index), index, who, paths, births,
            whole
        )
    return _score_term(T, score)
end

function group_records(b::MovingBranching, trees::AbstractVector)
    law = first(b.groups.laws)
    read = map(_trees_as_data(trees)) do tree
        parts = _read_tree(law, tree)
        _grouped_index(law, tree)
        who = _tree_groups(b.groups, tree.individuals, parts.index)
        paths = _read_paths(b, tree, who)
        return merge(
            parts, (; who, paths, whole = haskey(tree, :moves_until))
        )
    end
    groups = map(unique(map(typeof, read))) do R
        rows = R[r for r in read if r isa R]
        return (; rows, counts = ones(Int, length(rows)))
    end
    return RecordGroups(Tuple(groups))
end
function group_records(b::MovingBranching, trees::AbstractVector{<:NamedTuple})
    return invoke(
        group_records, Tuple{MovingBranching, AbstractVector}, b, trees
    )
end
function _sum_tree_group(b::MovingBranching, group)
    T, total = _score_type(typeof(b)), 0.0
    for r in group.rows
        total += _moving_logpdf(
            T, b, r.table, r.index, r.who, r.paths, r.births, r.whole
        )
    end
    return total
end

function _moving_logpdf(
        ::Type{T}, b, table, index, who, paths, births::Val, whole::Bool
    ) where {T}
    (; laws, groups, start) = b.groups
    n = length(laws)
    totals = T[_score_term(T, sum(@view groups[:, g])) for g in 1:n]
    # Unless every move that matters was seen, the totals have to be alike.
    level = !whole && !(
        births isa Val{true} &&
            first(laws).offspring isa Distributions.Poisson
    )
    courses = zeros(T, n, _tree_size(table))
    _add_courses!(courses, T, laws, table, who, paths, Val(1))
    total = _score_term(T, _seeds_logpdf(first(laws).seeds, table, index))
    if level
        for g in 2:n
            total += _chosen_again(_none_if_level, totals[1], totals[g])
        end
    end
    for i in 1:_tree_size(table)
        g, p = _first_group(who, i), _parent(who, i)
        total += courses[g, i] + _path_logpdf(T, b.moves, paths, i)
        if p == 0
            total += _score_term(T, log(start[g]))
        else
            age = _birth_time(table, i) - _birth_time(table, p)
            from = _group_at(paths, p, age)
            total += _score_term(
                T, _chosen_again(_log_share_of, groups[g, from], totals[from])
            )
        end
        _is_followed(index, i) || continue
        total += _moved_children(
            T, b, laws[g], totals, level, whole, table, index, paths, i, births
        )
    end
    return total
end
# A ReverseDiff tape checks this again on every replay.
function _none_if_level(R, other)
    isapprox(_break_value(R), _break_value(other); rtol = 1.0e-10) ||
        _throw_moves_unseen()
    return zero(R * other)
end
# The share `part` is of `total`, and its log. A group that infects nobody has a
# total of zero, and gives no share. The division is never of zero by zero, as
# the compiler can work it out before the test, and Enzyme then gives `NaN`.
_share_of(part, total) =
    part / (iszero(_break_value(total)) ? one(total) : total)
_log_share_of(part, total) = iszero(_break_value(part)) ?
    oftype(log(one(part) / one(total)), -Inf) : log(part / total)
@noinline function _throw_moves_unseen()
    throw(
        ArgumentError(
            "the number of children of an individual who moves depends on " *
                "its moves after `obs_time`, as the columns of `groups` have " *
                "different totals. Use columns with one total, or a record " *
                "of births alone (`observed = :births`) with a `Poisson` " *
                "offspring law, or give `moves_until` with the moves up to it"
        )
    )
end

# The density of the moves of individual `i`, and of no more until they were
# last seen.
@noinline function _path_logpdf(::Type{T}, rates, paths, i::Int) where {T}
    total = zero(T)
    for k in _stays(paths, i):_last_stay(paths, i)
        g, stop = _stay_group(paths, k), _stay_end(paths, i, k)
        stay = min(stop, _seen_until(paths, i)) - _stay_start(paths, k)
        total += _score_term(T, rates[g, g] * stay)
        stop < Inf && (
            total += _score_term(T, log(rates[_stay_group(paths, k + 1), g]))
        )
    end
    return total
end

# The column totals over the path of individual `i`, weighted by the chance that
# `law` puts on each stay up to `h`. The last stay goes on after the moves were
# last seen.
@noinline function _weighted(law, totals, paths, i::Int, h)
    first, last = _stays(paths, i), _last_stay(paths, i)
    before = _born_by(law, h) * false
    total = totals[1] * before
    for k in first:last
        by = _born_by(law, min(_stay_end(paths, i, k), h))
        total += totals[_stay_group(paths, k)] * (by - before)
        before = by
        _stay_end(paths, i, k) < h || break
    end
    return total
end
_mean_total(delay, totals, paths, i::Int) =
    _weighted(delay, totals, paths, i, Inf) / _born_by(delay, Inf)

@noinline function _moved_children(
        ::Type{T}, b, law, totals, level, whole, table, index, paths, i::Int,
        births::Val
    ) where {T}
    child = _instantiate_at(law.child, _child_covariates(table, i))
    delay, n = _birth_delay(child), _n_child_rows(index, i)
    h = _horizon(table, i)
    # Without the whole path the law is `Poisson` and only births are seen. Any
    # number then does here, as it cancels.
    mean_total = level ? totals[1] : whole ?
        _score_term(T, _mean_total(delay, totals, paths, i)) : one(T)
    offspring = b.offspring(mean_total)
    if births isa Val{true}
        born = _birth_law(child)
        p = _chosen_again(
            _share_of, _weighted(born, totals, paths, i, h), mean_total
        )
        total = _score_term(T, _thinned_count_logweight(offspring, n, p))
        for k in 1:n
            t = _child_time(table, _child_row(index, i, k))
            R = totals[_group_at(paths, i, t)]
            total += _score_term(
                T, logpdf_ad_safe(born, t) +
                    _chosen_again(_log_share_of, R, mean_total)
            )
        end
        return total
    end
    total = _score_term(T, _count_logpdf(offspring, n))
    for k in 1:n
        j = _child_row(index, i, k)
        outcome, t = _outcome(index, j), _child_time(table, j)
        term = _score_term(T, _child_logpdf(child, outcome, t, h))
        level || (
            term = _score_term(
                T, _moved_logpdf(
                    term, child, outcome, t, h, totals, mean_total, paths, i
                )
            )
        )
        total += term
    end
    return total
end

# The score `term` of a potential child, whose birth has the density of its
# delay, when that density is weighted by where the parent was.
function _moved_logpdf(
        term, child, outcome, t, h, totals, mean_total, paths, i
    )
    outcome == _birth_outcome(child) &&
        return term + _chosen_again(
        _log_share_of, totals[_group_at(paths, i, t)], mean_total
    )
    return _not_born_logpdf(
        term, child, outcome, outcome == 0 ? h : t, totals, mean_total, paths, i
    )
end
_birth_outcome(child) = 1
_birth_outcome(c::AbstractOneOf) = findfirst(==(:birth), component_names(c))
# A race: the chance of no birth by `t` is a factor.
function _not_born_logpdf(
        term, c::Compete, outcome, t, totals, mean_total, paths, i
    )
    delay = _birth_delay(c)
    weighted = _chosen_again(
        _share_of, _weighted(delay, totals, paths, i, t), mean_total
    )
    return term + log1p(-weighted) - logccdf_ad_safe(delay, t)
end
# Otherwise it is a term of the chance that nothing was seen.
function _not_born_logpdf(
        term, child, outcome, t, totals, mean_total, paths, i
    )
    outcome == 0 || return term
    born = _birth_law(child)
    weighted = _chosen_again(
        _share_of, _weighted(born, totals, paths, i, t), mean_total
    )
    return log(exp(term) + _born_by(born, t) - weighted)
end

# --- expected births ----------------------------------------------------------

# The expected births on each lag (first) and in each group from a parent born
# in each group (last), of a parent born at a uniform time on a lag of `width`.
# With `B` the chance of a birth by each time, `Q` the moves and `K` the groups,
# that is the integral of `K exp(Qt) dB(t)` over the lag, by parts so that a
# density that is infinite at its start does no harm.
function _moving_kernels(b::MovingBranching, lags::Int, width)
    (; laws, groups) = b.groups
    n, rates = length(laws), b.moves .* width
    T = promote_type(_score_type(typeof(b)), typeof(width))
    kernels = zeros(T, lags, n, n)
    step = _matrix_exp(rates)
    crowded, even = map(_LAG_RULES) do rule
        return map((x, w) -> (x, w, _matrix_exp(rates .* x)), rule...)
    end
    for j in 1:n
        born = _birth_law(laws[j].child)
        at = T[i == j for i in 1:n]
        for lag in 1:lags
            start = (lag - 1) * width
            before = _born_by(born, start)
            whole = _born_by(born, start + width) - before
            next = step * at
            _add_births!(kernels, lag + 1, j, groups * next, whole)
            for (x, w, part) in (lag == 1 ? crowded : even)
                by = w * (_born_by(born, start + x * width) - before)
                then = part * at
                value, slope = groups * then, groups * (rates * then)
                # The chance that the parent was born early enough in its lag
                # falls from this lag and rises for the next.
                _add_births!(kernels, lag, j, value .- (1 - x) .* slope, by)
                _add_births!(kernels, lag + 1, j, value .+ x .* slope, -by)
            end
            at = next
        end
    end
    return kernels
end
function _add_births!(kernels, lag, j, births, chance)
    lag > size(kernels, 1) && return nothing
    for i in axes(kernels, 2)
        kernels[lag, i, j] += births[i] * chance
    end
    return nothing
end
# Gauss points and weights on `(0, 1)`, crowded at zero for the first lag, where
# a birth's density can be infinite, and as they are for the others.
const _LAG_RULES = let (x, w) = gausslegendre(12)
    x, w = (x .+ 1) ./ 2, w ./ 2
    (Tuple(x .^ 6), Tuple(6 .* x .^ 5 .* w)), (Tuple(x), Tuple(w))
end

# The exponential of a small matrix of any numbers: a Taylor series for a part
# of it, squared back.
function _matrix_exp(A)
    size_of = maximum(sum(abs ∘ _break_value, A; dims = 1))
    halvings = max(0, ceil(Int, log2(max(size_of, 1.0)))) + 3
    part = A ./ 2^halvings
    total = one(part) .+ part
    term = part
    for k in 2:12
        term = term * part ./ k
        total = total .+ term
    end
    for _ in 1:halvings
        total = total * total
    end
    return total
end
