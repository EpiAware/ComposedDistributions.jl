# --- branching with groups ----------------------------------------------------
#
# Each individual is in a group, and a matrix says how many it gives rise to in
# each group. An individual of a known group follows an ordinary `Branching`, so
# a law with groups is one of those for each group, and the matrix.

@doc """

    GroupedBranching{L, K, P}

A [`Branching`](@ref) whose individuals are in groups, built with
[`branching`](@ref) and its `groups` keyword.

# Fields
- `laws`: the law of an individual of each group.
- `groups`: the expected number of potential children in each group (rows) of
  one individual of each group (columns).
- `start`: the chance that an ancestor is in each group.

# See also
- [`branching`](@ref): the constructor.
"""
struct GroupedBranching{L <: Branching, K, P} <:
    Distribution{BranchingTree, Continuous}
    "The law of an individual of each group."
    laws::Vector{L}
    "The expected potential children by group (rows) and parent's (columns)."
    groups::Matrix{K}
    "The chance that an ancestor is in each group."
    start::Vector{P}
end

const _TreeLaw = Union{Branching, GroupedBranching}

# The context that settles what a tree reads of the group, and leaves the times
# of the parent's events for later.
struct _InGroup{C <: Context} <: AbstractContext
    known::C
end
_InGroup(g::Int) = _InGroup(Context(; group = g))
Base.getproperty(c::_InGroup, name::Symbol) =
    getproperty(getfield(c, :known), name)
_has_covariate(c::_InGroup, name::Symbol) =
    _has_covariate(getfield(c, :known), name)
_covariate(c::_InGroup, name::Symbol) = _covariate(getfield(c, :known), name)
instantiate(d::Varying, ::_InGroup) = d
instantiate(d::Varying{<:_GroupMap}, c::_InGroup) =
    invoke(instantiate, Tuple{Varying, AbstractContext}, d, c)

function branching(
        offspring::Function, course, child; groups, start = 1, seeds = nothing
    )
    K, ancestors = _check_groups(groups), _check_seeds(seeds)
    laws = map(axes(K, 2)) do g
        ctx = _InGroup(g)
        return Branching(
            offspring(sum(@view K[:, g])), instantiate(course, ctx),
            instantiate(child, ctx), ancestors
        )
    end
    return GroupedBranching(
        _of_one_type(laws), K, _check_start(start, size(K, 1))
    )
end
# A number fitted in one group only makes its law hold another type of number.
function _of_one_type(laws)
    isconcretetype(eltype(laws)) && return laws
    T = mapreduce(law -> _score_type(typeof(law)), promote_type, laws)
    alike = map(law -> _with_numbers(T, law), laws)
    isconcretetype(eltype(alike)) || throw(
        ArgumentError(
            "the groups of `branching` need laws of one type. Give the same " *
                "family of distribution for every group, or a mixture of the " *
                "families whose weights depend on the group"
        )
    )
    return alike
end
# A sum and not a conversion, which a ReverseDiff tape would not replay.
function _with_numbers(::Type{T}, law::Branching) where {T}
    as(d) = d === nothing ? d :
        map_params(x -> x isa Integer ? x : zero(T) + x, d)
    return Branching(
        as(law.offspring), as(law.course), as(law.child), law.seeds
    )
end
function branching(
        offspring::Function, child; groups, start = 1, seeds = nothing
    )
    return branching(offspring, nothing, child; groups, start, seeds)
end
# A type, such as `Poisson`, is called by a function, so that what it gives is
# inferred.
branching(::Type{T}, trees...; keywords...) where {T <: _Offspring} =
    branching(R -> T(R), trees...; keywords...)

function _check_groups(K::AbstractMatrix{<:Real})
    n, m = size(K)
    n == m && n > 0 && all(k -> 0 <= _break_value(k) < Inf, K) || throw(
        ArgumentError(
            "`groups` is a square matrix of expected potential children, " *
                "finite and not negative, a row for the group of the child " *
                "and a column for that of its parent; got a $n by $m matrix"
        )
    )
    return convert(Matrix, float.(K))
end
function _check_groups(K)
    throw(ArgumentError("`groups` is a square matrix; got $(typeof(K))"))
end

function _check_start(start::Integer, n)
    1 <= start <= n || throw(
        ArgumentError("`start` is $start, and there are $n groups")
    )
    return Float64[g == start for g in 1:n]
end
function _check_start(start::AbstractVector{<:Real}, n)
    plain = map(_break_value, start)
    length(plain) == n && all(>=(0), plain) && sum(plain) ≈ 1 || throw(
        ArgumentError(
            "`start` is a group, or the chance of each of the $n groups, " *
                "which add up to one; got $start"
        )
    )
    return collect(float.(start))
end

# The chance that a child is in each group (rows) by that of its parent
# (columns), with a last column for an individual with no parent.
function _group_shares(b::GroupedBranching)
    (; groups, start) = b
    n = length(start)
    shares = zeros(promote_type(eltype(groups), eltype(start)), n, n + 1)
    for g in 1:n
        total = sum(@view groups[:, g])
        for h in 1:n
            iszero(_break_value(total)) ||
                (shares[h, g] = groups[h, g] / total)
        end
        shares[g, n + 1] = start[g]
    end
    return shares
end

# --- drawing ------------------------------------------------------------------

# The law of an individual of group `g`, which is `0` without groups.
_law_of(b::Branching, g::Int) = b
_law_of(b::GroupedBranching, g::Int) = b.laws[g]

# The group of a new individual whose parent is in group `from`, or is `0` for
# an ancestor.
_draw_group(rng, ::Branching, from::Int) = 0
function _draw_group(rng, b::GroupedBranching, from::Int)
    chances = from == 0 ? b.start : @view b.groups[:, from]
    u = rand(rng) * sum(chances)
    last = 0
    for (g, p) in enumerate(chances)
        p > 0 || continue
        last = g
        u -= p
        u < 0 && break
    end
    return last
end

# The groups of an observed tree, which a forecast continues.
_seen_groups(::Branching, individuals) = zeros(Int, length(individuals))
function _seen_groups(b::GroupedBranching, individuals)
    groups = _group_column(individuals, length(b.laws))
    0 in groups && throw(
        ArgumentError(
            "a forecast needs the group of every individual of the observed " *
                "tree"
        )
    )
    return groups
end

# The group of each individual, `0` when it is `missing`.
function _group_column(individuals, n)
    return Int[_checked_group(c, n) for c in individuals]
end
function _checked_group(c, n)
    hasproperty(c, :group) || throw(
        ArgumentError(
            "individual $(c.id) has no `group`; it is a number from 1 to " *
                "$n, or `missing`"
        )
    )
    c.group isa Missing && return 0
    c.group in 1:n || throw(
        ArgumentError(
            "individual $(c.id) has group $(c.group), and there are $n groups"
        )
    )
    return Int(c.group)
end

# --- scoring ------------------------------------------------------------------

# The groups of a tree's individuals (`0` when not known), the row of each
# one's parent (`0` for an ancestor), and the rows with parents before children.
struct _TreeGroups
    groups::Vector{Int}
    parents::Vector{Int}
    order::Vector{Int}
end
# The first and the last group that an individual may be in, of `n`: its own, or
# all of them when it is not known.
_first_group(t::_TreeGroups, i::Int) = max(1, t.groups[i])
_last_group(t::_TreeGroups, i::Int, n::Int) =
    t.groups[i] == 0 ? n : t.groups[i]
_parent(t::_TreeGroups, i::Int) = t.parents[i]
_in_order(t::_TreeGroups, k::Int) = t.order[k]

function _tree_groups(b, individuals, index)
    parents, n = index.parents, length(individuals)
    children = _child_rows(parents .+ 1, n + 1)
    order = collect(children[1])
    for i in order
        append!(order, children[i + 1])
    end
    length(order) == n || _throw_tree("an individual is its own ancestor")
    groups = _group_column(individuals, length(b.laws))
    return _TreeGroups(groups, parents, order)
end
function _grouped_index(law, tree)
    index = _tree_index(law, tree)
    _has_families(index) && throw(
        ArgumentError(
            "`branching` with groups does not average over a parent's event " *
                "not seen by `obs_time`. A child or a course that only stops " *
                "at the event can read it as `varying(Dirac; ...)`, which " *
                "needs no average; otherwise score the tree without groups"
        )
    )
    return index
end

function logpdf(b::GroupedBranching, record::NamedTuple)
    T, law = _score_type(typeof(b)), first(b.laws)
    fitted = _fitted_times(record)
    index = _grouped_index(law, record)
    who = _tree_groups(b, record.individuals, index)
    births = Val(_observed(record) === :births)
    # Two calls, as for a tree without groups, and no closure: Enzyme fails on
    # one before Julia 1.13.
    score = iszero(fitted) ? _grouped_logpdf(
            T, b, _data_table(law, record, index), index, who, births
        ) : _grouped_logpdf(
            T, b, _tree_table(law, record, index), index, who, births
        )
    return _score_term(T, score)
end

function group_records(b::GroupedBranching, trees::AbstractVector)
    law = first(b.laws)
    read = map(_trees_as_data(trees)) do tree
        parts = _read_tree(law, tree)
        _grouped_index(law, tree)
        who = _tree_groups(b, tree.individuals, parts.index)
        return merge(parts, (; who))
    end
    groups = map(unique(map(typeof, read))) do R
        rows = R[r for r in read if r isa R]
        return (; rows, counts = ones(Int, length(rows)))
    end
    return RecordGroups(Tuple(groups))
end
function group_records(b::GroupedBranching, trees::AbstractVector{<:NamedTuple})
    return invoke(
        group_records, Tuple{GroupedBranching, AbstractVector}, b, trees
    )
end
function _sum_tree_group(b::GroupedBranching, group)
    T, total = _score_type(typeof(b)), 0.0
    for r in group.rows
        total += _grouped_logpdf(T, b, r.table, r.index, r.who, r.births)
    end
    return total
end

# The score of a tree, from the last individuals to the ancestors. For each
# group that an individual may be in, `scores` holds the log density of what was
# seen of it and of all its descendants.
function _grouped_logpdf(
        ::Type{T}, b, table, index, who, births::Val
    ) where {T}
    n, shares = length(b.laws), _group_shares(b)
    scores = zeros(T, n, _tree_size(table))
    _add_courses!(scores, T, b.laws, table, who, Val(1))
    total = _score_term(T, _seeds_logpdf(first(b.laws).seeds, table, index))
    # What is done for each individual is in calls that are not inlined, as
    # Enzyme then keeps less for its reverse pass.
    chances = zeros(T, n)
    for k in _tree_size(table):-1:1
        i = _in_order(who, k)
        lo, hi = _first_group(who, i), _last_group(who, i, n)
        if _is_followed(index, i)
            for g in lo:hi
                scores[g, i] += _own_children(
                    T, b.laws[g], table, index, i, births
                )
            end
        end
        top = _chances!(chances, scores, i, lo, hi)
        p = _parent(who, i)
        if p == 0
            total += top + _log_chance(T, chances, shares, n + 1, lo, hi)
            continue
        end
        for g in _first_group(who, p):_last_group(who, p, n)
            scores[g, p] += top + _log_chance(T, chances, shares, g, lo, hi)
        end
    end
    return total
end

# The likelihoods of individual `i` and its descendants in each of the groups
# `lo` to `hi`, over the largest, whose log is returned. It is not taken as a
# plain number, which a ReverseDiff tape would keep when it is replayed.
@noinline function _chances!(chances, scores, i, lo, hi)
    top = scores[lo, i]
    for g in (lo + 1):hi
        top = max(top, scores[g, i])
    end
    for g in lo:hi
        chances[g] = _chosen_again(_chance_over, scores[g, i], top)
    end
    return top
end
# One that is impossible is left out, as its derivative can be `NaN`.
_chance_over(score, top) = _break_value(score) > -Inf ? exp(score - top) :
    zero(score - top)
# The log of the average of `chances` for a child of a parent in group `from`.
@noinline function _log_chance(
        ::Type{T}, chances, shares, from, lo, hi
    ) where {T}
    total = zero(T)
    for g in lo:hi
        total += _score_term(T, shares[g, from] * chances[g])
    end
    return _chosen_again(_log_of_chance, total)
end
_log_of_chance(p) = iszero(_break_value(p)) ? oftype(log(p), -Inf) : log(p)

@noinline function _own_children(
        ::Type{T}, law, table, index, i::Int, births::Val
    ) where {T}
    child = _instantiate_at(law.child, _child_covariates(table, i))
    total = _children_logpdf(
        T, zero(T), law.offspring, child, table, index, i, _horizon(table, i),
        births
    )
    births isa Val{true} && return total
    return total +
        _score_term(T, logpdf(law.offspring, _n_child_rows(index, i)))
end

# As `_courses_logpdf`, one type of record at a time, but kept apart.
function _add_courses!(
        scores, ::Type{T}, laws, table, who, ::Val{k}
    ) where {T, k}
    k > _n_course_groups(table) && return nothing
    for r in 1:_course_group_size(table, Val(k))
        i = _course_group_index(table, Val(k), r)
        record = _course_group_record(table, Val(k), r)
        for g in _first_group(who, i):_last_group(who, i, length(laws))
            course = _instantiate_at(
                laws[g].course, _course_covariates(table, i)
            )
            scores[g, i] += _course_logpdf(
                T, course, record, _horizon(table, i)
            )
        end
    end
    return _add_courses!(scores, T, laws, table, who, Val(k + 1))
end
