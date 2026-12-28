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
    isconcretetype(eltype(laws)) || throw(
        ArgumentError(
            "the groups of `branching` need laws of one type; the offspring " *
                "law, the course and the child have to give the same family " *
                "of distribution for every group"
        )
    )
    return GroupedBranching(laws, K, _check_start(start, size(K, 1)))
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
    n == m && n > 0 && all(k -> 0 <= k < Inf, K) || throw(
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
    length(start) == n && all(>=(0), start) && sum(start) ≈ 1 || throw(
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
            iszero(groups[h, g]) || (shares[h, g] = groups[h, g] / total)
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
_is_in(t::_TreeGroups, i::Int, g::Int) = t.groups[i] == 0 || t.groups[i] == g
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
                "needs no average"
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
    # Two calls, as for a tree without groups.
    score(table) = _grouped_logpdf(T, b, table, index, who, births)
    total = iszero(fitted) ? score(_data_table(law, record, index)) :
        score(_tree_table(law, record, index))
    return _score_term(T, total)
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
    for g in 1:n
        _add_courses!(scores, T, g, b.laws[g].course, table, who, Val(1))
    end
    total = _score_term(T, _seeds_logpdf(first(b.laws).seeds, table, index))
    for k in _tree_size(table):-1:1
        i = _in_order(who, k)
        for g in 1:n
            _is_followed(index, i) && _is_in(who, i, g) || continue
            scores[g, i] += _own_children(
                T, b.laws[g], table, index, i, births
            )
        end
        p = _parent(who, i)
        if p == 0
            total += _over_groups(T, scores, shares, who, i, n + 1)
            continue
        end
        for g in 1:n
            _is_in(who, p, g) || continue
            scores[g, p] += _over_groups(T, scores, shares, who, i, g)
        end
    end
    return total
end

# The score of individual `i` and its descendants, over the groups it may be in,
# when its parent is in group `from`.
function _over_groups(::Type{T}, scores, shares, who, i, from) where {T}
    total = T(-Inf)
    for g in axes(scores, 1)
        share = shares[g, from]
        _is_in(who, i, g) && !iszero(share) || continue
        term = _score_term(T, log(share) + scores[g, i])
        # Not `logaddexp`, whose derivative at `-Inf` can be `NaN`.
        total = _break_value(total) == -Inf ? term :
            _break_value(term) == -Inf ? total : logaddexp(total, term)
    end
    return total
end

function _own_children(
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
        scores, ::Type{T}, g::Int, law, table, who, ::Val{k}
    ) where {T, k}
    k > _n_course_groups(table) && return nothing
    for r in 1:_course_group_size(table, Val(k))
        i = _course_group_index(table, Val(k), r)
        _is_in(who, i, g) || continue
        course = _instantiate_at(law, _course_covariates(table, i))
        record = _course_group_record(table, Val(k), r)
        scores[g, i] += _course_logpdf(T, course, record, _horizon(table, i))
    end
    return _add_courses!(scores, T, g, law, table, who, Val(k + 1))
end
