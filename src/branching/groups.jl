# --- branching with groups ----------------------------------------------------
#
# Each individual is in a group, and a matrix says how many it gives rise to in
# each group. An individual of a known group follows an ordinary `Branching`, so
# a law with groups is one of those for each group, and the matrix.

@doc """

    GroupedBranching{L, K, P, S}

A [`Branching`](@ref) whose individuals are in groups, built with
[`branching`](@ref) and its `groups` keyword.

# Fields
- `laws`: the law of an individual of each group.
- `groups`: how the potential children of one individual of each group (columns)
  are spread over the groups (rows), as expected numbers or as shares.
- `start`: the chance that an ancestor is in each group.
- `sizes`: how many can be born into each group, or `nothing` for no limit.
- `alike`: whether the course, and the child, is one law for every group.
- `names`: the names of the groups in order, or empty for groups by number.

# See also
- [`branching`](@ref): the constructor.
"""
struct GroupedBranching{L <: Branching, K, P, S} <:
    Distribution{BranchingTree, Continuous}
    "The law of an individual of each group."
    laws::Vector{L}
    "The potential children by group (rows) and their parent's (columns)."
    groups::Matrix{K}
    "The chance that an ancestor is in each group."
    start::Vector{P}
    "How many can be born into each group, or `nothing`."
    sizes::S
    "Whether the course, and the child, is one law for every group."
    alike::@NamedTuple{course::Bool, child::Bool}
    "The names of the groups in order, or empty for groups by number."
    names::Vector{Symbol}
end

# The offspring, course and child of `branching` are each for every group, or a
# vector with one for each.
function _grouped_branching(
        offspring, course, child, seeds; groups, start, moves, sizes,
        names = Symbol[]
    )
    K, ancestors = _check_groups(groups), _check_seeds(seeds)
    n = size(K, 1)
    given = _for_each_group(offspring, n, "offspring")
    counts = map(_group_numbers(given), given) do g, law
        return _offspring_of_group(law, @view(K[:, g]), g)
    end
    laws = map(
        _of_one_family(counts), collect(_for_each_group(course, n, "course")),
        collect(_for_each_group(child, n, "child"))
    ) do count, own, birth
        return Branching(count, _as_leaf(own), _as_leaf(birth), ancestors)
    end
    grouped = GroupedBranching(
        _of_one_type(laws), K, _check_start(start, n), _check_sizes(sizes, n),
        (course = !_is_for_each(course), child = !_is_for_each(child)), names
    )
    return _with_moves(grouped, offspring, moves)
end
_for_each_group(law, n, name) = fill(law, n)
_is_for_each(laws) = laws isa Union{AbstractVector, Tuple}
function _for_each_group(laws::NamedTuple, n, name)
    throw(
        ArgumentError(
            "`$name` is by the names of groups, $(keys(laws)), so `groups` " *
                "needs names too, as in `(ward = (icu = 0.2,),)`"
        )
    )
end
function _for_each_group(laws::Union{AbstractVector, Tuple}, n, name)
    length(laws) == n || throw(
        ArgumentError(
            "there are $n groups and $(length(laws)) laws in `$name`; give " *
                "one, or one for each group"
        )
    )
    return laws
end
# A tuple stays one, so that laws of different types keep them.
_group_numbers(laws) = 1:length(laws)
_group_numbers(::Tuple{Vararg{Any, N}}) where {N} = ntuple(identity, Val(N))

# A function gives the law at a mean, which the column adds up to. A law has its
# own mean, so the column says only which groups.
_offspring_of_group(f, column, g) = f(sum(column))
function _offspring_of_group(law::_Offspring, column, g)
    total, own = _break_value(sum(column)), _break_value(mean(law))
    isapprox(total, 1; rtol = 1.0e-8) ||
        isapprox(total, own; rtol = 1.0e-8) || throw(
        ArgumentError(
            "group $g has on average $own children by its law, and $total by " *
                "its column of `groups`; make each column add up to 1, or to " *
                "the mean of the law"
        )
    )
    return law
end

# Offspring laws of different families as one type: each group holds them all,
# and which is its own.
struct _OneOfFamilies{T <: Tuple} <:
    Distributions.DiscreteUnivariateDistribution
    laws::T
    at::Int
end
_family_of(law) = Base.typename(typeof(law)).wrapper
_of_one_family(laws::Tuple{L, Vararg{L}}) where {L} = collect(laws)
_of_one_family(laws::Tuple) =
    [_OneOfFamilies(laws, g) for g in eachindex(laws)]
function _of_one_family(laws::AbstractVector)
    isconcretetype(eltype(laws)) && return laws
    allequal(Iterators.map(_family_of, laws)) && return laws
    all_laws = Tuple(laws)
    return [_OneOfFamilies(all_laws, g) for g in eachindex(laws)]
end
# `f(law, args...)` for the group's own law, one at a time so that its type is
# known.
@inline _own_law(f::F, laws::Tuple{Any}, at, args...) where {F} =
    f(first(laws), args...)
@inline function _own_law(f::F, laws::Tuple, at, args...) where {F}
    at == 1 && return f(first(laws), args...)
    return _own_law(f, Base.tail(laws), at - 1, args...)
end
for f in (:mean, :minimum, :maximum)
    @eval $f(d::_OneOfFamilies) = _own_law($f, d.laws, d.at)
end
for f in (:logpdf, :pdf, :cdf, :quantile)
    @eval $f(d::_OneOfFamilies, x::Real) = _own_law($f, d.laws, d.at, x)
end
Base.rand(rng::AbstractRNG, d::_OneOfFamilies) =
    _own_law((law, r) -> rand(r, law), d.laws, d.at, rng)
_count_logpdf(d::_OneOfFamilies, n::Int) =
    _own_law(_count_logpdf, d.laws, d.at, n)
_thinned_count_logweight(d::_OneOfFamilies, m::Int, p) =
    _own_law(_thinned_count_logweight, d.laws, d.at, m, p)
map_params(g::G, d::_OneOfFamilies) where {G} =
    _OneOfFamilies(map(law -> map_params(g, law), d.laws), d.at)

# A number fitted in one group only makes its law hold another type of number.
function _of_one_type(laws)
    isconcretetype(eltype(laws)) && return laws
    T = mapreduce(law -> _score_type(typeof(law)), promote_type, laws)
    # A sum and not a conversion, which a ReverseDiff tape would not replay.
    as(x) = x isa Integer ? x : zero(T) + x
    alike = map(law -> map_params(as, law), laws)
    isconcretetype(eltype(alike)) || throw(
        ArgumentError(
            "the groups of `branching` need a `course` and a `child` of one " *
                "shape. Give each the same families of distribution in every " *
                "group, or a mixture of the families whose weights differ"
        )
    )
    return alike
end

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
    return _draw_index(rng, from == 0 ? b.start : @view b.groups[:, from])
end
function _draw_index(rng, chances)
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

# --- groups by name -----------------------------------------------------------

# `groups = (from = (to = share, ...), ...)` and laws by name, as the matrix and
# the laws in order. The names are those of the parents and then any others.
# They are read from the types, so that the type of a law is known.
function _named_branching(
        offspring, course, child, seeds; groups::NamedTuple, start, moves, sizes
    )
    all(to -> to isa NamedTuple, values(groups)) || throw(
        ArgumentError(
            "`groups` by name gives the groups of the children of each, as " *
                "in `(ward = (icu = 0.2, home = 0.8), icu = (ward = 1.0,))`"
        )
    )
    names = _names_in(groups)
    order = _name_tuple(names)
    # Only a group with children needs a law for them.
    parents = keys(groups)
    return _grouped_branching(
        _by_order(names, offspring, "offspring", parents),
        _by_order(names, course, "course", order),
        _by_order(names, child, "child", parents), seeds;
        groups = _named_matrix(names, groups, "groups"),
        start = _named_start(names, start), moves = _named_moves(names, moves),
        sizes = _in_vector(_by_order(names, sizes, "sizes", order)),
        names = collect(order)
    )
end
_name_tuple(::Val{names}) where {names} = names
@generated function _names_in(::NamedTuple{K, V}) where {K, V}
    given = (n for to in fieldtypes(V) for n in fieldnames(to))
    return :(Val($(Tuple(unique((K..., given...))))))
end
# What is given for each group in the order of `names`. One that does not need
# its own takes the first, which is never used.
_by_order(::Val, x, what, needed) = x
@generated function _by_order(
        ::Val{names}, x::NamedTuple{K}, what, needed
    ) where {names, K}
    given = map(n -> n in K ? :(x.$n) : :(first(x)), names)
    return quote
        _check_names($names, $K, what, needed)
        return ($(given...),)
    end
end
_in_vector(x) = x
_in_vector(x::Tuple) = collect(promote(x...))
function _check_names(names, given, what, needed)
    extra, missed = setdiff(given, names), setdiff(needed, given)
    isempty(extra) && isempty(missed) && return nothing
    said = isempty(extra) ? "has nothing for $(join(repr.(missed), ", "))" :
        "names $(join(repr.(extra), ", "))"
    throw(
        ArgumentError(
            "`$what` $said; the groups are $(join(repr.(names), ", "))"
        )
    )
end
# A matrix from what each group gives to others, zero where nothing is said.
@generated function _named_matrix(
        ::Val{names}, from::NamedTuple{K, V}, what
    ) where {names, K, V}
    entries = [
        f in K && t in fieldnames(fieldtype(V, findfirst(==(f), K))) ?
            :(float(from.$f.$t)) : 0.0 for t in names, f in names
    ]
    told = Tuple(unique(n for to in fieldtypes(V) for n in fieldnames(to)))
    n = length(names)
    return quote
        _check_names($names, $((K..., told...)), what, ())
        return reshape(collect(promote($(entries...))), $n, $n)
    end
end
_named_moves(names, moves) = moves
function _named_moves(names::Val, moves::NamedTuple)
    rates = _named_matrix(names, moves, "moves")
    n = size(rates, 1)
    out = [sum(@view rates[:, j]) for j in 1:n]
    return [i == j ? rates[i, j] - out[j] : rates[i, j] for i in 1:n, j in 1:n]
end
_named_start(names, start) = start
function _named_start(names::Val, start::Symbol)
    _check_names(_name_tuple(names), (start,), "start", ())
    return findfirst(==(start), _name_tuple(names))
end
function _named_start(names::Val, start::NamedTuple)
    _check_names(_name_tuple(names), keys(start), "start", ())
    return [float(get(start, n, 0.0)) for n in _name_tuple(names)]
end

# A drawn tree with the names of its groups in place of their numbers.
_groups_named(::Branching) = Symbol[]
_groups_named(b::GroupedBranching) = b.names
function _with_group_names(b, tree)
    names = _groups_named(b)
    isempty(names) && return tree
    rows = tree.individuals.rows
    R = _named_row(eltype(rows))
    name = _group_names(names)
    named = R[R(map(name, keys(row), values(row))) for row in rows]
    return merge(tree, (individuals = _DataTable(named),))
end
function _group_names(names)
    move(m) = (time = m.time, group = names[m.group])
    return (field, value) -> field === :group ? names[value] :
        field === :moves ? map(move, value) : value
end
const _NamedMove = @NamedTuple{time::Float64, group::Symbol}
_named_row(::Type{NamedTuple{K, V}}) where {K, V} = NamedTuple{
    K, Tuple{
        map(K, fieldtypes(V)) do field, F
            field === :group ? Union{Missing, Symbol} :
                field === :moves ? Union{Missing, Vector{_NamedMove}} : F
        end...,
    },
}

# The number of a group in a record, by its number or its name, or zero.
_group_number(group, n, names) = 0
_group_number(group::Integer, n, names) = group in 1:n ? Int(group) : 0
_group_number(group::Symbol, n, names) =
    something(findfirst(==(group), names), 0)

# The groups of an observed tree, which a forecast continues.
_seen_groups(::Branching, individuals) = zeros(Int, length(individuals))
function _seen_groups(b::GroupedBranching, individuals)
    groups = _group_column(b, individuals)
    0 in groups && throw(
        ArgumentError(
            "a forecast needs the group of every individual of the observed " *
                "tree"
        )
    )
    return groups
end

# The group of each individual, `0` when it is `missing`.
function _group_column(b, individuals)
    n, names = length(b.laws), b.names
    return Int[_checked_group(c, n, names) for c in individuals]
end
function _checked_group(c, n, names)
    known = isempty(names) ? "a number from 1 to $n" :
        "one of $(join(repr.(names), ", "))"
    hasproperty(c, :group) || throw(
        ArgumentError(
            "individual $(c.id) has no `group`; it is $known, or `missing`"
        )
    )
    c.group isa Missing && return 0
    g = _group_number(c.group, n, names)
    g == 0 && throw(
        ArgumentError(
            "individual $(c.id) has group $(repr(c.group)), and a group is " *
                known
        )
    )
    return g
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
    groups = _group_column(b, individuals)
    _by_birth!(order, b, groups, individuals, index)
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
    _is_sized(b) && return _sized_logpdf(T, b, table, index, who, births)
    n, shares = length(b.laws), _group_shares(b)
    scores = zeros(T, n, _tree_size(table))
    _add_courses!(scores, T, b.laws, table, who, nothing, Val(1))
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
    return _chosen_again(_log_chance_of, total)
end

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
        _score_term(T, _count_logpdf(law.offspring, _n_child_rows(index, i)))
end

# As `_courses_logpdf`, one type of record at a time, but kept apart.
function _add_courses!(
        scores, ::Type{T}, laws, table, who, paths, ::Val{k}
    ) where {T, k}
    k > _n_course_groups(table) && return nothing
    for r in 1:_course_group_size(table, Val(k))
        i = _course_group_index(table, Val(k), r)
        record = _course_group_record(table, Val(k), r)
        for g in _first_group(who, i):_last_group(who, i, length(laws))
            course = _course_of(
                laws, g, paths, i, record, _course_covariates(table, i)
            )
            scores[g, i] += _course_logpdf(
                T, course, record, _horizon(table, i)
            )
        end
    end
    return _add_courses!(scores, T, laws, table, who, paths, Val(k + 1))
end
# Only a law with moves reads where the individual goes (see `moves.jl`).
_course_of(laws, g, ::Nothing, i, record, covs) =
    _instantiate_at(laws[g].course, covs)
