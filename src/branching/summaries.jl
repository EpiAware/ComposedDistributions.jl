# Summaries of observed branching trees: how many children each individual
# had, how unequally they were shared out, and the size and fate of each
# chain.
#
# A tree is a named tuple with an `individuals` table, as from `rand` of a
# [`Branching`](@ref): a vector of rows or a column table, read for `id`,
# `parent`, `generation`, `birth_time` and `open`. `open` is true for an
# individual whose children are not fully seen. An ancestor's `parent` is
# `missing`, or any value that is not an individual's `id`. Other fields are
# ignored, so a table traced by hand needs only these.

@doc """

    offspring_counts(tree)

The number of children of each individual of a branching tree, in the order
of its `individuals`.

Children are counted from the `parent` of each individual, so a table traced
by hand needs no `n_children`, and an open individual counts the children
seen so far.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: offspring_counts

individuals = (;
    id = 1:4, parent = [0, 1, 1, 2], generation = [0, 1, 1, 2],
    birth_time = [0.0, 4.0, 5.0, 8.0], open = falses(4),
)
offspring_counts((; individuals))

# output

4-element Vector{Int64}:
 2
 1
 0
 0
```

# See also
- [`chain_summary`](@ref): the size and fate of a tree.
"""
function offspring_counts(tree)
    individuals = _columns(tree.individuals)
    counts = Dict{eltype(individuals.id), Int}()
    for parent in individuals.parent
        ismissing(parent) || (counts[parent] = get(counts, parent, 0) + 1)
    end
    return [get(counts, id, 0) for id in individuals.id]
end

@doc """

    chain_summary(tree)

The size, number of generations, duration and extinction of a branching
tree.

`size` is the number of individuals, `generations` the number of generations,
`duration` the time from the first birth to the last, and `extinct` is true
when no individual is open, so the tree ended on its own.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: chain_summary

individuals = (;
    id = 1:3, parent = [0, 1, 1], generation = [0, 1, 1],
    birth_time = [0.0, 4.0, 6.5], open = [false, false, false],
)
chain_summary((; individuals))

# output

(size = 3, generations = 2, duration = 6.5, extinct = true)
```

# See also
- [`extinction_share`](@ref): the share of trees that ended.
"""
function chain_summary(tree)
    individuals = _columns(tree.individuals)
    generations = individuals.generation
    times = individuals.birth_time
    return (;
        size = length(individuals.id),
        generations = maximum(generations) - minimum(generations) + 1,
        duration = maximum(times) - minimum(times),
        extinct = !any(individuals.open),
    )
end

@doc """

    extinction_share(trees)

The share of branching trees that ended on their own, with no open individual.

# Arguments
- `trees`: a vector of branching trees.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: extinction_share

tree(open) = (;
    individuals = (;
        id = 1:2, parent = [0, 1], generation = [0, 1],
        birth_time = [0.0, 5.0], open = [false, open],
    ),
)
extinction_share([tree(false), tree(true), tree(false)])

# output

0.6666666666666666
```

# See also
- [`chain_summary`](@ref): the size and fate of one tree.
"""
function extinction_share(trees::AbstractVector)
    return count(tree -> chain_summary(tree).extinct, trees) / length(trees)
end

@doc """

    cluster_share(trees; size)

The share of clusters with more than `size` individuals.

A cluster is an ancestor, whose parent is not an individual of the tree, with
all of its descendants.
One tree can hold several clusters, and a vector of trees pools the clusters
of all of them.
A cluster with open individuals counts at its size so far, so for a tree
still growing the share is a lower bound.

# Arguments
- `trees`: a branching tree, or a vector of them.

# Keyword Arguments
- `size`: the cluster size to exceed.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: cluster_share

individuals = (;
    id = 1:6, parent = [0, 1, 1, 0, 0, 5], generation = [0, 1, 1, 0, 0, 1],
    birth_time = [0.0, 3, 4, 1, 2, 6], open = falses(6),
)
cluster_share((; individuals); size = 1)

# output

0.6666666666666666
```

# See also
- [`chain_summary`](@ref): the size and fate of one tree.
"""
cluster_share(tree::NamedTuple; size::Integer) = cluster_share([tree]; size)
function cluster_share(trees::AbstractVector; size::Integer)
    sizes = reduce(
        vcat, (_cluster_sizes(_columns(t.individuals)) for t in trees)
    )
    return count(>(size), sizes) / length(sizes)
end

# The size of each cluster, following each individual's parents to its
# ancestor.
function _cluster_sizes(individuals)
    parent_of = Dict(zip(individuals.id, individuals.parent))
    root(id) = haskey(parent_of, parent_of[id]) ? root(parent_of[id]) : id
    counts = Dict{eltype(individuals.id), Int}()
    for id in individuals.id
        r = root(id)
        counts[r] = get(counts, r, 0) + 1
    end
    return collect(values(counts))
end

@doc """

    top_share(tree; top)

The share of children had by the `top` fraction of the individuals of a
branching tree with the most children.

Only individuals that are not open are ranked, as an open one has not
finished having children.
They are ranked by their number of children, and the individual where the
fraction ends counts in part, as for a count law in
`ConvolvedDistributions.top_share(law; top)`, which this method extends.
For the people each case infects, this is the share of transmission from the
most infectious cases (Lloyd-Smith et al., 2005).

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Keyword Arguments
- `top`: the fraction of individuals, above 0 and at most 1.

# Examples
```jldoctest
using ComposedDistributions, ConvolvedDistributions

individuals = (;
    id = 1:6, parent = [0, 1, 1, 2, 2, 3], generation = [0, 1, 1, 2, 2, 2],
    birth_time = [0.0, 4.0, 5.0, 8.0, 9.0, 10.0],
    open = [false, false, false, true, true, true],
)
ConvolvedDistributions.top_share((; individuals); top = 1 / 3)

# output

0.4
```

# See also
- `ConvolvedDistributions.top_fraction`: the inverse, with a tree method here.
"""
function ConvolvedDistributions.top_share(tree::NamedTuple; top::Real)
    _check_tree_fraction(top, "top")
    counts = sort(_closed_offspring(tree); rev = true)
    _check_tree_total(counts)
    n = top * length(counts)
    whole = floor(Int, n)
    part = whole < length(counts) ? (n - whole) * counts[whole + 1] : 0
    return (sum(counts[1:whole]) + part) / sum(counts)
end

@doc """

    top_fraction(tree; share)

The smallest fraction of the individuals of a branching tree that had `share`
of the children.

Only individuals that are not open are ranked, and the individual where the
share is reached counts in part.
This is the inverse of the tree method of `top_share`, and extends
`ConvolvedDistributions.top_fraction(law; share)`.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Keyword Arguments
- `share`: the share of the children, above 0 and at most 1.

# Examples
```jldoctest
using ComposedDistributions, ConvolvedDistributions

individuals = (;
    id = 1:6, parent = [0, 1, 1, 2, 2, 3], generation = [0, 1, 1, 2, 2, 2],
    birth_time = [0.0, 4.0, 5.0, 8.0, 9.0, 10.0],
    open = [false, false, false, true, true, true],
)
ConvolvedDistributions.top_fraction((; individuals); share = 0.4)

# output

0.3333333333333333
```

# See also
- `ConvolvedDistributions.top_share`: the inverse, with a tree method here.
"""
function ConvolvedDistributions.top_fraction(tree::NamedTuple; share::Real)
    _check_tree_fraction(share, "share")
    counts = sort(_closed_offspring(tree); rev = true)
    _check_tree_total(counts)
    target = share * sum(counts)
    total = zero(target)
    for (i, z) in enumerate(counts)
        total + z >= target &&
            return (i - 1 + (target - total) / z) / length(counts)
        total += z
    end
    return one(target)
end

# The children of each individual that is not open.
function _closed_offspring(tree)
    individuals = _columns(tree.individuals)
    return offspring_counts(tree)[.!individuals.open]
end

function _check_tree_fraction(x, name)
    0 < x <= 1 ||
        throw(ArgumentError("`$name` must be above 0 and at most 1, got $x"))
    return nothing
end

# A tree whose closed individuals had no children has no total to share.
function _check_tree_total(counts)
    sum(counts) > 0 || throw(
        ArgumentError(
            "the individuals of the tree that are not open had no " *
                "children, so there is no total to share"
        )
    )
    return nothing
end

# A tree's individuals as columns, from a vector of rows or a column table.
_columns(individuals) = individuals
function _columns(rows::AbstractVector{<:NamedTuple{K}}) where {K}
    return NamedTuple{K}(map(k -> getfield.(rows, k), K))
end
