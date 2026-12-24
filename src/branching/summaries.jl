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

    offspring_counts(tree; open = true)

The number of children of each individual of a branching tree, in the order
of its `individuals`.

Children are counted from the `parent` of each individual, so a table traced
by hand needs no `n_children`.
An open individual counts the children seen so far, which can be fewer than
it will have.
With `open = false` open individuals are left out, so each count is complete.
A tree from `rand` marks an individual open when its children were not drawn
(`max_generations` or `max_individuals` stopped the tree) or when any of them
was not resolved by `obs_time`.
A table traced by hand must set `open` the same way.

The counts of the individuals that are not open give the tree's offspring
law, so the share of children from the individuals with the most is
`ConvolvedDistributions.top_share` of that law.
A tree whose closed individuals had no children has no total to share, which
`top_share` reports as an error.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Keyword Arguments
- `open`: whether to count individuals that are open.

# Examples
```jldoctest
using ComposedDistributions, ConvolvedDistributions, Distributions
using ComposedDistributions: offspring_counts

individuals = (;
    id = 1:6, parent = [0, 1, 1, 2, 2, 3], generation = [0, 1, 1, 2, 2, 2],
    birth_time = [0.0, 4.0, 5.0, 8.0, 9.0, 10.0],
    open = [false, false, false, true, true, true],
)
counts = offspring_counts((; individuals); open = false)
law = fit(DiscreteNonParametric, counts)
counts, ConvolvedDistributions.top_share(law; top = 1 / 3)

# output

([2, 2, 1], 0.4)
```

# See also
- [`chain_summary`](@ref): the size and fate of a tree.
- `ConvolvedDistributions.top_share` and
  `ConvolvedDistributions.top_fraction`: how unequally a law of counts, such
  as `fit(DiscreteNonParametric, offspring_counts(tree; open = false))`, is
  shared out.
"""
function offspring_counts(tree; open::Bool = true)
    individuals = _columns(tree.individuals)
    counts = Dict{eltype(individuals.id), Int}()
    for parent in individuals.parent
        ismissing(parent) || (counts[parent] = get(counts, parent, 0) + 1)
    end
    every = [get(counts, id, 0) for id in individuals.id]
    return open ? every : every[.!individuals.open]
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

The share of trees that ended on their own is
`mean(t -> chain_summary(t).extinct, trees)`.

# See also
- [`offspring_counts`](@ref): the children of each individual.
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

    cluster_share(trees; size)

The share of clusters with more than `size` individuals.

A cluster is an ancestor, whose parent is not an individual of the tree, with
all of its descendants.
One tree can hold several clusters, and a vector of trees pools the clusters
of all of them.
A cluster with open individuals counts at its size so far, so for a tree
still growing the share is a lower bound.
No trees, a tree with no individuals or a loop in `parent` is an error.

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
    isempty(trees) &&
        throw(ArgumentError("`cluster_share` needs at least one tree"))
    sizes = Int[]
    for tree in trees
        append!(sizes, _cluster_sizes(_columns(tree.individuals)))
    end
    return count(>(size), sizes) / length(sizes)
end

# The size of each cluster, following each individual's parents to its
# ancestor. A walk longer than the tree has individuals has met a loop.
function _cluster_sizes(individuals)
    ids = individuals.id
    isempty(ids) && throw(
        ArgumentError("`cluster_share` needs trees with individuals")
    )
    parent_of = Dict(zip(ids, individuals.parent))
    counts = Dict{eltype(ids), Int}()
    for id in ids
        root, steps = id, 0
        while haskey(parent_of, parent_of[root])
            root = parent_of[root]
            steps += 1
            steps > length(ids) && throw(
                ArgumentError(
                    "the parents of individual $id never reach an " *
                        "ancestor, so the `parent` column has a loop"
                )
            )
        end
        counts[root] = get(counts, root, 0) + 1
    end
    return collect(values(counts))
end

# A tree's individuals as columns, from a vector of rows or a column table.
_columns(individuals) = individuals
function _columns(rows::AbstractVector{<:NamedTuple{K}}) where {K}
    return NamedTuple{K}(map(k -> getfield.(rows, k), K))
end
