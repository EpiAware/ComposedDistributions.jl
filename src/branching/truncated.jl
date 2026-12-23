# --- the law of a tree observed to a horizon ----------------------------------

@doc """

    truncated(b::Branching; on = :birth, upper)

The law of a branching tree observed to time `upper`: only births by `upper`
are in the tree, and its record is right-censored at `obs_time = upper`.

`rand` draws to `upper`.
For one tree observed to `upper`, the censoring at `obs_time` is already its
likelihood, so `logpdf` is that of `b` on a tree whose `obs_time` is at most
`upper`.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(1.5), Exponential(5.0))
seen = truncated(b; on = :birth, upper = 10.0)
tree = rand(MersenneTwister(3), seen)
(tree.obs_time, all(c -> c.birth_time <= 10.0, tree.individuals))

# output

(10.0, true)
```
"""
function Distributions.truncated(
        b::Branching; on::Symbol = :birth, upper::Real
    )
    on === :birth || throw(
        ArgumentError(
            "a branching tree is truncated on `:birth`, the time each " *
                "individual is born; got `on = :$(on)`"
        )
    )
    return TruncatedBranching(b, float(upper))
end

@doc """

    TruncatedBranching

A [`Branching`](@ref) observed to a horizon, from
`truncated(b; on = :birth, upper)`.

# Fields
- `tree`: the tree law.
- `upper`: the observation horizon.
"""
struct TruncatedBranching{B <: Branching} <:
    Distribution{BranchingTree, Continuous}
    "The tree law."
    tree::B
    "The observation horizon."
    upper::Float64
end

function Base.rand(
        rng::AbstractRNG, d::TruncatedBranching; max_individuals::Real = Inf,
        max_generations::Real = Inf
    )
    return rand(
        rng, d.tree; max_individuals, max_generations, max_time = d.upper
    )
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
