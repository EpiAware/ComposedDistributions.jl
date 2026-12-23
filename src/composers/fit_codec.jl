# The flat-vector contract (`flat_dimension`, `reconstruct`) for a fittable
# object that is not a composed tree: a plain distribution, a truncated one,
# and this package's own wrappers standing on their own. A fitting package
# (DistributionsInference.jl) scores these through the same two functions it
# uses for a tree, so the methods live with the functions.
#
# A plain distribution standing on its own is fitted on every one of its
# parameters, in `Distributions.params` order. Inside a tree a plain leaf is
# fixed structure instead, and only `uncertain` specs are estimated; the tree
# codec never calls these methods.

# The families whose constructor takes their parameters positionally, in
# `params` order, so a flat vector rebuilds them directly.
const _FitFamily = Union{
    Distributions.Normal, Distributions.LogNormal, Distributions.Gamma,
    Distributions.Weibull, Distributions.Exponential, Distributions.Beta,
    Distributions.NegativeBinomial, Distributions.Poisson,
    Distributions.Uniform,
}

# The parameter count from the type alone, so the rebuild below is inferred.
_n_params(d::_FitFamily) = fieldcount(typeof(params(d)))

@noinline function _throw_flat_length(d, n::Int, x)
    throw(
        DimensionMismatch(
            "$(nameof(typeof(d))) has $n estimated parameters, got a flat " *
                "vector of length $(length(x))"
        )
    )
end

flat_dimension(d::_FitFamily) = _n_params(d)

# Unchecked, so a sampler or optimiser proposal at the support boundary (a
# parameter underflowed to zero) scores as a non-finite log density instead of
# throwing from the constructor.
function reconstruct(d::_FitFamily, x::AbstractVector)
    n = _n_params(d)
    length(x) == n || _throw_flat_length(d, n, x)
    family = Base.typename(typeof(d)).wrapper
    return family(ntuple(i -> x[i], Val(_n_params(d)))...; check_args = false)
end

# A truncated family is fitted through the law it truncates, and the rebuilt
# law is truncated to the same bounds. The AD-safe constructor forms the
# truncation mass from AD-safe log-CDFs, since `Distributions.truncated`
# evaluates the boundary CDFs through code the AD back ends cannot all
# differentiate (the regularised incomplete gamma, for a `Gamma`).
flat_dimension(d::Truncated{<:_FitFamily}) = flat_dimension(d.untruncated)
function reconstruct(d::Truncated{<:_FitFamily}, x::AbstractVector)
    return truncated_ad_safe(
        reconstruct(d.untruncated, x), d.lower, d.upper
    )
end

# A tie on its own is fitted through the leaf it tags, and keeps its tag.
flat_dimension(d::Shared) = flat_dimension(d.dist)
function reconstruct(d::Shared{tag}, x::AbstractVector) where {tag}
    return Shared{tag}(reconstruct(d.dist, x))
end

# A bare uncertain leaf is fitted as a one-leaf tree, and the fitted leaf is
# taken back out of the rebuilt tree.
# Built as a concrete one-leaf `Parallel` so its type, and so the fitted
# leaf's, is inferred.
_one_leaf_tree(d::Uncertain) = Parallel{(:x,)}((d,))
flat_dimension(d::Uncertain) = flat_dimension(_one_leaf_tree(d))
function reconstruct(d::Uncertain, x::AbstractVector)
    return only(reconstruct(_one_leaf_tree(d), x).components)
end

# A tree whose observed time is truncated or censored is fitted through the
# tree, and the time of the rebuilt tree is truncated or censored again.
flat_dimension(d::_LoweredTime) = flat_dimension(d.tree)
function reconstruct(d::_LoweredTime, x::AbstractVector)
    return _lower(reconstruct(d.tree, x), d.wrap, d.verb)
end

# A tree truncated on one event is fitted through the tree it wraps, and the
# truncation is put back on the rebuilt tree.
flat_dimension(d::TruncatedTree) = flat_dimension(d.tree)
function reconstruct(d::TruncatedTree{on}, x::AbstractVector) where {on}
    # Built from the type, so `on` stays in the inferred type.
    r = reconstruct(d.tree, x)
    return TruncatedTree{on, typeof(r)}(r)
end
