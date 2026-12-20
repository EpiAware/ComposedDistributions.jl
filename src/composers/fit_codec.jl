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
# law is truncated to the same bounds.
flat_dimension(d::Truncated{<:_FitFamily}) = flat_dimension(d.untruncated)
function reconstruct(d::Truncated{<:_FitFamily}, x::AbstractVector)
    return _truncate_ad_safe(reconstruct(d.untruncated, x), d.lower, d.upper)
end

# `Distributions.truncated` evaluates the boundary log-CDFs through code the AD
# back ends cannot all differentiate (the regularised incomplete gamma, for a
# `Gamma`). For a continuous family, build the same `Truncated` from the
# AD-safe log-CDF of EpiAwareADTools; a discrete family takes the stock
# constructor.
function _truncate_ad_safe(d::_FitFamily, lower, upper)
    Distributions.value_support(typeof(d)) === Continuous ||
        return truncated(d; lower = lower, upper = upper)
    isnothing(lower) && isnothing(upper) && return d
    # A bound at or beyond the support edge has a log-CDF of exactly `-Inf` or
    # `0` and nothing to differentiate, so it never reaches the CDF.
    at_floor = isnothing(lower) || lower <= minimum(d)
    at_ceiling = isnothing(upper) || upper >= maximum(d)
    loglcdf = at_floor ? float(-Inf) : EpiAwareADTools.logcdf_ad_safe(d, lower)
    logucdf = at_ceiling ? zero(loglcdf) :
        EpiAwareADTools.logcdf_ad_safe(d, upper)
    logtp = logsubexp(logucdf, loglcdf)
    bound_type(b) = isnothing(b) ? typeof(logtp) : typeof(b)
    T = promote_type(
        typeof(loglcdf), typeof(logucdf), typeof(logtp), bound_type(lower),
        bound_type(upper)
    )
    return Truncated(
        d, isnothing(lower) ? nothing : T(lower),
        isnothing(upper) ? nothing : T(upper),
        T(loglcdf), exp(T(loglcdf)), exp(T(logucdf)), exp(T(logtp)), T(logtp)
    )
end

# A tie on its own is fitted through the leaf it tags, and keeps its tag.
flat_dimension(d::Shared) = flat_dimension(d.dist)
function reconstruct(d::Shared{tag}, x::AbstractVector) where {tag}
    return Shared{tag}(reconstruct(d.dist, x))
end

# A bare uncertain leaf is fitted as a one-leaf tree, and the fitted leaf is
# taken back out of the rebuilt tree.
_one_leaf_tree(d::Uncertain) = compose((x = d,))
flat_dimension(d::Uncertain) = flat_dimension(_one_leaf_tree(d))
function reconstruct(d::Uncertain, x::AbstractVector)
    return only(reconstruct(_one_leaf_tree(d), x).components)
end

# A tree truncated on one event is fitted through the tree it wraps, and the
# truncation is put back on the rebuilt tree.
flat_dimension(d::TruncatedTree) = flat_dimension(d.tree)
function reconstruct(d::TruncatedTree{on}, x::AbstractVector) where {on}
    return truncated(reconstruct(d.tree, x); on = on)
end
