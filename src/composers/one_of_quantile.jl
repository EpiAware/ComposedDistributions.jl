# Numeric `Distributions.quantile` for the one_of composers (`Resolve` /
# `Compete`): their marginal -- a branch-weighted mixture, resp. a
# racing-hazard `min` -- has no closed-form inverse cdf in general, so the
# quantile is found by inverting `cdf` numerically.
#
# The inversion is a BRACKETED ROOT FIND (bisection on the monotone cdf), not
# a derivative-free optimisation. An optimiser (e.g. Nelder-Mead over the
# squared log-odds residual) can stall inside a single slow objective
# evaluation, and a wall-clock bound such as Optim's `time_limit` cannot help:
# it is only checked BETWEEN iterations. A cdf is monotone non-decreasing, so
# its inverse is a root find, and a bracketed root find terminates in a step
# count fixed by the bracket and the floating-point resolution -- by
# construction, whatever the node. It is also more accurate (machine precision
# rather than a solver's tolerance) and needs no optimisation dependency.

# The bracketing and bisection are ConvolvedDistributions' shared
# `cdf_bracket_quantile`: it grows a bracket from the support by doubling (no
# `mean`-based start, which for a `Compete` is itself a quadrature calling
# `quantile`, and is `NaN`/`Inf` for a heavy-tailed cause), then bisects
# the monotone cdf. The halving count resolves any finite bracket below the gap
# between adjacent floats.
const _QUANTILE_BISECT_STEPS = 100

function _one_of_quantile(d, p::Real)
    if isnan(p) || p < 0 || p > 1
        throw(ArgumentError("p must be in [0, 1], got $p"))
    end
    # The support ends are the exact answers at the boundaries.
    p == 0 && return minimum(d)
    p == 1 && return maximum(d)
    # `p` above the mass the node holds leaves the quantile at the support
    # ceiling: a defective node's cdf never reaches it.
    p > occurrence_probability(d) && return maximum(d)
    return ConvolvedDistributions.cdf_bracket_quantile(
        d, p; niter = _QUANTILE_BISECT_STEPS
    )
end

@doc """

Compute the quantile (inverse cdf) of a one_of node's marginal: the
fixed-probability mixture of a [`Resolve`](@ref), or the racing-hazard
any-event time of a [`Compete`](@ref), the minimum over its causes.

Neither marginal has a closed-form inverse in general, so [`cdf`](@ref) is
inverted numerically by bisection over a bracket grown from the node's
support. A cdf is monotone, so this is a root find with a step count bounded
by construction, and it resolves the quantile to floating-point precision.

`p = 0` and `p = 1` return the support ends exactly. A racing node whose
causes need not all fire has a cdf that tops out below one, so any `p` above
that ceiling returns `maximum(d)`.

# Arguments
- `d`: the one_of node ([`Resolve`](@ref) or [`Compete`](@ref)) to invert.
- `p`: the probability to invert at, in `[0, 1]`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.7))
round(quantile(node, 0.5); digits = 4)

# output

2.0395
```

```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
round(quantile(node, 0.9); digits = 4)

# output

7.0697
```

See also: [`Resolve`](@ref), [`Compete`](@ref), [`cdf`](@ref)
"""
quantile(d::AbstractOneOf, p::Real) = _searched_quantile(_one_of_quantile, d, p)

# A quantile found by a search, which carries no derivative of its own. The
# value is the search's, and is never moved. Where the cdf rises smoothly
# through `p`, the derivative is that of the inverse of the cdf. Where it jumps
# over `p`, the quantile sits on a point mass and moves only with it.
function _searched_quantile(search::S, d, p::Real) where {S}
    T = promote_type(_score_type(typeof(d)), typeof(float(p)))
    level = EpiAwareADTools.primal(p)
    find() = Float64(search(_plain_law(d), level))::Float64
    q = EpiAwareADTools.nondifferentiable(find)()
    isfinite(q) || return convert(T, q)
    slope() = _smooth_slope(_plain_law(d), q, level)::Float64
    density = EpiAwareADTools.nondifferentiable(slope)()
    isnan(density) && return convert(T, _follow_mass(q, _mass_points(d)))
    0 < density < Inf || return convert(T, q)
    step = (cdf(d, q) - p) / density
    value() = _break_value(step)
    return convert(T, q - (step - EpiAwareADTools.nondifferentiable(value)()))
end

# The density at the quantile `q` of level `p`, or `NaN` when the cdf jumps
# over `p` there.
function _smooth_slope(law, q, p)
    abs(cdf(law, q) - p) > _JUMP && return NaN
    return _plain_density(law, q)
end
const _JUMP = 1.0e-7

# Where a point mass of the law can sit: the ends of a delay, as for a `Dirac`
# or a censored one.
_mass_points(d) = ()
_mass_points(c::AbstractOneOf) = _density_edges(c)
# The point mass the search ended at, to its rounding.
_follow_mass(q, ::Tuple{}) = q
function _follow_mass(q, points::Tuple)
    T = promote_type(typeof(q), map(typeof, points)...)
    at = first(points)
    near = abs(_break_value(at) - q) <= 1.0e-8 * max(1.0, abs(q))
    return near ? T(at) : T(_follow_mass(q, Base.tail(points)))
end

# The law with plain parameters, or itself when a delay in it has none to read.
function _plain_law(d)
    return _try_or(() -> EpiAwareADTools.primal_distribution(d), d)
end
# Its density, or the slope of its cdf when a delay in it gives only that.
function _plain_density(law, q)
    density = _try_or(() -> pdf(law, q), nothing)
    density === nothing || return Float64(density)
    h = cbrt(eps()) * max(1.0, abs(q))
    return Float64((cdf(law, q + h) - cdf(law, q - h)) / 2h)
end
