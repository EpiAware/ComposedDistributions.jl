# Numeric `Distributions.quantile` for the one_of composers (`Resolve` /
# `Compete`): their marginal -- a branch-weighted mixture, resp. a
# racing-hazard `min` -- has no closed-form inverse cdf in general, so the
# quantile is found by inverting `cdf` numerically.
#
# The inversion is a BRACKETED ROOT FIND (bisection on the monotone cdf), not
# a derivative-free optimisation. This used to live in a weak-dependency
# extension that called `ConvolvedDistributions.quantile_by_optimization`, a
# Nelder-Mead solve over the squared log-odds residual, and #356 was a CI hang
# inside exactly that solve: the Windows Julia 1.x cell went silent the moment
# the extension loaded and ran to the 60-minute job timeout, while every other
# cell (including Windows on the Julia pre release, same solver versions)
# passed in minutes.
#
# A wall-clock bound on the solve could not fix that (#358 tried): the bound
# is forwarded to Optim's `time_limit`, which is only checked BETWEEN
# iterations, so it cannot interrupt one slow objective evaluation. Bisection
# removes the failure mode instead of bounding it. A cdf is monotone
# non-decreasing, so its inverse is a root find, and a bracketed root find
# terminates in a step count fixed by the bracket and the floating-point
# resolution -- by construction, whatever the node. It is also more accurate
# here (machine precision rather than the solver's tolerance) and drops the
# Optimization.jl / OptimizationOptimJL.jl stack from this package entirely.

# The bracketing and bisection are ConvolvedDistributions' shared
# `cdf_bracket_quantile`: it grows a bracket from the support by doubling (no
# `mean`-based start, which for a `Compete` is itself a quadrature calling
# `quantile`, and is `NaN`/`Inf` for a heavy-tailed cause, #344), then bisects
# the monotone cdf. Its window is a plain `Float64`: a quantile carries no
# gradient here. The halving count resolves any finite bracket below the gap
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

@doc "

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
"
quantile(d::AbstractOneOf, p::Real) = _one_of_quantile(d, p)
