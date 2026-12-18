@doc raw"""

The log density a one_of node uses for a branch's delay in its model
quantities.

A [`Resolve`](@ref) mixture and a [`Compete`](@ref) race form their marginal
density, cdf, quantile and outcome probabilities from each branch's density.
Those must be a proper density for the branch's `cdf`. The default is the
delay's own `logpdf`. A wrapper whose `logpdf` is not the density of its `cdf`
(a likelihood weight, say) adds a method that returns the density underneath,
so the model quantities ignore the weight.

The record likelihood of an observed outcome, `logpdf(node, record)`, still
uses the branch's own `logpdf`, so a weight there still weights that record.
An outcome a record does not observe is marginalised with the model density.
A weight meant for the whole node belongs on the node instead.

# Arguments
- `d`: a branch delay of a [`Resolve`](@ref) or [`Compete`](@ref) node.
- `t`: the time since the node's origin.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.branch_logdensity(Gamma(2.0, 1.0), 1.5) ≈
    logpdf(Gamma(2.0, 1.0), 1.5)

# output

true
```
"""
branch_logdensity(d, t::Real) = logpdf(d, t)
