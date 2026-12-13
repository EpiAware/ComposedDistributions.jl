# Overall moments (mean/var/std) of a composed distribution are the standard
# `Distributions` moments on the composer itself: a scalar for a
# univariate-collapsible composer, a per-endpoint `Vector` for a `Parallel`.
# For a single event's own moment, use `event(d, name)`. See the docstrings
# below.

# --- per-leaf moment (free-delay transparent) ------------------------------

# `Truncated`/`Censored`'s own `mean`/`var` is the correct wrapped moment when
# Distributions.jl provides it, but Distributions.jl only defines a closed
# form for some inner families (measured: `Truncated{Normal}` and
# `Truncated{Exponential}` have one, `Truncated{Gamma}` does not and falls
# through to `Statistics.mean`'s generic iterator method, which is not
# applicable to a `Distribution` and throws a confusing `iterate`
# `MethodError` rather than a clean "not implemented"). `leaf_mean`/`leaf_var`
# are not on the AD-differentiated path (only the flat codec and `logpdf`
# are), so trying the wrapper's own moment first and catching that failure is
# safe here; on failure the old inner-delay approximation is still reported
# rather than erroring, since a `leaf_mean` caller usually wants a scalar
# summary, not a hard failure over a family Distributions.jl has not
# implemented yet.
function _wrapper_moment(f, leaf)
    try
        v = f(leaf)
        v isa Real && isfinite(v) && return v
    catch
    end
    return f(free_leaf(leaf))
end

@doc raw"
Mean of a (possibly wrapped) leaf, seen through its fixed wrapper structure.

The default is that of the inner free delay (`mean(free_leaf(leaf))`): a plain
leaf is its own free leaf, a `Convolved` free-leafs to itself and reuses its
additive `mean`, and an `Uncertain` leaf free-leafs to its template (so a tree
containing one reports the template moment; guard with [`has_uncertain`](@ref)
first if that matters). A wrapper whose fixed structure changes the moment
(`Truncated`, `Distributions.Censored`, or a modifier's `Affine` scale/shift)
overrides this to report its own analytic moment instead of the untransformed
inner one when Distributions.jl provides one — peeling past a moment-changing
layer to its `free_leaf` silently reports the wrong number (measured:
`leaf_mean` on `truncated(Normal(0, 1); lower = 0.0)` gave `0.0`, the
untruncated `Normal` mean, against a true truncated mean of `0.7979`).

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose mean is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_mean(Gamma(2.0, 1.0))

# output

2.0
```

# See also
- [`leaf_var`](@ref): the matching per-leaf variance.
"
leaf_mean(leaf) = mean(free_leaf(leaf))
# `Truncated`/`Censored` change the moment relative to the inner free delay;
# see `_wrapper_moment` above for why this prefers the wrapper's own `mean`
# but falls back rather than erroring. Dispatches on the outermost type only:
# a wrapper nesting one of these one level further in (e.g. an `Uncertain`
# template that is itself `Truncated`) still peels through the general
# default below — tracked as a follow-up, since fixing it generically needs a
# per-layer walk this package does not yet have (see the PR discussion for
# the design).
leaf_mean(leaf::Truncated) = _wrapper_moment(mean, leaf)
leaf_mean(leaf::Distributions.Censored) = _wrapper_moment(mean, leaf)

@doc raw"
Variance of a (possibly wrapped) leaf, seen through its fixed wrapper structure.

The variance dual of [`leaf_mean`](@ref): the inner free delay's variance by
default (`var(free_leaf(leaf))`), overridden for `Truncated`/`Censored` (and by
a modifier whose transform changes the moment, such as an `Affine`) to report
the wrapper's own variance rather than the untransformed inner one, when
Distributions.jl provides one (see [`leaf_mean`](@ref)'s docstring for the
fallback rule).

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose variance is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_var(Gamma(2.0, 1.0))

# output

2.0
```

# See also
- [`leaf_mean`](@ref): the matching per-leaf mean.
"
leaf_var(leaf) = var(free_leaf(leaf))
leaf_var(leaf::Truncated) = _wrapper_moment(var, leaf)
leaf_var(leaf::Distributions.Censored) = _wrapper_moment(var, leaf)
# The underscored aliases retained for internal callers and the modifier
# extension's overrides; `const` makes each the same function object.

# --- overall observed-level moments on the composer itself ------------------

@doc "

Overall mean of a composed distribution (the simple \"mean delay\").

`mean(d)` behaves like a normal delay distribution's mean. For a
univariate-collapsible composer (a [`Sequential`](@ref) chain, a
`Convolved` (ConvolvedDistributions.jl), a [`Resolve`](@ref)) it returns the
scalar mean of the
overall observed delay — the mean of [`observed_distribution`](@ref)`(d)` (the
convolved total for a chain, the marginal time-to-resolution for a `Resolve`).
For a genuinely multivariate [`Parallel`](@ref) (several independent observed
endpoints) it returns the per-endpoint `Vector`, one overall mean per branch
endpoint, *not* the origin / intermediate events. Censoring is seen through to
the free delay. An [`uncertain`](@ref) leaf contributes its template moment
(parameter uncertainty is *not* propagated); guard with
[`has_uncertain`](@ref)`(d)` if that matters, draw the marginal with `rand`, or
collapse the leaf to its concrete template with [`update`](@ref)`(tree, params)`
to work with fixed parameters.

For a single event's own moment, fetch its distribution with [`event`](@ref)
and take its mean directly, e.g. `mean(event(d, :onset_admit))`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

seq = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
mean(seq)                 # overall mean delay (a scalar)

# output

3.7860384307500734
```

# See also
- [`var`](@ref), [`std`](@ref): the matching overall variance / std
- [`event`](@ref): fetch an edge/event's own distribution
- [`event_names`](@ref): the flat per-event labels
- [`observed_distribution`](@ref): collapse a chain to its terminal scalar
"
mean(d::Sequential) = _overall_moment(d, leaf_mean)

@doc "

Overall variance of a composed distribution.

`var(d)` mirrors [`mean`](@ref): the scalar variance of the overall observed
delay for a univariate-collapsible composer (the variance of
[`observed_distribution`](@ref)`(d)`), or the per-endpoint `Vector` for a
[`Parallel`](@ref). For a single event's own variance, use
`var(event(d, name))`.

# See also
- [`mean`](@ref), [`std`](@ref), [`event`](@ref)
"
var(d::Sequential) = _overall_moment(d, leaf_var)

@doc "

Overall standard deviation of a composed distribution.

`std(d)` is `sqrt(var(d))` (or its elementwise form for a [`Parallel`](@ref)).
For a single event's own std, use `std(event(d, name))`.

# See also
- [`mean`](@ref), [`var`](@ref), [`event`](@ref)
"
std(d::Sequential) = sqrt(var(d))

# A `Parallel` is genuinely multivariate: its overall moment is the per-endpoint
# NamedTuple, one overall moment per branch endpoint keyed by `_endpoint_names`
# (a nested `Parallel` flattens its own endpoints in). The origin / intermediate
# events are not included; fetch a branch's own distribution via
# `event(d, name)` for its moment.
function mean(d::Parallel)
    return _as_named(_endpoint_names(d), _endpoint_moment_vector(d, leaf_mean))
end
function var(d::Parallel)
    return _as_named(_endpoint_names(d), _endpoint_moment_vector(d, leaf_var))
end
std(d::Parallel) = map(sqrt, var(d))

# `minimum`/`maximum` of a `Parallel` are per-endpoint too, mirroring `mean`:
# one support bound per branch endpoint keyed by `_endpoint_names`. A leaf branch
# contributes its own bound; a `Sequential` branch contributes the summed bound
# of its steps (the support of the convolved total); a nested `Parallel`
# flattens its endpoints in. Reusing `_endpoint_moment_vector` keeps the layout
# identical to `mean(d::Parallel)`.
function Base.minimum(d::Parallel)
    return _as_named(_endpoint_names(d), _endpoint_moment_vector(d, minimum))
end
function Base.maximum(d::Parallel)
    return _as_named(_endpoint_names(d), _endpoint_moment_vector(d, maximum))
end

# A generic `minimum`/`maximum` over any other composed node would otherwise
# fall through to the `Distributions` fallback, which tries to `iterate` the
# node and throws an opaque `MethodError`. Give the univariate-collapsible
# composers (a `Sequential` chain, a `Choose`) a clear error instead. The
# per-branch `Parallel` methods above and the marginal `Compete` / `Resolve`
# methods are more specific and still win.
function Base.minimum(d::AbstractComposedDistribution)
    throw(
        ArgumentError(
            "minimum(::$(nameof(typeof(d)))) is not defined for this composed " *
                "distribution; take it per-branch (`minimum(event(d, name))`), " *
                "per-step, or on the collapsed `observed_distribution(d)`"
        )
    )
end
function Base.maximum(d::AbstractComposedDistribution)
    throw(
        ArgumentError(
            "maximum(::$(nameof(typeof(d)))) is not defined for this composed " *
                "distribution; take it per-branch (`maximum(event(d, name))`), " *
                "per-step, or on the collapsed `observed_distribution(d)`"
        )
    )
end

# `Resolve` already defines the scalar univariate moment (the marginal
# time-to-resolution, `mean(as_mixture(c))`) in `Resolve.jl`, matching the
# overall semantics; no override needed here.

# A `Choose` has no single layout (the active alternative is data-selected), so a
# whole-tree moment is ill-defined; direct the caller to the chosen alternative.
function mean(::Choose)
    throw(
        ArgumentError(
            "mean(::Choose) needs a selection; take the moment of the chosen " *
                "alternative, e.g. `mean(event(d, :index))`"
        )
    )
end
function var(::Choose)
    throw(
        ArgumentError(
            "var(::Choose) needs a selection; take the moment of the chosen " *
                "alternative, e.g. `var(event(d, :index))`"
        )
    )
end
function std(::Choose)
    throw(
        ArgumentError(
            "std(::Choose) needs a selection; take the moment of the chosen " *
                "alternative, e.g. `std(event(d, :index))`"
        )
    )
end

# --- the overall scalar moment of a univariate-collapsible node -------------
#
# `_overall_moment(d, f)` is the scalar overall moment of a node that collapses
# to a single observed univariate quantity. For independent steps the mean of the
# sum is the sum of means and the variance of the sum is the sum of variances, so
# a `Sequential` is the additive total over its free-delay leaf steps (the moment
# of `observed_distribution(d)`, computed free-delay-transparently). `f` is
# `leaf_mean` or `leaf_var`.
function _overall_moment(d::Sequential, f::F) where {F}
    return sum(_overall_moment(c, f) for c in d.components)
end
_overall_moment(c::Resolve, ::typeof(leaf_mean)) = _one_of_mix_mean(c)
_overall_moment(c::Resolve, ::typeof(leaf_var)) = _one_of_mix_var(c)
# A racing-hazard node collapses to its marginal any-event (min) moment.
_overall_moment(c::Compete, ::typeof(leaf_mean)) = mean(c)
_overall_moment(c::Compete, ::typeof(leaf_var)) = var(c)
# A `Parallel` step inside a chain has several independent endpoints, so the chain
# has no single observed scalar to collapse to (mirroring `observed_distribution`,
# which rejects a `Sequential` whose step is a `Parallel`).
function _overall_moment(::Parallel, ::F) where {F}
    throw(
        ArgumentError(
            "cannot collapse a composer with a Parallel branch to a single overall " *
                "moment; take the moment of each `event(d, name)` branch instead"
        )
    )
end
_overall_moment(leaf, f::F) where {F} = float(f(leaf))

# The per-endpoint moment Vector of a `Parallel`: one overall scalar moment per
# branch endpoint, in branch order. A nested `Parallel` branch contributes each
# of its own endpoints (flattened), so the vector length matches the number of
# independent observed endpoints. A `Sequential`/`Resolve`/leaf branch collapses
# to its single overall scalar via `_overall_moment`.
function _endpoint_moment_vector(d::Parallel, f::F) where {F}
    out = Float64[]
    for branch in d.components
        _append_endpoint_moments!(out, branch, f)
    end
    return out
end

function _append_endpoint_moments!(out, branch::Parallel, f::F) where {F}
    (
        for b in branch.components
            _append_endpoint_moments!(out, b, f)
        end; out
    )
end
function _append_endpoint_moments!(out, branch, f::F) where {F}
    return push!(out, _overall_moment(branch, f))
end

# --- scalar marginal moment of an outcome / value child ---------------------

# The scalar marginal moment of an outcome / value child: a leaf's free-delay
# moment; a `Resolve`'s branch-prob-weighted mixture moment (over its free
# per-outcome moments, seeing through censored leaves, not the censored
# `mean`/`var(Resolve)`); a `Compete`'s marginal any-event moment.
_outcome_scalar_moment(leaf, ::typeof(leaf_mean)) = leaf_mean(leaf)
_outcome_scalar_moment(leaf, ::typeof(leaf_var)) = leaf_var(leaf)
function _outcome_scalar_moment(c::Resolve, ::typeof(leaf_mean))
    return _one_of_mix_mean(c)
end
function _outcome_scalar_moment(c::Resolve, ::typeof(leaf_var))
    return _one_of_mix_var(c)
end
# A racing-hazard outcome's scalar moment is the node's marginal any-event moment.
_outcome_scalar_moment(c::Compete, ::typeof(leaf_mean)) = mean(c)
_outcome_scalar_moment(c::Compete, ::typeof(leaf_var)) = var(c)

# A `Resolve`'s branch-prob-weighted mixture mean / variance, built from the
# free per-outcome moments so it sees through censored leaves (not the censored
# `mean(Resolve)`/`var(Resolve)`, which lower through `as_mixture` and have
# no analytic moment for a censored leaf).
function _one_of_mix_mean(c::Resolve)
    scalar_means = map(d -> _outcome_scalar_moment(d, leaf_mean), c.delays)
    return sum(c.branch_probs .* scalar_means)
end

function _one_of_mix_var(c::Resolve)
    scalar_means = map(d -> _outcome_scalar_moment(d, leaf_mean), c.delays)
    scalar_vars = map(d -> _outcome_scalar_moment(d, leaf_var), c.delays)
    mix_mean = sum(c.branch_probs .* scalar_means)
    second = sum(c.branch_probs .* (scalar_vars .+ scalar_means .^ 2))
    return second - mix_mean^2
end
