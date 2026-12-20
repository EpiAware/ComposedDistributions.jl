# ============================================================================
# Uncertain: a leaf whose parameters are themselves distributions
# ============================================================================
#
# An `Uncertain` leaf pairs a concrete `template` with `specs`: priors (or
# `no_prior()` markers, free with no prior yet) attached to the template's
# free parameters. The user-facing story (the hierarchical
# model, the marginal `rand`, the collapse-by-`update`, the truncation
# push-inside) lives in the docstrings below.
#
# `Uncertain` is the *latent* case of a deferred leaf — a leaf that is not yet a
# concrete distribution but a map to one, delegating silently to a fallback
# until resolved, and guarded by a `has_*` predicate. Its sibling is the
# *observed* case, `Varying` (`varying.jl`): `Varying` maps an observed
# covariate read from a `Context` and is resolved by `instantiate`; `Uncertain`
# maps a latent parameter draw with a prior and is resolved by `rand` (the
# marginal) or collapsed by `update`. The two share the `node_children` guard
# walk (see `has_uncertain` below) and `Varying`'s `instantiate` shares the
# `node_rebuild` reconstruction machinery. Maintenance notes:
#
#   - The specs are priors attached to the template's free parameters, so the
#     leaf protocol treats the uncertainty like a wrapper: `free_leaf` peels to
#     the template's free delay and `rewrap_leaf`/`_update_leaf` rebuild the
#     concrete leaf *without* the specs. Pinning values with `update` therefore
#     collapses the uncertainty by design.
#   - `uncertain_specs` is the routing hook (default `nothing`,
#     introspection.jl); wrapper types forward it exactly like `shared_tag`
#     (`Shared` here, `Truncated` in introspection.jl, the modifiers in the
#     ModifiedDistributions extension).
#   - The one special behaviour is `rand`, which draws the marginal by drawing
#     each spec and rebuilding the concrete leaf through `_uncertain_leaf`. The
#     density and distribution functions (`logpdf`/`pdf`/`cdf`/`logcdf`/
#     `ccdf`/`logccdf`) refuse, because answering at the template's values
#     would be a silently wrong score. `quantile` and the moments report the
#     template's central values. `has_uncertain` (below) checks a whole tree.
#   - `Uncertain` is parameterised on the template's `ValueSupport` (`VS`), not
#     the abstract `ValueSupport` itself: `Distributions.MixtureModel` (built by
#     `Resolve`'s `as_mixture`, so `rand`/`mean`/`var`/`logpdf` on a `Resolve`
#     branch) dispatches on `value_support(eltype(components))`, which has no
#     method for the abstract type. An `Uncertain` branch sitting alongside a
#     differently-typed sibling (the ordinary case) would otherwise widen
#     `collect(c.delays)` to that abstract eltype and crash every `Resolve`
#     verb with a confusing `MethodError`, not just the moments this file
#     otherwise guards.

# A spec value: a prior (any distribution-like leaf), a `pool(...)` group, or
# the `no_prior()` marker (free, no prior chosen yet). Shared by the
# `Uncertain` constructor, `uncertain`'s keyword form and `_merge_leaf` so the
# three accepted kinds cannot drift apart.
# A prior is drawn and scored exactly as a leaf is, so it is admitted on the
# same terms a leaf is (`is_composable`) rather than by subtyping. A
# multivariate composer is excluded: a prior is over ONE scalar parameter, and
# `is_composable` admits composer nodes as well as leaves.
function _is_spec_value(v)
    return v isa Union{Pool, NoPrior} ||
        (
        is_composable(v) &&
            !(v isa AbstractComposedDistribution{Multivariate})
    )
end

@doc raw"""

A leaf distribution whose parameters are themselves distributions.

`Uncertain` pairs a concrete `template` leaf with `specs`, a `NamedTuple`
mapping parameter names (as in [`composed_to_table`](@ref)'s `param` column) to
distributions. A spec entry may itself be an `Uncertain`, so parameter
uncertainty nests. Parameters without a spec stay fixed at the template's
values, and the template's fixed wrapper structure (truncation, censoring) is
carried through every draw via [`free_leaf`](@ref)/[`rewrap_leaf`](@ref).

The generative model is hierarchical:

```math
\theta_j \sim \text{spec}_j, \qquad x \sim D(\theta),
```

with fixed parameters taken from the template. `rand` draws the marginal
(parameters drawn internally). The density and distribution functions
(`logpdf`, `pdf`, `cdf`, `logcdf`, `ccdf`, `logccdf`) refuse with an error: at
the template's values they would not be the marginal, so a score would be
silently wrong. `quantile` and the moments report the template's central
values. Collapse an uncertain leaf to a concrete distribution by pinning its
parameters with [`update`](@ref)`(tree, params)`.

!!! warning \"Only `rand` is marginal\"
    Scoring a raw `Uncertain` leaf is an error. `quantile` and the moments
    `mean`/`var`/`std` report the template's central values, not the
    marginal, so a summary answers \"as if\" its parameters were fixed at the
    template. Check a tree with [`has_uncertain`](@ref), and collapse to
    concrete values first with [`update`](@ref)`(tree, params)`.

# Fields
- `template`: the concrete (possibly wrapped) leaf supplying the family, the
  fixed parameter values, and the fixed wrapper structure.
- `specs`: `NamedTuple` of the uncertain parameters, each value a distribution
  (possibly itself an `Uncertain`).

# See also
- [`uncertain`](@ref): the public constructor.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.
"""
struct Uncertain{VS <: ValueSupport, L, S <: NamedTuple} <:
    UnivariateDistribution{VS}
    "The concrete (possibly wrapped) template leaf: family, fixed parameter
    values, and fixed wrapper structure (truncation / censoring)."
    template::L
    "`NamedTuple` of the uncertain parameters: each key a parameter name of the
    template's free delay, each value a distribution (possibly `Uncertain`)."
    specs::S

    function Uncertain(template::L, specs::S) where {L, S <: NamedTuple}
        template isa Uncertain && throw(
            ArgumentError(
                "the template of an Uncertain must be a concrete " *
                    "distribution; nest uncertainty in the parameter specs " *
                    "instead"
            )
        )
        isempty(specs) && throw(
            ArgumentError(
                "Uncertain needs at least one distribution-valued parameter; " *
                    "use the plain distribution for a fully fixed leaf"
            )
        )
        tvals = params(free_leaf(template))
        all(v -> v isa Real, tvals) || throw(
            ArgumentError(
                "the template of an Uncertain must have scalar " *
                    "parameters; $(template) has composite (non-scalar) " *
                    "parameters $(tvals) (e.g. a Convolved/Difference leaf, " *
                    "whose parameters are its components' own parameter " *
                    "tuples); make an individual component uncertain instead " *
                    "— build the composite from uncertain components, or " *
                    "target one via " *
                    "`update(tree, " *
                    "(leaf = (component_1 = (param = prior,),),))`"
            )
        )
        _check_leaf_param_alignment(free_leaf(template))
        pnames = leaf_param_names(template)
        for (k, v) in pairs(specs)
            k in pnames || throw(
                ArgumentError(
                    "unknown uncertain parameter $(repr(k)); the template " *
                        "$(template) has parameters $(collect(pnames))"
                )
            )
            _is_spec_value(v) || throw(
                ArgumentError(
                    "the spec for $(repr(k)) must be a distribution-like " *
                        "leaf (a distribution over the parameter), a " *
                        "`pool(...)` spec (partial pooling across a group), " *
                        "or `no_prior()` (free, no prior yet); got " *
                        "$(typeof(v))"
                )
            )
        end
        return new{value_support(L), L, S}(template, specs)
    end
end

@doc raw"""

Attach parameter uncertainty to a distribution: parameters that are themselves
distributions, nestable to any depth.

`uncertain` has three forms:

- `uncertain(template; kwargs...)` wraps a concrete `template` leaf so the named
  parameters are drawn from the given distributions rather than fixed. Each
  keyword is a parameter name of the template's free delay (as in
  [`composed_to_table`](@ref)'s `param` column); a distribution value makes that
  parameter uncertain, a `Real` value re-pins it to a new fixed value.
- `uncertain(Family, args...)` (a type, e.g. `Gamma`) takes one positional
  argument per parameter, in the family's constructor order: a
  `UnivariateDistribution` makes that parameter uncertain, a `Real` fixes it.
  The template is the family's default instance with the `Real` slots pinned;
  the uncertain slots are driven by their specs.
- `uncertain(Family; kwargs...)` is the keyword form on the family's
  default-constructed template; every parameter must then be given explicitly.

A spec may itself be an [`uncertain`](@ref) distribution, so hyper-uncertainty
nests. The template may be a wrapped leaf (`truncated(...)`, a censoring
wrapper): the wrapper is fixed structure re-applied to every draw. Apply such
wrappers inside the template. `truncated` is the exception: applied outside it
pushes itself into the template automatically.

The result is a `Distributions.UnivariateDistribution` and composes as a leaf
everywhere ([`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
[`compete`](@ref), [`choose`](@ref), [`shared`](@ref)): `rand` draws the
marginal, and [`update`](@ref)`(tree, params)` collapses an uncertain leaf to
its concrete template. In [`composed_to_table`](@ref) an uncertain parameter's
spec rides the row's `prior` column.

!!! warning \"Only `rand` is marginal\"
    Scoring the result is an error until it is resolved. `quantile` and the
    moments `mean`/`var`/`std` report the template's central values, not the
    marginal. Check a tree with [`has_uncertain`](@ref) before assuming it is
    fully concrete.

A `template` whose parameters are themselves composite (e.g. a `Convolved`/
`Difference` node from the ConvolvedDistributions interop, whose parameters
are its components' own parameter tuples rather than scalars) is refused with
an informative `ArgumentError`: attach uncertainty to an individual component
instead, either by building the composite from uncertain components or by
targeting one through [`update`](@ref) at its `component_i` path (that interop
sees through a composite leaf to its component parameters).

# Arguments
- `template`: the concrete (possibly wrapped) leaf distribution, or a
  distribution type (e.g. `Gamma`).
- `args...`: for the positional family form, one value per parameter (a
  distribution for an uncertain parameter, a `Real` for a fixed one).

# Keyword Arguments
- `kwargs...`: parameter name `=` spec pairs. A distribution spec makes the
  parameter uncertain; a `Real` re-pins the template's fixed value.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A literature-reported Gamma delay with an uncertain alpha.
u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
rand(u)

# The positional family form: alpha uncertain, theta fixed at 1.0.
uncertain(Gamma, LogNormal(log(2.0), 0.2), 1.0)

# Nested: the alpha's prior location is itself uncertain.
uncertain(Gamma(2.0, 1.0);
    alpha = uncertain(LogNormal(log(2.0), 0.2); mu = Normal(log(2.0), 0.1)))

# output

Uncertain distribution
Parameters:
  template = Gamma(2.0, 1.0)
  specs    = (alpha = uncertain(LogNormal(0.6931471805599453, 0.2); mu = Normal(0.6931471805599453, 0.1)),)
```

# See also
- [`Uncertain`](@ref): the wrapper type.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.
"""
function uncertain(template; kwargs...)
    nt = values(kwargs)
    pnames = leaf_param_names(template)
    for (k, v) in pairs(nt)
        k in pnames || throw(
            ArgumentError(
                "unknown parameter $(repr(k)) for $(template); expected " *
                    "one of $(collect(pnames))"
            )
        )
        v isa Real || _is_spec_value(v) ||
            throw(
            ArgumentError(
                "the value for $(repr(k)) must be a Real (a fixed value), " *
                    "a distribution-like leaf (an uncertain parameter), a " *
                    "`pool(...)` spec (partial pooling), or `no_prior()` " *
                    "(free, no prior yet); got $(typeof(v))"
            )
        )
    end
    spec_keys = Tuple(k for (k, v) in pairs(nt) if _is_spec_value(v))
    specs = NamedTuple{spec_keys}(Tuple(nt[k] for k in spec_keys))
    fixed_keys = Tuple(k for (k, v) in pairs(nt) if v isa Real)
    pinned = if isempty(fixed_keys)
        template
    else
        tvals = params(free_leaf(template))
        extras = extra_leaf_params(template)
        newvals = ntuple(length(pnames)) do i
            p = pnames[i]
            # A native parameter reads its current value positionally from
            # `tvals`; an extra (modifier-owned) parameter reads its current
            # value from the extra map, since `tvals` holds only native params.
            if p in fixed_keys
                nt[p]
            elseif i <= length(tvals)
                tvals[i]
            else
                extras[p].value
            end
        end
        _update_leaf(template, newvals)
    end
    return Uncertain(pinned, specs)
end

# The positional family form: one argument per parameter, in the family's
# constructor order. A `UnivariateDistribution` argument makes that positional
# parameter uncertain, a `Real` fixes it. The family's default instance supplies
# a valid concrete placeholder for the uncertain slots (the specs then drive the
# draws), and the `Real` slots re-pin it, so this reduces to the keyword form.
function uncertain(::Type{D}, arg1, args...) where {D}
    probe = try
        D()
    catch
        throw(
            ArgumentError(
                "$(D) has no default template; pass a concrete template " *
                    "instead, e.g. uncertain($(nameof(D))(...); ...)"
            )
        )
    end
    positional = (arg1, args...)
    pnames = leaf_param_names(probe)
    length(positional) == length(pnames) || throw(
        ArgumentError(
            "uncertain($(nameof(D)), ...) needs one positional argument per " *
                "parameter; $(D) has parameters $(collect(pnames)) but got " *
                "$(length(positional)) argument(s)"
        )
    )
    kwargs = NamedTuple{pnames}(positional)
    return uncertain(probe; kwargs...)
end

function uncertain(::Type{D}; kwargs...) where {D}
    probe = try
        D()
    catch
        throw(
            ArgumentError(
                "$(D) has no default template; pass a concrete template " *
                    "instead, e.g. uncertain($(nameof(D))(...); ...)"
            )
        )
    end
    nt = values(kwargs)
    pnames = leaf_param_names(probe)
    for n in pnames
        haskey(nt, n) || throw(
            ArgumentError(
                "uncertain($(nameof(D)); ...) needs every parameter " *
                    "given explicitly; missing $(repr(n)) (expected " *
                    "$(collect(pnames)))"
            )
        )
    end
    return uncertain(probe; kwargs...)
end

# --- uncertain(tree, ...): the promotion verb over an existing tree ---------
#
# The three constructor forms above build a new leaf; these three build a new
# tree with one or more of an already-built tree's free parameters promoted
# to uncertain. They dispatch on `AbstractComposedDistribution` (not a
# `Union{Sequential, Parallel, AbstractOneOf, Choose}` of the composer node
# types): `AbstractOneOf` (`Resolve`/`Compete`) is itself a
# `UnivariateDistribution` (the univariate arm of the composer hierarchy, see
# `Resolve.jl`), so it is also a candidate for the leaf-construction method
# above; dispatching on the single abstract root gives Julia a clean subtype
# chain (`AbstractComposedDistribution <: UnivariateDistribution` for that
# arm) to resolve unambiguously in favour of promotion, where a bespoke Union
# would not reliably out-specify `UnivariateDistribution`.
#
# The underlying mechanism is the same as `update`'s existing merge mode
# (`_update(d, params, params, true)`, the same dotted-path/`Shared`-tag
# routing `_merge_leaf` already implements) — `uncertain` is the
# intention-revealing spelling for the promotion case, not a new mechanism.
# `update(tree, nt)` with a distribution value works too (it is not
# deprecated): a caller building `nt` programmatically, not
# knowing upfront whether an entry will be a prior or a plain number, keeps
# using `update`'s auto-detection; a caller who already knows this call
# promotes something reaches for `uncertain` instead, and gets a loud error
# if it turns out to promote nothing.

@doc raw"""

Promote one or more of an existing tree's free parameters to uncertain.

`uncertain(tree, params)` / `uncertain(tree; kwargs...)` apply `params` (or
the keywords, packed the same way) through the same dotted/nested targeting
[`update`](@ref) uses — a `Shared` tag routes through its tag, a nested edge
targets a descendant node — but restricted to calls that introduce or extend
at least one spec. A distribution or [`no_prior`](@ref)`()` value promotes
that parameter (replacing any spec already there — promoting an
already-uncertain parameter *replaces* its spec; it does not nest a
hyperprior); a `Real` value alongside it re-pins a sibling parameter in the
same call without itself becoming uncertain. A call with no spec anywhere is
refused: use [`update`](@ref) for a purely concrete edit.

`uncertain(tree)` (no `params`) marks every currently-fixed free parameter
[`no_prior`](@ref)`()` — free, no prior chosen yet — including a
[`Resolve`](@ref)'s branch-probability simplex. ComposedDistributions does not
choose a prior (that is DistributionsInference.jl's job): attach one
afterwards with a targeted `uncertain(tree; param = prior, ...)` call, or by
editing `composed_to_table(tree)`'s `prior` column and calling
`update(tree, table)`.

This is the preferred way to write a promotion: `update(tree, nt)` still
accepts the identical spec-valued `nt` directly (unchanged), for a call site
that assembles `nt` programmatically without knowing in advance whether it
promotes anything.

# Arguments
- `tree`: the composed distribution to promote parameters of.
- `params`: a nested `NamedTuple`, dotted/nested like [`update`](@ref)'s
  `params`, with at least one spec-valued entry.

# Keyword Arguments
- `kwargs...`: the same targeting, as keywords (`onset_admit = (alpha = ...,)`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))

# Targeted promotion: only onset_admit.alpha becomes uncertain.
u = uncertain(tree; onset_admit = (alpha = LogNormal(log(2.0), 0.2),))
has_uncertain(u)

# Mark every free parameter estimated, no prior chosen yet.
everything = uncertain(tree)
composed_to_table(everything).prior

# output

9-element Vector{Any}:
 nothing
 nothing
 nothing
 no_prior()
 no_prior()
 nothing
 nothing
 no_prior()
 no_prior()
```

# See also
- [`update`](@ref): the underlying mechanism (merge mode) this promotes
  through; also the concrete-set / node-replacement / flat-vector / table /
  chain verb.
- [`Uncertain`](@ref): the leaf type a promoted parameter's spec builds.
- [`no_prior`](@ref): the marker `uncertain(tree)` (bare) applies.
- [`has_uncertain`](@ref): check whether any promotion remains unresolved.
"""
function uncertain(d::AbstractComposedDistribution, params::NamedTuple)
    _has_distribution_value(params) || throw(
        ArgumentError(
            "uncertain(tree, params) needs at least one spec-valued " *
                "parameter (a distribution or no_prior()); use update(tree, " *
                "params) to set concrete values"
        )
    )
    return _update(d, params, params, Val(true))
end

function uncertain(d::AbstractComposedDistribution; kwargs...)
    isempty(kwargs) || return uncertain(d, values(kwargs))
    nt = _estimate_all(d)
    isempty(nt) && return d
    return uncertain(d, nt)
end

# --- the leaf-protocol hooks -------------------------------------------------
#
# The specs are priors attached to the template's free parameters, so the
# prior/params interface sees through an `Uncertain` exactly like a fixed
# wrapper: `free_leaf` peels to the template's free delay (its parameters *are*
# the leaf's free parameters), and `rewrap_leaf` re-applies the template's
# fixed wrapper structure around a rebuilt delay *without* the uncertainty —
# pinning definite values (an `update` from fitted draws) collapses the
# uncertain leaf to its concrete distribution.

inner_dist(d::Uncertain) = d.template
# One layer of the shared `get_dist` unwrap protocol; the
# occurrence probability is the template's (its parameters only move delays).
get_dist(d::Uncertain) = d.template
occurrence_probability(d::Uncertain) = occurrence_probability(d.template)
panel_breaks(d::Uncertain) = panel_breaks(d.template)
rewrap_leaf(d::Uncertain, inner) = rewrap_leaf(d.template, inner)

# `Uncertain` is a wrapper layer of its own in `composed_to_table`, peeling to
# the template's layers through `inner_dist` above; it has no attributes of
# its own (its specs already ride the `:param` rows' `prior` column, so the
# default empty `node_attributes` is right and needs no override).

# A modifier-owned extra parameter (e.g. a thinned template's `:thin` factor)
# survives an uncertain leaf, so `composed_to_table` still surfaces it
# (forwarded via `inner_dist(::Uncertain)`). There is no
# `set_extra_leaf_params(::Uncertain)`: `rewrap_leaf` strips the uncertainty, so
# the setter always runs on the rebuilt concrete leaf, not on the `Uncertain`.

# A shared tag survives an uncertain leaf (a `shared(:inc, uncertain(...))`
# is tagged outside, but forward for robustness when nested the other way).
shared_tag(d::Uncertain) = shared_tag(d.template)

# The uncertain-spec protocol hook (default `nothing` in introspection.jl):
# an `Uncertain` reports its own specs, and the known wrapper leaves forward so
# a wrapped uncertain leaf still exposes them to `composed_to_table`'s prior
# column. (Extension wrapper types add their own forwarding methods.)
uncertain_specs(d::Uncertain) = d.specs
uncertain_specs(d::Shared) = uncertain_specs(d.dist)

# --- merge mode: `update` introduces or extends uncertainty ------------------
#
# `_merge_leaf` folds a (possibly partial) NamedTuple of specs/values into a
# leaf: a spec value (a distribution, `pool(...)`, or `no_prior()`) makes that
# parameter uncertain, a `Real` value pins it (collapsing any existing spec),
# and an absent parameter keeps the leaf's current spec or fixed value. This
# is the object-level spelling of "spec in the slot = estimate, value = fix":
# `update` with spec values is the targeted way to make parameters uncertain,
# and bare `uncertain(tree)` promotes a whole tree to uncertainty over its
# free parameters with the `no_prior()` marker (the explicit
# estimate-everything escape hatch, no prior guessed). Called from the leaf
# `_update` in merge mode; the methods live here (not introspection.jl) so
# they can dispatch on `Shared`/`Uncertain`.
# Shared stays outermost so its tag keeps routing; `Uncertain` wraps the
# concrete (possibly `Truncated`) template so its `ValueSupport` stays concrete
# (see the parameterisation note above).

# Shared stays outermost: peel the tag, merge the inner leaf, re-apply the tag.
function _merge_leaf(leaf::Shared{tag}, updates::NamedTuple) where {tag}
    return Shared{tag}(_merge_leaf(leaf.dist, updates))
end

function _merge_leaf(leaf, updates::NamedTuple)
    pnames = leaf_param_names(leaf)
    _check_merge_keys(updates, pnames, nameof(typeof(leaf)))
    tvals = params(free_leaf(leaf))
    extras = extra_leaf_params(leaf)
    existing = uncertain_specs(leaf)
    # Re-pin the fixed value at any `Real` update; keep the current value else.
    # A native parameter's current value comes from `tvals` positionally; an
    # extra (modifier-owned) parameter's from the extra map (`tvals` holds only
    # native params, so an extra index would overrun it).
    new_vals = ntuple(length(pnames)) do i
        p = pnames[i]
        if haskey(updates, p) && updates[p] isa Real
            updates[p]
        elseif i <= length(tvals)
            tvals[i]
        else
            extras[p].value
        end
    end
    new_template = _update_leaf(leaf, new_vals)
    # The new specs: a distribution update wins, a `Real` drops the spec, else
    # keep any existing spec.
    names = Symbol[]
    vals = Any[]
    for p in pnames
        if haskey(updates, p) && _is_spec_value(updates[p])
            push!(names, p)
            push!(vals, updates[p])
        elseif haskey(updates, p) && updates[p] isa Real
            # pinned: collapses any existing spec, so no entry.
        elseif existing !== nothing && haskey(existing, p)
            push!(names, p)
            push!(vals, existing[p])
        end
    end
    isempty(names) && return new_template
    return Uncertain(new_template, NamedTuple{Tuple(names)}(Tuple(vals)))
end

# --- the univariate surface: delegate to the template ------------------------
#
# Support, `quantile` and the moments are answered at the template's (central)
# parameter values; they are not the marginal, which integrates over the
# parameter draws. The density and distribution functions refuse (below).
# `rand` is the one method that draws the marginal, and `update` collapses to a
# concrete leaf.

# The uncertainty does not change the draw's element type.
Base.eltype(::Type{<:Uncertain{VS, L}}) where {VS, L} = eltype(L)

params(d::Uncertain) = params(d.template)
minimum(d::Uncertain) = minimum(d.template)
maximum(d::Uncertain) = maximum(d.template)
insupport(d::Uncertain, x::Real) = insupport(d.template, x)

# Scoring an unresolved uncertain leaf would silently use the template's
# values rather than the marginal, so the density and distribution functions
# refuse. A fit resolves each uncertain parameter to a draw first (`update` or
# `unflatten`), which leaves a concrete leaf.
@noinline function _unresolved_uncertain_error(d::Uncertain, f::Symbol)
    throw(
        ArgumentError(
            "$f of an unresolved uncertain leaf (uncertain parameters " *
                "$(collect(keys(d.specs)))) would use the template's values, " *
                "not the marginal. Resolve it first, e.g. " *
                "`update(tree, unflatten(tree, θ))`, or `rand` to draw from " *
                "the marginal."
        )
    )
end
logpdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :logpdf)
pdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :pdf)
cdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :cdf)
logcdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :logcdf)
ccdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :ccdf)
logccdf(d::Uncertain, ::Real) = _unresolved_uncertain_error(d, :logccdf)
quantile(d::Uncertain, q::Real) = quantile(d.template, q)

mean(d::Uncertain) = mean(d.template)
var(d::Uncertain) = var(d.template)
std(d::Uncertain) = std(d.template)

sampler(d::Uncertain) = d

@doc """

Draw the marginal of an uncertain distribution: draw every uncertain parameter
from its spec (recursively, so a nested `Uncertain` spec draws via its own
`rand`), rebuild the concrete leaf (fixed wrapper structure re-applied), then
draw the value. Each call draws a fresh parameter set, so repeated draws are iid
from the marginal.

A parameter still marked [`no_prior`](@ref)`()` (free, no prior chosen yet)
has nothing to draw from, so `rand` refuses eagerly, naming every such
parameter, rather than failing deep inside the draw with a confusing
`MethodError`.

See also: [`Uncertain`](@ref), [`update`](@ref), [`no_prior`](@ref)
"""
function Base.rand(rng::AbstractRNG, d::Uncertain)
    unresolved = Tuple(k for (k, v) in pairs(d.specs) if v isa NoPrior)
    isempty(unresolved) || throw(
        ArgumentError(
            "cannot draw from $(d): $(join(unresolved, ", ")) " *
                (length(unresolved) == 1 ? "is" : "are") *
                " marked no_prior() " *
                "(free, no prior chosen yet); attach a prior with " *
                "uncertain(tree; param = prior, ...) or update(tree, table) " *
                "before drawing, or collapse first with update(tree, params)"
        )
    )
    return rand(
        rng, _uncertain_leaf(
            d.template,
            map(spec -> rand(rng, spec), d.specs)
        )
    )
end

# Rebuild the concrete leaf implied by drawn scalar parameter values: the
# template's values overridden at each spec'd name by the draw, rebuilt through
# the `free_leaf`/`rewrap_leaf` protocol so the fixed wrapper structure carries
# through. Reused by `rand` (and available for a hand-written two-stage draw).
function _uncertain_leaf(template, drawn::NamedTuple)
    pnames = leaf_param_names(template)
    tvals = params(free_leaf(template))
    extras = extra_leaf_params(template)
    # A native parameter's fallback is its current value in `tvals`; an extra
    # (modifier-owned) parameter's is its stored value in the extra map, since
    # `tvals` holds only the native params and would overrun on an extra index.
    newvals = ntuple(length(pnames)) do i
        p = pnames[i]
        if haskey(drawn, p)
            drawn[p]
        elseif i <= length(tvals)
            tvals[i]
        else
            extras[p].value
        end
    end
    return _update_leaf(template, newvals)
end

@doc """

Print an [`Uncertain`](@ref) leaf as its constructor form: the template and
the `name = spec` pairs.

See also: [`uncertain`](@ref)
"""
function Base.show(io::IO, d::Uncertain)
    specs = join(("$(k) = $(v)" for (k, v) in pairs(d.specs)), ", ")
    print(io, "uncertain(", _leaf_label(d.template), "; ", specs, ")")
    return nothing
end

# Structural equality/hash (the composers' equality.jl loads before this type
# exists, so the methods live here): same template, same specs.
Base.:(==)(a::Uncertain, b::Uncertain) = a.template == b.template &&
    a.specs == b.specs
Base.hash(d::Uncertain, h::UInt) = hash(
    d.specs, hash(
        d.template,
        hash(:Uncertain, h)
    )
)

# --- truncation pushes inside ------------------------------------------------
#
# The eager `truncated` constructor computes the wrapped distribution's cdf at
# the bounds. Truncating an uncertain distribution instead truncates the
# template, so every draw is from the truncated concrete distribution — the
# conditional (per-parameter-draw) semantics an observation model needs — and
# `Truncated{Uncertain}` never exists. The method set mirrors the upstream
# `truncated` signatures, so both the positional and `lower =`/`upper =` keyword
# forms route here.

function Distributions.truncated(
        d::Uncertain, lower::T,
        upper::T
    ) where {T <: Real}
    return Uncertain(truncated(d.template, lower, upper), d.specs)
end
function Distributions.truncated(d::Uncertain, lower::Real, ::Nothing)
    return Uncertain(truncated(d.template, lower, nothing), d.specs)
end
function Distributions.truncated(d::Uncertain, ::Nothing, upper::Real)
    return Uncertain(truncated(d.template, nothing, upper), d.specs)
end
Distributions.truncated(d::Uncertain, ::Nothing, ::Nothing) = d

# --- has-uncertainty predicate ----------------------------------------------

# The composer nodes recurse through the shared `node_children` accessor,
# mirroring `has_varying` (the two deferred-leaf guards share one walk); the
# leaf base case reports a spec via the `uncertain_specs` routing hook.
# Structural dispatch against the public `AbstractComposedDistribution` root,
# not a closed list of the built-in types (`has_varying` in `varying.jl`
# mirrors this exactly, including the `Multivariate`/`AbstractOneOf` split
# that keeps the two methods below from colliding on a univariate one_of node).

@doc """

Whether a composed distribution still contains an [`Uncertain`](@ref) leaf.

An `Uncertain` leaf refuses to be scored until it is collapsed with
[`update`](@ref)`(tree, params)`, while `quantile` and the moments report the
template's central values rather than the marginal. Check a tree with this
predicate before summarising it or handing it to a fit:

```julia
collapsed = update(tree, fitted_params)
@assert !has_uncertain(collapsed)   # catch a forgotten update before scoring
logpdf(collapsed, x)
```

`has_uncertain` walks the tree (through `Sequential`/`Parallel`/`Choose`/the
one_of composers, and through wrapper leaves via the `uncertain_specs` routing
hook so a `shared`/modifier-wrapped uncertain leaf is still seen) and returns
`true` as soon as any leaf carries a spec; a fully collapsed tree returns
`false`.

# Arguments
- `d`: the composed distribution, node, or leaf to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
tree = compose((onset_admit = u, admit_death = LogNormal(0.5, 0.4)))
has_uncertain(tree)   # an uncertain leaf remains

collapsed = update(tree, (onset_admit = (alpha = 3.0, theta = 1.5),
    admit_death = (mu = 0.7, sigma = 0.5)))
has_uncertain(collapsed)   # resolved: false

# output

false
```

# See also
- [`Uncertain`](@ref), [`uncertain`](@ref): the leaf and its constructor.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.
- [`has_varying`](@ref): the same guard for the observed (varying) case.
"""
function has_uncertain(d::AbstractComposedDistribution{Multivariate})
    return any(has_uncertain, node_children(d))
end
has_uncertain(d::AbstractOneOf) = any(has_uncertain, node_children(d))
# A `Resolve` is also uncertain when its branch probabilities carry an attached
# simplex prior (a node-level uncertain parameter, not a leaf), so a tree with
# an uncertain branch-probability simplex but fully fixed delays is still seen.
function has_uncertain(c::Resolve)
    return c.branch_prob_prior !== nothing || any(has_uncertain, c.delays)
end
has_uncertain(leaf) = uncertain_specs(leaf) !== nothing
