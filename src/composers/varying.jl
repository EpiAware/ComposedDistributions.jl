# Non-stationarity (a delay that changes with calendar time, a stratum, a
# region) is modelled here by generalising the leaf rather than adding a new
# composer verb; see the [`Varying`](@ref) and [`instantiate`](@ref)
# docstrings below.
#
# `Varying` is one of two deferred leaf types: a leaf that is not yet a concrete
# distribution but a map to one, which has no density, moments or draws of its
# own until it is resolved. The two cases differ only in what indexes the map
# and who fills the slot:
#
#   - `Varying` (here) maps an *observed* covariate (time, stratum) read from a
#     `Context`; resolved by `instantiate(tree, ctx)` looking the covariate up.
#   - `Uncertain` (`Uncertain.jl`) maps a *latent* parameter draw with a prior;
#     resolved by `rand` (the marginal) or collapsed by `update`.
#
# They share one resolution machinery: `instantiate` rebuilds through the same
# `node_children` / `node_rebuild` walk that `update`'s value collapse and
# `structural_edits.jl`'s path edits use, rather than hand-rolling its own tree
# walk.
# A leaf can be both (a time-varying delay whose per-level parameter is itself
# `uncertain`): `instantiate` resolves the covariate and yields an `uncertain`
# leaf the estimation layer then reads as latent.

# --- the per-record / per-step context -------------------------------------

@doc """

Supertype of the covariate contexts a composed tree is resolved against.

A subtype carries the covariates a [`Varying`](@ref) leaf reads. [`Context`](@ref)
is the concrete open-`NamedTuple` implementation; the abstract type is what the
`uncertain distributions` work can extend with its own sampled-parameter
context. [`instantiate`](@ref) dispatches on `AbstractContext`.

# See also
- [`Context`](@ref): the concrete covariate bag.
- [`instantiate`](@ref): resolves a tree against a context.
"""
abstract type AbstractContext end

@doc """

The covariate context a [`Varying`](@ref) leaf is resolved against.

A `Context` is an open bag of covariates (a `NamedTuple`) — calendar `time`, a
`region`/`stratum`, or (for the uncertain-distributions work) sampled parameter
values. [`instantiate`](@ref) reads the covariate a leaf names from it. Build one
with keyword covariates. It is open (rather than a fixed `time` field) so it can
also carry the uncertain-distributions work's sampled parameters.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: Context

ctx = Context(time = 4.0)
ctx.covariates.time

# output

4.0
```

# See also
- [`instantiate`](@ref): resolve a tree/leaf against a context.
- [`Varying`](@ref): the context-indexed leaf.
"""
struct Context{NT <: NamedTuple} <: AbstractContext
    "The covariates keyed by name (`time`, `region`, sampled params, ...)."
    covariates::NT
end

Context(; covariates...) = Context(NamedTuple(covariates))

# Fetch a named covariate, with a clear error naming what was asked for and what
# the context actually carries (a missing covariate is a caller mistake, not a
# silent fallback).
function _covariate(ctx::Context, name::Symbol)
    nt = ctx.covariates
    return _covariate_named(ctx, name, keys(nt), values(nt))
end

# The value under `name`, by recursion so that the covariates are not boxed.
_covariate_named(ctx, name, ::Tuple{}, ::Tuple{}) =
    _throw_missing_covariate(ctx, name)
function _covariate_named(ctx, name, ks::Tuple, vs::Tuple)
    first(ks) === name && return first(vs)
    return _covariate_named(ctx, name, Base.tail(ks), Base.tail(vs))
end

@noinline function _throw_missing_covariate(ctx::Context, name::Symbol)
    ks = keys(ctx.covariates)
    near = _closest_key(name, ks)
    throw(
        ArgumentError(
            "context has no covariate $(repr(name)); it carries " *
                "$(collect(ks))" *
                (near === nothing ? "" : ". Did you mean $(repr(near))?")
        )
    )
end

# Whether a context carries a named covariate. The `Choose`-on-the-seam path
# uses this to decide select-vs-resolve-all; a custom `AbstractContext` extends
# it.
_has_covariate(ctx::Context, name::Symbol) = haskey(ctx.covariates, name)

@doc """

Add or override covariates on a [`Context`](@ref), returning a new context.

`with_covariates(ctx; kwargs...)` is how the sampling layer of the *uncertain
distributions* work threads its *latent* index into the same covariate channel
an *observed* covariate uses: starting from a per-record observed context (calendar
`time`,
`region`), it adds the parameter values it has sampled
(`with_covariates(ctx; inc_shape = θ)`), and a [`Varying`](@ref) leaf keyed on
that name resolves against them exactly as a time-varying leaf resolves against
`time`. Observed and latent indices are the same covariate channel; the only
difference is who fills the slot — the data, or the sampler.

The context is one shared bag keyed by bare name, so two components that pick
the same name would collide. `with_covariates` therefore only adds names: a name
the context already carries is an error. Re-bind an existing covariate with
[`rebind_covariates`](@ref).

# Arguments
- `ctx`: the [`Context`](@ref) to extend.

# Keyword Arguments
- `covariates...`: new covariate `name = value` pairs to add.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: Context, with_covariates

base = Context(time = 4.0)                       # observed covariates
drawn = with_covariates(base; inc_shape = 2.3)   # sampler adds a latent param
(drawn.covariates.time, drawn.covariates.inc_shape)

# output

(4.0, 2.3)
```

# See also
- [`rebind_covariates`](@ref): change covariates the context already carries.
- [`Context`](@ref), [`instantiate`](@ref), [`Varying`](@ref).
"""
function with_covariates(ctx::Context; covariates...)
    new = NamedTuple(covariates)
    _check_new_covariates(keys(ctx.covariates), keys(new))
    return Context(merge(ctx.covariates, new))
end

function _check_new_covariates(have::Tuple, adding::Tuple)
    for k in adding
        k in have && _throw_covariate_overwrite(k)
    end
    return nothing
end

@noinline function _throw_covariate_overwrite(k::Symbol)
    throw(
        ArgumentError(
            "the context already carries covariate $(repr(k)); " *
                "with_covariates only adds new covariates. Use " *
                "rebind_covariates to change an existing one"
        )
    )
end

@doc """

Change covariates a [`Context`](@ref) already carries, returning a new context.

This is the explicit update for a shared covariate that is meant to be
re-bound, such as a sampler writing a new latent value into a covariate it
added earlier. Every name must already be in the context: a name it does not
carry is an error, which catches a misspelled covariate. Add new covariates
with [`with_covariates`](@ref).

# Arguments
- `ctx`: the [`Context`](@ref) to update.

# Keyword Arguments
- `covariates...`: covariate `name = value` pairs, each already in `ctx`.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: Context, rebind_covariates

ctx = Context(time = 4.0, inc_shape = 2.3)
rebind_covariates(ctx; inc_shape = 2.5).covariates

# output

(time = 4.0, inc_shape = 2.5)
```

# See also
- [`with_covariates`](@ref): add new covariates.
- [`Context`](@ref), [`Varying`](@ref).
"""
function rebind_covariates(ctx::Context; covariates...)
    new = NamedTuple(covariates)
    for k in keys(new)
        haskey(ctx.covariates, k) || _throw_missing_covariate(ctx, k)
    end
    return Context(merge(ctx.covariates, new))
end

# --- the Varying leaf -------------------------------------------------------

@doc """

A context-indexed leaf: a delay whose distribution varies with a covariate.

`Varying` holds a map `f` from a covariate value to a `UnivariateDistribution`
(e.g. `t -> Gamma(alpha(t), theta)`), the `covariate` name it reads from a
[`Context`](@ref) (default `:time`), and a `reference` distribution, which
gives the leaf its parameters and event names. It drops into
[`Sequential`](@ref), [`Parallel`](@ref) and [`compose`](@ref) as an ordinary
leaf.

[`instantiate`](@ref)`(leaf; time = 4.0)` returns `f(4.0)`. Resolve a whole tree
this way, then score, sample or convolve the concrete result. Doing so with the
leaf unresolved is an error.

[`composed_to_table`](@ref) and [`update`](@ref) read the parameters of the
`reference`. The coefficients of `f` are not parameters of the tree; see
[`varying`](@ref) for how to estimate them.

# Fields
- `f`: map from a covariate value to a `UnivariateDistribution`.
- `covariate`: the [`Context`](@ref) field name to read (`Symbol`, default `:time`).
- `reference`: a distribution of the shape `f` gives.

# See also
- [`varying`](@ref): friendly constructor.
- [`instantiate`](@ref): resolves the leaf against a context.
- [`Context`](@ref): the covariate bag.
"""
struct Varying{F, D} <: UnivariateDistribution{Continuous}
    "Map from a covariate value to a `UnivariateDistribution`."
    f::F
    "The `Context` field name this leaf reads (default `:time`)."
    covariate::Symbol
    "A distribution of the shape `f` gives."
    reference::D
end
# A type such as `Dirac` is held as itself, so that what it gives is inferred.
Varying(f::Type{T}, covariate::Symbol, reference::D) where {T, D} =
    Varying{Type{T}, D}(f, covariate, reference)

@doc """

Build a [`Varying`](@ref) context-indexed leaf.

`varying(f; covariate = :time, reference = f(0.0))` wraps a map `f` (a covariate
value to a `UnivariateDistribution`) as a leaf that varies with the named
`covariate`. The `reference` distribution gives the leaf its parameters
and event names. It is never scored or drawn from. It defaults to `f(0.0)`,
which suits a `:time` covariate, or to `f(1)` for `covariate = :group`, the
group of an individual in [`branching`](@ref). Pass one for a covariate that is
not a number.

# Arguments
- `f`: map from a covariate value to a `UnivariateDistribution`.

# Keyword Arguments
- `covariate`: the [`Context`](@ref) field name to read (default `:time`).
- `reference`: a distribution of the shape `f` gives (default `f(0.0)`, or
  `f(1)` for `covariate = :group`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

# An onset->admit delay whose mean shortens over calendar time.
d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t); covariate = :time)
mean(instantiate(d; time = 5.0)) # the delay at t = 5

# output

3.0
```

To estimate the coefficients of `f`, build the tree from them inside the model,
so the map uses the values being fitted.

```jldoctest
using ComposedDistributions, Distributions

function loglik(slope)
    tree = sequential(
        :onset_admit => varying(t -> Gamma(2.0, exp(slope * t))),
        :admit_death => Gamma(1.5, 1.0)
    )
    return logpdf(instantiate(tree; time = 5.0), [2.0, 1.0])
end
round(loglik(0.1); digits = 3)

# output

-2.399
```

# See also
- [`Varying`](@ref): the leaf type.
- [`instantiate`](@ref): resolve against a context.
"""
Base.@constprop :aggressive function varying(
        f; covariate::Symbol = :time,
        reference = covariate === :group ? f(1) : f(0.0)
    )
    _is_leaf_value(reference) || throw(
        ArgumentError(
            "varying `reference` must be a distribution-like leaf; got " *
                "$(typeof(reference))"
        )
    )
    covariate === :group &&
        return Varying(_GroupMap(f), covariate, _as_leaf(reference))
    return Varying(f, covariate, _as_leaf(reference))
end
# The law at a value of the covariate. A number is a fixed step, as elsewhere.
_law_at_value(d::Varying, x) = _as_leaf(d.f(x))
# The map of a leaf that reads the group of an individual. Its type tells it
# from other leaves, so that `branching` can settle the group alone and the type
# of the result is known.
struct _GroupMap{F}
    f::F
end
(m::_GroupMap)(g) = m.f(g)

@doc """

Build a covariate-threshold [`Varying`](@ref) node: one subtree below a
covariate value, another at or above it.

`threshold(covariate, cutoff; below, above)` is the common activation shape
(a regime that switches at a given index value) as one call rather than a
hand-written `varying` map. Right-continuous at `cutoff`, matching the rest
of the ecosystem's step-function convention: `below` applies for a
covariate strictly less than `cutoff`, `above` for a covariate at or past
it. `below` and `above` may themselves be composite nodes (a `Resolve`/
`Compete`), since `threshold` builds on [`varying`](@ref).

# Arguments
- `covariate`: the [`Context`](@ref) field name to read.
- `cutoff`: the switching value; `above` applies at or past it.

# Keyword Arguments
- `below`: the subtree used for a covariate strictly less than `cutoff`.
- `above`: the subtree used for a covariate at or past `cutoff`.
- `reference`: a distribution of the same shape (default `below`).

# Examples
```julia
using ComposedDistributions, Distributions

sw = threshold(:x, 10.0; below = Gamma(2.0, 1.0), above = Gamma(2.0, 3.0))
instantiate(sw; x = 5.0)    # the `below` subtree
instantiate(sw; x = 15.0)   # the `above` subtree
```

# See also
- [`varying`](@ref): the general covariate-indexed map this specialises.
"""
function threshold(
        covariate::Symbol, cutoff::Real;
        below, above, reference = below
    )
    return varying(x -> x < cutoff ? below : above; covariate, reference)
end

# --- the univariate surface --------------------------------------------------
#
# The parameters are the reference's. Nothing else has an answer until the
# covariate is known. That includes the support, which a survival before it
# would read in place of the law.
params(d::Varying) = params(d.reference)
_point_mass(d::Varying) = _point_mass(d.reference)

@noinline function _unresolved_varying_error(d, f)
    names = sort!(collect(keys(required_covariates(d))))
    throw(
        ArgumentError(
            "$f of a varying leaf needs its covariate, " *
                "$(join(map(repr, names), ", ")). Resolve it first, e.g. " *
                "`instantiate(tree; $(first(names)) = value)`."
        )
    )
end
for f in (
        :logpdf, :pdf, :cdf, :logcdf, :ccdf, :logccdf, :quantile, :insupport,
    )
    @eval $f(d::Varying, ::Real) = _unresolved_varying_error(d, $f)
end
for f in (:mean, :var, :std, :minimum, :maximum, :probs)
    @eval $f(d::Varying) = _unresolved_varying_error(d, $f)
end
logpdf(d::Varying, ::NamedTuple) = _unresolved_varying_error(d, logpdf)
sampler(d::Varying) = d
Base.rand(::AbstractRNG, d::Varying; kwargs...) =
    _unresolved_varying_error(d, rand)
Base.rand(d::Varying; kwargs...) = _unresolved_varying_error(d, rand)

# Refuse `f` of a leaf that still holds a varying or uncertain one, which a
# wrapper's own answer could otherwise look through.
function _check_resolved(leaf, f)
    has_varying(leaf) && _unresolved_varying_error(leaf, f)
    specs = uncertain_specs(leaf)
    specs === nothing || _unresolved_uncertain_error(specs, f)
    return nothing
end

# `truncated` takes the cdf at its bounds, so it is applied to what the map
# gives.
function _truncated_varying(d::Varying, l, u)
    return Varying(
        x -> truncated(_law_at_value(d, x), l, u), d.covariate,
        truncated(d.reference, l, u)
    )
end
Distributions.truncated(d::Varying, l::T, u::T) where {T <: Real} =
    _truncated_varying(d, l, u)
Distributions.truncated(d::Varying, l::Real, u::Nothing) =
    _truncated_varying(d, l, u)
Distributions.truncated(d::Varying, l::Nothing, u::Real) =
    _truncated_varying(d, l, u)
Distributions.truncated(d::Varying, ::Nothing, ::Nothing) = d

# The varying map is fixed structure; the reference carries the free parameters.
# Peel/rewrap through the wrapper so `composed_to_table` / `update` see the
# inner free delay and a parameter update rebuilds the same varying leaf
# around it.
get_dist(d::Varying) = d.reference
function rewrap_leaf(d::Varying, inner)
    return Varying(d.f, d.covariate, rewrap_leaf(d.reference, inner))
end

# The covariate map is fixed structure (an `:attribute` row; `map` carries a
# live function object, so composed_to_table's in-memory round trip only, no
# CSV), and `Varying` is a wrapper layer of its own, peeling to the
# reference's layers.
node_attributes(d::Varying) = (; covariate = d.covariate, map = d.f)

# The reverse. The covariate map is a live function object, which is why this
# round trip is in-memory only: no text format can carry it back.
function from_table(::Type{<:Varying}, inner, attrs::NamedTuple)
    return Varying(attrs.map, attrs.covariate, inner)
end
shared_tag(d::Varying) = shared_tag(d.reference)

@doc """

Print a [`Varying`](@ref) leaf as its constructor form: the covariate it maps
and its reference distribution.

See also: [`varying`](@ref)
"""
function Base.show(io::IO, d::Varying)
    print(io, "varying(", d.covariate, " -> ", _leaf_label(d.reference), ")")
    return nothing
end

# --- node-aware delegation ---------------------------------------------------
#
# `Varying <: UnivariateDistribution` so a `reference` that is itself a
# composite univariate node (a `Resolve`/`Compete` one_of, the only
# univariate composers) is admitted by the `D <: UnivariateDistribution`
# bound already -- `varying(x -> resolve(...))` constructs today. What is
# missing is that every tree walker below sees `Varying` as an opaque leaf
# rather than looking through it at the reference's own node shape: the
# outcome-count, event-name and flat-slot machinery all special-case
# `AbstractOneOf` (and `Sequential`/`Parallel`/`Choose`, structurally
# unreachable here since they are multivariate) by CONCRETE type, so a
# `Varying` wrapping one falls to each function's generic leaf branch
# instead. Each delegation below forwards to `d.reference`, so a
# `Varying`-wrapped one_of node has the same event names and flat slot count
# before `instantiate` as after it. All are unconstrained on the reference
# type: for a plain leaf reference they reach the same generic leaf method.

# The node-interface trio (`component_names`/`event_names`/`event_tree`):
# stable BEFORE resolution, reading the reference's own outcome/branch
# names rather than treating the wrapper as one flat leaf slot.
component_names(d::Varying) = component_names(d.reference)
event_names(d::Varying) = event_names(d.reference)
event_tree(d::Varying) = event_tree(d.reference)
# `event_tree`'s own composer methods recurse through this private
# NAME-carrying per-child helper (introspection.jl), not `event_tree`
# itself, so a `Varying` child needs its own entry here too: delegating to
# `_event_tree_child(name, d.reference)` (not the one-arg `event_tree`)
# keeps a plain-leaf reference on its existing `::Any` branch (the name,
# unchanged) and only a composite reference expands to its own nested
# NamedTuple.
_event_tree_child(name::Symbol, d::Varying) = _event_tree_child(
    name, d.reference
)

# The flat value-vector width (nesting.jl) is the reference's.
child_nleaves(d::Varying) = child_nleaves(d.reference)

# The flat event-NAME tree walk (tree_events.jl): a `Varying` nested as a
# `Sequential`/`Parallel` child, or as a one_of outcome, contributes its
# reference's own event-name shape (one slot per one_of outcome) rather than
# a single positional slot.
_event_child_nleaves(d::Varying) = _event_child_nleaves(d.reference)
_one_of_outcome_slots(d::Varying) = _one_of_outcome_slots(d.reference)
_is_composer_outcome(d::Varying) = _is_composer_outcome(d.reference)
_reference_type(::Type{V}) where {V <: Varying} = fieldtype(V, :reference)
function _edge_origin_pair(edge_name::Symbol, ::Type{V}) where {V <: Varying}
    return _edge_origin_pair(edge_name, _reference_type(V))
end
function _walk_edge!(
        names, edge_name::Symbol, ::Type{V}, origin::Symbol, counter
    ) where {V <: Varying}
    R = _reference_type(V)
    return _walk_edge!(names, edge_name, R, origin, counter)
end
function _walk_one_of_outcome!(
        names, oname::Symbol, ::Type{V}, origin::Symbol, counter
    ) where {V <: Varying}
    R = _reference_type(V)
    return _walk_one_of_outcome!(names, oname, R, origin, counter)
end

# --- the resolution seam ----------------------------------------------------

@doc """

Resolve a composed tree (or a leaf) at named covariate values.

`instantiate(d; covariates...)` walks a composed distribution and returns the
same tree with every [`varying`](@ref) leaf replaced by its distribution at
the covariate it reads; a fixed leaf is returned unchanged, so a stationary
tree is untouched. The result is a fully concrete composer that scores,
samples and convolves exactly as a hand-built stationary tree would:
non-stationarity is resolved here, before those steps, so the convolution
layer receives a concrete kernel per covariate value.

`instantiate(d, ctx)` takes a prepared context instead, for an extension that
defines its own `AbstractContext`; `instantiate(d, nothing)` is a no-op.

# Arguments
- `d`: a composer, a leaf, or a `varying` leaf.

# Keyword Arguments
- `covariates...`: covariate `name = value` pairs, such as `time = 5.0` or
  `region = :north`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event

chain = sequential(:onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    :admit_death => LogNormal(0.5, 0.4))
at_day5 = instantiate(chain; time = 5.0)  # concrete, stationary chain
event(at_day5, :onset_admit)              # the step's law at t = 5

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.5
```

# See also
- [`varying`](@ref): the covariate-indexed leaf.
- [`observed_distribution`](@ref): collapse the resolved chain to its kernel.
"""
instantiate(d; covariates...) = instantiate(d, Context(NamedTuple(covariates)))
instantiate(d, ::Nothing) = d
instantiate(d, ::AbstractContext) = d
# Recurses into the produced subtree, not just `d.f(...)` alone: `f` can
# itself build a composite node (a `Resolve`/`Compete`) whose own outcomes
# may embed a further `Varying` leaf, and that nested leaf needs resolving
# against the SAME context too, so a single `instantiate` call fully
# resolves a `Varying` node regardless of how deep its produced subtree
# goes. A no-op for the common case where `f` returns an
# already-stationary subtree.
function instantiate(d::Varying, ctx::AbstractContext)
    leaf = _law_at_value(d, _covariate(ctx, d.covariate))
    has_uncertain(leaf) && !has_uncertain(d.reference) &&
        _throw_undeclared_uncertain(d)
    return instantiate(leaf, ctx)
end

# The tree reads its estimated parameters off the reference, so it would count
# none for this leaf and a fit would leave them out.
@noinline function _throw_undeclared_uncertain(d::Varying)
    throw(
        ArgumentError(
            "the map of a varying leaf returned an uncertain leaf, but its " *
                "`reference` has no uncertain parameters, so a fit would not " *
                "estimate them. Give an uncertain `reference`, or build the " *
                "tree inside the model from sampled parameters"
        )
    )
end

# A composer resolves every child against the context and rebuilds itself
# unchanged, so the tree shape and names are preserved and only the leaves
# change. This reuses the `node_children` / `node_rebuild` reconstruction
# machinery that `update`'s value walk and `structural_edits.jl`'s path edits
# already share, so resolution is not a third hand-rolled tree walk. `Resolve` /
# `Compete` are `UnivariateDistribution`s, so these node methods win over the
# leaf identity.
function instantiate(
        d::Union{Sequential, Parallel, Resolve, Compete},
        ctx::AbstractContext
    )
    return node_rebuild(d, map(c -> instantiate(c, ctx), node_children(d)))
end

# A `Choose` selects an alternative by an observed data field (its `selector`).
# That is the categorical instance of covariate indexing, so it joins the same
# seam: if the context carries the selector covariate, `instantiate` selects
# that alternative and resolves it (collapsing the disjunction to the chosen
# branch), unifying `Choose`'s `kind`-keyword dispatch with the continuous
# covariate case. Without the selector in the context there is no selection yet,
# so every alternative is resolved and the `Choose` is kept (the
# forward-simulation form).
function instantiate(d::Choose, ctx::AbstractContext)
    if _has_covariate(ctx, d.selector)
        return instantiate(_pick(d, _covariate(ctx, d.selector)), ctx)
    end
    d.rules === nothing ||
        return instantiate(_pick(d, _select(d, ctx.covariates)), ctx)
    return node_rebuild(d, map(c -> instantiate(c, ctx), node_children(d)))
end

@doc """

    rand(rng, d::Choose, ctx)

Draw from the alternative a covariate context picks, as a record tagging it.

The context picks by its `selector` value when it has one, and otherwise by the
alternatives' predicates (see [`choose`](@ref)). The draw is the chosen
alternative, resolved at `ctx`, in a record whose `selector` field names it,
so [`logpdf`](@ref) scores it with no extra argument.

# Arguments
- `rng`: random number generator. Defaults to the global one.
- `d`: the [`Choose`](@ref) node to draw from.
- `ctx`: the covariate [`Context`](@ref ComposedDistributions.Context).

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: Context

d = choose(
    :severe => (Gamma(4.0, 1.5), x -> x.age > 65),
    :mild => Gamma(2.0, 1.0); selector = :severity
)
rand(Xoshiro(1), d, Context(age = 72)).severity

# output

:severe
```

See also: [`choose`](@ref), [`logpdf`](@ref)
"""
function Base.rand(rng::AbstractRNG, d::Choose, ctx::AbstractContext)
    name = _chosen_name(d, ctx)
    alt = instantiate(_pick(d, name), ctx)
    return _choose_tagged_record(d, name, rand(rng, alt))
end
Base.rand(d::Choose, ctx::AbstractContext) = rand(default_rng(), d, ctx)

function _chosen_name(d::Choose, ctx::AbstractContext)
    _has_covariate(ctx, d.selector) && return _covariate(ctx, d.selector)
    d.rules === nothing && throw(
        ArgumentError(
            "this choose picks by its selector $(repr(d.selector)), which " *
                "the context does not carry"
        )
    )
    return _select(d, ctx.covariates)
end

# A tagged shared leaf keeps its tag through resolution (the resolved value is
# still the same shared parameter group); it is a wrapper leaf, so it forwards
# into its wrapped distribution rather than through `node_children`.
function instantiate(d::Shared{tag}, ctx::AbstractContext) where {tag}
    return Shared{tag}(instantiate(d.dist, ctx))
end
function instantiate(d::Distributions.Censored, ctx::AbstractContext)
    has_varying(d) || return d
    return censored(instantiate(d.uncensored, ctx), d.lower, d.upper)
end

# --- guarding against a forgotten `instantiate` -----------------------------

@doc """

Whether a composed distribution still contains an un-resolved [`Varying`](@ref) leaf.

Scoring, summarising or sampling a `Varying` leaf is an error until the tree is
resolved with [`instantiate`](@ref).

`has_varying` walks the tree and returns `true` as soon as any leaf is a
`Varying`; a fully stationary or fully-`instantiate`d tree returns `false`.

# Arguments
- `d`: the composed distribution, node, or leaf to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
has_varying(tree)                                    # a varying leaf remains
has_varying(instantiate(tree; time = 5.0))  # resolved: false

# output

false
```

# See also
- [`instantiate`](@ref): resolve every varying leaf against a context.
- [`Varying`](@ref): the context-indexed leaf.
- [`has_uncertain`](@ref): the same guard for the latent (uncertain) case.
"""
has_varying(d::Varying) = true
has_varying(::Any) = false
has_varying(d::Truncated) = has_varying(d.untruncated)
has_varying(d::Shared) = has_varying(d.dist)
# Structural dispatch against the public `AbstractComposedDistribution` root
# (the one `instantiate` also rebuilds through via `node_children`), not a
# closed list of the built-in types, so a downstream composer node gets this
# for free once it defines `node_children` — `has_uncertain` mirrors this, and
# the `::Any` leaf case above matches `has_uncertain`'s own fallback so a
# duck-typed leaf needs no method. `AbstractOneOf` dispatches on its own line
# since parameterising the generic method on `Multivariate` leaves a univariate
# one_of node to the leaf fallback otherwise.
function has_varying(d::AbstractComposedDistribution{Multivariate})
    return any(has_varying, node_children(d))
end
has_varying(d::AbstractOneOf) = any(has_varying, node_children(d))

# --- required_covariates / missing_covariates -------------------------------
#
# `has_varying` (above) only answers *that* a covariate is still needed;
# these name *which* one(s), keyed to the node paths that read them, so a
# fitting loop can validate a data source's columns up front rather than
# discovering a gap reactively, one covariate at a time, mid-`instantiate`.
# A dedicated tree walk (not routed through `node_children`) since it needs
# per-position edge names (`component_names`), like `composed_to_table`'s walk.

@doc """

The covariate names a composed distribution's [`Varying`](@ref) leaves and
data-selected [`Choose`](@ref) disjunctions will read, keyed to the node paths
that read them.

Returns a `Dict{Symbol, Vector{Symbol}}`: each key is a covariate name a
[`Varying`](@ref) leaf's `covariate` field or a [`Choose`](@ref)'s `selector`
names, and each value is the dotted edge path (the same `edge` namespace
[`composed_to_table`](@ref) uses) of every node that reads it. A stationary tree
(no `Varying` leaf, no data-selected `Choose`) returns an empty `Dict`.

Pair with [`missing_covariates`](@ref) to check a [`Context`](@ref) up front,
reporting every covariate a fitting loop still needs instead of discovering
each one reactively, one at a time, mid-[`instantiate`](@ref).

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
required_covariates(tree)

# output

Dict{Symbol, Vector{Symbol}} with 1 entry:
  :time => [:onset]
```

# See also
- [`required_parameters`](@ref): the symmetric sibling over unpinned parameters.
- [`missing_covariates`](@ref): check a [`Context`](@ref) against this set.
- [`has_varying`](@ref): the boolean guard this generalises.
"""
function required_covariates(d)
    acc = Dict{Symbol, Vector{Symbol}}()
    _walk_covariates!(acc, d, ())
    return acc
end

function _walk_covariates!(acc, d::Union{Sequential, Parallel}, path)
    for (name, child) in zip(component_names(d), d.components)
        _walk_covariates!(acc, child, (path..., name))
    end
    return nothing
end

# A `Choose` itself reads a covariate (its `selector`, a data-selected
# disjunction) in addition to whatever its alternatives read; its own
# requirement is labelled with a `:selector` suffix (mirroring how
# `composed_to_table` labels a `Resolve`'s own `branch_probs` row), so a
# root-level `Choose` reports a real edge name instead of an empty path.
function _walk_covariates!(acc, d::Choose, path)
    push!(get!(acc, d.selector, Symbol[]), _join_path((path..., :selector)))
    for (name, alt) in zip(component_names(d), d.alternatives)
        _walk_covariates!(acc, alt, (path..., name))
    end
    return nothing
end

function _walk_covariates!(acc, c::AbstractOneOf, path)
    for (name, delay) in zip(component_names(c), c.delays)
        _is_no_event(delay) && continue
        _walk_covariates!(acc, delay, (path..., name))
    end
    return nothing
end

function _walk_covariates!(acc, d::Varying, path)
    push!(get!(acc, d.covariate, Symbol[]), _join_path(path))
    return nothing
end

# A wrapped leaf reads what the leaf inside it reads.
function _walk_covariates!(acc, d, path)
    inner = get_dist(d)
    return inner === d ? nothing : _walk_covariates!(acc, inner, path)
end

@doc """

The unpinned (estimated) parameters a composed distribution's
[`composed_to_table`](@ref) still needs, as `(edge, param)` pairs.

The symmetric sibling of [`required_covariates`](@ref): where that lists the
covariate columns a tree's [`Varying`](@ref)/[`Choose`](@ref) leaves still
need from a [`Context`](@ref), this lists the parameters an [`uncertain`](@ref)
leaf still needs a value for (every `:param` row whose `prior` is not
`nothing`). A fully concrete (pinned) tree returns an empty vector.

A bare leaf (`d` is not wrapped in a composer) has no name path, so its edge
is the empty `Symbol` (`Symbol(\"\")`) — the same root-row convention
[`composed_to_table`](@ref) uses for a leaf at the tree root.

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.3)),
    admit = LogNormal(0.5, 0.4)))
required_parameters(tree)

# output

1-element Vector{@NamedTuple{edge::Symbol, param::Symbol}}:
 (edge = :onset, param = :alpha)
```

# See also
- [`required_covariates`](@ref): the symmetric sibling over covariate columns.
- [`composed_to_table`](@ref): the full structural inventory this reads.
"""
function required_parameters(d)
    s = _ParamSink()
    _walk_rows!(s, Set{Symbol}(), d, ())
    return [
        (edge = e, param = p)
            for (e, p, prior) in zip(s.edge, s.param, s.prior)
            if prior !== nothing
    ]
end

@doc """

The covariate names [`required_covariates`](@ref)`(d)` lists that a data
source does not carry.

`missing_covariates(d, names)` returns the (possibly empty) vector of covariate
names required by `d` but absent from `names`, so a caller can validate a data
source up front — confirming every needed covariate column is present before
the first [`instantiate`](@ref) — rather than discovering a gap reactively,
one covariate at a time, mid-resolution. An extension that defines its own
`AbstractContext` can pass a context in place of `names`.

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.
- `names`: the covariate names the data source carries (a tuple or vector of
  `Symbol`s), or a context.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
missing_covariates(tree, (:region,))

# output

1-element Vector{Symbol}:
 :time
```

# See also
- [`required_covariates`](@ref): the full set this checks against.
- [`instantiate`](@ref): resolve a tree once its covariates are all present.
"""
function missing_covariates(d, names::Union{Tuple, AbstractVector})
    required = keys(required_covariates(d))
    return Symbol[name for name in required if !(name in names)]
end
function missing_covariates(d, ctx::AbstractContext)
    names = keys(required_covariates(d))
    return [name for name in names if !_has_covariate(ctx, name)]
end
