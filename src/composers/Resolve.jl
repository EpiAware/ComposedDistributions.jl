# --- AbstractOneOf: the shared supertype for the one_of-outcome composers ---
@doc raw"""

Shared supertype of the one_of-outcome composers.

The two one_of-outcome nodes — the fixed-probability mixture [`Resolve`](@ref)
(cause and timing independent) and the racing-hazard [`Compete`](@ref) (the
winning probability derived from the hazards, timing coupled) — subtype
`AbstractOneOf`. The tree walkers dispatch on it wherever the behaviour is shared
(one event slot per outcome, the shared origin, the per-outcome `rand`) and on
the concrete type only where the scoring arithmetic differs.

`AbstractOneOf` is the univariate arm of the composer hierarchy: it subtypes
[`AbstractComposedDistribution`](@ref)`{Univariate, Continuous}`, so it stays a
`UnivariateDistribution` while sharing the composed supertype the multivariate
`Sequential` / `Parallel` / `Choose` also sit under.

# Examples
```jldoctest
using ComposedDistributions, Distributions

r = resolve(
    :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
    share = (; death = 0.3)
)
r isa ComposedDistributions.AbstractOneOf

# output

true
```

# See also
- [`Resolve`](@ref), [`Compete`](@ref): the concrete one_of nodes.
"""
abstract type AbstractOneOf <:
AbstractComposedDistribution{Univariate, Continuous} end

# Outcome names, one per one_of outcome. Both concrete types carry `names` as a
# type parameter (see the per-type `component_names` methods below and in
# `Compete.jl`).
_n_branches(c::AbstractOneOf) = length(component_names(c))

@doc """

Marker distribution for a no-event (absorbing) outcome of a [`resolve`](@ref)
node: the outcome where *nothing happens* and no event time is written.

Its share, `q`, is the chance that no event occurs. On `rand` a no-event win yields `missing` (no
time recorded). On `logpdf` an *observed* non-occurrence (an explicit `no event
by the horizon` record) scores the survival term `log q` (mixture) or the
racing-hazard survival `∏ S_k`; a *latent* non-occurrence (a record whose no-event
slot is simply missing) contributes no one_of term.

`NoEvent` is a degenerate placeholder, not a sampling distribution: it has no
support and errors if asked for a density or a draw. It exists only to mark the
absorbing branch so the one_of node carries its mass `q`.

# See also
- [`resolve`](@ref): the fixed-probability constructor.
- [`Resolve`](@ref): the mixture one_of node.
"""
struct NoEvent <: UnivariateDistribution{Continuous} end

@doc """

Mark a no-event (absorbing) outcome of a [`resolve`](@ref) node.

`resolve((death = delay, recover = no_event()); share = (; death = 0.3))` says
that the other outcome is that nothing happens: it carries the remaining mass and writes no
event time.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(
    :death => Gamma(2.0, 3.0), :recover => no_event(); share = (; death = 0.3)
)
probs(node)

# output

(death = 0.3, recover = 0.7)
```

# See also
- [`resolve`](@ref): the node the marker is an outcome of.
"""
no_event() = NoEvent()

Base.show(io::IO, ::NoEvent) = print(io, "no_event()")
Base.show(io::IO, ::MIME"text/plain", ::NoEvent) = print(io, "no_event()")

# `NoEvent` is a marker, not a sampleable density: every density / draw /
# support query errors with a clear message so a stray use surfaces immediately
# rather than silently scoring a degenerate term. The one_of scorers
# special-case the no-event branch (its mass is a survival term, never
# `logpdf(no_event(), .)`).
function _no_event_error()
    throw(
        ArgumentError(
            "NoEvent is a marker for a one_of no-event branch and has no " *
                "density or support; its mass is scored as a survival term " *
                "by the one_of node"
        )
    )
end
logpdf(::NoEvent, ::Real) = _no_event_error()
pdf(::NoEvent, ::Real) = _no_event_error()
cdf(::NoEvent, ::Real) = _no_event_error()
Base.minimum(::NoEvent) = _no_event_error()
Base.maximum(::NoEvent) = _no_event_error()
Base.rand(::AbstractRNG, ::NoEvent) = _no_event_error()
params(::NoEvent) = ()

# Whether an outcome's delay payload is the no-event marker. Used by the scorers
# and the tree walkers to skip a no-event slot's density and treat its mass as a
# survival term.
_is_no_event(::NoEvent) = true
_is_no_event(::Any) = false

# Whether a one_of node carries a no-event branch (one of its delays is the
# marker). Such a node is a defective marginal (the observed-time mass is
# `< 1`): its scalar `cdf` and `logpdf` are the sub-stochastic sums over the
# occurring branches, and `as_mixture` errors because a `MixtureModel` has mass
# one.
_has_no_event(c::AbstractOneOf) = any(_is_no_event, c.delays)

# `_is_composer_outcome` / `_is_nonterminal` (the non-terminal one_of
# predicates) reference `Sequential` / `Parallel` / `Choose`, which are loaded
# after this file, so they are defined in `nesting.jl` (loaded once all composer
# types exist) rather than here.

@doc """

Resolve outcomes composed from any univariate distributions: exactly one of
several outcomes occurs, governed by shares summing to one.

`Resolve` names each one_of outcome, its delay distribution, and the share
of that outcome. It lowers to a `Distributions.MixtureModel`
(see [`as_mixture`](@ref)) over the outcome delays weighted by the shares,
so the realisation is a single time and the type is univariate.
A death-versus-recovery competition makes the death share the
case-fatality ratio.

Being univariate, a `Resolve` nests as a child of [`Sequential`](@ref) or
[`Parallel`](@ref). This is the plain generic composition; per-record outcome
selection and censoring are not part of this type.

The shares are ordinarily fixed structure. To estimate them,
give [`resolve`](@ref) a prior for them, or attach a `Distributions.Dirichlet`
prior (or the [`no_prior`](@ref)`()` marker, free with no prior chosen yet) with
[`update`](@ref)`(node, (share = Dirichlet(α),))`: the `Dirichlet` is
what you write, but the codec estimates the node through the `Dirichlet`'s K-1
stick-breaking coordinates (`:stick_1 … :stick_{K-1}`, each a `Beta`, so every
draw lands on the simplex and the gradient is well-defined), and the
probabilities are recovered from any draw (via [`update`](@ref) /
`Distributions.probs`). See [`update`](@ref) for the full story.

# Fields
- the one_of outcome names (`Symbol`s) live in the `names` type parameter
  (read with [`component_names`](@ref)).
- `delays`: tuple of the one_of outcome delay distributions.
- `share`: tuple of the shares, summing to one.
- `share_prior`: the attached `Dirichlet` prior (or [`no_prior`](@ref)
  marker) when the shares are uncertain, else `nothing` (fixed
  structure).

# See also
- [`as_mixture`](@ref): the `MixtureModel` lowering
- [`update`](@ref): attach a `Dirichlet`/`no_prior()` to estimate the shares
- [`Sequential`](@ref): a chain of additive steps
- [`Parallel`](@ref): independent branches
"""
struct Resolve{names, D <: Tuple, P <: Tuple, S} <: AbstractOneOf
    "Tuple of the one_of outcome delay distributions."
    delays::D
    "Tuple of the shares, summing to one."
    share::P
    "The attached simplex-valued prior over the shares (a
    `Distributions.Dirichlet`, or the `no_prior()` marker), or `nothing` when
    the probabilities are fixed structure. When present the shares
    are estimated through the stick-breaking codec: the user
    writes the `Dirichlet` (or marks it `no_prior()`), K-1 stick
    coordinates are what the sampler estimates, and the probabilities are
    recovered from any draw (see [`update`](@ref))."
    share_prior::S

    # Validate the structural invariants in the inner constructor so every
    # construction path (the `Pair...` outer constructor, equality round-trips,
    # `update` value- and node-edits, and direct struct calls) is checked,
    # rather than silently building a malformed node whose failure only surfaces
    # later as a confusing `DomainError` from `Categorical` inside `as_mixture`.
    #
    # The bounds (each prob in `[0, 1]`) and structure (at least two outcomes;
    # names, delays and share of equal length) hold on every path,
    # including a fit that rebuilds a `Resolve` through `update` from shares
    # sampled independently from priors. Those sampled probs are
    # in `[0, 1]` but need not sum to one (the AD-safe `_one_of_logmix` scorer
    # handles an unnormalised weight set), so the sum-to-one requirement is
    # enforced at the user-facing `Pair...` constructor and at `as_mixture`
    # (which does need a normalised `Categorical`), not here.
    function Resolve{names}(
            given::Tuple, share::P, share_prior
        ) where {names, P <: Tuple}
        delays = map(_as_leaf, given)
        length(names) >= 2 ||
            throw(ArgumentError("Resolve needs at least two outcomes"))
        (length(names) == length(delays) == length(share)) ||
            throw(
            ArgumentError(
                "Resolve names, delays and share must have equal " *
                    "length; got $(length(names)), $(length(delays)), " *
                    "$(length(share))"
            )
        )
        allunique(names) ||
            throw(ArgumentError("Resolve outcome names must be unique"))
        _validate_share_bounds(share)
        _validate_share_prior(share_prior, length(names))
        prior = _without_array(share_prior, Val(length(names)))
        return new{names, typeof(delays), P, typeof(prior)}(
            delays, share, prior
        )
    end
end

# The names live in the `names` type parameter (like `NamedTuple{names}`); this
# instantiates it directly from the runtime tuple `resolve`/`compose` pass, with
# no call-site change from the field-based constructor.
Base.@constprop :aggressive function Resolve(
        names::C, delays::D, share::P,
        share_prior::S
    ) where {C <: Tuple, D <: Tuple, P <: Tuple, S}
    return Resolve{names}(delays, share, share_prior)
end

# The attached `share_prior` (an uncertain node's `Dirichlet`) is fixed
# structure at the node itself, not a per-outcome free parameter (its K-1
# stick coordinates ride the node's own `:param` rows separately). A fixed
# node (no attached prior) reports no attributes.
#
# An UNCERTAIN node also reports its probabilities here, because its `:param`
# rows are the K-1 stick coordinates rather than the simplex: recovering the
# probabilities from those is a stick-breaking round trip that agrees only to
# floating-point rounding (a `(0.7, 0.3)` node comes back `(0.7,
# 0.30000000000000004)`), so the node's own point rides an `:attribute` row
# instead. Exactly the reason a pooled parameter's `:attribute` row carries its
# `template` value (`Pool.jl`): wherever the `:param` rows are a reparameterised
# latent, the node's own value is fixed structure alongside them. A FIXED node
# needs none — its `:param` rows ARE its probabilities, one per outcome.
function node_attributes(c::Resolve)
    return c.share_prior === nothing ? (;) :
        (;
            share_prior = c.share_prior,
            share = c.share,
        )
end

# The reverse. Names come first, and the shares are node-level
# rather than children, so they reach `attrs` by one of two routes depending on
# whether the node is uncertain -- and the `share_prior` entry is what
# says which:
#
#   - FIXED (no prior): the probabilities are `:param` rows, one per outcome,
#     under the node's `<edge>.share` edge, and arrive as that block.
#   - UNCERTAIN: the `:param` rows there are stick coordinates, so the node's
#     own probabilities ride its `:attribute` row instead (see
#     `node_attributes` above) and win the merge.
#
# `update(d, table)` writes the prior back over this afterwards; the
# probabilities it leaves alone (merge mode keeps the node's own), which is
# why they have to be right here rather than approximately right.
function from_table(
        ::Type{<:Resolve}, names::Tuple, children::Tuple,
        attrs::NamedTuple
    )
    prior = get(attrs, :share_prior, nothing)
    haskey(attrs, :share) || throw(
        ArgumentError(
            "compose(table): a Resolve node has neither `share` " *
                "rows nor a `share` attribute; composed_to_table " *
                "writes one or the other for every Resolve"
        )
    )
    block = attrs.share
    probs = prior === nothing ? Tuple(block[n] for n in names) : Tuple(block)
    return Resolve(names, children, probs, prior)
end

# A `Resolve` with no attached prior is fixed structure; this three-argument
# form keeps every existing construction path (the `Pair...` constructor,
# `node_rebuild`, `prune`, equality round-trips) building a fixed node
# unchanged.
Base.@constprop :aggressive function Resolve(
        names::Tuple, delays::Tuple, share::Tuple
    )
    return Resolve(names, delays, share, nothing)
end

# A fixed node has no share prior. An attached prior must be a
# `Distributions.Dirichlet` over the `k` outcomes (one weight per outcome); it
# is decomposed into K-1 stick-breaking `Beta`s by the codec. `NoPrior`
# (`no_prior.jl`) marks the simplex estimated with no prior chosen yet — the
# marker carries no outcome count of its own, so it skips the length check a
# `Dirichlet` needs.
_validate_share_prior(::Nothing, ::Int) = nothing
_validate_share_prior(::NoPrior, ::Int) = nothing
function _validate_share_prior(prior, k::Int)
    prior isa Distributions.Dirichlet || throw(
        ArgumentError(
            "the share prior must be a `Dirichlet` over the " *
                "$k outcomes, or no_prior() (free, no prior yet); got a " *
                "$(typeof(prior))"
        )
    )
    length(prior) == k || throw(
        ArgumentError(
            "the share `Dirichlet` prior must have one " *
                "weight per outcome (length $k); got length $(length(prior))"
        )
    )
    return nothing
end

# A `Dirichlet`, checked already, with its weights in a tuple. A tree with no
# array in it needs no copy when a model holds it, and Enzyme cannot
# differentiate that copy.
struct _Weights{K, T} <: AbstractVector{T}
    values::NTuple{K, T}
end
Base.size(::_Weights{K}) where {K} = (K,)
Base.@propagate_inbounds Base.getindex(w::_Weights, i::Int) = w.values[i]
_without_array(prior, ::Val) = prior
function _without_array(prior::Distributions.Dirichlet, ::Val{K}) where {K}
    weights = ntuple(k -> prior.alpha[k], Val(K))
    return Distributions.Dirichlet(_Weights(weights); check_args = false)
end

# --- stick-breaking codec for an uncertain share simplex --------
#
# A `Dirichlet(α)` over the K outcomes is estimated through its stick-breaking
# reparameterisation: K-1 coordinates `v_k ∈ (0, 1)`, independently
# `v_k ~ Beta(α_k, Σ_{j>k} α_j)`, mapped to the K-simplex by `p_1 = v_1`,
# `p_k = v_k ∏_{j<k}(1 - v_j)`, `p_K = ∏_j (1 - v_j)`. The product of those
# `Beta`s over `v` equals the `Dirichlet` over `p` exactly, so scoring each
# `v_k` with its `Beta` (the codec's per-row univariate scoring) reproduces the
# `Dirichlet` with no separate Jacobian. Every `v ∈ (0, 1)^{K-1}` maps to a
# valid simplex, so the map is smooth and always in-support (AD-safe on every
# backend) and needs only K-1 free dimensions (the simplex dimension).

# The stick-coordinate parameter name for coordinate `k` (`:stick_k`), the label
# a fitted chain and `composed_to_table` carry for the estimated share
# simplex.
_stick_name(k::Int) = Symbol(:stick_, k)

# The K-1 stick-coordinate names for a `k`-outcome node.
_stick_param_names(k::Int) = ntuple(_stick_name, k - 1)

# The K-1 stick-breaking `Beta`s of a `Dirichlet` prior, in outcome order.
function _dirichlet_stick_betas(prior::Distributions.Dirichlet)
    a = prior.alpha
    K = length(a)
    return ntuple(K - 1) do k
        Distributions.Beta(a[k], sum(@view a[(k + 1):K]))
    end
end

# Stick-breaking map: K-1 coordinates `v` in (0, 1) -> a K-simplex, returned as
# a tuple. Preserves the element type (an AD `Dual` flows through), so the
# reconstructed probabilities differentiate w.r.t. the estimated coordinates.
function _stick_to_simplex(v)
    M = length(v)                      # K - 1
    T = eltype(v)
    rem = Vector{T}(undef, M + 1)      # rem[k] = ∏_{j<k}(1 - v_j)
    rem[1] = one(T)
    @inbounds for k in 1:M
        rem[k + 1] = rem[k] * (one(T) - v[k])
    end
    return ntuple(k -> k <= M ? v[k] * rem[k] : rem[M + 1], M + 1)
end

# Inverse stick-breaking: a K-simplex `p` -> its K-1 coordinates `v`. Used for
# the current probabilities' `value` column; not on a differentiated path.
function _simplex_to_stick(p)
    K = length(p)
    T = float(eltype(p))
    v = Vector{T}(undef, K - 1)
    remaining = one(T)
    @inbounds for k in 1:(K - 1)
        v[k] = p[k] / remaining
        remaining -= p[k]
    end
    return v
end

@doc raw"""

Build a [`Resolve`](@ref) node: exactly one of several outcomes happens, with a chance that does not depend on when.

`share` holds the chance of each outcome by its name.
One of them can be left out, and takes what the others leave.
Any other missing share is an error.
For outcomes that race, so that the first to happen wins, use [`compete`](@ref).

A share is one of:

- a number between 0 and 1; numbers for every outcome add up to 1.
- a `Beta` prior, for one of two outcomes, when it is to be estimated.
- a function of a covariate, such as `age -> 1 / (1 + exp(-(age - 60) / 10))`.

A `Dirichlet` prior with one weight per outcome, in order, is given for all of them, as `share = Dirichlet([3, 1, 6])`.
With a prior the node's own shares are the means of the prior.

A node with a share that is a function depends on the `covariate` keyword's value: [`instantiate`](@ref) evaluates the shares there and scales them to add up to one, with an error if that is not possible.
The covariate can be a label, such as an age group, as well as a number.
Until it is instantiated, `probs`, `mean`, `logpdf` and `rand` throw an error.

An outcome can also be a chain of delays, such as a stay on a ward that goes on to intensive care.
A record then has a time for each event of the chain (see [`event_names`](@ref)), and `logpdf` scores those that were seen.
Such a node has no single time, so it has no `mean` or `cdf`; `outcome_time(node, name)` gives the time to the end of one outcome.

# Arguments
- `outcomes`: the delay to each outcome, as a named tuple or as two or more `name => delay` pairs, which suit names made at run time.

# Keyword Arguments
- `share`: the chance of each outcome.
- `covariate`: the covariate that a function in `share` reads (default `:time`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(
    (death = Gamma(1.5, 1.0), discharge = Gamma(2.0, 1.5)); share = (; death = 0.3)
)
mean(node)

# output

2.55
```

```jldoctest
using ComposedDistributions, Distributions

# A prior for the chance of death.
node = resolve(
    (death = Gamma(1.5, 1.0), discharge = Gamma(2.0, 1.5));
    share = (; death = Beta(3.0, 7.0))
)
probs(node)

# output

(death = 0.3, discharge = 0.7)
```

```jldoctest
using ComposedDistributions, Distributions

# One in five go on to intensive care.
stay = resolve(
    (
        home = Gamma(2.0, 2.5),
        worse = sequential(:icu => Gamma(2.0, 1.0), :discharge => Gamma(3.0, 2.0)),
    ); share = (; worse = 0.2)
)
event_names(stay)

# output

(:origin, :home, :icu, :discharge)
```

# See also
- [`Resolve`](@ref): the composer type
- [`compete`](@ref): the outcomes race
- [`no_event`](@ref): an outcome that never happens
- [`as_mixture`](@ref): the `MixtureModel` lowering
"""
Base.@constprop :aggressive function resolve(
        outcomes::Pair...; share = nothing, covariate::Symbol = :time
    )
    # `map`, not `Tuple(gen)`, which makes an `Array` that Enzyme cannot
    # type-analyse.
    names = map(first, outcomes)
    all(n -> n isa Symbol, names) ||
        throw(ArgumentError("each outcome of `resolve` is named by a Symbol"))
    return _resolved(Val(names), map(last, outcomes), share, covariate)
end
function resolve(
        outcomes::NamedTuple{names}; share = nothing, covariate::Symbol = :time
    ) where {names}
    return _resolved(Val(names), values(outcomes), share, covariate)
end

function _resolved(
        ::Val{names}, given::Tuple, share, covariate
    ) where {names}
    length(names) >= 2 ||
        throw(ArgumentError("resolve needs at least two outcomes"))
    :share in names && throw(
        ArgumentError(
            "an outcome cannot be named `share`, the name of the chances " *
                "in `update` and in the table"
        )
    )
    foreach(_check_outcome_delay, names, given)
    delays = map(_as_leaf, given)
    return _with_share(
        _share_kind(share), Val(names), delays, share, covariate
    )
end
_check_outcome_delay(name, d) = _is_leaf_value(d) || _throw_not_a_delay(name, d)
@noinline function _throw_not_a_delay(name, d)
    pair = d isa Tuple && length(d) == 2
    throw(
        ArgumentError(
            "the outcome $(repr(name)) of `resolve` is a delay; got $d" *
                (
                pair ? ". Its chance goes in `share`, as in " *
                    "`resolve((; $name = ..., ...); share = (; $name = " *
                    "$(last(d))))`" : ""
            )
        )
    )
end

# What the shares are, from their types alone. Before Julia knows the names of
# the outcomes it follows every kind that is left, and the code for a prior
# makes it lose the type of a node that is built inside a `sum`.
_share_kind(::Union{Distributions.Dirichlet, NoPrior}) = Val(:prior)
@generated function _share_kind(::NamedTuple{K, S}) where {K, S}
    holds(T) = any(P -> P <: T, fieldtypes(S))
    return holds(Function) ? Val(:functions) :
        holds(Distribution) ? Val(:split_prior) : Val(:numbers)
end
_share_kind(share) = Val(:none)

# The share of each outcome in order, `nothing` for one that has none.
@generated function _share_in_order(
        ::Val{names}, share::NamedTuple{K}
    ) where {names, K}
    unknown = Tuple(setdiff(K, names))
    isempty(unknown) || return :(_throw_share_of($unknown, $names))
    return :(($((n in K ? :(share.$n) : nothing for n in names)...),))
end
_with_share(::Val{:none}, ::Val{names}, delays, ::Nothing, _) where {names} =
    _throw_no_share(names)
_with_share(::Val{:none}, ::Val{names}, delays, share, _) where {names} = throw(
    ArgumentError(
        "`share` gives the chance of each outcome by name, as in " *
            "`(; $(first(names)) = 0.3)`, or a `Dirichlet` for them all; got " *
            "$share"
    )
)
@noinline function _throw_no_share(names)
    throw(
        ArgumentError(
            "each outcome of `resolve` but one needs its share, as in " *
                "`share = (; $(first(names)) = 0.3)`; the outcomes are " *
                "$(join(repr.(names), ", ")). If the first to happen wins, " *
                "use `compete`"
        )
    )
end
@noinline function _throw_share_of(unknown, names)
    throw(
        ArgumentError(
            "`share` names $(join(repr.(unknown), ", ")); the outcomes are " *
                "$(join(repr.(names), ", "))"
        )
    )
end

function _with_share(
        ::Val{:prior}, ::Val{names}, delays, prior, covariate
    ) where {names}
    _validate_share_prior(prior, length(names))
    centre = _prior_centre(prior)
    share = ntuple(k -> centre[k], Val(length(names)))
    return Resolve{names}(delays, share, prior)
end
_prior_centre(prior::Distributions.Dirichlet) = prior.alpha ./ prior.alpha0
_prior_centre(::NoPrior) = throw(
    ArgumentError(
        "no_prior() gives `resolve` no shares to start from; give each " *
            "outcome a share and attach it with `uncertain`"
    )
)
function _with_share(
        ::Val{:split_prior}, ::Val{names}, delays, share, covariate
    ) where {names}
    prior = _split_prior(names, _share_in_order(Val(names), share))
    return _with_share(Val(:prior), Val(names), delays, prior, covariate)
end
# A share that is a function makes the node depend on a covariate.
function _with_share(
        ::Val{:functions}, ::Val{names}, delays, share, covariate
    ) where {names}
    shares = _share_in_order(Val(names), share)
    all(p -> p isa Union{Real, Nothing, Function}, shares) ||
        _throw_not_a_share(shares)
    return _covariate_resolve(names, covariate, delays, shares)
end
function _with_share(
        ::Val{:numbers}, ::Val{names}, delays, share, covariate
    ) where {names}
    shares = _share_in_order(Val(names), share)
    all(p -> p isa Union{Real, Nothing}, shares) || _throw_not_a_share(shares)
    count(isnothing, shares) <= 1 || _throw_no_share(names)
    filled = _fill_share(shares)
    _validate_share_sum(filled)
    return Resolve{names}(delays, filled, nothing)
end
# The one outcome with no share takes what the others leave. It rides their
# element type, so it stays a differentiable function of them.
_fill_share(share::Tuple{Vararg{Real}}) = share
function _fill_share(share::Tuple)
    given = filter(!isnothing, share)
    _validate_share_bounds(given)
    total = sum(given)
    total <= 1 + 1.0e-6 || throw(
        ArgumentError(
            "the shares given add up to $total, which leaves nothing for the " *
                "outcome without one"
        )
    )
    left = one(total) - total
    return map(p -> p === nothing ? left : p, share)
end
@noinline function _throw_not_a_share(share)
    k = findfirst(p -> !(p isa Union{Real, Nothing, Function}), share)
    beside = any(p -> p isa Function, share)
    throw(
        ArgumentError(
            (
                beside ? "beside a function of a covariate, a share is a " *
                    "number or another function" :
                    "a share is a number, a `Beta` prior or a function of a " *
                    "covariate"
            ) * "; got $(share[k])"
        )
    )
end

# `Beta(a, b)` for one of two outcomes is a `Dirichlet` for both.
function _split_prior(names, share::Tuple)
    k = something(findfirst(p -> p isa Distribution, share))
    length(names) == 2 && share[k] isa Distributions.Beta &&
        share[3 - k] === nothing || throw(
        ArgumentError(
            "a prior for one share is a `Beta` for one of two outcomes, and " *
                "the other has none; for more outcomes give " *
                "`share = Dirichlet([...])`, with a weight for each"
        )
    )
    a, b = params(share[k])
    return Distributions.Dirichlet(k == 1 ? [a, b] : [b, a])
end

@doc """

Build a [`Compete`](@ref) node, in which the first outcome to happen wins.

Each outcome is a name and a delay.
The chance of each outcome follows from the delays, and so does the time to it.
To give the chances instead use [`resolve`](@ref).

An outcome can be a chain of delays, such as a move to intensive care and then the stay there: the first steps race, the winner decides which chain is entered, and the rest of that chain follows.
For a race between whole chains, give the total time of each as one delay, as in `compete(:home => home, :out => convolved(icu, out))`.

# Arguments
- `outcomes`: two or more `name => delay` pairs, each giving the outcome
  name (a `Symbol`) and the delay to it if nothing else happened first.
  A single named tuple `(name = delay, …)` is the equivalent
  positional spelling for hand-written outcomes; use Pairs for data-driven or
  computed names. Literal names, in either spelling, stay in the node's type,
  so a function building the node infers its type; names computed at run time
  do not.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling for hand-written outcomes.
node = compete((death = Gamma(2.0, 3.0), recover = Gamma(3.0, 2.0)))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

```jldoctest
using ComposedDistributions, Distributions

# A patient goes home, or first gets worse and is in intensive care for a time.
stay = compete(
    :home => Gamma(2.0, 2.5),
    :worse => sequential(:icu => Gamma(2.0, 4.0), :discharge => Gamma(3.0, 2.0))
)
event_names(stay)

# output

(:origin, :home, :icu, :discharge)
```

# See also
- [`Compete`](@ref): the composer type
- [`resolve`](@ref): the outcomes have given chances instead
- `Distributions.probs`: the derived per-cause winning probabilities
- [`compose`](@ref): the front-end that nests the node as a branch
"""
Base.@constprop :aggressive function compete(outcomes::Pair...)
    length(outcomes) >= 2 ||
        throw(ArgumentError("compete needs at least two outcomes"))
    names = map(first, outcomes)
    delays = map(last, outcomes)
    _check_raced(names, delays)
    return Compete(outcomes...)
end
function compete(outcomes::NamedTuple{names}) where {names}
    _check_raced(names, values(outcomes))
    return Compete{names}(values(outcomes))
end

# Fixed times alone have no race, and look like the shares of `resolve`.
function _check_raced(names, delays)
    all(d -> d isa Real, delays) && throw(
        ArgumentError(
            "every outcome of `compete` is a number, a fixed time, so the " *
                "first always wins. For chances use `resolve`, with `share`"
        )
    )
    all(_is_leaf_value, delays) || throw(
        ArgumentError(
            "each outcome of `compete` is a delay alone, as its chance " *
                "follows from the race. To give the chances use `resolve`, " *
                "as in `resolve(...; share = (; $(first(names)) = 0.3))`"
        )
    )
    return nothing
end

# Each share must lie in `[0, 1]`. The bounds carry a small tolerance so that a
# share `logistic(Xβ)` a hair past 0 or 1 is accepted.
# Comparisons are value-based, so an AD `Dual`/tracked `share` is
# compared on its value without being stripped of its derivative information.
function _validate_share_bounds(share::Tuple)
    tol = 1.0e-6
    for p in share
        (p >= -tol && p <= 1 + tol) ||
            throw(
            ArgumentError(
                "each share must lie in [0, 1]; got $p"
            )
        )
    end
    return nothing
end

# The shares must additionally sum to one. Applied on the
# user-facing `Pair...` constructor and at `as_mixture` (which lowers to a
# `Categorical` and so needs a normalised weight set), but not in the inner
# constructor, where a prior-sampled (unnormalised) weight set is legitimate.
# The `isapprox` sum check is value-based, so an AD `Dual` is not stripped.
function _validate_share_sum(share::Tuple)
    total = sum(share)
    isapprox(total, 1; atol = 1.0e-6) ||
        throw(
        ArgumentError(
            "the shares of the outcomes sum to $total, not one"
        )
    )
    return nothing
end

# ---------------------------------------------------------------------------
# Outcome scoring
# ---------------------------------------------------------------------------
#
# Each helper takes resolved inputs (the observed outcome or `nothing`, the gap
# from the node's anchor, and the shares) and returns a log
# density. The probabilities keep their element type, so an AD `Dual` from a
# covariate CFR such as `logistic(Xβ)` differentiates through the node.

# Condition on the observed outcome `i`: `log(p[i]) + logpdf(delay[i], gap)`,
# the observed branch's own (censored) logpdf at its gap from the node's anchor.
# `delay` is optionally pre-censored/truncated by the caller (the same delay the
# top-level path scores), so this is purely the conditioned-branch arithmetic.
function _one_of_condition_logpdf(probs, delay, gap, i::Int)
    return log(probs[i]) + _safe_step_logpdf(delay, gap)
end

# Marginalise an unknown outcome at a resolution time `t`: the share-
# weighted mixture log-density `log Σ_i p_i f_i(t)` via the log-sum-exp of
# `log p_i + branch_logdensity(delay_i, t)` (the branch's model density, so a
# likelihood weight on a branch does not distort the mixture). `delays` may be
# pre-censored/truncated by the caller (matching the conditioned path's
# per-record horizon), else the node's delays.
#
# Computed directly, not via `MixtureModel(delays, float.(probs))`: `float.`
# strips an AD `Dual`/tracked type from the probabilities, breaking the gradient
# through a sampled / `logistic(Xβ)` share on the marginalised
# path. The explicit reduction keeps the probabilities' element type, so a
# `Dual` propagates exactly as it does on the conditioned path. A zero
# probability contributes no term (its `log` is `-Inf`); an all-zero set returns
# `-Inf`. A no-event branch carries no density at a finite observed time `t`
# (its mass is the survival, not a density term), so it contributes `-Inf` and
# is skipped here, leaving the marginal as the sum over the real outcomes.
function _one_of_logmix(probs, delays, t)
    logs = map(delays) do d
        _is_no_event(d) ? -Inf : _branch_gap_logpdf(d, t)
    end
    return _log_weighted_sum(probs, logs)
end

# `log Σ_i w_i exp(l_i)`, scaled by the largest term that has weight. The
# weights stay outside the logarithm, so the gradient in a weight of zero is
# finite. A term without weight adds nothing to the value, and the cap keeps it
# from overflowing.
function _log_weighted_sum(weights, logs)
    m = maximum(map((w, l) -> iszero(w) ? oftype(l, -Inf) : l, weights, logs))
    isfinite(m) || return m
    return m + log(sum(map((w, l) -> _weighted_term(w, l, m), weights, logs)))
end
# A term that cannot happen is left out. Its `-Inf` is a constant, which
# Enzyme's forward mode can take for its own derivative.
_weighted_term(w, l, m) = _break_value(l) == -Inf ? zero(w * m) :
    w * exp(min(l - m, 700))

@doc """

Lower a [`Resolve`](@ref) node to a `Distributions.MixtureModel`.

Returns the `MixtureModel` over the outcome delays weighted by the shares,
the marginal time-to-resolution regardless of which outcome
occurs.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(
    :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
    share = (death = 0.3, disch = 0.7)
)
as_mixture(node)

# output

MixtureModel distribution
Components:
  [1] Gamma(1.5, 1.0)
  [2] Gamma(2.0, 1.5)
Prior:
  Categorical([0.3, 0.7])
```

# See also
- [`Resolve`](@ref): the composer type
"""
function as_mixture(c::Resolve)
    # A non-terminal node (a composer-valued outcome) is multivariate: no single
    # marginal time-to-resolution exists, so the scalar lowering is rejected.
    _is_nonterminal(c) && _nonterminal_marginal_error("as_mixture")
    # A no-event branch makes the observed-time mass `< 1` (a defective
    # marginal), so there is no proper `MixtureModel` over the observed delays.
    # Reject the lowering with a clear message.
    _has_no_event(c) && _no_event_marginal_error("as_mixture")
    # The `Categorical` inside the `MixtureModel` needs a normalised weight set,
    # so reject an unnormalised `Resolve` (e.g. one built directly with
    # shares that do not sum to one) with a clear error rather
    # than the confusing `DomainError` `Categorical` would otherwise throw.
    _validate_share_sum(c.share)
    return MixtureModel(
        collect(c.delays), collect(float.(c.share))
    )
end

# A defective-marginal (no-event) one_of node has no `as_mixture`: its
# observed-time mass is `< 1`, which a `MixtureModel` cannot hold. Its scalar
# `logpdf`, `cdf` and `mean` report the defective (or conditional) value
# instead; see them below. Errors with a clear message.
function _no_event_marginal_error(what::AbstractString)
    throw(
        ArgumentError(
            "a Resolve node with a no-event branch is a defective " *
                "marginal (its observed-time mass is < 1) and has no " *
                "`$(what)`; use its sub-stochastic `cdf` / `logpdf`, or " *
                "score it through the event-vector path (its " *
                "observed-outcome / no-event record)"
        )
    )
end

# A node with an outcome that is itself a tree has several times, so it has no
# scalar `logpdf`, `mean` or `as_mixture`.
@noinline function _nonterminal_marginal_error(what::AbstractString)
    throw(
        ArgumentError(
            "an outcome of this node is a chain or another tree, so the " *
                "node has no single time and no `$(what)`; draw or score it " *
                "as a record of its events (see `event_names`), or take one " *
                "outcome's time with `outcome_time`"
        )
    )
end

params(c::Resolve) = (map(params, c.delays), c.share)

# The univariate interface delegates to the mixture lowering, so a `Resolve`
# behaves as the marginal time-to-resolution wherever a distribution is needed.
# A no-event branch has no time, so a defective node's support is that of its
# occurring branches.
Base.minimum(c::Resolve) = _occurring_bound(minimum, min, Inf, c)
Base.maximum(c::Resolve) = _occurring_bound(maximum, max, -Inf, c)
function insupport(c::Resolve, x::Real)
    _has_no_event(c) || return insupport(as_mixture(c), x)
    return any(d -> !_is_no_event(d) && insupport(d, x), c.delays)
end

function _occurring_bound(f::F, op::O, init::Float64, c::Resolve) where {F, O}
    _is_nonterminal(c) && _nonterminal_marginal_error("support")
    ends = map(d -> _is_no_event(d) ? init : float(f(d)), c.delays)
    return reduce(op, ends)
end

@doc """

Mean of the one_of-outcome marginal.

For a proper node this is the ordinary mixture mean. For a defective node (a
no-event branch present) there is no unconditional mean — the marginal has an
atom at \"never\", no finite time — so this reports the conditional-on-
occurrence mean instead: the share-weighted average of the observed
branches' means, renormalised by [`occurrence_probability`](@ref).

See also: [`as_mixture`](@ref), [`occurrence_probability`](@ref)
"""
function mean(c::Resolve)
    _is_nonterminal(c) && _nonterminal_marginal_error("mean")
    return _one_of_mix_mean(c)
end

# Like `mean`, a defective node reports the conditional-on-occurrence variance:
# the mixture variance of its occurring branches, renormalised by
# `occurrence_probability`.
function var(c::Resolve)
    _is_nonterminal(c) && _nonterminal_marginal_error("var")
    return _one_of_mix_var(c)
end

# The mean and variance of a split, from functions for those of one outcome.
function _split_mean(c::Resolve, outcome_mean::F) where {F}
    return _split_average(c, outcome_mean)
end
function _split_var(c::Resolve, outcome_mean::F, outcome_var::G) where {F, G}
    second = _split_average(c, d -> outcome_var(d) + outcome_mean(d)^2)
    return second - _split_mean(c, outcome_mean)^2
end
function _split_average(c::Resolve, f::F) where {F}
    terms = map(c.share, c.delays) do p, d
        _is_no_event(d) ? zero(p) : p * f(d)
    end
    _has_no_event(c) || return sum(terms)
    occ = occurrence_probability(c)
    iszero(occ) && throw(
        ArgumentError(
            "a Resolve node with occurrence_probability == 0 (every " *
                "branch is no-event) has no conditional-on-occurrence mean: " *
                "there is no occurring branch to average over"
        )
    )
    return sum(terms) / occ
end

@doc """

Log probability density of the one_of-outcome marginal at `x`.

Routed through the AD-safe `_one_of_logmix` reduction rather than
`logpdf(as_mixture(c), x)`: `as_mixture` does `float.(share)`, which
strips an AD `Dual`/tracked type from the shares, breaking the
gradient w.r.t. a covariate case-fatality term (`logistic(Xβ)`) when a
`Resolve` is scored as a leaf of a plain (non-censored) `compose(...)` tree.
The explicit log-sum-exp keeps the probabilities' element type, so a `Dual`
propagates exactly as on the censored-tree scorer.

For a defective node (a no-event branch present) a no-event branch has no
density, so it is skipped: the result is the log sub-density
`log Σ_i p_i f_i(x)` over the occurring branches, which integrates to
[`occurrence_probability`](@ref)`(c)` and matches [`cdf`](@ref).

See also: [`as_mixture`](@ref), [`occurrence_probability`](@ref)
"""
function logpdf(c::Resolve, x::Real)
    _is_nonterminal(c) && _nonterminal_marginal_error("logpdf")
    return _chosen_again(_mixed_logpdf, c, x)
end
_mixed_logpdf(c::Resolve, x) = _one_of_logmix(c.share, c.delays, x)

@doc """

Probability density of the one_of-outcome marginal at `x`.

`exp` of the AD-safe [`logpdf`](@ref), so share gradients survive (see the
`logpdf` note on why `as_mixture` is avoided on a differentiated path).

See also: [`logpdf`](@ref)
"""
pdf(c::Resolve, x::Real) = exp(logpdf(c, x))

@doc """

Cumulative distribution function of the one_of-outcome marginal at `x`.

The share-weighted mixture cdf `Σ_i p_i F_i(x)`, summed directly so the
probabilities keep their (possibly AD `Dual`) element type rather than being
stripped by `as_mixture`'s `float.(share)`. This keeps the cdf AD-safe on
a differentiated path (e.g. a censored-survival term), matching `logpdf`.

For a defective node (a no-event branch present) a no-event branch never
contributes to \"occurred by `x`\" at any `x`, so it is skipped rather than
scored; the sum rises only to [`occurrence_probability`](@ref)`(c)` as `x → ∞`,
a proper sub-stochastic law rather than one coerced back to mass one.
[`ccdf`](@ref) of such a node flattens at the no-event probability instead of
decaying to zero.

See also: [`as_mixture`](@ref), [`occurrence_probability`](@ref)
"""
function cdf(c::Resolve, x::Real)
    _is_nonterminal(c) && _nonterminal_marginal_error("cdf")
    total = zero(float(eltype(c.share)))
    @inbounds for i in 1:_n_branches(c)
        _is_no_event(c.delays[i]) && continue
        total += c.share[i] * cdf_ad_safe(c.delays[i], x)
    end
    return total
end
# A parent that asks for the AD-safe cdf (a convolution's closed form, a
# racing node) gets the same mixture, whose terms are already AD-safe.
EpiAwareADTools.cdf_ad_safe(c::Resolve, x::Real) = cdf(c, x)

# The tails are summed in log space over the branches, so they stay accurate
# where `1 - cdf` rounds to zero. An outcome that never happens is in the
# survival at every time.
function logccdf(c::Resolve, x::Real)
    _is_nonterminal(c) && _nonterminal_marginal_error("logccdf")
    logs = map(d -> _is_no_event(d) ? 0.0 : logccdf_ad_safe(d, x), c.delays)
    return _log_weighted_sum(c.share, logs)
end
ccdf(c::Resolve, x::Real) = exp(logccdf(c, x))
EpiAwareADTools.logccdf_ad_safe(c::Resolve, x::Real) = logccdf(c, x)
EpiAwareADTools.ccdf_ad_safe(c::Resolve, x::Real) = ccdf(c, x)
function logcdf(c::Resolve, x::Real)
    p = cdf(c, x)
    return p < 0.5 ? log(p) : log1mexp(logccdf(c, x))
end

@doc """

Sample a one_of node ([`Resolve`](@ref) / [`Compete`](@ref)).

By default (`outcome = false`) the draw returns the full named event record of
the outcome that fired: a `NamedTuple` keyed by [`event_names`](@ref), a
positional origin slot then one slot per outcome, with the fired outcome's time
present and the others `missing`. This is the same self-describing record the
in-tree path produces (the node nested in a `compose(...)` tree), so a
standalone draw identifies which outcome won and feeds straight back into
[`logpdf`](@ref).

With `outcome = true` the draw instead returns the compact `(name, time)` pair
of the outcome that fired, so a standalone draw tells you which outcome/cause
won without reading the sparse record. For a [`Resolve`](@ref) the outcome is
drawn from the shares and the time from that outcome's own delay;
for a [`Compete`](@ref) a latent time is drawn per cause and the `argmin` cause
with its `min` time is returned (the marginal any-event time `min_k D_k` alone
is the pair's second element). A no-event win yields a `missing` time.

To recover the marginal time-to-resolution alone (the mixture over outcomes,
discarding which fired) sample [`as_mixture`](@ref)`(c)` instead.

A [`Resolve`](@ref) whose `share_prior` still carries an unresolved
[`no_prior`](@ref)`()` marker has nothing to draw the shares
from, so `rand` refuses eagerly, naming the node, rather than silently
drawing from the node's current fixed `share` (matching
[`Uncertain`](@ref)'s leaf-level guard).

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

node = resolve(
    :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
    share = (death = 0.3, disch = 0.7)
)
rand(MersenneTwister(1), node)                      # the named event record
rand(MersenneTwister(1), node; outcome = true)      # the (name, time) pair

# output

(:death, 2.541234182575806)
```

See also: [`event_names`](@ref), [`as_mixture`](@ref)
"""
Base.@constprop :aggressive function Base.rand(
        rng::AbstractRNG, given::AbstractOneOf; outcome::Bool = false
    )
    c = _with_drawn_priors(rng, given)
    return outcome ? _rand_outcome(rng, c) : _one_of_event_record(rng, c)
end
Base.@constprop :aggressive function Base.rand(
        c::AbstractOneOf; outcome::Bool = false
    )
    return rand(default_rng(), c; outcome)
end

# `share` refuses to draw when its attached prior is still `no_prior()`
# (estimated, no prior chosen yet), naming the node, exactly like `Uncertain`'s
# leaf-level guard (`Uncertain.jl`) refuses an unresolved parameter spec — the
# same silent-draw failure the guard prevents there. A fixed node
# (`share_prior === nothing`) or one carrying a resolved `Dirichlet`
# draws from `share`; only the unresolved marker
# refuses.
function _check_share_resolved(c::Resolve)
    c.share_prior isa NoPrior || return nothing
    throw(
        ArgumentError(
            "cannot draw from $(c): share is marked no_prior() (free, " *
                "no prior chosen yet); attach a prior with uncertain(tree; " *
                "share = prior, ...) or update(tree, table) before " *
                "drawing, or collapse first with update(tree, params)"
        )
    )
end

# The scalar marginal draw of a terminal Resolve (its share-weighted
# mixture time-to-resolution, discarding which outcome fired). Used by the plain
# flat value path (`child_rand!`), where a Resolve child is one value slot, and
# wherever the marginal time alone is wanted.
function _one_of_marginal_rand(rng::AbstractRNG, c::Resolve)
    _check_share_resolved(c)
    # A no-event outcome has no time, so the draw is `missing` when it wins.
    any(_is_no_event, c.delays) && return _rand_outcome(rng, c)[2]
    return rand(rng, as_mixture(c))
end

# Internal: sample a one_of outcome and its time, returning `(name, time)`. This
# is the compact pair view backing `rand(c; outcome = true)`; it retains which
# outcome/cause occurred, unlike the univariate marginal draw (the time only,
# which discards which outcome/cause won). Dispatches on the composer:
#
# - a `Resolve` node (below): draws the resolved outcome from the shares
# and the time from that outcome's own delay;
# - a `Compete` node (in `Compete.jl`): draws a racing-hazard outcome, a
#   latent time per cause with the `argmin` cause and its `min` time returned.
#   That is the generative dual of the `Compete` `logpdf` (`f_j ∏_{k≠j} S_k`)
#   and of the cause-resolved sub-density stream, so the Monte Carlo
#   winning-cause frequencies match the derived `Distributions.probs` split.
#
# The no-`rng` method uses the global default. Both are private (the user entry
# point is `rand(c; outcome = true)`).
function _rand_outcome end

function _rand_outcome(rng::AbstractRNG, c::Resolve)
    _check_share_resolved(c)
    i = _sample_branch(rng, c.share)
    names = component_names(c)
    # A no-event win yields `missing` (no event time recorded); a real outcome
    # draws its own delay.
    _is_no_event(c.delays[i]) && return names[i], missing
    return names[i], _total_time(rand(rng, c.delays[i]))
end

# The time to the end of an outcome that is a chain, from its steps.
_total_time(t) = t
_total_time(steps::NamedTuple) = sum(values(steps))
_total_time(steps::Tuple) = sum(steps; init = 0.0)

_rand_outcome(c::Resolve) = _rand_outcome(default_rng(), c)

# ----------------------------------------------------------------------------
# Standalone one_of event records: the shape a bare `rand(::Resolve)` /
# `rand(::Compete)` returns, and its round-trip scorer
# ----------------------------------------------------------------------------
#
# A standalone one_of node (sampled on its own, not nested in a `compose(...)`
# tree) draws the full named event record of the outcome that fired: a
# `NamedTuple` keyed by
# `_flat_event_names(c) = (:origin, component_names(c)...)`, an
# origin slot (anchored at zero) then one slot per outcome, with the fired
# outcome's time present and the others `missing`. This is the same
# self-describing record the in-tree path produces, so a standalone draw
# identifies which outcome won and round-trips through `logpdf(c, rand(c))`.
function _one_of_event_record(rng::AbstractRNG, c::AbstractOneOf)
    _is_nonterminal(c) && return _chain_outcome_record(rng, c)
    name, time = _rand_outcome(rng, c)
    T = float(_one_of_record_eltype(c))
    out = Vector{Union{Missing, T}}(missing, _event_child_nleaves(c) + 1)
    out[1] = zero(T)
    # A no-event win records no time (every outcome slot stays `missing`); a
    # real outcome fills its slot (outcome `i` at slot `i + 1`; origin at 1).
    if time !== missing
        i = something(findfirst(==(name), component_names(c)))
        out[i + 1] = convert(T, time)
    end
    names = _flat_event_names(c)
    N = length(names)
    return NamedTuple{names, NTuple{N, Union{Missing, T}}}(
        ntuple(i -> out[i], Val(N))
    )
end

# The same when an outcome is a chain, whose steps each have an event.
function _chain_outcome_record(rng::AbstractRNG, c::AbstractOneOf)
    _check_outcomes(c)
    c isa Resolve && _check_share_resolved(c)
    names = _flat_event_names(c)
    T = float(_one_of_record_eltype(c))
    times = Vector{Union{Missing, T}}(missing, length(names))
    times[1] = t = zero(T)
    name, took = _rand_outcome(rng, _first_steps(c))
    i = findfirst(==(name), component_names(c))
    # The first step was drawn with the outcome.
    steps = (nothing, _later_steps(c.delays[i])...)
    for (k, step) in zip(_outcome_blocks(typeof(c))[i], steps)
        step === nothing || (took = rand(rng, step))
        # The steps after one that does not happen do not either.
        took === missing && break
        t += took
        times[k + 1] = t
    end
    N = length(names)
    return NamedTuple{names, NTuple{N, Union{Missing, T}}}(Tuple(times))
end

# The promoted float element type of a terminal one_of node's sampled event
# times: each outcome delay's own `eltype` promoted together (a no-event marker
# carries none and is skipped). head/tail recursion, not `mapreduce`, to keep
# the promotion inferable over the heterogeneous outcome tuple (the same reason
# `_one_of_outcome_nleaves` recurses).
_one_of_record_eltype(c::AbstractOneOf) = _promote_outcome_eltype(c.delays)
_promote_outcome_eltype(::Tuple{}) = Float64
function _promote_outcome_eltype(delays::Tuple)
    rest = _promote_outcome_eltype(Base.tail(delays))
    d = first(delays)
    return _is_no_event(d) ? rest : promote_type(eltype(d), rest)
end

# The index of the outcome a standalone record observed, or `0` when it saw
# none, once the record is checked. The node is terminal, so each outcome is
# one event, after the origin.
function _recorded_outcome(c::AbstractOneOf, enames::Tuple, row::NamedTuple)
    _check_event_fields(enames, row)
    names = component_names(c)
    obs_i = 0
    for i in 1:_n_branches(c)
        row[enames[i + 1]] === missing && continue
        obs_i == 0 || throw(
            ArgumentError(
                "a standalone one_of record may observe at most one " *
                    "outcome; got outcomes $(names[obs_i]) and $(names[i])"
            )
        )
        obs_i = i
    end
    D = _row_obs_time(row)
    D === nothing && return obs_i
    if obs_i == 0
        o = row[first(enames)]
        o === missing || o <= D || throw(
            ArgumentError(
                "the record's obs_time $D is before its origin event at $o"
            )
        )
    elseif !_is_no_event(c.delays[obs_i])
        _check_within_follow_up(row[enames[obs_i + 1]], D, names[obs_i])
    end
    return obs_i
end

# Score a vector or column table of standalone one_of records.
function logpdf(c::AbstractOneOf, rows::AbstractVector{<:NamedTuple})
    R = eltype(rows)
    isconcretetype(R) && _has_open_field(R) || return _sum_records(c, rows)
    return _data_term(rows) + _one_of_table_logpdf(c, R, rows)
end

function _one_of_columns_logpdf(c::AbstractOneOf, cols::NamedTuple)
    R = _row_type(typeof(cols))
    _has_open_field(R) || return _sum_rows(c, cols)
    return _data_term(values(cols)...) + _one_of_table_logpdf(c, R, cols)
end

# Score a table whose fields may be `missing`, with row type `R`. Its times are
# read in one step, because Mooncake cannot read such a record.
function _one_of_table_logpdf(c::AbstractOneOf, ::Type{R}, table) where {R}
    enames = _flat_event_names(c)
    by_row = _is_nonterminal(c) || _uses_event_windows(Val(enames), R) ||
        :count in fieldnames(R)
    by_row &&
        return _sum_settled(c, Tables.namedtupleiterator(table))
    outcomes = _recorded_outcomes(c, enames, table)
    times = _recorded_times(_score_type(R), Val(enames), table)
    # Not a closure, as Enzyme's forward mode refuses one that holds the times,
    # which are data, with a fitted node.
    T = promote_type(_score_type(typeof(c)), eltype(times))
    total = zero(T)
    for i in eachindex(outcomes)
        total += _score_term(T, _timed_row_logpdf(c, outcomes, times, i))
    end
    return total
end
function _timed_row_logpdf(c, outcomes, times, i)
    k = outcomes[i]
    return _one_of_times_logpdf(
        c, k, _time_at(times, i, 1), _time_at(times, i, k + 1),
        _time_at(times, i, size(times, 2))
    )
end

# Which outcome each record of a table observed, and a row for each record with
# its event times and then its follow-up time. Each time is read by `_time_at`,
# which is data to Enzyme: read in place, a constant time can be taken for its
# own derivative in Enzyme's forward mode, without an error.
_time_at(times, i, k) = times[i, k]
function _recorded_outcomes(c::AbstractOneOf, enames::Tuple, cols::NamedTuple)
    return Int[
        _recorded_outcome(c, enames, map(col -> col[i], cols))
            for i in eachindex(first(cols))
    ]
end
function _recorded_outcomes(
        c::AbstractOneOf, enames::Tuple, rows::AbstractVector
    )
    return _recorded_outcomes(c, enames, Tables.columntable(rows))
end
function _recorded_times(::Type{T}, ::Val{E}, cols::NamedTuple) where {T, E}
    unseen = map(_ -> missing, first(cols))
    times = (values(NamedTuple{E}(cols))..., get(cols, :obs_time, unseen))
    return reduce(
        hcat, map(col -> T[_time_or_nan(T, v) for v in col], times)
    )
end
function _recorded_times(::Type{T}, E::Val, rows::AbstractVector) where {T}
    return _recorded_times(T, E, Tables.columntable(rows))
end

# A record with no outcome by its follow-up time `obs_time = D` is still at
# risk: it scores the probability that no outcome has occurred by `D - o`,
# `log(1 - cdf(c, D - o))`, which keeps any no-event or defective mass. With no
# follow-up time, or no origin, the record carries no information (`0`).
function _one_of_at_risk_logpdf(c::AbstractOneOf, o, D)
    (isnan(D) || isnan(o)) && return 0.0
    return _one_of_logsurvival(c, D - o)
end

_one_of_logsurvival(c::Resolve, t::Real) = logccdf(c, t)

@doc """

Score a standalone [`Resolve`](@ref) outcome record (the shape a bare `rand(c)`
returns): `log p_i + logpdf(delay_i, t)` for the fired outcome `i` at time `t`,
so `logpdf(c, rand(c))` round-trips. A column table (a `NamedTuple` of vectors)
is a multi-record source, summed per row.

A record with no outcome scores `0` unless it carries a follow-up time
`obs_time = D`: it is then right censored at `D` and scores
`log(1 - Σ_k p_k F_k(D - o))`, the probability that no outcome has occurred by
`D` (a `NoEvent` outcome's mass stays in it). An outcome observed after `D` is
an error.

See also: `rand`, [`event_names`](@ref),
[`reserved_record_fields`](@ref)
"""
logpdf(c::Resolve, x::NamedTuple) = _one_of_record_logpdf(c, x)

# Score one record of a one_of node, or a table of them.
function _one_of_record_logpdf(c::AbstractOneOf, x::NamedTuple)
    Tables.istable(x) && return _one_of_columns_logpdf(c, x)
    haskey(x, :count) && return _counted_logpdf(c, x)
    _has_open_field(typeof(x)) && return _settled_logpdf(c, x)
    enames = _flat_event_names(c)
    windows = _uses_event_windows(Val(enames), typeof(x))
    if _is_nonterminal(c)
        _check_outcomes(c)
        windows || _check_event_fields(enames, x)
        return _one_of_event_logpdf(c, x)
    end
    windows && return _one_of_event_logpdf(c, x)
    obs_i = _recorded_outcome(c, enames, x)
    T = _score_type(typeof(x))
    times = _event_times(T, Val(enames), x)
    return _one_of_times_logpdf(
        c, obs_i, first(times), times[obs_i + 1],
        _time_or_nan(T, get(x, :obs_time, missing))
    )
end

# Score one record of a `Resolve` from the outcome `obs_i` it observed (`0` for
# none), its origin `o`, that outcome's time `y` and its follow-up time `D`,
# each `NaN` when not seen.
function _one_of_times_logpdf(c::Resolve, obs_i, o, y, D)
    obs_i == 0 && return _one_of_at_risk_logpdf(c, o, D)
    # An observed non-occurrence scores the no-event mass `log q` alone.
    _is_no_event(c.delays[obs_i]) && return log(c.share[obs_i])
    isnan(o) && return 0.0
    gap = y - o
    return _one_of_condition_logpdf(c.share, c.delays[obs_i], gap, obs_i)
end

@doc """

Print a [`Resolve`](@ref) node as a recursive indented tree, labelling each
outcome with its name and share and descending into any nested
composer outcome so the whole structure is shown at once.

See also: [`Resolve`](@ref)
"""
function Base.show(io::IO, ::MIME"text/plain", c::Resolve)
    _show_composer_tree(io, c)
    return nothing
end

function Base.show(io::IO, c::Resolve)
    names = component_names(c)
    known = c.share_prior === nothing
    parts = map(1:_n_branches(c)) do k
        return known ? "$(names[k])@$(c.share[k])" : "$(names[k])"
    end
    prior = known ? "" : "; p ~ $(_prior_label(c))"
    print(io, "Resolve(", join(parts, " | "), prior, ")")
    return nothing
end

# ----------------------------------------------------------------------------
# Fixed-probability outcome probabilities (the Compete duals live in
# Compete.jl)
# ----------------------------------------------------------------------------

@doc """

The per-outcome probabilities of a fixed-probability [`Resolve`](@ref) node:
its declared shares (the no-event branch's mass is the
non-occurrence probability), returned as a `NamedTuple` keyed by the outcome
names.

This is the [`Resolve`](@ref) method of `Distributions.probs`, the standard
mixture-weight reader: a `Resolve` lowers to a `MixtureModel` (see
[`as_mixture`](@ref)), so its weights *are* the declared shares.
The racing-hazard [`Compete`](@ref) sibling derives the same split from the
hazards instead.

# Arguments
- `c`: the [`Resolve`](@ref) node whose declared shares to read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(
    :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
    share = (death = 0.3, disch = 0.7)
)
probs(node)

# output

(death = 0.3, disch = 0.7)
```

See also: [`occurrence_probability`](@ref)
"""
function probs(c::Resolve)
    return NamedTuple{component_names(c)}(c.share)
end

@doc """

The probability that an outcome occurs for a fixed-probability
[`Resolve`](@ref) node.

Each branch is taken with its probability, and its outcome then occurs with
its delay's own occurrence probability: zero for a [`NoEvent`](@ref), below
one for a defective delay (such as a gated one), and one otherwise. The node's
occurrence probability is the sum of those products.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(
    :death => Gamma(1.5, 1.0), :recover => no_event(); share = (; death = 0.3)
)
occurrence_probability(node)

# output

0.3
```

See also: `Distributions.probs`
"""
function occurrence_probability(c::Resolve)
    total = zero(float(eltype(c.share)))
    @inbounds for k in 1:_n_branches(c)
        total += c.share[k] * occurrence_probability(c.delays[k])
    end
    return total
end
