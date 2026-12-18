# Shared nesting machinery for the composers, defined once both composer types
# exist so the `Union{Sequential, Parallel}` methods resolve. A realisation of
# any composer is a flat vector of leaf values; a nested child contributes its
# own flat sub-vector, so nesting is pure concatenation and that nesting is the
# tree. These helpers do the flat-slice recursion shared by `Sequential` and
# `Parallel`. This layer adds no censored-internal behaviour.

# Implementation notes (the user-facing contract is the docstring below).
# Every method returns a literal, so `all(is_composable, children)` folds to
# `true` at compile time and the composer constructors on the `reconstruct`
# gradient path keep no branch. Used both to validate a child and to
# discriminate a one_of payload shape (`_is_prob_payload` in `Resolve.jl`),
# so a duck-typed leaf gets the right `resolve` / `compete` error rather
# than a misleading one.
@doc """

Whether a value is admissible as a composer child.

A leaf must *implement* the univariate `Distributions` interface (`params`,
`logpdf`, `rand`, `minimum`, `maximum`) but need not *subtype*
`UnivariateDistribution`, so this is a blacklist rather than a whitelist: only
the shapes the [`compose`](@ref) front ends already spend on something else are
rejected, and any other object composes with no method defined here. A `Real`
is a one_of branch probability, a `Tuple`/`AbstractVector` is a chain to lower
and a `NamedTuple` a subtree to recurse, a `Pair` is an unsplatted outcome, a
`Symbol`/`AbstractString` is a label, a `Type` is a distribution left
unconstructed and a `Function` a [`varying`](@ref) body left unwrapped.

A leaf that genuinely has one of those shapes — a leaf that subtypes `Number`,
say — opts back in with a single method, which is the only registration a leaf
ever needs:

    ComposedDistributions.is_composable(::MyNumberLeaf) = true

# Arguments
- `x`: the candidate child (a leaf, a composer node, or neither).

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.is_composable(Gamma(2.0, 1.0))

# output

true
```

```jldoctest
using ComposedDistributions, Distributions

# A branch probability is not a delay.
ComposedDistributions.is_composable(0.5)

# output

false
```

# See also
- [`value_support`](@ref): the matching type-domain leaf hook.
- [`compose`](@ref): the front end whose children this gates.
"""
is_composable(
    ::Union{
        Number, AbstractString, Symbol, AbstractArray, Tuple,
        NamedTuple, Pair, Nothing, Missing, Function, Type,
    }
) = false
is_composable(::Any) = true

@doc """

The `Distributions.ValueSupport` a leaf's draws take, in the type domain.

Fixes the `ValueSupport` an [`Uncertain`](@ref) leaf reports on its own
supertype, so a leaf that does not subtype `Distribution` can still be made
uncertain. A leaf that subtypes `Distribution` reports the support it already
declares; any other leaf is read off `Base.eltype`, integer-valued draws being
`Discrete` and anything else (including a leaf declaring no `eltype`)
`Continuous`. A duck-typed leaf therefore needs no method here unless it wants a
support its element type does not imply.

# Arguments
- `L`: the leaf TYPE (not an instance) whose value support is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.value_support(Gamma{Float64})

# output

Continuous
```

```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.value_support(Poisson{Float64})

# output

Discrete
```

# See also
- [`is_composable`](@ref): the matching admission gate for a leaf.
- [`Uncertain`](@ref): the wrapper whose supertype this fixes.
"""
value_support(::Type{<:Distribution{<:VariateForm, VS}}) where {VS} = VS
function value_support(::Type{L}) where {L}
    return eltype(L) <: Integer ? Discrete : Continuous
end

@doc """

The child names of a composer node, positionally matching
[`node_children`](@ref).

Read from the node's FIRST type parameter by default, which is the layout the
flat-vector codec already requires of any node wanting `flatten`/`unflatten`
support (see [Writing a new composer node](@ref new-composer-node)). A node
declaring its names there — the shape `Sequential`, `Parallel`, `Choose`,
`Compete` and `Resolve` all use — therefore needs no method of its own, and
the node contract is [`node_children`](@ref) and [`node_rebuild`](@ref) alone.

A node holding its names elsewhere defines this explicitly; the default throws
naming the type rather than guessing.

# Arguments
- `node`: the composer node whose child names are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.component_names(compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0))))

# output

(:onset, :report)
```

# See also
- [`node_children`](@ref): the children these name.
"""
function component_names(node::AbstractComposedDistribution)
    names = Base.unwrap_unionall(typeof(node)).parameters[1]
    _is_name_tuple(names) || _throw_no_names(node)
    return names
end

_is_name_tuple(x) = x isa Tuple && all(n -> n isa Symbol, x)

@noinline function _throw_no_names(node)
    T = nameof(typeof(node))
    throw(
        ArgumentError(
            "$(T) does not carry its child names as its first type " *
                "parameter, so `component_names` cannot be derived. Give it " *
                "that layout (the shape the flat-vector codec also " *
                "requires), or define " *
                "`ComposedDistributions.component_names(::$(T))`."
        )
    )
end

# --- generic root behaviour for a multivariate composer node ---------------
#
# A node satisfying the contract gets these off `child_nleaves`/`node_children`
# rather than needing its own, so a downstream node is usable as a standalone
# root -- it can be `rand`ed, scored, measured and inspected, not merely nested.
# That matters for fitting: DistributionsInference's default likelihood is
# `sum(record -> logpdf(obj, record), data)`, so a node with no root `logpdf`
# cannot be a fit root at all. The built-ins define their own and are
# unaffected; these are strictly more general.

Base.length(d::AbstractComposedDistribution{Multivariate}) = child_nleaves(d)

function Base.eltype(
        ::Type{T}
    ) where {T <: AbstractComposedDistribution{Multivariate}}
    P = Base.unwrap_unionall(T).parameters
    return length(P) >= 2 && P[2] isa Type && P[2] <: Tuple ?
        _composer_eltype(fieldtypes(P[2])) : Float64
end

function Base.rand(
        rng::AbstractRNG, d::AbstractComposedDistribution{Multivariate}
    )
    out = Vector{float(eltype(d))}(undef, length(d))
    child_rand!(out, 0, rng, d)
    return out
end
function Base.rand(d::AbstractComposedDistribution{Multivariate})
    return rand(default_rng(), d)
end

function Distributions.logpdf(
        d::AbstractComposedDistribution{Multivariate},
        x::AbstractVector
    )
    n = child_nleaves(d)
    length(x) == n || _throw_logpdf_dimmismatch(d, x, "event")
    return child_logpdf(d, x, 0, n)
end

# Whether an outcome's payload is itself a composer subtree (a non-terminal
# one_of branch) rather than a leaf delay. A nested `Resolve`
# (univariate but multi-slot) also counts: its event layout spans more than one
# slot. A leaf delay (including the `NoEvent` marker) is terminal. Defined here
# (not in `Resolve.jl`) so `Sequential` / `Parallel` / `Choose` are all loaded.
_is_composer_outcome(
    ::Union{Sequential, Parallel, Choose, AbstractOneOf}
) = true
_is_composer_outcome(::Any) = false

# Whether a one_of node is non-terminal: any outcome's payload is a composer
# subtree. A non-terminal one_of node is multivariate (its outcomes span their
# subtrees' event slots), so its scalar `logpdf` / `mean` / `as_mixture` error
# and its outputs are NamedTuples; an all-leaf node is the plain univariate
# (collapsible) terminal node.
_is_nonterminal(c::AbstractOneOf) = any(_is_composer_outcome, c.delays)

# A non-terminal one_of node (a `Resolve`/`Compete` whose outcomes are subtrees)
# spans multiple event slots, but the flat value path a `Sequential`/`Parallel`
# child walks (`child_nleaves`/`child_logpdf`/`child_rand!`) treats a one_of
# child as a single scalar slot (its marginal time-to-resolution). A
# non-terminal node has no scalar marginal, so the flat `rand`/`logpdf` of a
# tree nesting one would otherwise fail deep inside the mixture collapse with a
# cryptic `as_mixture` error. Composition itself stays permissive: a
# non-terminal one_of nests fine for the structural verbs
# (`update`/`prune`/`tie`/`splice`, which walk the tree by name and never touch
# the flat value vector), so the clear error lives at the flat value boundary
# rather than at construction.
@noinline function _throw_nonterminal_nesting(c)
    throw(
        ArgumentError(
            "a non-terminal one_of node (a $(nameof(typeof(c))) whose " *
                "outcomes are subtrees) cannot be scored or sampled while " *
                "nested inside a Sequential/Parallel: the flat value path " *
                "(rand/logpdf) treats a nested one_of as one scalar slot, " *
                "its time-to-resolution, but a subtree-outcome node has no " *
                "scalar marginal. Keep the subtree-outcome one_of at the top " *
                "level, or give its outcomes leaf delays. Structural edits " *
                "(update/prune/tie/splice) do work on such a nested node."
        )
    )
end

# Default positional names for a composer node, used when the front-end (or a
# positional constructor) supplies none. `_default_names(:step, 3)` is
# `(:step_1, :step_2, :step_3)`; the prefix is `:step` for `Sequential` and
# `:branch` for `Parallel`. Built as a typed tuple so the names field stays
# concretely typed.
function _default_names(prefix::Symbol, n::Int)
    return ntuple(i -> Symbol(prefix, :_, i), n)
end

# Coerce a user-supplied names collection (a tuple/vector of Symbols, or
# `nothing` for "use defaults") to a Symbol tuple of the right length. Used by
# the `compose` front-ends so every input format threads names through.
_coerce_names(::Nothing, prefix::Symbol, n::Int) = _default_names(prefix, n)
function _coerce_names(names, ::Symbol, n::Int)
    length(names) == n || throw(
        ArgumentError(
            "supplied $(length(names)) names for $n components"
        )
    )
    return Tuple(Symbol(x) for x in names)
end

# --- the public composer-node extension contract ---------------------------
#
# A composer node combines branches into one flat event vector. The three
# methods below are the contract a new node implements; they are public (see
# `public.jl`) and documented in `docs/src/developer/extending.md`. They are
# reached by the qualified name (`ComposedDistributions.child_nleaves` etc.), as
# the leaf hooks `free_leaf` / `rewrap_leaf` are. The underscored aliases
# (`child_nleaves` / `child_logpdf` / `child_rand!`) defined alongside each
# are retained for the package's existing internal callers, so dropping the
# underscore is source-compatible.
#
#   - `child_nleaves(node)`: how many flat slots the node occupies.
#   - `child_logpdf(node, x, offset, n)`: the node's contribution to the joint
#     log density, scoring the `n`-wide slice `x[offset + 1 : offset + n]`.
#   - `child_rand!(out, offset, rng, node)`: draw the node into the same slice.
#
# A node walks the flat vector by the same offset arithmetic the composer uses:
# `child_nleaves` gives the slice width, `child_logpdf` / `child_rand!` read and
# write `x[offset + 1 : offset + n]`. Composing two nodes is concatenation, so a
# nested node recurses by passing the same `(x, offset, n)` inward.

@doc raw"""
    child_nleaves(node)

Number of flat event-vector slots a composer node occupies (one per leaf below
it). Part of the public composer-node extension contract, alongside
[`child_logpdf`](@ref) and [`child_rand!`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf occupies
one slot; a nested node occupies the sum of its children's widths.

# Arguments
- `node`: the composer node or leaf distribution whose flat slot width is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.child_nleaves(node)

# output

2
```

# See also
- [`child_logpdf`](@ref): score a node's slice of the flat vector.
- [`child_rand!`](@ref): draw a node into its slice of the flat vector.
"""
function child_nleaves end

child_nleaves(::Any) = 1
child_nleaves(c::Union{Sequential, Parallel}) = length(c)
# Any OTHER multivariate composer node: the sum of its children's widths, the
# generic default for a "concatenating" node (one whose flat value vector is
# just its children's laid end to end, exactly `Sequential`/`Parallel`'s own
# semantics). A node with different combination semantics (a disjunction like
# `Choose`, above) overrides this directly.
function child_nleaves(d::AbstractComposedDistribution{Multivariate})
    return _nleaves(node_children(d))
end
# A nested `Choose` swaps in one alternative of fixed width, so it occupies a
# fixed flat slot only when every alternative has the same leaf count. The
# common width is the nested Choose's leaf count; disagreeing widths cannot
# share one flat slot and error (a `length(::Choose)` has no single answer).
function child_nleaves(c::Choose)
    n = child_nleaves(_flat_select_alternative(c))
    widths = map(child_nleaves, c.alternatives)
    all(==(n), widths) || throw(
        ArgumentError(
            "a nested Choose needs every alternative to have the same " *
                "leaf count to occupy a fixed flat slot; got $(widths)"
        )
    )
    return n
end

# Backward-compatible internal alias: the package's existing callers reach the
# node contract by the underscored name.

# Total leaf count over a tuple of children. A head/tail recursion, not
# `sum(child_nleaves, components)`: `sum(f, ::Tuple)` over a heterogeneous tuple
# is inferred `Any` on the CI compilers (`lts`/`1`) -- it lowers to a generic
# `mapreduce` whose accumulator type the older inference cannot resolve -- which
# poisons every downstream `Vector{...}(undef, _nleaves(...) + 1)` constructor
# (its length argument becomes `Any`, so the constructed array type widens to
# `Any` and the whole sampling/scoring path infers `Any`). Julia 1.12 happens to
# constant-fold the `sum` and so masks the problem locally. The recursion
# below resolves to a concrete `Int` per step on every supported version.
_nleaves(::Tuple{}) = 0
function _nleaves(components::Tuple)
    return child_nleaves(first(components)) + _nleaves(Base.tail(components))
end

# A child's declared value type, or `Union{}` when it declares none. Base's
# `eltype` fallback answers `Any` for a duck-typed leaf, which carries no
# information and must not poison the promotion -- `float(Any)` throws where
# `_composer_rand` allocates the flat draw. `Union{}` is `promote_type`'s
# identity, so a declining child is simply skipped.
_value_eltype(::Type{T}) where {T} = eltype(T) === Any ? Union{} : eltype(T)

# The promotion of a children tuple's value types, for a composer's `eltype`. A
# head/tail recursion, not `mapreduce`, for the inference reason `_nleaves`
# documents above; an all-declining tree reduces to `Union{}` and takes the
# `Float64` default rather than the `Any` that `float` cannot widen.
_promote_value_eltypes(::Tuple{}) = Union{}
function _promote_value_eltypes(types::Tuple)
    return promote_type(
        _value_eltype(first(types)),
        _promote_value_eltypes(Base.tail(types))
    )
end
function _composer_eltype(types::Tuple)
    T = _promote_value_eltypes(types)
    return T === Union{} ? Float64 : T
end

# Number of event slots a child contributes to the flat event vector.
# Distinct from `child_nleaves` (the generic value-vector layout): a `Resolve`
# node contributes one value (its marginal time-to-resolution) to the value
# vector but exposes one event slot per outcome so a record's death/discharge
# columns each land in their own slot and the observed outcome is identified
# positionally (self-dispatch). Every other child contributes the same count
# as `child_nleaves`, so the value and event layouts coincide for Resolve-free
# trees and `length`/the generic value path are untouched.
_event_child_nleaves(c) = child_nleaves(c)
# Both one_of nodes (the mixture `Resolve` and the racing-hazard `Compete`)
# expose event slots per outcome. A leaf outcome (a plain delay) occupies one
# slot; a non-terminal outcome whose payload is itself a composer subtree
# (`Sequential`/`Parallel`/`Choose`/nested `Resolve`) occupies its whole
# subtree's event-slot width, anchored at the outcome's resolution event (shared
# like a nested-composer origin). The all-leaf fast path is exactly
# `_n_branches(c)` (every outcome contributes one slot), the terminal-Resolve
# layout; a composer outcome instead recurses through `_event_child_nleaves`, so
# its sub-event slots are summed in. Dispatch on the shared supertype so the
# mixture and racing nodes share the layout.
function _event_child_nleaves(c::AbstractOneOf)
    return _one_of_outcome_nleaves(c.delays)
end

# Sum the event-slot width of each one_of outcome: a leaf outcome is one slot, a
# composer outcome is its own `_event_child_nleaves` (its subtree's slots).
# head/tail recursion for the same `Any`-inference reason as `_event_nleaves`
# (`sum`/`mapreduce` over a heterogeneous outcome tuple widens to `Any` on the
# CI compilers and poisons the downstream event-vector length).
_one_of_outcome_nleaves(::Tuple{}) = 0
function _one_of_outcome_nleaves(delays::Tuple)
    return _one_of_outcome_slots(first(delays)) +
        _one_of_outcome_nleaves(Base.tail(delays))
end

# Event-slot width of one one_of outcome's payload: a leaf delay (including the
# no-event marker) is one slot; a composer payload recurses to its subtree
# width.
_one_of_outcome_slots(::Any) = 1
function _one_of_outcome_slots(
        d::Union{
            Sequential, Parallel, Choose,
            AbstractOneOf,
        }
    )
    return _event_child_nleaves(d)
end
_event_child_nleaves(c::Union{Sequential, Parallel}) = _event_nleaves(
    c.components
)
# A nested `Choose` occupies its (common) alternative's event-slot width: every
# alternative must expose the same number of event slots to share one flat slot,
# so the chosen alternative for a row lands in the same slice whichever it is.
function _event_child_nleaves(c::Choose)
    n = _event_child_nleaves(_flat_select_alternative(c))
    widths = map(_event_child_nleaves, c.alternatives)
    all(==(n), widths) || throw(
        ArgumentError(
            "a nested Choose needs every alternative to expose the same " *
                "number of event slots to occupy a fixed flat slot; got " *
                "$(widths)"
        )
    )
    return n
end

# Total event-slot count over a tuple of children (the flat event vector minus
# its shared origin). head/tail recursion for the same reason as `_nleaves`:
# `sum(_event_child_nleaves, ::Tuple)` infers `Any` on the CI compilers and
# widens the `Vector{Union{Missing, T}}(missing, _event_nleaves(...) + 1)`
# constructor in `_tree_event_vector` to `Any`, breaking `@inferred` on the
# sampling walk on every version except the one that constant-folds it (1.12).
_event_nleaves(::Tuple{}) = 0
function _event_nleaves(components::Tuple)
    return _event_child_nleaves(first(components)) +
        _event_nleaves(Base.tail(components))
end

# Sum the per-child log-densities over the matching flat slices of `x`. A leaf
# consumes one scalar; a nested composer consumes a `child_nleaves`-long slice
# and recurses. The offset walk is pure control flow over the constant index, so
# the differentiated arithmetic sees only concrete values (AD-safe).
function _composite_logpdf(components::Tuple, x::AbstractVector)
    total = zero(eltype(x))
    offset = 0
    @inbounds for c in components
        n = child_nleaves(c)
        total += child_logpdf(c, x, offset, n)
        offset += n
    end
    return total
end

# Shared by `Sequential`/`Parallel`'s `logpdf` length guards. Interpolating
# `d` into the message would be safe today (only its `length` is read), but
# hoisting the message construction into its own `@noinline` function keeps
# the guard consistent with the codec's `DimensionMismatch` helpers
# (`codec_gen.jl`, `named_outputs.jl`), which do need this to stay
# Mooncake-safe, and shields any future message change here from the same
# `show`-in-a-differentiated-function trap.
@noinline function _throw_logpdf_dimmismatch(d, x, kind::String)
    throw(
        DimensionMismatch(
            "expected $(length(d)) $kind values, got $(length(x))"
        )
    )
end

@doc raw"""
    child_logpdf(node, x, offset, n)

A composer node's contribution to the joint log density, scoring its `n`-wide
slice `x[offset + 1 : offset + n]` of the flat event vector. Part of the public
composer-node extension contract, alongside [`child_nleaves`](@ref) and
[`child_rand!`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf scores
the one scalar at its slot; a nested node recurses into its children, passing
each its own offset.

# Arguments
- `node`: the composer node or leaf distribution to score.
- `x`: the flat event vector being scored.
- `offset`: the zero-based start index of this node's slice in `x`.
- `n`: the slice width, `child_nleaves(node)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
n = ComposedDistributions.child_nleaves(node)
x = [1.5, 2.0]
ComposedDistributions.child_logpdf(node, x, 0, n)

# output

-2.6271790639766177
```

# See also
- [`child_nleaves`](@ref): the slice width `n` to pass.
- [`child_rand!`](@ref): draw a node into its slice of the flat vector.
"""
function child_logpdf end

# A leaf occupies one flat slot: score its own value there. `missing` in the
# slot means the value was not observed (the ecosystem-wide convention, matching
# the outcome-node record): its own marginal integrates to 1 over its support,
# so an unobserved leaf contributes zero log density rather than throwing. The
# check is on the value, not a second method on `x`'s element type: a leaf base
# case dispatching on `::Any` would make an `AbstractVector{>:Missing}` method
# ambiguous with the composer methods below, and for a vector that cannot hold
# `missing` the comparison is statically false and the branch is eliminated, so
# the AD'd path is unchanged either way.
function child_logpdf(c, x, offset, ::Int)
    v = x[offset + 1]
    v === missing && return zero(nonmissingtype(eltype(x)))
    return logpdf(c, v)
end
# A nested child scores its own contiguous slice of the value vector; a `@view`
# avoids a copy and differentiates on every supported backend.
function child_logpdf(c::Union{Sequential, Parallel}, x, offset, n::Int)
    return logpdf(c, @view x[(offset + 1):(offset + n)])
end
# A nested `Choose` in the data-free flat value-vector path commits to its first
# alternative (a deterministic default so flat `logpdf`/`rand` round-trip); the
# selector-driven choice lives in the row/record path, not the flat path.
function child_logpdf(c::Choose, x, offset, n::Int)
    return child_logpdf(_flat_select_alternative(c), x, offset, n)
end
# Any OTHER multivariate composer node: sum the per-child log-densities over
# the matching sub-slices of this node's own slice, the generic
# "concatenating" default (see `child_nleaves` above).
function child_logpdf(
        d::AbstractComposedDistribution{Multivariate}, x, offset,
        n::Int
    )
    return _composite_logpdf(
        node_children(d), @view x[(offset + 1):(offset + n)]
    )
end

# Backward-compatible internal alias (see `child_nleaves`).

# The alternative a nested Choose commits to on the data-free path: the first.
# The row/record path overrides this by the row's selector value (`_pick` /
# `_resolve_selects`). This is the single source of the "Choose routes to its
# first alternative" rule shared by every tree walk -- the flat value path here,
# the event-name walk (`tree_events.jl`), the per-event moment / discretisation
# / sampling walks (`composed_moments.jl` / `censored_rand.jl`), and the AD'd
# scorer (`censored_scoring_tree.jl` / `censored_one_of.jl`). It is a pure
# structural accessor (no leaf values, no closures), so the scorer routing
# through it stays AD-safe (it inlines to the bare `first(c.alternatives)`).
_flat_select_alternative(c::Choose) = first(c.alternatives)

# Concatenate the per-child draws into one flat vector of element type `T`.
function _composite_rand(
        rng::AbstractRNG, components::Tuple, ::Type{T}; chain::Bool = false
    ) where {T}
    # A component that may not occur (a no-event outcome, a defective law)
    # leaves its event unrealised, so the draw admits `missing`.
    S = any(_may_miss, components) ? Union{Missing, T} : T
    out = Vector{S}(undef, _nleaves(components))
    offset = 0
    stopped = false
    @inbounds for c in components
        n = child_nleaves(c)
        if stopped
            # A chain's later events cannot occur once an earlier one has not.
            for k in 1:n
                out[offset + k] = missing
            end
        else
            child_rand!(out, offset, rng, c)
            chain && !(c isa Parallel) && out[offset + n] === missing &&
                (stopped = true)
        end
        offset += n
    end
    return out
end

# Whether a draw of `c` can leave an event unrealised.
_may_miss(c) = occurrence_probability(c) < 1
_may_miss(d::Union{Sequential, Parallel}) = any(_may_miss, d.components)
_may_miss(d::Choose) = any(_may_miss, d.alternatives)
function _may_miss(c::AbstractOneOf)
    return occurrence_probability(c) < 1 || any(_may_miss, c.delays)
end
_may_miss(d::AbstractComposedDistribution) = any(_may_miss, node_children(d))

@doc raw"""
    child_rand!(out, offset, rng, node)

Draw a composer node in place into its slice `out[offset + 1 : offset + n]` of the
flat output vector, where `n` is [`child_nleaves`](@ref)`(node)`. Returns
`nothing`. Part of the public composer-node extension contract, alongside
[`child_nleaves`](@ref) and [`child_logpdf`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf writes
its one slot; a nested node fills its slice by recursing into its children.

# Arguments
- `out`: the flat output vector to write into.
- `offset`: the zero-based start index of this node's slice in `out`.
- `rng`: the random number generator to draw from.
- `node`: the composer node or leaf distribution to draw.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
out = zeros(ComposedDistributions.child_nleaves(node))
ComposedDistributions.child_rand!(out, 0, Random.default_rng(), node)
all(>(0), out)

# output

true
```

# See also
- [`child_nleaves`](@ref): the slice width written.
- [`child_logpdf`](@ref): score a node's slice of the flat vector.
"""
function child_rand! end

function child_rand!(out, offset, rng::AbstractRNG, c)
    out[offset + 1] = rand(rng, c)
    return nothing
end
# A nested one_of node (a `Resolve` / `Compete` child) is one scalar value slot
# on the flat value path: its marginal time-to-resolution, not the standalone
# named event record its own `rand` returns. This matches the scalar the
# flat scorer's `child_logpdf(::UnivariateDistribution)` reads from that slot.
function child_rand!(out, offset, rng::AbstractRNG, c::AbstractOneOf)
    _is_nonterminal(c) && _throw_nonterminal_nesting(c)
    out[offset + 1] = _one_of_marginal_rand(rng, c)
    return nothing
end
function child_rand!(
        out, offset, rng::AbstractRNG, c::Union{Sequential, Parallel}
    )
    # Use the internal vector-valued realisation (`_composer_rand`), not the
    # public `rand`: the public `rand` labels a top-level multivariate draw as a
    # NamedTuple, but a nested child here is concatenated into the flat value
    # vector by position, so it must stay vector-valued.
    sub = _composer_rand(rng, c)
    @inbounds for k in eachindex(sub)
        out[offset + k] = sub[k]
    end
    return nothing
end
# A nested `Choose` samples its first alternative on the flat path, matching the
# committed alternative the flat `child_logpdf` scores.
function child_rand!(out, offset, rng::AbstractRNG, c::Choose)
    return child_rand!(out, offset, rng, _flat_select_alternative(c))
end
# Any OTHER multivariate composer node: draw each child in turn into the
# matching sub-slice of this node's own slice, the generic "concatenating"
# default (see `child_nleaves` above).
function child_rand!(
        out, offset, rng::AbstractRNG,
        d::AbstractComposedDistribution{Multivariate}
    )
    T = float(nonmissingtype(eltype(out)))
    sub = _composite_rand(rng, node_children(d), T)
    @inbounds for k in eachindex(sub)
        out[offset + k] = sub[k]
    end
    return nothing
end

# Backward-compatible internal alias (see `child_nleaves`).

# The recursive indented-tree printing and the `params`/`composed_to_table`
# traversal share the hand-rolled, type-stable helpers defined in
# `introspection.jl` (`_named_children`, `_show_children`, `_node_header`).
