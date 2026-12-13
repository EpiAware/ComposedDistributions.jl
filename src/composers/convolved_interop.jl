# ============================================================================
# ConvolvedDistributions interop: composed totals and composite leaves
# ============================================================================
#
# ComposedDistributions integrates with ConvolvedDistributions at two points:
#   - `difference(chain, other)`: the difference of two observed totals;
#   - a `Convolved` / `Difference` node as a see-through composite leaf inside a
#     tree (its component parameters inventoried and fitted in place).
#
# --- difference of two observed totals ---------------------------------------

# Collapse a composed chain operand to its observed total delay; a bare
# distribution (including a univariate `Resolve` / `Compete` marginal) is already
# the observed quantity and passes through unchanged. After collapsing, both
# operands are univariate, so the univariate ConvolvedDistributions `difference`
# runs and there is no dispatch recursion (the collapsed operands are no longer
# `Sequential`).
_observed_operand(d::Sequential) = observed_distribution(d)
_observed_operand(d) = d

@doc "

Difference of two observed total delays, `Z = X - Y`.

`difference(a, b)` accepts a [`Sequential`](@ref) chain for either operand and
collapses it to its observed total delay ([`observed_distribution`](@ref)) before
forming the `Difference`. With both operands chains, `Z` is the difference
of the two convolved totals; a bare distribution operand is used as-is. This
extends the univariate ConvolvedDistributions `difference` to composed stacks.

# Examples
```jldoctest
using ComposedDistributions, ConvolvedDistributions, Distributions

onset = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
report = Sequential(Gamma(1.5, 1.0), Gamma(1.0, 2.0))
gap = difference(onset, report)

# output

Difference distribution
Parameters:
  x      = Convolved((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), AnalyticalSolver{ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}}(GaussLegendre(64)), (pdf = false, logpdf = false, cdf = false, logcdf = false, ccdf = false, logccdf = false))
  y      = Convolved((Gamma(1.5, 1.0), Gamma(1.0, 2.0)), AnalyticalSolver{ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}}(GaussLegendre(64)), (pdf = false, logpdf = false, cdf = false, logcdf = false, ccdf = false, logccdf = false))
  method = AnalyticalSolver{ConvolvedDistributions.GaussLegendre{ConvolvedDistributions._GL{Vector{Float64}, Vector{Float64}}}}(GaussLegendre(64))
```

# See also
- [`observed_distribution`](@ref): the chain-to-total-delay collapse.
- `Difference`: the univariate difference distribution.
"
function ConvolvedDistributions.difference(a::Sequential, b; kwargs...)
    return difference(_observed_operand(a), _observed_operand(b); kwargs...)
end

function ConvolvedDistributions.difference(a, b::Sequential; kwargs...)
    return difference(_observed_operand(a), _observed_operand(b); kwargs...)
end

function ConvolvedDistributions.difference(
        a::Sequential, b::Sequential; kwargs...
    )
    return difference(_observed_operand(a), _observed_operand(b); kwargs...)
end

# --- Convolved / Difference as a see-through composite leaf ------------------
#
# A `Convolved` / `Difference` node used as a leaf is a pre-formed composite
# delay whose parameters *are* its components' parameters. The prior/params
# interface sees through it to the component leaves: `composed_to_table` inventories
# each component's scalar parameters under a `component_i` path segment (so a
# two-Gamma `Convolved` at edge `:total` lists `total.component_1.shape`,
# `total.component_1.scale`, `total.component_2.shape`, ...), and `update`
# rebuilds the composite from the updated components. A component may itself be
# an [`uncertain`](@ref) / [`Varying`](@ref) leaf or a nested composite (the walk
# recurses), so the uncertain-first codec estimates a spec'd component parameter
# like any other leaf parameter.
#
# So the composite joins the shared `node_children` / `node_rebuild` walk the
# composer nodes use: its components *are* its node children, which lets the
# deferred-leaf guards (`has_uncertain` / `has_varying`) and `instantiate` recurse
# through it with the same machinery rather than a parallel per-composite path.
# It nonetheless stays a single flat scored slot (`length` 1) and an atomic node
# to the structural edits (`prune` / `splice` navigate by child name and do not
# read `node_children`), so only the parameter inventory, reconstruction, and
# deferred-leaf resolution see inside it.

# A composite's node children are its component delays; `node_rebuild` reassembles it
# from a new component tuple, preserving the solver method. Pairing these lets the
# composite ride every `node_children` / `node_rebuild` walk.
node_children(d::Convolved) = d.components
node_children(d::Difference) = (d.x, d.y)
node_rebuild(d::Convolved, comps::Tuple) = Convolved(comps; method = d.method)
function node_rebuild(d::Difference, comps::Tuple)
    return Difference(
        comps[1], comps[2];
        method = d.method
    )
end

# The solver is the composite's fixed structure -- the one thing `node_rebuild`
# above preserves that is not a component -- so it rides an `:attribute` row,
# exactly as a `Truncated`'s bounds or a `Varying`'s covariate map do. Without
# this the composite's rows named the type and its components and silently
# dropped the solver, which is the only piece of a composite that cannot be
# re-derived from the rest of the table. Like a `Varying`'s map it is a live
# object, so the table stays an in-memory round trip.
node_attributes(d::Convolved) = (; method = d.method)
node_attributes(d::Difference) = (; method = d.method)

# The reverse: a composite takes its components positionally with the solver as
# a keyword, not the `(children, names)` the default `from_table` calls.
# The `component_i` names are positional labels the walk generates and carry no
# information, so they are discarded here rather than restored.
function from_table(
        ::Type{<:Convolved}, ::Tuple, children::Tuple,
        attrs::NamedTuple
    )
    return Convolved(children; method = attrs.method)
end
function from_table(
        ::Type{<:Difference}, ::Tuple, children::Tuple,
        attrs::NamedTuple
    )
    return Difference(children[1], children[2]; method = attrs.method)
end

# The `component_i` path segment names for an `n`-component composite leaf,
# mirroring the edge/param naming the composers use for their named children.
_composite_component_names(n::Int) = ntuple(i -> Symbol(:component_, i), n)

# Composed-table rows: the composite's own `:node`/`:attribute` rows (like any
# other composer node), then recurse into each component under a
# `component_i` segment, reusing the generic leaf walk for each component (so
# a plain, censored, uncertain, or nested-composite component is inventoried
# exactly as it would be as a standalone leaf, one row-group per component).
function _walk_rows!(sink, seen, d::Union{Convolved, Difference}, path)
    edge = _join_path(path)
    kind = _node_kind(d)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(d))
    children = node_children(d)
    names = _composite_component_names(length(children))
    for (name, child) in zip(names, children)
        _walk_rows!(sink, seen, child, (path..., name))
    end
    return nothing
end

# `update` rebuilds a composite from its updated components: the nested
# NamedTuple is keyed by `component_i`, one entry per component, each recursing
# through the leaf update (strict replace or merge-mode uncertainty). Mirrors the
# `Sequential`/`Parallel` recursion but rebuilds a `Convolved`/`Difference`,
# keeping the composite an atomic (single-slot) leaf everywhere else. A value
# aimed at the composite's own level (no `component_i` segment, whether a `Real`
# or a distribution) hits the shared unexpected-key check and errors informatively
# listing the component keys, rather than vanishing as a silent no-op.
function _update(
        d::Union{Convolved, Difference}, params::NamedTuple, shared,
        merge::Bool
    )
    children = node_children(d)
    names = _composite_component_names(length(children))
    _check_child_keys(params, names, nameof(typeof(d)), shared)
    updated = ntuple(length(names)) do i
        _update(children[i], _child_params(params, names[i]), shared, merge)
    end
    return node_rebuild(d, updated)
end

# Deferred-leaf resolution sees through a composite the same way, riding the
# shared `node_children` / `node_rebuild` walk: a composite reports `has_uncertain`
# / `has_varying` when any component does (so a fitting-loop guard and
# `observed_distribution`'s collapse guard catch an un-pinned / un-resolved
# component), and `instantiate` resolves each component against the context and
# reassembles the composite. These win over the univariate-leaf base cases
# (`false` / identity) because the concrete-type union is more specific.
has_uncertain(d::Union{Convolved, Difference}) = any(
    has_uncertain,
    node_children(d)
)
has_varying(d::Union{Convolved, Difference}) = any(
    has_varying,
    node_children(d)
)
function instantiate(d::Union{Convolved, Difference}, ctx::AbstractContext)
    return node_rebuild(d, map(c -> instantiate(c, ctx), node_children(d)))
end
