# `Shared` tags a leaf so multiple occurrences of the same name are treated as
# one free parameter (see its docstring below). It is transparent in the hot
# path: every `Distributions` method delegates to the wrapped leaf, so AD
# flows straight through; only introspection/reconstruction read the tag.

@doc """

A name-tagged leaf tied across the branches of a composed distribution.

`Shared` wraps a leaf distribution with a `tag` (a `Symbol`) marking it as a
shared parameter group. Two `Shared` leaves carrying the same tag are treated as
the same free parameter by the prior/params interface:
[`composed_to_table`](@ref) lists the group's parameters once, the flat
parameter vector holds one value for each, and [`update`](@ref) updates all
occurrences from one entry. The wrapper is transparent to scoring and sampling (every
distribution method delegates to the wrapped leaf), so it only changes how
parameters are inventoried, sampled and reconstructed.

# Fields
- the shared-parameter group name (`Symbol`) lives in the `tag` type parameter
  (read with [`shared_tag`](@ref)).
- `dist`: the wrapped leaf distribution.

# See also
- [`shared`](@ref): constructor over a name and a distribution.
- [`composed_to_table`](@ref), [`update`](@ref): dedup occurrences by tag.
"""
struct Shared{tag, D} <: UnivariateDistribution{ValueSupport}
    "The wrapped leaf distribution."
    dist::D
end

# The tag lives in the `tag` type parameter (like `NamedTuple{names}`); these
# instantiate it directly from the runtime `Symbol` `shared`/`tie` pass, with no
# call-site change from the field-based constructor.
function Shared{tag}(dist::D) where {tag, D}
    return Shared{tag, D}(dist)
end
# Both type parameters are given here, so a literal tag stays in the inferred
# type and an objective that builds a shared tree infers.
Shared(tag::Symbol, dist) = Shared{tag, typeof(dist)}(dist)

@doc """

Tag a leaf distribution as a shared parameter group named `name`.

`shared(name, dist)` marks `dist` as a tied parameter so multiple occurrences of
the same `name` in a composed distribution are handled once by the prior/params
interface (inventoried, sampled and updated as a single free parameter), with the
shared value placed in every occurrence. The result is transparent to scoring and
sampling.

`shared(name, dist)` is the *leaf-local* spelling of the tie, applied where the
leaf is built. [`tie`](@ref)`(d, paths...; name)` is the *tree-level* spelling of
the same tie: it walks a composed `d` to the named leaves and wraps each in the
exact
`shared(name, leaf)` artefact this produces. Use whichever is convenient; the
tagged occurrences are one free parameter either way.

# Arguments
- `name`: the shared-parameter group name (`Symbol`).
- `dist`: the leaf distribution to tag.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# The same incubation `inc` tied across two branches of a `choose`.
inc = shared(:inc, Gamma(2.0, 1.0))
d = choose(:index => inc,
    :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc)))
event_names(d)

# output

(:index, :sourced)
```

# See also
- [`Shared`](@ref): the tagged-leaf type.
- [`tie`](@ref): the tree-level, path-based spelling of the same tie.
"""
shared(name::Symbol, dist) = Shared(name, dist)

@doc raw"""
The shared tag of a (possibly wrapped) leaf, or `nothing` when untagged.

A `shared(:tag, dist)` leaf carries a tag that ties every occurrence to one set
of parameters. The tag survives wrapper leaves (a `Truncated`, and the
censoring / modifier wrappers whose own methods live in their owning package or
extension), so a `shared(:inc, ...)` leaf and a bare
`shared(:inc, Gamma(...))` both report `:inc`. An untagged leaf reports
`nothing`. [`composed_to_table`](@ref) uses the tag as a leaf's edge and
inventories a tied parameter once.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose tag is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.shared_tag(shared(:inc, Gamma(2.0, 1.0)))

# output

:inc
```

# See also
- [`shared`](@ref): constructs a tagged leaf.
- [`tie`](@ref): the tree-level, path-based spelling of the same tie.
"""
shared_tag(::Shared{tag}) where {tag} = tag
@inline function shared_tag(leaf)
    inner = _peel(leaf)
    return _peeled(leaf, inner) ? shared_tag(inner) : nothing
end

# `Shared` is transparent: every distribution method delegates to the wrapped
# leaf, so the hot path (logpdf/rand/cdf/quantile/...) is unchanged and AD flows
# straight through. Only the introspection/reconstruction layers read the tag.
# Leaves tied to different groups are not the same, whatever their delays.
function _same_law(a::Shared{s}, b::Shared{t}) where {s, t}
    return s === t && _same_law(a.dist, b.dist)
end

# One layer of the shared `get_dist` unwrap protocol (ConvolvedDistributions).
get_dist(d::Shared) = d.dist
occurrence_probability(d::Shared) = occurrence_probability(d.dist)
panel_breaks(d::Shared) = panel_breaks(d.dist)
density_breaks(d::Shared) = density_breaks(d.dist)
function rewrap_leaf(d::Shared{tag}, inner) where {tag}
    return Shared{tag}(rewrap_leaf(d.dist, inner))
end

# The tag is fixed structure (an `:attribute` row), and `Shared` is a wrapper
# layer of its own in `composed_to_table` (peeling to the wrapped `dist`'s
# layers through `get_dist` above), mirroring `Truncated`/`Censored`.
node_attributes(d::Shared{tag}) where {tag} = (; tag = tag)

# The reverse: the tag lives in the type parameter, so it is read back off the
# layer's own `:attribute` row rather than passed to a constructor argument.
function from_table(::Type{<:Shared}, inner, attrs::NamedTuple)
    return Shared{attrs.tag}(inner)
end

# Any modifier-owned extra parameters of the wrapped leaf survive the tag (a
# `shared(:tag, thin(...))`); the setter re-applies the tag around the rebuilt
# inner. The empty-`NamedTuple` method disambiguates the forward from the
# generic identity in introspection.jl.
# (`extra_leaf_params` forwards through the new `get_dist(::Shared)` hook.)
set_extra_leaf_params(d::Shared, ::NamedTuple{()}) = d
function set_extra_leaf_params(d::Shared{tag}, vals::NamedTuple) where {tag}
    return Shared{tag}(set_extra_leaf_params(d.dist, vals))
end

# The tag does not change the realisation type, so the element type is the
# wrapped leaf's (keeps a composed tree's `eltype`/`rand` element type correct).
Base.eltype(::Type{<:Shared{tag, D}}) where {tag, D} = eltype(D)
minimum(d::Shared) = minimum(d.dist)
maximum(d::Shared) = maximum(d.dist)
insupport(d::Shared, x::Real) = insupport(d.dist, x)
params(d::Shared) = params(d.dist)

logpdf(d::Shared, x::Real) = logpdf(d.dist, x)
# A tie is transparent to the branch density too, so a weight under it peels.
branch_logdensity(d::Shared, t::Real) = branch_logdensity(d.dist, t)
pdf(d::Shared, x::Real) = pdf(d.dist, x)
cdf(d::Shared, x::Real) = cdf(d.dist, x)
logcdf(d::Shared, x::Real) = logcdf(d.dist, x)
ccdf(d::Shared, x::Real) = ccdf(d.dist, x)
logccdf(d::Shared, x::Real) = logccdf(d.dist, x)
# The versions that can be differentiated are the wrapped leaf's as well: a
# plain `cdf` of a `Gamma` has no derivative in its shape.
for f in (
        :logpdf_ad_safe, :pdf_ad_safe, :cdf_ad_safe, :logcdf_ad_safe,
        :ccdf_ad_safe, :logccdf_ad_safe,
    )
    @eval EpiAwareADTools.$f(d::Shared, x::Real) = EpiAwareADTools.$f(d.dist, x)
end
_point_mass(d::Shared) = _point_mass(d.dist)
quantile(d::Shared, p::Real) = quantile(d.dist, p)
# The moments are the wrapped leaf's, so a sum of tied delays (a `convolved`
# with a shared component) can choose its method from them.
mean(d::Shared) = leaf_mean(d.dist)
var(d::Shared) = leaf_var(d.dist)
std(d::Shared) = std(d.dist)
Base.rand(rng::AbstractRNG, d::Shared) = rand(rng, d.dist)

@doc """

Print a [`Shared`](@ref) tagged leaf as its tag and wrapped distribution.

See also: [`shared`](@ref)
"""
function Base.show(io::IO, d::Shared)
    print(io, "shared(", repr(shared_tag(d)), ", ", _leaf_label(d.dist), ")")
    return nothing
end

# --- shared-tag collection (for dedup in params/sampling) -------------------

# Collect the first-occurrence leaf per shared tag in pre-order, as a
# `tag => leaf` ordered pairs vector. The first occurrence defines the tag's
# free parameters (its inner family) for the prior table; later occurrences
# reuse its values.
function _collect_shared(d)
    acc = Pair{Symbol, Any}[]
    seen = Set{Symbol}()
    _collect_shared!(acc, seen, d)
    return acc
end

function _collect_shared!(acc, seen, d::Union{Sequential, Parallel})
    for c in d.components
        _collect_shared!(acc, seen, c)
    end
    return nothing
end
function _collect_shared!(acc, seen, d::Choose)
    for a in d.alternatives
        _collect_shared!(acc, seen, a)
    end
    return nothing
end
function _collect_shared!(acc, seen, c::AbstractOneOf)
    for g in c.delays
        _collect_shared!(acc, seen, g)
    end
    return nothing
end
function _collect_shared!(acc, seen, leaf)
    tag = shared_tag(leaf)
    (tag === nothing || tag in seen) && return nothing
    push!(seen, tag)
    push!(acc, tag => leaf)
    return nothing
end

# --- tie: tree-level, path-based shared-leaf grouping -----------------------
#
# `shared(:tag, dist)` tags a leaf locally, where the leaf is built. `tie` is
# the same tie done at the tree level: given a composed `d` and the paths of two
# or more leaves, it walks to each named leaf and wraps it in
# `Shared(name, leaf)`, producing the exact artefact a hand-written
# `shared(name, dist)` would. Every tag consumer (`composed_to_table`,
# `update`, the flat codec, the compute-reuse) reads the tag, not how it was
# placed, so a `tie`d tree and a hand-`shared`d tree are identical. The walk
# reuses `_edit_at` (the `update` path machinery); paths take the same forms
# `event`/`update` accept (a bare `Symbol`, a dotted-path `Symbol` like
# `:"sourced.inc"`, or a tuple of edge names).

# Normalise an `event`/`update` path form to a tuple of edge-name steps:
# a tuple stays as-is, a dotted `Symbol` (`:a.b`) splits, a bare `Symbol` is one
# step. Mirrors how `event(d, name::Symbol)` accepts a path.
_tie_path(p::Tuple) = p
_tie_path(p::Symbol) = _split_edge(p)

# True for the composer (non-leaf) nodes a path can run through; a path that
# resolves to one of these is pointing at a subtree, not a tieable leaf. A
# structural check against the public abstract root, not a closed list, so a
# downstream composer node is recognised with no registration.
_is_composer_node(::AbstractComposedDistribution) = true
_is_composer_node(::Any) = false

# The tie-identity signature a tie groups by; delegates to the public
# `leaf_signature` hook (the egal-stability contract lives on its docstring).
function _tie_signature(leaf)
    return leaf_signature(leaf)
end

@doc """

Tie leaves at named paths of a composed distribution into one shared group.

`tie(d, paths...; name)` walks the composed distribution `d` to each leaf named
by `paths` and wraps it in a [`Shared`](@ref) group tagged `name`, returning the
rebuilt composed distribution. This is the tree-level, path-based spelling of
[`shared`](@ref): `tie(d, p1, p2; name = :inc)` produces the exact same artefact
as building `d` with `shared(:inc, leaf)` at each of those leaves, so every tag
consumer ([`composed_to_table`](@ref), [`update`](@ref) and the flat parameter
vector) treats the tied leaves as a single free parameter.

Each `path` takes the same forms [`event`](@ref) and [`update`](@ref) accept: a
bare `Symbol` direct child, a dotted-path `Symbol` (`:\"sourced.inc\"`, as in
[`composed_to_table`](@ref)'s `edge` column), or a tuple of edge names from the
root. Every path must resolve to a leaf (not a composer subtree), and the tied
leaves must be parameter-compatible (same inner family and parameter structure),
since they become one group.

# Arguments
- `d`: the composed distribution to tie leaves in.
- `paths`: one or more leaf paths to tie together.

# Keyword Arguments
- `name`: the shared-parameter group name (`Symbol`, required).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: tie

d = choose(:index => compose((inc = Gamma(2.0, 1.0),)),
    :sourced => compose((src = LogNormal(0.5, 0.4), inc = Gamma(2.0, 1.0))))
tied = tie(d, (:index, :inc), (:sourced, :inc); name = :inc)
composed_to_table(tied)  # the tied `inc` parameters appear once

# output

composed table (15 rows)
  edge         param     node       role       value  support      prior
  ───────────  ────────  ─────────  ─────────  ─────  ───────────  ─────
                         Choose     node
               selector  Choose     attribute  kind
  index                  Parallel   node
  index.inc              Shared     node
  index.inc    tag       Shared     attribute  inc
  index.inc              Gamma      node
  inc          alpha     Gamma      param      2.0    (0.0, Inf)
  inc          theta     Gamma      param      1.0    (0.0, Inf)
  sourced                Parallel   node
  sourced.src            LogNormal  node
  sourced.src  mu        LogNormal  param      0.5    (-Inf, Inf)
  sourced.src  sigma     LogNormal  param      0.4    (0.0, Inf)
  sourced.inc            Shared     node
  sourced.inc  tag       Shared     attribute  inc
  sourced.inc            Gamma      node
```

# See also
- [`shared`](@ref): the leaf-local spelling of the same tie.
- [`event`](@ref), [`update`](@ref): share the path forms `tie` accepts.
"""
function tie(
        d::Union{Sequential, Parallel, AbstractOneOf, Choose},
        paths...; name::Symbol
    )
    isempty(paths) && throw(
        ArgumentError(
            "tie needs at least one path to a leaf"
        )
    )
    norm = map(_tie_path, paths)
    sig = nothing
    out = d
    for (raw, path) in zip(paths, norm)
        isempty(path) && throw(
            ArgumentError(
                "tie path $(repr(raw)) is empty; a path must name a leaf"
            )
        )
        # Resolve the leaf first so a bad path or a subtree errors loudly,
        # before any rebuild. `event` descends the same name path forms.
        leaf = event(d, path...)
        _is_composer_node(leaf) && throw(
            ArgumentError(
                "tie path $(repr(raw)) points at a composer subtree " *
                    "($(nameof(typeof(leaf)))), not a leaf; tie groups leaves"
            )
        )
        leafsig = _tie_signature(leaf)
        if sig === nothing
            sig = leafsig
        elseif leafsig != sig
            throw(
                ArgumentError(
                    "tie(:$name): leaf at $(repr(raw)) is not " *
                        "parameter-compatible with the others (family/params " *
                        "$(leafsig) vs $(sig)); tied leaves become one " *
                        "parameter group"
                )
            )
        end
        out = _edit_at(out, path, leaf -> shared(name, leaf))
    end
    return out
end
