# Prior introspection helpers (`params`, `composed_to_table`, `event_names`,
# `event`); see their docstrings below. Implementation note: the `show` and
# `params`/`composed_to_table` traversals are hand-rolled, type-stable
# recursion over the component tuples, not generic tree iterators (not
# type-stable for the heterogeneous composer tree).

# --- node headers ----------------------------------------------------------

# Header label for a composer node (its type plus a count).
_node_header(d::Sequential) = "Sequential ($(length(d.components)) steps)"
_node_header(d::Parallel) = "Parallel ($(length(d.components)) branches)"
function _node_header(c::Resolve)
    prior = c.branch_prob_prior
    shown = prior === nothing ? "" : ", p ~ $(_prior_label(c))"
    return "Resolve ($(_n_branches(c)) outcomes$shown)"
end
# The prior of a `Resolve`'s probabilities, with two outcomes that of the first.
function _prior_label(c::Resolve)
    prior = c.branch_prob_prior
    prior isa Distributions.Dirichlet || return repr(prior)
    weights = Tuple(prior.alpha)
    length(weights) == 2 && return "Beta($(join(weights, ", ")))"
    return "Dirichlet([$(join(weights, ", "))])"
end
function _node_header(c::Compete)
    return "Compete ($(_n_branches(c)) racing outcomes)"
end

# Is a child a composer (has named children) or a leaf?
_is_composer_dist(::Union{Sequential, Parallel, AbstractOneOf}) = true
_is_composer_dist(::Any) = false

# Named children of a composer as `(name, child[, note])` triples. The note is
# an extra print annotation (a `Resolve` outcome's branch probability), empty
# otherwise. Hand-rolled and type-stable (a tuple comprehension over the
# constant-length component tuple).
function _named_children(d::Union{Sequential, Parallel})
    names = component_names(d)
    return ntuple(i -> (names[i], d.components[i], ""), length(d.components))
end
# Any other composer node: read children and names off the contract, so a
# downstream node renders as a tree in `show`/`inspect` rather than falling
# back to a raw struct dump. The built-ins below are more specific.
function _named_children(d::AbstractComposedDistribution)
    names = component_names(d)
    children = node_children(d)
    return ntuple(i -> (names[i], children[i], ""), length(names))
end

function _named_children(c::Resolve)
    names, known = component_names(c), c.branch_prob_prior === nothing
    return ntuple(length(names)) do i
        p = known ? "p = $(c.branch_probs[i])" :
            i == 1 && length(names) == 2 ? "p" :
            length(names) == 2 ? "1 - p" : "p[$i]"
        (names[i], c.delays[i], p)
    end
end
# A racing-hazard node has no per-outcome branch probability (it is derived), so
# its children carry the `racing` annotation instead.
function _named_children(c::Compete)
    names = component_names(c)
    return ntuple(length(names)) do i
        (names[i], c.delays[i], "racing")
    end
end

# --- recursive indented-tree show (hand-rolled, type-stable) ---------------
#
# A nested composed distribution prints as one indented tree, recursing into
# every child so the whole structure is visible at once. Shared `├─ / └─` glyphs
# and indentation: a header line for the root, then each child indented one
# level, composer children recursing and leaf delays printed inline. The compact
# `show(io, d)` one-liners on each type are kept for inline/array display.

# Entry point shared by the three composer `show(::MIME"text/plain")` methods.
function _show_composer_tree(io::IO, d)
    println(io, _node_header(d))
    _show_children(io, d, "")
    return nothing
end

# A leaf's inline label. `show(io, leaf)` is the label, routed through this
# shim so a foreign leaf type whose upstream `show` is a multi-line struct dump
# still gets a one-line label inside the tree (Distributions.jl dumps any
# distribution with a distribution-valued field, `Censored` being the one that
# reaches a tree, over several lines). A wrapper type this package or a
# downstream one OWNS needs no method here — it defines `Base.show` instead.
_leaf_label(leaf) = sprint(show, leaf)

# The label split into lines, trailing blank lines dropped. A label that is
# still multi-line (a foreign type with no shim) then keeps the tree prefix on
# every line rather than breaking out of the tree.
_leaf_label_lines(leaf) = split(rstrip(_leaf_label(leaf), '\n'), '\n')

# Print the named children of `node` under `prefix`. Each child gets a `├─ `
# connector (`└─ ` for the last); a composer child recurses with an extended
# prefix (`│  ` for non-last siblings, three spaces for the last), and a leaf's
# label continuation lines sit under that same prefix.
function _show_children(io::IO, node, prefix::String)
    children = _named_children(node)
    n = length(children)
    for i in 1:n
        last = i == n
        connector = last ? "└─ " : "├─ "
        name, child, note = children[i]
        label = isempty(note) ? "$(name): " : "$(name) ($(note)): "
        child_prefix = prefix * (last ? "   " : "│  ")
        if _is_composer_dist(child)
            println(io, prefix, connector, label, _node_header(child))
            _show_children(io, child, child_prefix)
        else
            lines = _leaf_label_lines(child)
            println(io, prefix, connector, label, first(lines))
            for line in Iterators.drop(lines, 1)
                println(io, child_prefix, line)
            end
        end
    end
    return nothing
end

# --- opt-in detailed inspection ---------------------------------------------
#
# `show` is deliberately compact (structure plus short leaf labels); `inspect`
# is the explicit opt-in for the full detail, recursing the same tree but
# printing each leaf's full `text/plain` representation (every field) under an
# indented prefix.

@doc """

Print a composed distribution's full nested detail.

`inspect(io, d)` walks the same tree as `show` but prints each leaf's full
`text/plain` representation (every field), so it is the opt-in companion to
the compact structural `show`. A composer node prints its header and
recurses; a leaf prints its detailed representation indented under its name.
Writes to `io` (default `stdout`) and returns nothing.

# Arguments
- `io`: the IO stream to print to (default `stdout`).
- `d`: the composed distribution (or bare leaf) to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: inspect

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
inspect(tree)

# output

Parallel (2 branches)
├─ onset_admit:
│  Gamma distribution
│  Parameters:
│    α = 2.0
│    θ = 1.0
└─ admit_death:
   LogNormal distribution
   Parameters:
     μ = 0.5
     σ = 0.4
```

# See also
- [`event_tree`](@ref): the nested tree of event names
- [`composed_to_table`](@ref): the flat structural inventory
"""
function inspect(io::IO, d)
    if _is_composer_dist(d)
        println(io, _node_header(d))
        _inspect_children(io, d, "")
    else
        _inspect_leaf(io, d, "")
    end
    return nothing
end

inspect(d) = inspect(stdout, d)

# Recurse the composer tree like `_show_children`, but print each leaf's full
# `text/plain` detail (rather than its compact one-line label) indented under
# its name.
function _inspect_children(io::IO, node, prefix::String)
    children = _named_children(node)
    n = length(children)
    for i in 1:n
        last = i == n
        connector = last ? "└─ " : "├─ "
        name, child, note = children[i]
        label = isempty(note) ? "$(name): " : "$(name) ($(note)): "
        child_prefix = prefix * (last ? "   " : "│  ")
        if _is_composer_dist(child)
            println(io, prefix, connector, label, _node_header(child))
            _inspect_children(io, child, child_prefix)
        else
            println(io, prefix, connector, label)
            _inspect_leaf(io, child, child_prefix)
        end
    end
    return nothing
end

# A leaf's detail lines, indented under `prefix`, one line at a time (so a
# multi-line detail stays aligned). The lines come from the `leaf_detail_lines`
# hook so a leaf-wrapper layer can supply richer per-leaf detail.
function _inspect_leaf(io::IO, leaf, prefix::String)
    for line in leaf_detail_lines(leaf)
        println(io, prefix, line)
    end
    return nothing
end

@doc raw"""

Per-leaf `inspect` detail lines for a (possibly wrapped) leaf.

The leaf-detail extension point [`inspect`](@ref) reads through
`_inspect_leaf`: the generic method returns the leaf's full `text/plain` show,
split into lines so a multi-line struct dump stays aligned under its tree
prefix. A leaf-wrapper type (censoring in CensoredDistributions, the modifiers
in ModifiedDistributions) adds its own method dispatching on its own type, to
surface the inner free delay's detail instead of the wrapper's raw struct
dump. Pair with [`uncertain_specs`](@ref), the sibling extension hook for the
`prior` column.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to render.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_detail_lines(Gamma(2.0, 1.0))

# output

4-element Vector{SubString{String}}:
 \"Gamma distribution\"
 \"Parameters:\"
 \"  α = 2.0\"
 \"  θ = 1.0\"
```

# See also
- [`free_leaf`](@ref), [`rewrap_leaf`](@ref): the sibling leaf-wrapper hooks.
- [`inspect`](@ref): the tree-printing entry point this feeds.
"""
leaf_detail_lines(leaf) = split(sprint(show, MIME"text/plain"(), leaf), '\n')

# --- nested name-keyed params (hand-rolled, type-stable) --------------------

@doc """

Nested, name-keyed parameters of a composed distribution.

Returns a `NamedTuple` keyed by the node names, each value the `params` of that
child (recursing into nested composers; a leaf delegates to its standard/
extended `Distributions.params`). A `Resolve` node contributes a name-keyed
NamedTuple of its outcomes plus a `branch_probs` entry. This nested form is for
prior introspection via [`composed_to_table`](@ref); a composed distribution
reconstructs through [`compose`](@ref), not through `Distribution(params...)`.

See also: [`composed_to_table`](@ref), [`event_names`](@ref), [`event`](@ref)
"""
function _composed_params(d::Union{Sequential, Parallel})
    names = component_names(d)
    vals = map(_child_params, d.components)
    return NamedTuple{names}(vals)
end

_child_params(c::Union{Sequential, Parallel}) = _composed_params(c)
_child_params(c::Resolve) = _one_of_params(c)
_child_params(c::Compete) = _hazard_one_of_params(c)
_child_params(c::Choose) = _select_params(c)
_child_params(c) = params(c)

# Any OTHER composer node's nested params: name-keyed, recursing into each
# child through `_child_params` (which falls through to plain `params` for a
# leaf child, and back into this method for a further-nested custom node).
# Mirrors `_composed_params` above, generalised off `node_children`/
# `component_names` rather than the `.components` field.
function params(d::AbstractComposedDistribution)
    names = component_names(d)
    vals = map(_child_params, node_children(d))
    return NamedTuple{names}(vals)
end

# A racing-hazard node's nested params: each outcome name -> its delay's params.
# There is no `branch_probs` entry (the winning probability is derived).
function _hazard_one_of_params(c::Compete)
    return NamedTuple{component_names(c)}(map(params, c.delays))
end

# A `Resolve` node's nested params: each outcome name -> its delay's params,
# plus a `branch_probs` entry carrying the outcome probabilities (a fixed node)
# or the K-1 stick coordinates (an uncertain node), so the codec flattens the
# same estimated representation the table lists.
function _one_of_params(c::Resolve)
    outcome_vals = map(params, c.delays)
    outcomes = NamedTuple{component_names(c)}(outcome_vals)
    return merge(outcomes, (; branch_probs = _branch_prob_params(c)))
end

# The nested-params entry for the branch probabilities: the raw probability
# tuple for a fixed node, or the K-1 stick coordinates (keyed `:stick_k`) when
# the node carries an attached `Dirichlet` or `no_prior()` marker, so
# `flatten`/`unflatten` round-trip the estimated stick subset.
_branch_prob_params(c::Resolve) = _branch_prob_params(c, c.branch_prob_prior)
_branch_prob_params(c::Resolve, ::Nothing) = c.branch_probs
function _branch_prob_params(
        c::Resolve,
        ::Union{Distributions.Dirichlet, NoPrior}
    )
    v = _simplex_to_stick(collect(c.branch_probs))
    names = _stick_param_names(length(component_names(c)))
    return NamedTuple{names}(Tuple(v))
end

# A `Choose` node's nested params: a NamedTuple keyed by the alternative names,
# each value the alternative's own `_child_params` (recursing into a nested
# composer, delegating to `params` at a leaf). The public `params(::Choose)`
# stays positional (mirroring `params(::Resolve)`), but this name-keyed form is
# what the nested params tree threads when a `Choose` is a child, so a `Choose`
# under a `Sequential`/`Parallel` yields a name-keyed subtree rather than a
# positional tuple. Per-branch params are namespaced per alternative
# (`index.…`/`sourced.…`); a tag shared across alternatives via
# `shared(:tag,...)` still appears once per occurrence here and is
# inventoried/sampled once by `composed_to_table`/the prior model.
function _select_params(d::Choose)
    vals = map(_child_params, d.alternatives)
    return NamedTuple{component_names(d)}(vals)
end

# --- censoring-transparent leaves ------------------------------------------
#
# A composed leaf may itself be a censored delay (e.g. a
# `double_interval_censored(Gamma(...))`, i.e. an
# `IntervalCensored{Truncated{PrimaryCensored{Gamma}}}`). The censoring bounds
# (primary event, truncation, interval) are fixed structure, not free
# parameters; only the inner delay's parameters (the `Gamma` alpha/theta) are
# free. `free_leaf` peels the fixed censoring off to the inner free delay, and
# `rewrap_leaf` rebuilds the same censoring around a new inner delay. The
# introspection (`composed_to_table`, names) and reconstruction layers go
# through these, so a censored leaf is transparent: its rows show only the
# inner free params and it round-trips by re-censoring the rebuilt delay. A
# plain leaf is the identity for both. The public `Distributions.params` is
# unchanged.

@doc raw"""

Innermost free delay of a (possibly wrapped) leaf.

The base identity contract: a plain leaf is its own free leaf, and a `Truncated`
peels to its untruncated inner delay (the truncation bounds are fixed structure,
not free parameters). A wrapper type (censoring in CensoredDistributions, the
modifiers in ModifiedDistributions) adds its own method dispatching on its own
type, so a composed leaf is transparent to the prior/params interface. Pair with
[`rewrap_leaf`](@ref), which rebuilds the same wrapper around a new inner delay.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to peel.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: free_leaf

free_leaf(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`rewrap_leaf`](@ref): the inverse rebuild.
"""

# The single-layer peel the read-through leaf-wrapper hooks (`free_leaf`,
# `uncertain_specs`, `extra_leaf_params`, `shared_tag`) recurse through. A
# wrapper type defines `ConvolvedDistributions.get_dist` returning its inner
# distribution (with `rewrap_leaf` as the inverse) and every read-through hook
# forwards through it. A plain leaf's `get_dist` is itself, which stops the
# peel. A `get_dist` that returns a vector belongs to a distribution with
# several components (a `Convolved`, a `Product`), which is a leaf here.
#
# The peel stops when the inner value has the leaf's own type, so a wrapper
# should store its inner distribution in a field typed by its own type
# parameter; `TestUtils.test_leaf_protocol_completeness` checks for a wrapper
# whose abstractly typed field would stop the peel early.
@inline _peel(leaf) = _peel_layer(leaf, get_dist(leaf))
@inline _peel_layer(leaf, inner) = inner
@inline _peel_layer(leaf, ::AbstractVector) = leaf

# Whether `_peel(leaf)` peeled a layer off `leaf`, decided from the two
# types alone. A wrapper holds its inner delay in a field typed by its own type
# parameter, so its inner always has a different type from the wrapper, and a
# plain leaf's inner is itself. Deciding by dispatch constant-folds, so every
# peel below inlines to straight field reads; a runtime `inner === leaf` test
# does not fold for a plain leaf and leaves a self-recursive call behind in
# each peel, which Mooncake then traces as a rule of its own.
@inline _peeled(leaf, inner) = true
@inline _peeled(::T, ::T) where {T} = false

@doc raw"""

Innermost free delay of a (possibly wrapped) leaf.

The base identity contract: a plain leaf is its own free leaf, and a wrapper
peels one `ConvolvedDistributions.get_dist` layer at a time to the inner free
delay. A wrapper type (censoring in CensoredDistributions, the modifiers in
ModifiedDistributions) defines `get_dist` on its own type and the peel follows
automatically. Pair with [`rewrap_leaf`](@ref), which rebuilds
the same wrapper around a new inner delay.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to peel.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.free_leaf(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`rewrap_leaf`](@ref): the inverse rebuild.
"""
@inline function free_leaf(leaf)
    inner = _peel(leaf)
    return _peeled(leaf, inner) ? free_leaf(inner) : leaf
end

# A bare leaf IS its own inner distribution, so rebuilding it is just the new
# delay. A wrapper is not: it peels to something else through `get_dist`, and
# returning `inner` here would discard the fixed structure it carries (a
# censoring window, a scale, a tie) with no error, leaving every later
# `logpdf`/`rand` quietly wrong. That is a silent wrong answer on the fit path,
# since `reconstruct` rebuilds through `update`, so the mismatch is refused
# rather than absorbed. Every wrapper shipped here defines its own method and
# never reaches this branch.
@doc raw"""

Rebuild the same wrapper around a new inner delay `inner`.

The inverse of [`free_leaf`](@ref): the base identity returns `inner`, and a
`Truncated` re-applies its bounds around the rebuilt inner delay. A wrapper type
adds its own method on its own type, so `rewrap_leaf(leaf, free_leaf_of_new)`
carries the fixed structure across a parameter update.

# Arguments
- `leaf`: the wrapped leaf whose fixed structure is re-applied.
- `inner`: the new inner delay to wrap.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: rewrap_leaf

rewrap_leaf(truncated(Gamma(2.0, 1.0); upper = 10.0), Gamma(3.0, 1.5))

# output

Truncated Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
Truncation:
  upper = 10.0
```

# See also
- [`free_leaf`](@ref): peel to the inner free delay.
"""
function rewrap_leaf(leaf, inner)
    _peeled(leaf, _peel(leaf)) || return inner
    return _throw_missing_rewrap(leaf)
end

@noinline function _throw_missing_rewrap(leaf)
    T = nameof(typeof(leaf))
    throw(
        ArgumentError(
            "$(T) defines `get_dist` but not `rewrap_leaf`, so " *
                "rebuilding it would silently drop the wrapper layer it " *
                "carries. Define " *
                "`ComposedDistributions.rewrap_leaf(d::$(T), inner)` " *
                "returning a $(T) rebuilt around `inner`, keeping the " *
                "layer's own fixed fields."
        )
    )
end
# The AD-safe constructor, because the mass between the bounds depends on the
# parameters: Enzyme drops its derivative from `truncated`, without an error.
function rewrap_leaf(d::Truncated, inner)
    return truncated_ad_safe(
        rewrap_leaf(d.untruncated, inner); lower = d.lower,
        upper = d.upper
    )
end

@doc raw"""

The constructor that rebuilds a leaf's free delay from a positional tuple of
parameter values, in [`leaf_param_names`](@ref) order (excluding any trailing
[`extra_leaf_params`](@ref), which `_update_leaf` splits off and re-attaches
around the rebuild).

The base identity returns the inner delay's type constructor, which is right
for a Distributions.jl family whose `params` are its constructor arguments.

A leaf type whose free parameters are not its native constructor arguments
needs a different rebuild. [`rebuild_leaf`](@ref) is the extension point for
that — an ordinary method taking the leaf and the value tuple, with no
constructor-identity contract to keep — and should be overridden first. Only
override `leaf_ctor` itself when the constructor value is also needed on its
own, e.g. as half of a tied group's identity (see [`leaf_signature`](@ref)).

# Arguments
- `leaf`: the leaf whose free delay is rebuilt.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ctor = ComposedDistributions.leaf_ctor(Gamma(2.0, 1.0))
ctor(3.0, 1.5)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# See also
- [`rebuild_leaf`](@ref): the value-tuple rebuild `_update_leaf` actually
  calls; override this first for a non-native leaf.
- [`leaf_signature`](@ref): the tie-identity pairing this constructor feeds.
- [`free_leaf`](@ref): peel to the inner free delay.
- [`rewrap_leaf`](@ref): re-apply the fixed structure around a rebuilt delay.
"""
function leaf_ctor(leaf)
    inner = free_leaf(leaf)
    # A bare leaf: its own type constructor rebuilds it. Reached only when no
    # override applies, since an override is the more specific method.
    _peeled(leaf, inner) || return Base.typename(typeof(leaf)).wrapper
    # A wrapper (`Truncated`, `Uncertain`, `Shared`, a censored or modified
    # leaf): recurse rather than read the peeled type directly, so an inner
    # leaf's override is honoured through the wrapper. `leaf_param_names` peels
    # and then dispatches `param_names` for the same reason; the two must agree
    # or a wrapped leaf would report one set of names and rebuild from another.
    return leaf_ctor(inner)
end

@doc raw"""

Rebuild a leaf's free delay from a positional tuple of parameter values, in
[`leaf_param_names`](@ref) order (excluding any trailing
[`extra_leaf_params`](@ref), which `_update_leaf` splits off and re-attaches
around the rebuild).

This is the reconstruction hook `_update_leaf` actually calls: `update`, the
`unflatten` then `update` posterior read-back, `uncertain`'s pinning path, and
a tied leaf's rebuild all go through it. The default peels one
[`free_leaf`](@ref) layer at a time and recurses, so an override on the inner
leaf is reached through any wrapper (`Truncated`, `Uncertain`, `Shared`, a
censored or modified leaf), exactly like [`leaf_ctor`](@ref)'s own peeling.
Once the leaf is its own free delay, the default composes `leaf_ctor` with the
value tuple, `leaf_ctor(leaf)(vals...)`, so a native-family leaf needs no
method here. Where that constructor takes a `check_args` keyword, the rebuild
passes `check_args = false`: a proposal at the support boundary (a parameter
underflowed to zero during AD or HMC) then gives a non-finite log density
rather than throwing. The user-facing constructors keep their checks.

A leaf type whose free parameters are not its native constructor arguments —
a moment-parameterised wrapper reporting a mean and a standard deviation
rather than a shape and a scale, or a type carrying its family in a type
parameter the bare constructor cannot infer positionally — overrides this
directly instead of `leaf_ctor`. Unlike `leaf_ctor`, `rebuild_leaf` carries no
egal-stability contract (see [`leaf_signature`](@ref) for that one): an
ordinary method is enough, no callable struct required. Because the default
peels down to the free delay before dispatching, such an override is honoured
whether the leaf is used bare or under `truncated`, `uncertain`, `shared`, or
any other wrapper.

# Arguments
- `leaf`: the leaf whose free delay is rebuilt.
- `vals`: the leaf's native parameter values, positional, in
  [`leaf_param_names`](@ref) order.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.rebuild_leaf(Gamma(2.0, 1.0), (3.0, 1.5))

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# See also
- [`leaf_ctor`](@ref): the constructor this default rebuild composes.
- [`leaf_signature`](@ref): the tie-identity pairing, kept separate from
  reconstruction.
"""
function rebuild_leaf(leaf, vals::Tuple)
    inner = free_leaf(leaf)
    _peeled(leaf, inner) || return _unchecked_build(leaf_ctor(leaf), vals)
    return rebuild_leaf(inner, vals)
end

# Build without the argument check where the constructor supports it, so a
# sampler or AD proposal at the support boundary (a parameter underflowed to
# zero, say) gives a non-finite log density rather than throwing mid-gradient.
# User-facing constructors keep their validation.
function _unchecked_build(ctor, vals::Tuple)
    _ctor_has_check_args(ctor, vals) && return ctor(vals...; check_args = false)
    return ctor(vals...)
end

@doc raw"""

Leaf-level distribution-valued parameter specs, or `nothing` for a fixed leaf.

The uncertain-spec protocol: a `NamedTuple` of a leaf's distribution-valued
parameters (its attached priors), keyed by parameter name, or `nothing` when
the leaf carries no attached prior. The base identity returns `nothing`, and a
`Truncated` peels to its untruncated inner delay's specs (the truncation
bounds are fixed structure, not free parameters). [`Uncertain`](@ref) reports
its own specs (see Uncertain.jl), and a leaf-wrapper type (censoring in
CensoredDistributions, the modifiers in ModifiedDistributions) adds its own
method dispatching on its own type and forwarding to its inner delay's specs,
so an uncertain prior attached under a wrapper still reaches
[`composed_to_table`](@ref)'s `prior` column. Without a forwarding method the
attached prior is silently dropped and the parameter is treated as fixed.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.uncertain_specs(Gamma(2.0, 1.0)) === nothing

# output

true
```

# See also
- [`free_leaf`](@ref), [`rewrap_leaf`](@ref): the sibling leaf-wrapper hooks.
- [`leaf_detail_lines`](@ref): the sibling extension hook for `inspect`
  rendering.
- [`has_uncertain`](@ref): the boolean check built on this protocol.
"""
@inline function uncertain_specs(leaf)
    inner = _peel(leaf)
    return _peeled(leaf, inner) ? uncertain_specs(inner) : nothing
end

@doc raw"""
The extra, modifier-owned parameters of a leaf, keyed by name.

A `NamedTuple` mapping each extra-parameter name to a `(value, support)`
`NamedTuple`: `value` is the parameter's current value and `support` the
`(lower, upper)` bounds a default prior is derived from. The default (a plain
leaf, no extras) is the empty `NamedTuple` `(;)`, and a `Truncated` peels to its
untruncated inner delay. A modifier layer that owns a free parameter which is
not one of the inner delay's native parameters plugs in by defining this on its
own wrapper type. The thinning factor of `thin(d, p)` (ModifiedDistributions'
`ThinOp`) is the first instance: it reports `(thin = (value = p, support =
(0.0, 1.0)),)`, at which point [`composed_to_table`](@ref) surfaces a `:thin`
row and [`update`](@ref) round-trips it.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.extra_leaf_params(Gamma(2.0, 1.0))

# output

NamedTuple()
```

# See also
- [`set_extra_leaf_params`](@ref): the setter dual that rebuilds the leaf.
- [`leaf_param_names`](@ref): appends the extra names after the native ones.
"""
@inline function extra_leaf_params(leaf)
    inner = _peel(leaf)
    return _peeled(leaf, inner) ? extra_leaf_params(inner) : (;)
end

@doc raw"""
Set a leaf's extra, modifier-owned parameters by name and rebuild the leaf.

The setter dual of [`extra_leaf_params`](@ref): `vals` is a `NamedTuple` mapping
each extra name to a new value (the support is fixed structure, not passed), and
the leaf is rebuilt carrying the updated values. The default no-extras method is
the identity on the empty `NamedTuple`, and a `Truncated` re-applies its bounds
around the rebuilt inner delay. A modifier layer that owns an extra parameter
defines this on its own wrapper type, rebuilding around the new value.

# Arguments
- `leaf`: the leaf whose extra parameters are set.
- `vals`: a `NamedTuple` of extra name to new value.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.set_extra_leaf_params(Gamma(2.0, 1.0), (;))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`extra_leaf_params`](@ref): reads the extra parameters and their supports.
"""
set_extra_leaf_params(leaf, ::NamedTuple{()}) = leaf
set_extra_leaf_params(d::Truncated, ::NamedTuple{()}) = d
function set_extra_leaf_params(d::Truncated, vals::NamedTuple)
    return truncated_ad_safe(
        set_extra_leaf_params(d.untruncated, vals);
        lower = d.lower, upper = d.upper
    )
end

# Whether a leaf distribution constructor `ctor` accepts a `check_args` keyword
# for the sampled value tuple `vals`. `_unchecked_build` uses it so leaf
# reconstruction skips the argument check (a sampler probing an out-of-support
# point yields a non-finite log density rather than throwing mid-gradient) only
# where the family supports it.
#
# Decided by dispatch, with no method-table reflection on the AD path (Mooncake
# forward has no rule for the `hasmethod` lookup): when the package loads, one
# `true` method is defined for each Distributions family whose constructor
# takes a `check_args` keyword, so method selection settles the answer at
# compile time. A family outside that set, or a callable `leaf_ctor` instance,
# falls back to `false` and is built with its checks.
_ctor_has_check_args(ctor, vals::Tuple) = false
for T in unique(
        T for T in (getfield(Distributions, n) for n in names(Distributions))
            if T isa Type && T <: Distributions.Distribution &&
            any(m -> :check_args in Base.kwarg_decl(m), methods(T))
    )
    @eval _ctor_has_check_args(::Type{<:$T}, ::Tuple) = true
end

# --- parameter-name introspection for leaves -------------------------------

# Greek-letter fieldnames (`α`, `θ`, ...) transliterated to their English
# spelling, generation-time-only (called from inside `_derived_param_names`'s
# `@generated` body, never at runtime). Julia's parser already normalises
# identifiers to NFC, so no `Unicode` dependency is needed here; every
# fieldname of every constructible exported univariate family in
# Distributions.jl is either plain ASCII or one of these single characters.
# Anything not in the map passes through unchanged -- a non-ASCII `Symbol` is a
# legal `NamedTuple` key, so pass-through is safe, just less friendly.
const _GREEK_TO_LATIN = Dict{Char, String}(
    'α' => "alpha", 'β' => "beta", 'γ' => "gamma", 'δ' => "delta",
    'ε' => "epsilon", 'ζ' => "zeta", 'η' => "eta", 'θ' => "theta",
    'ι' => "iota", 'κ' => "kappa", 'λ' => "lambda", 'μ' => "mu",
    'ν' => "nu", 'ξ' => "xi", 'ο' => "omicron", 'π' => "pi",
    'ρ' => "rho", 'σ' => "sigma", 'ς' => "sigma", 'τ' => "tau",
    'υ' => "upsilon", 'φ' => "phi", 'χ' => "chi", 'ψ' => "psi",
    'ω' => "omega",
    'Α' => "Alpha", 'Β' => "Beta", 'Γ' => "Gamma", 'Δ' => "Delta",
    'Ε' => "Epsilon", 'Ζ' => "Zeta", 'Η' => "Eta", 'Θ' => "Theta",
    'Ι' => "Iota", 'Κ' => "Kappa", 'Λ' => "Lambda", 'Μ' => "Mu",
    'Ν' => "Nu", 'Ξ' => "Xi", 'Ο' => "Omicron", 'Π' => "Pi",
    'Ρ' => "Rho", 'Σ' => "Sigma", 'Τ' => "Tau", 'Υ' => "Upsilon",
    'Φ' => "Phi", 'Χ' => "Chi", 'Ψ' => "Psi", 'Ω' => "Omega"
)

@doc raw"""

Spell a parameter name in Latin letters.

Each Greek letter in `name` becomes its English spelling (`α` to `alpha`,
`θ` to `theta`); other characters pass through unchanged, and a plain ASCII
name is returned as it is. This is how the parameter table names a leaf's
parameters from its field names.

# Arguments
- `name`: a field or parameter name.

# Examples
```jldoctest
using ComposedDistributions

ComposedDistributions.transliterate_param_name(:α),
ComposedDistributions.transliterate_param_name(:μ_log)

# output

(:alpha, :mu_log)
```
"""
function transliterate_param_name(s::Symbol)
    str = String(s)
    isascii(str) && return s
    buf = IOBuffer()
    for c in str
        write(buf, get(_GREEK_TO_LATIN, c, string(c)))
    end
    return Symbol(String(take!(buf)))
end

# The type-domain derivation. `D` is the leaf type, `P` the type of
# `params(leaf)` (a `Tuple` type); both are `Const` at every call site, so the
# body below -- Base type reflection only, nothing user-extensible -- runs
# once per `(D, P)` pair at specialization time and the generated method body
# is a literal tuple of `Symbol`s. `fieldcount(P)` (not `length(params(d))`)
# is what keeps the arity in the type domain.
#
# Falls back to positional `:param_1, :param_2, ...` whenever the leaf's own
# fields don't line up 1:1 with its `params` in order: too few fields, a
# fieldtype mismatch at some slot, or (after transliteration) a name collision.
# That fallback is intentionally silent -- see `param_names`'s docstring for
# how a leaf whose fields do not line up overrides this.
@generated function _derived_param_names(::Type{D}, ::Type{P}) where {D, P}
    n = fieldcount(P)
    positional = ntuple(i -> Symbol(:param_, i), n)
    n == 0 && return :(())
    fns = fieldnames(D)
    length(fns) < n && return :($positional)
    for i in 1:n
        fieldtype(D, i) === fieldtype(P, i) || return :($positional)
    end
    names = ntuple(i -> transliterate_param_name(fns[i]), n)
    length(unique(names)) == n || return :($positional)
    return :($names)
end

@doc raw"""

The scalar parameter names of a leaf distribution, matched positionally to
`params(leaf)`.

Distributions.jl exposes parameter values through `params` but not their names,
so the names are derived from the leaf's own type: the first `N` fieldnames of
`typeof(leaf)`, transliterated (Greek letters to their English spelling), where
`N` is the arity of `params(leaf)`. This works with no method of its own for
any type whose fields line up 1:1 with `params`, in order -- the common case for
a Distributions.jl-conforming family. A leaf whose fields don't line up (either
because the arity is short, or because a field's declared type disagrees with
the matching `params` slot, or because two transliterated names collide) falls
back to `:param_1, :param_2, ...`. A wrapper (`Truncated`, `Uncertain`,
`Shared`, a censoring/modifier layer) reports its inner leaf's names, read
through `get_dist`.

A leaf type whose free parameters are not aligned with its own fields overrides
this explicitly, in step with [`leaf_ctor`](@ref): the two together fix the
coordinates that `composed_to_table`, `uncertain` and the flat codec work in. A
moment-parameterised wrapper naming a mean and a standard deviation, rather
than a shape and a scale, is the motivating case. The override returns a
constant tuple: names that depend on a value make `unflatten` and `reconstruct`
type-unstable.

# Arguments
- the leaf distribution whose parameter names are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`leaf_ctor`](@ref): the matching rebuild.
- `get_dist`: the peel a wrapper's own names follow.
"""
function param_names(d)
    inner = _peel(d)
    _peeled(d, inner) && return param_names(inner)
    return _derived_param_names(typeof(d), typeof(params(d)))
end
# Its first field is another distribution, not its shape.
param_names(::Distributions.InverseGamma) = (:alpha, :theta)

@doc raw"""

The range each parameter of a leaf distribution can take, matched to
`params(leaf)`.

`param_supports(leaf)` returns a tuple with a `(lower, upper)` pair for each
parameter. A parameter whose range is not known has `nothing` in its place.

The common `Distributions.jl` families have their ranges here. For any other
type each entry is `nothing`, so that code needing a bound can stop instead of
using a wrong one. Give a type its ranges with a method:

```julia
ComposedDistributions.param_supports(::MyDelay) = ((0.0, Inf), (-Inf, Inf))
```

A wrapper (`Truncated`, `Uncertain`, `Shared`, a censoring or modifier layer)
has the ranges of its inner leaf.

# Arguments
- the leaf distribution whose parameter ranges are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.param_supports(LogNormal(1.5, 0.4))

# output

((-Inf, Inf), (0.0, Inf))
```

# See also
- [`param_names`](@ref): the names of the same parameters.
- [`composed_to_table`](@ref): lists each range in its `support` column.
"""
function param_supports(d)
    inner = _peel(d)
    _peeled(d, inner) && return param_supports(inner)
    return map(_ -> nothing, params(d))
end

const _REAL_LINE = (-Inf, Inf)
const _POSITIVE = (0.0, Inf)
const _UNIT = (0.0, 1.0)
for (families, supports) in (
        (
            (
                :Normal, :LogNormal, :LogitNormal, :NormalCanon, :Cauchy,
                :Laplace, :Logistic, :Gumbel, :Levy,
            ),
            (_REAL_LINE, _POSITIVE),
        ),
        (
            (
                :Gamma, :Erlang, :Weibull, :InverseGamma, :InverseGaussian,
                :Frechet, :LogLogistic, :Pareto, :Beta, :BetaPrime,
                :FDist, :Skellam,
            ),
            (_POSITIVE, _POSITIVE),
        ),
        (
            (:Exponential, :Rayleigh, :Chi, :Chisq, :TDist, :Poisson),
            (_POSITIVE,),
        ),
        ((:Geometric, :Bernoulli), (_UNIT,)),
        ((:NegativeBinomial, :Binomial), (_POSITIVE, _UNIT)),
        ((:Uniform,), (_REAL_LINE, _REAL_LINE)),
        (
            (:GeneralizedExtremeValue, :GeneralizedPareto, :SkewNormal),
            (_REAL_LINE, _POSITIVE, _REAL_LINE),
        ),
        ((:Dirac,), (_REAL_LINE,)),
    )
    for T in families
        # An older Distributions has fewer of these.
        isdefined(Distributions, T) || continue
        @eval param_supports(::Distributions.$T) = $supports
    end
end

@doc raw"""
The estimable parameter names of a (possibly wrapped) leaf.

The inner free delay's `param_names`, padding with positional fallbacks
(`:param_1`, ...) so every value has a label even when the leaf's fields don't
line up 1:1 with its `params`, then the names of any
[`extra_leaf_params`](@ref) appended in order. A censored or modified leaf
delegates to its free delay (`free_leaf`), so the fixed wrapper structure
never appears, while a thinning modifier's `:thin` factor rides the trailing
extra-parameter slot. These names are the coordinates
[`composed_to_table`](@ref) and [`uncertain`](@ref) key on.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose parameter names are
  read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`extra_leaf_params`](@ref): the extra names appended after the native ones.
"""
function leaf_param_names(leaf)
    inner = free_leaf(leaf)
    vals = params(inner)
    base = param_names(inner)
    n = length(vals)
    names = ntuple(n) do i
        i <= length(base) ? base[i] : Symbol(:param_, i)
    end
    # Any modifier-owned extra parameters (e.g. a thinned leaf's `:thin` factor)
    # append after the delay params, in `extra_leaf_params` order.
    return (names..., keys(extra_leaf_params(leaf))...)
end

@doc raw"""

The `(constructor, parameter-names)` signature [`tie`](@ref) groups leaves by:
tied leaves become one free parameter, so they must share a rebuild and a
parameter structure. The default pairs [`leaf_ctor`](@ref) with
[`leaf_param_names`](@ref), peeling one [`free_leaf`](@ref) layer at a time so
the constructor half is read from the inner leaf's own signature (honouring an
override there) while the parameter-names half stays the outer leaf's
[`leaf_param_names`](@ref) — a wrapper's own name set, including any
[`extra_leaf_params`](@ref) it adds, which a naive full peel would drop.

An override must return an **egal-stable** value: two structurally identical
leaves must return `==`-equal signatures, since a tie compares them. In
particular a constructor closing over a runtime *value* is not egal-stable —
two structurally identical leaves would build two different, unequal,
closures — and would make `tie` wrongly reject two compatible leaves. A
callable closing over a type parameter is egal-stable; prefer a callable
struct over an anonymous closure when a signature needs to carry one. A leaf
that overrides [`rebuild_leaf`](@ref) instead of `leaf_ctor` usually overrides
this too, pairing the leaf's family (a type or a callable struct) with its
parameter names.

# Arguments
- `leaf`: the leaf whose tie-identity signature is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_signature(Gamma(2.0, 1.0))

# output

(Gamma, (:alpha, :theta))
```

# See also
- [`leaf_ctor`](@ref), [`rebuild_leaf`](@ref): the reconstruction hooks a
  non-native leaf's signature is built from, or replaces.
- [`tie`](@ref): the leaf-grouping verb keyed on this signature.
"""
function leaf_signature(leaf)
    inner = free_leaf(leaf)
    fam = _peeled(leaf, inner) ? first(leaf_signature(inner)) : leaf_ctor(leaf)
    return (fam, leaf_param_names(leaf))
end

# A diagnostic, never a name selector: `_derived_param_names` decides labels
# from the type alone (unconditionally, so names never depend on values), and
# this catches the one thing the type-level rule cannot see -- a
# contract-conforming type whose field ORDER differs from its `params` order
# with matching field *types* (so the type-level structural check passes but
# the field at slot `i` does not actually hold `params(free)[i]`). Restricted
# to `Real`-valued slots so a vector-parameter leaf cannot trip it spuriously.
# Called where the values are already in hand (`Uncertain`'s inner
# constructor) and by `TestUtils`'s conformance check; never from
# `param_names`/`leaf_param_names`/`_update_leaf`/`_walk_rows!`, which must
# stay on the gradient path with no runtime branch to shield from Mooncake. A
# plain `throw` (never `@warn`, never `try`/`catch`) keeps it AD-safe even if
# it is ever reached from a differentiated path.
function _check_leaf_param_alignment(free)
    fs = fieldnames(typeof(free))
    tvals = params(free)
    n = length(tvals)
    n == 0 && return nothing
    length(fs) < n && return nothing
    # Names given by a method of `param_names` do not come from the fields.
    param_names(free) == _derived_param_names(typeof(free), typeof(tvals)) ||
        return nothing
    for i in 1:n
        v = tvals[i]
        v isa Real || continue
        getfield(free, fs[i]) === v && continue
        throw(
            ArgumentError(
                "$(typeof(free)) has parameters $(tvals) whose order does " *
                    "not match its field order $(fs[1:n]); define " *
                    "`ComposedDistributions.param_names` (and `leaf_ctor` in " *
                    "step with it) for $(typeof(free))"
            )
        )
    end
    return nothing
end

# The values matching `leaf_param_names(leaf)` positionally: the free delay's
# native `params`, then each `extra_leaf_params` value, in the same order
# `leaf_param_names` appends their names. Built entirely from the generic,
# instance-level hooks (`free_leaf`, `Distributions.params`,
# `extra_leaf_params`), so it is correct for any leaf type an extension
# defines those on, with no registration step -- the seam `_leaf_entry` and
# `_leaf_flatten_values` (below) read from for the flat codec's leaf case
# (`unflatten`, `flatten`), with no type-level table to keep in sync.
function _leaf_param_values(leaf)
    native = params(free_leaf(leaf))
    extras = extra_leaf_params(leaf)
    return (native..., map(v -> v.value, values(extras))...)
end

# A leaf's `unflatten` entry: `leaf_param_names(leaf)` walked in order, taking
# the next value from `slots` for each name present in `speckeys` (an
# `Uncertain` node's estimated parameter names, fixed as a `Val` type
# parameter) and the leaf's own current value from `_leaf_param_values`
# otherwise. `speckeys` membership decides *whether* a name is substituted;
# `slots` is consumed strictly in `leaf_param_names` order, NOT `speckeys`'s
# own order (`speckeys` holds the constructor's kwargs order, which can
# differ), so this reproduces the layout the generated codec builds by
# walking the same `leaf_param_names` order and advancing its slot index on
# each match.
function _leaf_entry(leaf, ::Val{speckeys}, slots::Tuple) where {speckeys}
    names = leaf_param_names(leaf)
    vals = _leaf_param_values(leaf)
    return NamedTuple{names}(_leaf_substitute(names, vals, speckeys, slots))
end

@inline _leaf_substitute(::Tuple{}, ::Tuple{}, ::Tuple, ::Tuple) = ()
@inline function _leaf_substitute(
        names::Tuple, vals::Tuple, speckeys::Tuple,
        slots::Tuple
    )
    hit = names[1] in speckeys
    v = hit ? slots[1] : vals[1]
    rest = hit ? Base.tail(slots) : slots
    return (
        v, _leaf_substitute(
            Base.tail(names), Base.tail(vals), speckeys,
            rest
        )...,
    )
end

# A `Pool`-noncentred entry's dual: after `_leaf_entry` builds the leaf's
# `(native..., extra...)` NamedTuple, wrap whichever of its fields are
# `Pool`-noncentred parameters in a `(z = value,)` sub-NamedTuple, by NAME
# (`pool_names`, a `Val` of the noncentred spec'd names -- generation-time
# information from `speckeys`/`specvaltypes` alone, no `leaf_param_names`
# order needed). Kept as a separate pass over `_leaf_entry`'s own tested
# 3-argument contract (introspection.jl) rather than folded into it, since
# `_leaf_entry` has no notion of `Pool` at all -- codec_gen.jl's
# `_leaf_unflatten_expr` is the only caller that needs the wrap.
function _wrap_pool_entries(
        entry::NamedTuple{names}, ::Val{pool_names}
    ) where {names, pool_names}
    return NamedTuple{names}(_wrap_pool_vals(names, entry, pool_names))
end

@inline _wrap_pool_vals(::Tuple{}, ::NamedTuple, ::Tuple) = ()
@inline function _wrap_pool_vals(
        names::Tuple, entry::NamedTuple, pool_names::Tuple
    )
    pname = names[1]
    raw = getproperty(entry, pname)
    v = pname in pool_names ? (z = raw,) : raw
    return (v, _wrap_pool_vals(Base.tail(names), entry, pool_names)...)
end

# The read-direction counterpart of `_leaf_entry`/`_wrap_pool_entries`:
# `flatten`'s leaf case. `entry` is the leaf's own already-`unflatten`ed
# NamedTuple sub-tree (keyed by `leaf_param_names(leaf)`, native then extra);
# this extracts the `speckeys`-named values back out, in `leaf_param_names`
# order (`_leaf_entry`'s own substitution order, so the two stay inverse),
# unwrapping a `Pool`-noncentred entry's `z` field the same way
# `_wrap_pool_entries` wrapped it.
#
# The walk order comes from `entry`'s own `keys` rather than from a
# `leaf_param_names(leaf)` call. The two are the same sequence -- `_leaf_entry`
# builds `entry` as `NamedTuple{leaf_param_names(leaf)}` and
# `_wrap_pool_entries` preserves it -- but `entry`'s copy is carried in its
# type, so the spec'd/fixed test below resolves by dispatch. Driven off the
# runtime call instead, inference could not settle how many names pass the
# test and returned a `Union` over result lengths, which propagated out to
# `flatten` as a `Union{Vector{Any}, Vector{Float64}}` return type. `leaf` is
# still taken (unused) so the seam's signature stays the one `codec_gen.jl`
# emits and `leaf_entry_seam.jl` pins.
function _leaf_flatten_values(
        leaf, ::Val{speckeys}, ::Val{pool_names},
        entry::NamedTuple{names}
    ) where {speckeys, pool_names, names}
    return _leaf_extract(Val(names), Val(speckeys), Val(pool_names), entry)
end

@inline _leaf_extract(::Val{()}, ::Val, ::Val, ::NamedTuple) = ()
@inline function _leaf_extract(
        ::Val{names}, ::Val{speckeys}, ::Val{pool_names},
        entry::NamedTuple
    ) where {names, speckeys, pool_names}
    pname = names[1]
    rest = _leaf_extract(
        Val(Base.tail(names)), Val(speckeys), Val(pool_names), entry
    )
    pname in speckeys || return rest
    raw = getproperty(entry, pname)
    v = pname in pool_names ? raw.z : raw
    return (v, rest...)
end

# --- node emission ----------------------------------------------------------
#
# The single pre-order walk (`_walk_rows!` below) emits a `:node` row for
# every composer node and every leaf (wrapper) layer, alongside the existing
# `:param` rows. `node_attributes` and `node_kind` are the hooks a downstream
# node or leaf-wrapper type defines to control those rows, and most need only
# the first. A leaf's wrapper layers fold out of the `get_dist` peel
# (`_leaf_layers`) a wrapper already defines to take part in the leaf protocol
# at all.

@doc raw"""

What the `node` column of [`composed_to_table`](@ref) holds for a node or leaf
(wrapper) layer: the type that [`from_table`](@ref) is called with to rebuild
it.

The default is the type without its parameters, so a `Gamma{Float64}` leaf gives
`Gamma`.
The values of the parameters are in rows of their own.
A type whose parameters hold what is needed to build it, such as the family that
a wrapper stands for, returns itself with those parameters kept, and has a
`from_table` method that reads them.

# Arguments
- `x`: the composer node or (possibly wrapped) leaf layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.node_kind(Gamma(2.0, 1.0))

# output

Gamma
```

# See also
- [`from_table`](@ref): rebuilds a component from this type.
- [`node_attributes`](@ref): fixed structure that is a value, not a type.
"""
node_kind(x) = Base.typename(typeof(x)).wrapper

# A (possibly wrapped) leaf's wrapper layers, outermost to innermost, folded out
# of the single-layer `get_dist` peel: `truncated(shared(:inc, Gamma(...)))`
# gives its `Truncated`, `Shared` and `Gamma` layers in that order, each then
# emitting its own `:node` row (and any `node_attributes`) at the leaf's one
# edge. The fold terminates at a plain leaf, whose inner is itself, so a wrapper
# with no `get_dist` method appears as one opaque node row.
function _leaf_layers(x)
    inner = _peel(x)
    return _peeled(x, inner) ? (x, _leaf_layers(inner)...) : (x,)
end

@doc raw"""

A node or leaf (wrapper) layer's own fixed-structure attributes, for the
`:attribute` rows of [`composed_to_table`](@ref).

Returns a `NamedTuple` of name-value pairs that are fixed structure, not free
parameters (a `Truncated`'s bounds, a `Choose`'s `selector`, a `Shared`'s
tag): each entry becomes one `:attribute` row at the node's edge. The default
is the empty `NamedTuple` `(;)` (no attributes), which is right for a leaf
family whose parameters are already fully covered by the `:param` rows. A
node or leaf-wrapper type with fixed, non-parameter structure overrides this
on its own type.

A row's structural label is the type itself, unless [`node_kind`](@ref) says
otherwise, and a wrapped leaf's layers are peeled through `get_dist`.

# Arguments
- `x`: the composer node or (possibly wrapped) leaf layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.node_attributes(Gamma(2.0, 1.0))
ComposedDistributions.node_attributes(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

(lower = nothing, upper = 10.0)
```

# See also
- [`composed_to_table`](@ref): the table this feeds.
- `get_dist`: the peel a wrapper layer's own rows follow.
"""
node_attributes(x) = (;)

# `Truncated`'s bounds are fixed structure, not free parameters (its inner
# delay's own parameters ride the `:param` rows as always).
node_attributes(d::Truncated) = (; lower = d.lower, upper = d.upper)

function from_table(::Type{<:Truncated}, inner, attrs::NamedTuple)
    return truncated(inner; lower = attrs.lower, upper = attrs.upper)
end

# --- row sinks: a single walk feeding two projections -----------------------
#
# `_walk_rows!` threads one sink object rather than five positional column
# vectors, so the same pre-order walk feeds either the five-column
# parameter-only sink (`_ParamSink`, the walk internal callers run directly
# for a zero-extra-work parameter inventory) or the full seven-column
# node/attribute/param table ([`composed_to_table`](@ref)) with no extra
# traversal. The `_ParamSink` node/attribute push methods are no-ops
# (`@inline`), so a `_ParamSink` walk costs nothing extra on its AD-adjacent
# call sites (e.g. `centred_pool_rows`, called once per gradient evaluation
# for a centred-pooled tree) — this is materialise-once-per-sink, never
# materialise-then-filter.

struct _ParamSink
    edge::Vector{Symbol}
    param::Vector{Symbol}
    value::Vector{Any}
    support::Vector{Any}
    prior::Vector{Any}
end
_ParamSink() = _ParamSink(Symbol[], Symbol[], Any[], Any[], Any[])

# The `node` column holds type objects (`node_kind`), which have no common
# concrete supertype -- a leaf family's `UnionAll` and `Sequential` are both
# `Type`s but of unrelated `DataType`/`UnionAll` kinds -- so the column is
# `Vector{Any}`, like `value`/`support`/`prior` already are. This walk is not a
# gradient hot path (`_ParamSink`, the AD-adjacent projection, emits no node
# rows at all), so the widening costs nothing that matters.
struct _FullSink
    edge::Vector{Symbol}
    param::Vector{Symbol}
    node::Vector{Any}
    role::Vector{Symbol}
    value::Vector{Any}
    support::Vector{Any}
    prior::Vector{Any}
end
function _FullSink()
    return _FullSink(
        Symbol[], Symbol[], Any[], Symbol[], Any[], Any[], Any[]
    )
end

# One `:param` row: a scalar free parameter. `node` is the leaf family's type
# (or `Pool`/`Resolve`) the parameter belongs to; ignored by `_ParamSink`.
function _push_param!(
        s::_ParamSink, edge::Symbol, param::Symbol,
        ::Type, value, support, prior
    )
    push!(s.edge, edge)
    push!(s.param, param)
    push!(s.value, value)
    push!(s.support, support)
    push!(s.prior, prior)
    return nothing
end
function _push_param!(
        s::_FullSink, edge::Symbol, param::Symbol, node::Type,
        value, support, prior
    )
    push!(s.edge, edge)
    push!(s.param, param)
    push!(s.node, node)
    push!(s.role, :param)
    push!(s.value, value)
    push!(s.support, support)
    push!(s.prior, prior)
    return nothing
end

# One `:node` row, naming a composer node or a leaf (wrapper) layer; no
# value/support/prior. A no-op on the parameter-only sink.
@inline _push_node!(::_ParamSink, ::Symbol, ::Type) = nothing
function _push_node!(s::_FullSink, edge::Symbol, node::Type)
    push!(s.edge, edge)
    push!(s.param, Symbol(""))
    push!(s.node, node)
    push!(s.role, :node)
    push!(s.value, nothing)
    push!(s.support, nothing)
    push!(s.prior, nothing)
    return nothing
end

# One `:attribute` row: a node/layer's own fixed-structure attribute (not a
# free parameter). A no-op on the parameter-only sink.
@inline function _push_attr!(
        ::_ParamSink, ::Symbol, ::Type, ::Symbol,
        value
    )
    return nothing
end
function _push_attr!(
        s::_FullSink, edge::Symbol, node::Type, param::Symbol,
        value
    )
    push!(s.edge, edge)
    push!(s.param, param)
    push!(s.node, node)
    push!(s.role, :attribute)
    push!(s.value, value)
    push!(s.support, nothing)
    push!(s.prior, nothing)
    return nothing
end

# Push one `:attribute` row per entry of a `node_attributes(x)` NamedTuple, in
# field order.
function _push_attr_rows!(sink, edge::Symbol, node::Type, attrs::NamedTuple)
    for k in keys(attrs)
        _push_attr!(sink, edge, node, k, attrs[k])
    end
    return nothing
end

# A leaf's `:node`/`:attribute` rows, one pair per `_leaf_layers(leaf)` layer.
# A no-op on `_ParamSink`: `_leaf_layers` peels a leaf-wrapper stack (e.g.
# `Truncated`) that only the full table shows, so a parameter-only walk's hot
# path must not build or iterate it at all, not just discard the rows it
# would produce.
@inline _emit_layers!(::_ParamSink, ::Symbol, leaf) = nothing
function _emit_layers!(sink::_FullSink, edge_path::Symbol, leaf)
    for layer in _leaf_layers(leaf)
        kind = node_kind(layer)
        _push_node!(sink, edge_path, kind)
        _push_attr_rows!(sink, edge_path, kind, node_attributes(layer))
    end
    return nothing
end

# --- composed_to_table (hand-rolled pre-order walk) -------------------------

# A thin wrapper over the flat column table so `composed_to_table(d)` prints as
# an actual table rather than as a bare `NamedTuple` of vectors, while staying a
# first-class Tables.jl source. It forwards the whole Tables.jl column interface
# to the wrapped `NamedTuple`, so `Tables.istable`, `Tables.columns`,
# `Tables.getcolumn` and `DataFrame(tbl)` all work unchanged, and `getproperty`
# forwards `tbl.edge`/`tbl.param`/... to the columns. Only the
# `show(::MIME"text/plain")` is customised, to render a padded ASCII table.

@doc """

A Tables.jl column table of a composed distribution's structure.

The value [`composed_to_table`](@ref) returns: a Tables.jl source (a column
table) that prints as a padded `edge | param | node | role | value | support |
prior` table. It is a thin wrapper over a `NamedTuple` of equal-length column
vectors, forwarding the whole Tables.jl column interface and column access
(`tbl.edge`, `tbl.param`, ...), so `Tables.istable`, `Tables.columns`,
`Tables.getcolumn` and `DataFrame(tbl)` all consume it unchanged; only its
display is customised.

See also: [`composed_to_table`](@ref), [`update`](@ref)`(tree, table)`.
"""
struct _ComposedTable{C <: NamedTuple}
    columns::C
end

# Tables.jl source interface: a column table, delegating to the wrapped columns.
Tables.istable(::Type{<:_ComposedTable}) = true
Tables.columnaccess(::Type{<:_ComposedTable}) = true
Tables.columns(t::_ComposedTable) = getfield(t, :columns)
Tables.columnnames(t::_ComposedTable) = keys(getfield(t, :columns))
Tables.getcolumn(t::_ComposedTable, i::Int) = getfield(t, :columns)[i]
Tables.getcolumn(t::_ComposedTable, nm::Symbol) = getfield(t, :columns)[nm]
Tables.schema(t::_ComposedTable) = Tables.schema(getfield(t, :columns))
Tables.rowaccess(::Type{<:_ComposedTable}) = true
Tables.rows(t::_ComposedTable) = Tables.rows(getfield(t, :columns))

# Forward column access (`tbl.edge`, `tbl.param`, ...) to the wrapped columns so
# the table reads like the NamedTuple it wraps.
Base.getproperty(t::_ComposedTable, nm::Symbol) = getfield(t, :columns)[nm]
Base.propertynames(t::_ComposedTable) = keys(getfield(t, :columns))

# The number of rows (every column is equal length).
function _nrows(t::_ComposedTable)
    cols = getfield(t, :columns)
    return isempty(cols) ? 0 : length(first(cols))
end

# A compact one-liner for inline / array display.
function Base.show(io::IO, t::_ComposedTable)
    print(io, "_ComposedTable($(_nrows(t)) rows)")
    return nothing
end

# A padded ASCII table for `text/plain` display, so `composed_to_table(d)`
# renders as an actual table. Columns are `edge | param | node | role | value |
# support | prior`; each cell is the `string` of the value, columns padded to
# their widest cell (header included).
function Base.show(io::IO, ::MIME"text/plain", t::_ComposedTable)
    cols = getfield(t, :columns)
    names = collect(keys(cols))
    n = _nrows(t)
    println(io, "composed table ($n rows)")
    isempty(names) && return nothing
    # Stringify every cell (an absent entry, e.g. a row with no attached
    # prior, renders blank), then size each column to its widest entry.
    cells = [_cell_string.(getindex(cols, nm)) for nm in names]
    headers = string.(names)
    widths = [
        maximum(length, vcat(headers[j], cells[j]); init = 0)
            for j in eachindex(names)
    ]
    pad(s, w) = s * " "^(w - length(s))
    row(parts) = "  " * join(
        (
            pad(parts[j], widths[j])
                for j in eachindex(parts)
        ), "  "
    )
    println(io, row(headers))
    println(io, "  " * join(("─"^w for w in widths), "  "))
    for i in 1:n
        line = row([cells[j][i] for j in eachindex(names)])
        i == n ? print(io, line) : println(io, line)
    end
    return nothing
end

# A blank cell for an absent (`nothing`) entry; `string` otherwise.
_cell_string(x) = x === nothing ? "" : string(x)
# A type prints by its bare name, so the table reads the same whatever `Main`
# has loaded (`string(Gamma)` is `Distributions.Gamma` unless it is in scope).
_cell_string(x::Type) = string(nameof(x))

@doc """

Flatten a composed distribution's full structure into one node/attribute/
parameter table.

`composed_to_table(d)` returns a Tables.jl column table (a
[`_ComposedTable`](@ref) wrapping a `NamedTuple` of equal-length column vectors)
with one row per composer node, per leaf (wrapper) layer, per fixed-structure
attribute, and per scalar free parameter. Columns:

- `edge`: the dotted path of names to the row's node/leaf (e.g. `:onset_admit`),
  or the tag/group for a [`shared`](@ref)/pooled parameter row (see below).
- `param`: the parameter or attribute name; the empty `Symbol` on a `:node`
  row.
- `node`: the TYPE of the owning composer node or leaf layer (e.g.
  `Sequential`, `Gamma`, `Truncated`) — the type object, not its name, so a
  row can be rebuilt by ordinary dispatch with no name-to-type registry. It
  prints as the bare name, and `nameof` gives that name as a `Symbol`.
- `role`: one of `:node`, `:attribute`, `:param`.
- `value`: the current value (a `:param`/`:attribute` row), or `nothing` (a
  `:node` row).
- `support`: the range the parameter can take (a `:param` row), or `nothing`
  when it is not known (see [`param_supports`](@ref)) and on other rows.
- `prior`: the attached spec of an [`uncertain`](@ref) parameter (a `:param`
  row) — a distribution, a [`pool`](@ref)`(...)` group, or the
  [`no_prior`](@ref)`()` marker (free, with no prior) — or `nothing` for a
  fixed parameter.

The parameter-only view (the `role == :param` rows, minus the `node`/`role`
columns) is a filter over this table, not a separate function: `filter(row ->
row.role == :param, Tables.rows(composed_to_table(d)))`. `composed_to_table`
recovers structure a parameter-only view alone cannot: whether two branches
with the same names are the same node kind, whether a leaf carries a wrapper
(`Truncated`, `Censored`, ...), and a wrapper's own fixed attributes (a
`Truncated`'s bounds, a `Choose`'s `selector`). Read parameter structure off
the rows of this table instead of hand-matching names, and write priors back
onto it (edit `prior`, then [`update`](@ref)`(tree, table)`) instead of
hand-matching the tree. Built from [`params`](@ref) (nested, name-keyed
values) plus the edge distributions' support.

A node row's `edge` is always the row's real dotted tree path. A `:param` row's
`edge` is the real path too, *except* for a [`shared`](@ref)`(:tag, ...)` leaf
(keyed by its tag) or a pooled parameter's hyperparameter rows (keyed by its
[`pool`](@ref) group). A shared leaf's params are inventoried once, at the
first occurrence; every later occurrence still gets its own `:node` and
`:attribute` rows at its real path, so the `tag` attribute row is there to
point at the one set of param rows. So a node row and a `:param` row at the
same object can
legitimately disagree on `edge` — do not join the two by `edge` alone; join a
leaf's node rows to its param rows by path prefix instead. A `Resolve`'s own
`branch_probs` param rows are emitted after its children's rows (not
immediately after its own node/attribute rows), so a node's rows are not
generally contiguous in the table.

The composed distribution `d` itself is a Tables.jl source forwarding to this
table (`Tables.columns(d) == Tables.columns(composed_to_table(d))`), so
`DataFrame(tree)` yields the full table; filter its `role` column to `:param`
for the parameter-only projection.

Only an in-memory (DataFrame) round trip is supported: the `node` column holds
types, and a `Varying` leaf's `map` attribute, a combined delay's `method`
solver and a pooled parameter's [`pool`](@ref) spec are
live objects — none are values a text format (CSV) can carry.

# Arguments
- `d`: the composed distribution to flatten.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = LogNormal(1.5, 0.4),
    admit_death = truncated(Gamma(2.0, 1.0); upper = 10.0)))
tbl = composed_to_table(tree)
tbl.node  # Parallel, LogNormal, Truncated, Gamma, ...

# output

10-element Vector{Any}:
 ComposedDistributions.Parallel
 LogNormal
 LogNormal
 LogNormal
 Truncated
 Truncated
 Truncated
 Gamma
 Gamma
 Gamma
```

# See also
- [`node_attributes`](@ref): the one hook a downstream node or leaf-wrapper
  type defines to control its own rows here.
- `get_dist`: the peel a wrapped leaf's per-layer rows follow.
"""
function composed_to_table(d::AbstractComposedDistribution)
    s = _FullSink()
    _walk_rows!(s, Set{Symbol}(), d, ())
    return _ComposedTable(
        (
            edge = s.edge, param = s.param, node = s.node, role = s.role,
            value = s.value, support = s.support, prior = s.prior,
        )
    )
end

# The parameter rows only, from the `_ParamSink` walk rather than by filtering
# `composed_to_table`. It is computed independently of the `_FullSink` walk, so
# the test suite checks the two agree. Not public: a user filters
# `composed_to_table` for `role == :param` rows.
function _param_rows(d::AbstractComposedDistribution)
    s = _ParamSink()
    _walk_rows!(s, Set{Symbol}(), d, ())
    return _ComposedTable(
        (
            edge = s.edge, param = s.param,
            value = s.value, support = s.support, prior = s.prior,
        )
    )
end

# --- a composed distribution as a Tables.jl source --------------------------
#
# A composed tree forwards the whole Tables.jl column interface to its FULL
# table ([`composed_to_table`](@ref), not the parameter-only projection), so
# `DataFrame(tree)` yields the full node/attribute/param table; filter its
# `role` column to `:param` for the parameter-only one. Deliberately no
# `Base.getproperty`/`Base.propertynames` override here (unlike
# [`_ComposedTable`](@ref)): a composed distribution's own fields
# (`.components`, `.delays`, ...) must keep working, so only the explicit
# Tables.jl generic functions are forwarded.
Tables.istable(::Type{<:AbstractComposedDistribution}) = true
Tables.columnaccess(::Type{<:AbstractComposedDistribution}) = true
Tables.rowaccess(::Type{<:AbstractComposedDistribution}) = true
function Tables.columns(d::AbstractComposedDistribution)
    return Tables.columns(composed_to_table(d))
end
function Tables.columnnames(d::AbstractComposedDistribution)
    return Tables.columnnames(composed_to_table(d))
end
function Tables.getcolumn(d::AbstractComposedDistribution, i::Int)
    return Tables.getcolumn(composed_to_table(d), i)
end
function Tables.getcolumn(d::AbstractComposedDistribution, nm::Symbol)
    return Tables.getcolumn(composed_to_table(d), nm)
end
function Tables.schema(d::AbstractComposedDistribution)
    return Tables.schema(composed_to_table(d))
end
Tables.rows(d::AbstractComposedDistribution) = Tables.rows(composed_to_table(d))

# Pre-order walk over the composer tree. `path` is the tuple of names from the
# root to the current node (the empty tuple at the root, so `_join_path(())`
# `== Symbol("")`; no child name can be empty, so this cannot collide, unlike
# `:root` which would collide with a depth-1 child actually called `root`). A
# composer node emits its own `:node` row, then one `:attribute` row per
# `node_attributes` entry, then recurses into its named children, then any of
# its OWN param rows (a `Resolve`'s `branch_probs`, emitted last — see below).
# A leaf emits one `:node`/`:attribute` row per `_leaf_layers` layer, then one
# `:param` row per scalar free parameter. Hand-rolled recursion to stay
# type-stable.
function _walk_rows!(sink, seen, d::Union{Sequential, Parallel}, path)
    edge = _join_path(path)
    kind = node_kind(d)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(d))
    names = component_names(d)
    for (name, child) in zip(names, d.components)
        _walk_rows!(sink, seen, child, (path..., name))
    end
    return nothing
end

# A `Choose`'s alternatives each contribute their own rows; a tag shared across
# alternatives is deduped via `seen`, so a parameter tied across the index and
# sourced branches is inventoried once.
function _walk_rows!(sink, seen, d::Choose, path)
    edge = _join_path(path)
    kind = node_kind(d)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(d))
    for (name, alt) in zip(component_names(d), d.alternatives)
        _walk_rows!(sink, seen, alt, (path..., name))
    end
    return nothing
end

# A `Resolve`'s own `branch_probs` rows are emitted AFTER its children's rows
# (parity with the codec's type-level walk beats a tidy "node, then its own
# rows" ordering — see `_walk_rows!`'s header comment). A `NoEvent` branch
# gets its own `:node` row (so it is visible in `composed_to_table`) and then
# is skipped, unchanged from the params-only behaviour (no param rows).
function _walk_rows!(sink, seen, c::Resolve, path)
    edge = _join_path(path)
    kind = node_kind(c)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(c))
    for (name, delay) in zip(component_names(c), c.delays)
        child_path = (path..., name)
        if _is_no_event(delay)
            _push_node!(sink, _join_path(child_path), node_kind(delay))
            continue
        end
        _walk_rows!(sink, seen, delay, child_path)
    end
    bp_edge = _join_path((path..., :branch_probs))
    _branch_prob_rows!(sink, c, bp_edge, c.branch_prob_prior)
    return nothing
end

# The branch-probability rows. A fixed node lists one informational row per
# outcome probability (no attached prior, so it is not estimated). An uncertain
# node (an attached `Dirichlet`, or the `no_prior()` marker) lists its K-1
# stick coordinates instead: each a scalar estimated parameter `:stick_k` in
# (0, 1) carrying its stick-breaking `Beta` prior (or `no_prior()`, unresolved),
# so the codec flattens the simplex through the existing per-row scoring with
# no special-casing.
function _branch_prob_rows!(sink, c::Resolve, edge, ::Nothing)
    sup = (zero(eltype(c.branch_probs)), one(eltype(c.branch_probs)))
    cnames = component_names(c)
    for (k, p) in enumerate(c.branch_probs)
        _push_param!(sink, edge, Symbol(cnames[k]), Resolve, p, sup, nothing)
    end
    return nothing
end

function _branch_prob_rows!(
        sink, c::Resolve, edge, prior::Distributions.Dirichlet
    )
    v = _simplex_to_stick(collect(c.branch_probs))
    betas = _dirichlet_stick_betas(prior)
    names = _stick_param_names(length(component_names(c)))
    for k in eachindex(names)
        _push_param!(sink, edge, names[k], Resolve, v[k], (0.0, 1.0), betas[k])
    end
    return nothing
end

# The marker case: same stick-coordinate rows, but with no `Dirichlet` to
# factor into per-stick `Beta`s, so every row's `prior` is the marker itself
# (free, no prior chosen yet).
function _branch_prob_rows!(sink, c::Resolve, edge, ::NoPrior)
    v = _simplex_to_stick(collect(c.branch_probs))
    names = _stick_param_names(length(component_names(c)))
    for k in eachindex(names)
        _push_param!(sink, edge, names[k], Resolve, v[k], (0.0, 1.0), NoPrior())
    end
    return nothing
end

# A racing-hazard node emits only its outcome delays' parameter rows; there is
# no branch-probability block (the winning probability is derived, not free).
function _walk_rows!(sink, seen, c::Compete, path)
    edge = _join_path(path)
    kind = node_kind(c)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(c))
    for (name, delay) in zip(component_names(c), c.delays)
        _walk_rows!(sink, seen, delay, (path..., name))
    end
    return nothing
end

# Any OTHER composer node (a downstream type implementing the node-extension
# contract: [`node_children`](@ref) / [`node_rebuild`](@ref) /
# [`component_names`](@ref)) walks generically through those three accessors,
# exactly mirroring the `Sequential`/`Parallel` method above. Dispatch on the
# shared `AbstractComposedDistribution` supertype rather than the closed Union
# above means a node subtyping it with no matching method here falls through
# to THIS method, not silently to the untyped leaf method below — a node
# missing `node_children`/`component_names` gets a `MethodError` naming the
# missing method, not a silent zero-row table.
function _walk_rows!(sink, seen, d::AbstractComposedDistribution, path)
    edge = _join_path(path)
    kind = node_kind(d)
    _push_node!(sink, edge, kind)
    _push_attr_rows!(sink, edge, kind, node_attributes(d))
    for (name, child) in zip(component_names(d), node_children(d))
        _walk_rows!(sink, seen, child, (path..., name))
    end
    return nothing
end

# Leaf distribution: one `:node`/`:attribute` row per `_leaf_layers` layer,
# then one `:param` row per scalar free parameter. A censored leaf shows only
# its inner free delay's params (the censoring
# bounds are fixed structure, see `free_leaf`); its wrapper layer still gets
# its own node/attribute rows via `_leaf_layers`. A shared-tagged leaf
# (`shared_tag`) is inventoried once under its tag as the PARAM edge: the
# first occurrence emits the param rows, later occurrences with the same tag
# are skipped so the tied parameter is listed once. The leaf's node/attribute
# rows are emitted BEFORE that dedup check and always use the leaf's real
# path (never the tag), so every shared occurrence gets its own node rows —
# a node row and a param row for the same leaf can legitimately disagree on
# `edge`. An uncertain leaf's attached spec rides each row's `prior` entry
# (`nothing` for a fully fixed parameter).
function _walk_rows!(sink, seen, leaf, path)
    edge_path = _join_path(path)
    _emit_layers!(sink, edge_path, leaf)
    tag = shared_tag(leaf)
    tag !== nothing && tag in seen && return nothing
    inner = free_leaf(leaf)
    pnames = leaf_param_names(leaf)
    specs = uncertain_specs(leaf)
    # Each modifier-owned extra parameter (e.g. a thinned leaf's `:thin` factor)
    # follows the delay's own, with its current value and declared range.
    extras = extra_leaf_params(leaf)
    native = params(inner)
    all(v -> v isa Real, native) || throw(
        ArgumentError(
            "$(nameof(typeof(inner))) has vector-valued (non-scalar) " *
                "parameters $(native); vector-parameter leaves are not " *
                "representable as the scalar :param rows of " *
                "composed_to_table (e.g. Categorical's probability vector); " *
                "read or update this leaf's parameters directly rather than " *
                "through the table"
        )
    )
    vals = (native..., map(e -> e.value, extras)...)
    sups = (param_supports(inner)..., map(e -> e.support, extras)...)
    edge = tag === nothing ? edge_path : tag
    tag === nothing || push!(seen, tag)
    leaf_kind = node_kind(inner)
    for (pname, v, s) in zip(pnames, vals, sups)
        spec = specs === nothing ? nothing : get(specs, pname, nothing)
        # A pooled parameter lowers to the group's shared population
        # hyperparameters (once) plus this member's own latent, all scalar rows.
        if spec isa Pool
            _pool_rows!(sink, seen, spec, edge, pname, v, s)
            continue
        end
        _push_param!(sink, edge, pname, leaf_kind, v, s, spec)
    end
    return nothing
end

# Join a name path to a single dotted `Symbol` (e.g. `(:a, :b)` -> `:a.b`); a
# single-element path keeps its bare name. This is the dotted ("." separator)
# parameter-path namespace (composed_to_table edges / priors), distinct from
# the underscored ("_" separator) event/value namespace (`_join_value_path`,
# `_split_edge_name`).
_join_path(path::Tuple) = Symbol(join(string.(path), "."))

# --- update: nested NamedTuple -> reconstructed distribution ----------------

# Reconstruct a (possibly censored) leaf from a new inner free delay built out
# of `vals`, re-applying the fixed censoring.
function _update_leaf(leaf, vals::Tuple)
    # The trailing values are the modifier-owned extra parameters (the trailing
    # rows the walker emits, one per `extra_leaf_params` entry): rebuild the
    # inner delay from the leading native params, then re-attach the updated
    # extras by name. Inert (no split) when the leaf has no extras.
    extras = extra_leaf_params(leaf)
    k = length(extras)
    k == 0 && return rewrap_leaf(leaf, rebuild_leaf(leaf, vals))
    native = vals[1:(end - k)]
    extra_vals = vals[(end - k + 1):end]
    rebuilt = rewrap_leaf(leaf, rebuild_leaf(leaf, native))
    return set_extra_leaf_params(
        rebuilt,
        NamedTuple{keys(extras)}(extra_vals)
    )
end

@doc """

Update a composed distribution's parameters or replace named nodes — the
single verb for every shape-preserving edit, dispatching on the second
argument.

- a nested `NamedTuple` of parameter values/specs (below): fixes or re-specs
  free parameters, the fine-grained value edit;
- one or more `path => new_node` pairs ([`update`](@ref)`(d, edits::Pair...)`
  in `structural_edits.jl`): replaces whole nodes, coarser than a value edit but
  still same-shape.

For topology edits that change the tree shape, use [`prune`](@ref) or
[`splice`](@ref) instead.

# `update(d, params::NamedTuple)` — set free parameters

`update(d, params)` returns a new distribution of the same structure as `d` with
its parameters set from `params`, a nested NamedTuple mirroring the tree: a
[`Sequential`](@ref)/[`Parallel`](@ref) is keyed by its edge names, a leaf by
its parameter names (as in [`composed_to_table`](@ref)'s `param` column), and a
[`Resolve`](@ref) by its outcome names plus an optional `branch_probs` entry. A
censored leaf is transparent: supply only the inner delay's parameters and the
censoring is carried through.

The value type at a leaf parameter decides what happens (the object-level
spelling of \"distribution in the slot = estimate, value = fix\"):

- a **`Real`** pins the parameter to that fixed value, collapsing any
  [`uncertain`](@ref) spec on it. A NamedTuple of all-`Real` values replaces
  every free parameter (each key required), the plain concrete update;
- a **distribution** makes the parameter [`uncertain`](@ref) with that spec.
  Passing distributions switches to a partial update: only the named parameters
  change (an absent parameter keeps its current spec or fixed value), so
  `update(tree, (onset = (alpha = LogNormal(log(2), 0.2),),))` makes just
  `onset`'s `alpha` uncertain;
- an **[`no_prior`](@ref)`()` marker** makes the parameter uncertain with no
  prior chosen yet. `uncertain(tree)` (bare) is the whole-tree escape hatch
  built on this: it marks every currently-fixed free parameter this way,
  including a [`Resolve`](@ref)'s branch-probability simplex;
- a **[`pool`](@ref) spec** makes the parameter partially pooled across the
  leaves that name the same group (also a partial update), e.g.
  `update(tree, (onset = (alpha = pool(:district),),))`.

A [`Resolve`](@ref) node's `branch_probs` are a node-level parameter, not a
leaf: attach a simplex-valued `Distributions.Dirichlet` (or the
[`no_prior`](@ref)`()` marker) at the `branch_probs` slot to make them
uncertain, `update(node, (branch_probs = Dirichlet(ones(K)),))`. The
`Dirichlet` is the prior you write; the codec estimates the node through the
`Dirichlet`'s K-1 stick-breaking coordinates (labelled `:stick_1 …
:stick_{K-1}` in [`composed_to_table`](@ref) and a fitted chain), each a
`Beta` in (0, 1), so every draw lands on the probability simplex and the
gradient is well-defined. The probabilities are recovered from any draw: a
strict `update` from the stick coordinates (as read back from a chain)
collapses the node to concrete probabilities summing to one (read them with
`Distributions.probs`). `uncertain(tree)` (bare) marks the simplex
`no_prior()` per `Resolve`, no prior chosen. Numbers fix them, by outcome or in
order: `branch_probs = (death = 0.3, disch = 0.7)` or `[0.3, 0.7]`.

The numbers of a [`pool`](@ref)'s population are under the pool's name, at the
top: `update(tree, (district = (sigma = Exponential(0.1),),))`.
A name at the top that is not a branch, a shared tag or a pool of the tree is
an error.

DistributionsInference.jl fits a tree and reads the fitted chain back as a
NamedTuple that `update` takes.

## Arguments
- `d`: the composed distribution (or bare leaf) to update.
- `params`: a nested NamedTuple keyed like `d`, each leaf value a `Real` (fix)
  or a `UnivariateDistribution` (make uncertain).

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
# Concrete values pin the parameters.
tree2 = update(tree, (onset_admit = (alpha = 3.0, theta = 1.5),
    admit_death = (mu = 0.7, sigma = 0.5)))
event(tree2, :onset_admit)
# A distribution makes just that parameter uncertain (a partial update).
est = update(tree, (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),))
has_uncertain(est)

# output

true
```

# `update(d, path => new_node, ...)` — replace nodes

`update(d, path => new_node, ...)` returns a new composed distribution of the
same outer structure as `d` with the node addressed by each `path` replaced by
`new_node`. A `path` is a `Symbol` (a top-level child), a dotted `Symbol`
(`:admit_path.admit_resolution.death`, as in [`event`](@ref) /
[`composed_to_table`](@ref)), or a tuple of edge names from the root (e.g.
`(:admit_path, :admit_resolution, :death)`); the same address [`event`](@ref)
reads is the one this writes. `new_node` may be a leaf distribution or a nested
composer. This shares the recursive reconstruction with the value-update form
above, so the result scores and `rand`s. It preserves the tree shape; for shape
changes use [`prune`](@ref) or [`splice`](@ref).

## Arguments
- `d`: the composed distribution to edit.
- `edits`: one or more `path => new_node` pairs.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tree2 = update(tree, :admit_death => Gamma(3.0, 1.5))
event(tree2, :admit_death)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# `update(d, x::AbstractVector)` — set from flat vector

`update(d, x)` is a shorthand for `update(d, unflatten(d, x))`: rebuild the
distribution with parameters read from the flat estimated vector `x`. Each
estimated parameter (an [`uncertain`](@ref) spec in [`composed_to_table`](@ref))
takes its value from the vector, each fixed parameter its template value. This
collapses the tree at the draw and is commonly used to rebuild a distribution
from a sampler output after reading it into the flat coordinate system.

## Arguments
- `d`: the composed distribution to update.
- `x`: a flat vector of estimated parameters, of length [`flat_dimension`](@ref)
  `(d)`.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
# The one estimated parameter is onset_admit.alpha; the vector is length 1.
# This is equivalent to
# update(tree, ComposedDistributions.unflatten(tree, [3.0])).
result = update(tree, [3.0])
event(result, :onset_admit)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.0
```

# `update(d, table)` — bulk-set from a Tables.jl table

`update(d, table)` reads a [`composed_to_table`](@ref)-shaped Tables.jl table
(any `Tables.istable` source with `edge`/`param` columns) and folds every row
into the tree in one call: a row's `prior` (when present and not `nothing`)
promotes that parameter to [`uncertain`](@ref), otherwise its `value` sets it
— the spreadsheet-style bulk-edit route, an input format for `update` rather
than a separate verb.

## Arguments
- `d`: the composed distribution to update.
- `table`: a Tables.jl table with `edge`/`param` columns and a `value` and/or
  `prior` column.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
update(tree, composed_to_table(tree))   # a no-op round-trip here

# output

Parallel (2 branches)
├─ onset_admit: Gamma(2.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`uncertain`](@ref)`(tree, ...)`: the promotion-only entry point built on
  the same merge-mode pipeline as this docstring's distribution-valued forms
- [`composed_to_table`](@ref): the flat inventory whose `param` names key the
  leaves; filter to `role == :param` for the parameter-only rows
- [`no_prior`](@ref): the marker `uncertain(tree)` (bare) applies
- [`flatten`](@ref), [`unflatten`](@ref): the flat <-> nested codec
- [`prune`](@ref), [`splice`](@ref): topology edits that change the shape
"""
function update end

# Typed on the abstract root, not an enumerated
# `Union{Sequential, Parallel, AbstractOneOf, Choose}`:
# `update(d::AbstractComposedDistribution, table)` below is untyped in its
# second argument (any `Tables.istable` source), so for a `(composed
# distribution, NamedTuple)` call it ties with the untyped-first-argument
# `update(leaf, params::NamedTuple)` fallback unless a method exists that is
# strictly more specific in both arguments. An enumerated Union would leave any
# composer subtype outside it with a live dispatch ambiguity between the table
# arm and the leaf fallback; typing on the root covers every subtype.
function update(d::AbstractComposedDistribution, params::NamedTuple)
    unknown = _unknown_names(typeof(d), params)
    isempty(unknown) || _throw_unknown_names(d, unknown)
    return _update(d, params, params, _merge_mode(params))
end

# The entries of an update that are for nothing in the tree. Those of a shared
# leaf and of a pool are at the top, so nodes below cannot tell a wrong name.
@generated function _unknown_names(
        ::Type{T}, ::NamedTuple{K}
    ) where {T <: AbstractComposedDistribution, K}
    names = T isa DataType && !isempty(T.parameters) ? T.parameters[1] : ()
    # A node that keeps its names elsewhere checks its own.
    _is_name_tuple(names) || return ()
    known = Set{Symbol}(names)
    T <: AbstractOneOf && push!(known, :branch_probs)
    _shared_names!(known, T)
    return QuoteNode(filter(k -> !(k in known), K))
end
# The tags of shared leaves and the groups of pools, which types hold.
function _shared_names!(names, T)
    T isa DataType || return nothing
    T <: Union{Shared, Pool} && push!(names, T.parameters[1])
    foreach(P -> _shared_names!(names, P), T.parameters)
    return nothing
end
@noinline function _throw_unknown_names(d, unknown)
    known = Set{Symbol}()
    _shared_names!(known, typeof(d))
    names = join(repr.((component_names(d)..., sort!(collect(known))...)), ", ")
    throw(
        ArgumentError(
            "update: $(join(repr.(unknown), ", ")) is not in this tree; its " *
                "own names, shared tags and pools are $names"
        )
    )
end

function update(leaf, params::NamedTuple)
    return _update(leaf, params, params, _merge_mode(params))
end

function update(d::AbstractComposedDistribution, x::AbstractVector)
    # A `Vector{<:NamedTuple}` is both an `AbstractVector` (matching this
    # method, more specific than the untyped table arm below) and
    # `Tables.istable` (a Tables.jl row table) — so it would otherwise
    # silently reach `unflatten`, which expects `Real` elements, instead of
    # the table arm it is actually shaped for. A duck-typed flat vector
    # (`Vector{Any}` holding only `Real`s, say) is not `Tables.istable`
    # (checked on the vector's static element type, not its contents), so
    # this probe does not affect it.
    Tables.istable(x) && return update(d, _table_to_nested_updates(x))
    return update(d, unflatten(d, x))
end

@doc """

Bulk-`update` a composed distribution from a Tables.jl table.

`update(d, table)` reads a [`composed_to_table`](@ref)-shaped Tables.jl table
(any `Tables.istable` source with `edge`/`param` columns, e.g.
`composed_to_table(d)` itself, a `DataFrame`, or a hand-built
`Vector{<:NamedTuple}`) and folds it into the same nested-`NamedTuple`
[`update`](@ref) pipeline used everywhere else: a row's `prior` entry (when
the table carries one and it is not `nothing`) promotes that parameter to
[`uncertain`](@ref); otherwise its `value` entry sets it, so a plain
four-column table (no `prior` column) is a purely concrete bulk write — the
spreadsheet-style workflow this table shape is built to round-trip. This is
`update`'s table input format, not a separate verb: the result is identical
to building the nested `NamedTuple` by hand and calling `update(d, nt)`.

A `Vector{<:NamedTuple}` is `Tables.istable` (a Tables.jl row table) under
both this package's `edge`/`param` convention and
`DistributionsInference`'s dotted-`name` row convention (its
`parameter_rows`) — the two are not interchangeable. Either way it
reaches this same logic (a `Vector{<:NamedTuple}` argument is caught by the
[`update`](@ref)`(d, x::AbstractVector)` method, which checks
`Tables.istable` before treating `x` as a flat numeric vector, and forwards
here). This logic requires `edge` and `param` columns and errors naming the
columns it found otherwise, so a `DistributionsInference`-shaped row vector
is refused loudly rather than silently misread.

A [`composed_to_table`](@ref)-shaped table (a `role` column present, e.g. a
`DataFrame(tree)` — a composed distribution is itself a Tables.jl source over
its full table) is filtered to its `role == :param` rows first, so passing
the whole tree straight to `update` still only writes parameters, never a
`:node`/`:attribute` row. The two exceptions are the parameters that live at
node level rather than at a leaf: a pooled parameter and an uncertain
[`Resolve`](@ref)'s branch-probability simplex are both written from their
`:attribute` row (which carries the [`pool`](@ref) spec and the `Dirichlet`
respectively), because their `:param` rows are a projection — a `z` latent,
a `CentredPoolPrior` marker, stick coordinates — that is not what `update`
takes. Edit those two through the `:attribute` row's value. A composed
distribution as the second argument itself (`update(a, b)`) is rejected with
a clear error rather than silently reaching this table path — pass
`composed_to_table(b)` explicitly to copy `b`'s rows.

`update(d, composed_to_table(d))` is an identity on every tree shape.

# Arguments
- `d`: the composed distribution to edit.
- `table`: a Tables.jl table with `edge`/`param` columns and a `value` and/or
  `prior` column (as in [`composed_to_table`](@ref)).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tbl = composed_to_table(tree)
# A bulk concrete write: every `value` re-applied (a no-op read/write
# round-trip here, but the same call works after editing `tbl.value` in
# place or in a DataFrame).
update(tree, tbl)

# output

Parallel (2 branches)
├─ onset_admit: Gamma(2.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`composed_to_table`](@ref): the table shape this reads.
- [`update`](@ref)`(d, params::NamedTuple)`: the underlying pipeline.
- [`uncertain`](@ref)`(tree, ...)`: the promotion-only entry point.
"""
function update(d::AbstractComposedDistribution, table)
    return update(d, _table_to_nested_updates(table))
end

# A composed distribution is a Tables.jl source in its own right (see
# above), so `update(a, b)` with `b` a tree would otherwise silently reach the
# table arm above and bulk-write `b`'s rows into `a` (both `edge` and `param`
# are present on any composed distribution). Reject it with a clear error
# naming the fix instead: `composed_to_table` makes the intent to copy rows
# explicit.
function update(
        ::AbstractComposedDistribution, other::AbstractComposedDistribution
    )
    throw(
        ArgumentError(
            "update(d, table): the second argument is a " *
                "$(nameof(typeof(other))) (a composed distribution), not a " *
                "table. Composed distributions are now Tables.jl sources, so " *
                "pass composed_to_table(other) explicitly if you meant to " *
                "copy its rows."
        )
    )
end

# Whether an `update` NamedTuple carries any spec-valued parameter, which
# switches `update` to *merge* mode: a spec (a distribution, `pool(...)`, or
# `no_prior()` — see `_is_spec_value`, `Uncertain.jl`) introduces an uncertain
# spec, a `Real` pins (collapsing any spec), and an absent parameter keeps the
# leaf's current spec or fixed value (so a partial NamedTuple targets only the
# named parameters). Without a spec anywhere the update is a plain concrete
# replacement (*strict* mode, exact cover). Any spec
# counts: a `UnivariateDistribution`/`no_prior()` makes a leaf parameter
# uncertain, and a multivariate simplex prior (a `Dirichlet`/`no_prior()` at a
# `Resolve`'s `branch_probs`) makes the branch probabilities uncertain, so a
# lone `branch_probs` update also switches to merge mode. `Pool`/`NoPrior`
# extend this generic (their own files, `Pool.jl`/`no_prior.jl`) rather than
# widening the `Union` here, since neither is a `Distribution`.
_has_distribution_value(x::Distribution) = true
_has_distribution_value(x::NamedTuple) = any(_has_distribution_value, values(x))
_has_distribution_value(::Any) = false

# The update mode as a type: `Val(true)` to merge (a distribution value
# somewhere in `params`), `Val(false)` to set concrete values. It is read from
# the type of `params` wherever that type fixes it, so `update` is type-stable;
# an abstract field type falls back to the values.
function _merge_flag(T::Type)
    T <: Union{Distribution, Pool, NoPrior} && return true
    if T <: NamedTuple
        isconcretetype(T) || return nothing
        flags = map(_merge_flag, fieldtypes(T))
        any(f -> f === true, flags) && return true
        any(f -> f === nothing, flags) && return nothing
        return false
    end
    return isconcretetype(T) ? false : nothing
end

@generated function _merge_mode(params::NamedTuple)
    flag = _merge_flag(params)
    flag === nothing && return :(Val(_has_distribution_value(params)))
    return flag ? :(Val(true)) : :(Val(false))
end

_is(::Val{b}) where {b} = b

# `_update` is the recursive worker. The whole top-level `params` is threaded
# down as the `shared` source: a shared-tagged leaf is keyed at the top level by
# its tag (matching `composed_to_table`'s tag edge), so every occurrence reads
# the one entry; per-node keys are validated against the per-occurrence params
# with the shared tags excluded. `merge` carries the mode (see
# `_has_distribution_value`); the composer recursion is mode-agnostic (it
# already tolerates absent children), only the leaf method and the `Resolve`
# branch-probability block branch on it.

function _update(c::Resolve, params::NamedTuple, shared, merge::Val)
    names = component_names(c)
    _check_child_keys(
        params, names, :Resolve, shared;
        optional = (:branch_probs,)
    )
    delays = _update_children(c.delays, Val(names), params, shared, merge)
    return _update_branch_probs(c, delays, params, merge)
end

# Rebuild the `Resolve` with updated delays, resolving the branch probabilities
# and their attached prior from the update NamedTuple:
#
# - *merge* mode with a `branch_probs = Dirichlet(...)` or
#   `branch_probs = no_prior()` entry attaches that spec, making the simplex
#   uncertain (the probabilities stay as the point). Without a `branch_probs`
#   entry the node's probabilities and prior are kept.
# - *strict* mode on a node that carries a prior/marker reconstructs the
#   probabilities from the stick coordinates supplied (a draw from the
#   sampler) and collapses the node to concrete structure (drops the
#   prior/marker), mirroring a leaf collapse.
# - *strict* mode on a fixed node replaces the probabilities from concrete
#   per-outcome values.
function _update_branch_probs(
        c::Resolve, delays, params::NamedTuple,
        merge::Val
    )
    names = component_names(c)
    if _is(merge)
        haskey(params, :branch_probs) || return Resolve(
            names, delays,
            c.branch_probs, c.branch_prob_prior
        )
        bp = params.branch_probs
        # A `Dirichlet`/`no_prior()` attaches a spec, making the simplex
        # uncertain.
        bp isa Union{Distributions.Dirichlet, NoPrior} &&
            return Resolve(names, delays, c.branch_probs, bp)
        # Concrete values pin the probabilities, exactly as a `Real`
        # value pins a leaf parameter in merge mode: set them from the supplied
        # values (collapsing any prior), reusing the strict-mode handling. This
        # is what makes `update(tree, composed_to_table(tree))` round-trip a
        # fixed-probability `Resolve` when an uncertain leaf elsewhere in the
        # tree has flipped the whole update into merge mode — the fixed node's
        # `branch_probs` come back as a per-outcome `NamedTuple` unrelated to
        # that leaf.
        bp isa _ProbValues && return _update_branch_probs_strict(c, delays, bp)
        throw(
            ArgumentError(
                "update(Resolve, ...): a `branch_probs` update in merge " *
                    "mode must be a `Dirichlet` over the outcomes or " *
                    "`no_prior()` (making the simplex uncertain) or the " *
                    "probability of each outcome (fixing them); " *
                    "got a $(typeof(bp))"
            )
        )
    end
    haskey(params, :branch_probs) || return Resolve(
        names, delays,
        c.branch_probs, nothing
    )
    bp = params.branch_probs
    bp isa _ProbValues || throw(
        ArgumentError(
            "update(Resolve, ...): a strict `branch_probs` update must " *
                "be the probability of each outcome, or the stick " *
                "coordinates of an uncertain node by name; got a " *
                "$(typeof(bp))"
        )
    )
    return _update_branch_probs_strict(c, delays, bp)
end

# Set the K probabilities from the value of each outcome, by name or in order,
# or from the stick coordinates of an uncertain node, and rebuild the node
# without a prior (a concrete branch_probs collapses any uncertainty). Shared by
# the strict path and the merge path's concrete pin.
const _ProbValues = Union{NamedTuple, Tuple, AbstractVector{<:Real}}
function _update_branch_probs_strict(c::Resolve, delays, bp::_ProbValues)
    probs = _given_branch_probs(c, bp)
    # `update` is user-facing, so enforce sum-to-one here: the inner `Resolve`
    # constructor deliberately skips it (a prior-sampled/readback weight set is
    # legitimately unnormalised, and `_one_of_logmix` handles it), so a
    # collapse-to-concrete pin that skipped this check would build a node whose
    # `logpdf` silently scores an unnormalised mixture. A stick-reconstructed
    # simplex already sums to one, so a readback round-trip still passes; a
    # hand-supplied fixed set that does not — e.g. `(0.9, 0.9)` — is rejected.
    _validate_branch_probs_sum(probs)
    return Resolve(component_names(c), delays, probs, nothing)
end

# An update of an uncertain node by name can be of its coordinates, and not of
# its outcomes.
_given_branch_probs(c::Resolve, bp) = _replace_branch_probs(c, bp)
function _given_branch_probs(c::Resolve, bp::NamedTuple)
    names = component_names(c)
    c.branch_prob_prior === nothing || all(k -> k in names, keys(bp)) ||
        return _reconstruct_branch_probs(c, bp)
    return _replace_branch_probs(c, bp)
end

# Replace the K probabilities from concrete per-outcome values, keyed by outcome
# name or in order.
function _replace_branch_probs(c::Resolve, bp)
    names = component_names(c)
    length(bp) == length(names) || throw(
        ArgumentError(
            "update(Resolve, ...): `branch_probs` has $(length(bp)) values, " *
                "and there are $(length(names)) outcomes, $(collect(names))"
        )
    )
    return ntuple(i -> bp[i], length(names))
end
function _replace_branch_probs(c::Resolve, bp::NamedTuple)
    names = component_names(c)
    _check_update_keys(bp, names, Symbol("Resolve branch_probs"))
    return ntuple(i -> bp[names[i]], length(names))
end

# Reconstruct the K probabilities from the K-1 stick coordinates supplied (keyed
# `:stick_k`), read in coordinate order so the mapping is independent of the
# NamedTuple's key order.
function _reconstruct_branch_probs(c::Resolve, sticks::NamedTuple)
    names = _stick_param_names(length(component_names(c)))
    _check_update_keys(sticks, names, Symbol("Resolve branch_probs"))
    v = ntuple(k -> sticks[names[k]], length(names))
    return _stick_to_simplex(v)
end

# Every other node updates its children and is rebuilt around them. A tag
# shared across children reads one entry from `shared` and is placed in every
# occurrence.
function _update(
        d::AbstractComposedDistribution, params::NamedTuple, shared,
        merge::Val
    )
    names = component_names(d)
    _check_child_keys(params, names, nameof(typeof(d)), shared)
    parts = _update_children(
        node_children(d), Val(names), params, shared, merge
    )
    return node_rebuild(d, parts)
end

# The updated children of a node, as a tuple. A child with no entry in `params`
# gets an empty one: the values of a shared leaf are in `shared`, under its tag.
#
# Generated because inference gives up on `update` calling itself through a
# `map` or `ntuple` closure when trees nest, and `reconstruct` then returns an
# abstract type on every evaluation of a fit.
@generated function _update_children(
        children::Tuple, ::Val{names}, params::NamedTuple, shared, merge::Val
    ) where {names}
    parts = map(enumerate(names)) do (i, name)
        child_params = hasfield(params, name) ?
            :(getfield(params, $(QuoteNode(name)))) : :(NamedTuple())
        :(_update(getfield(children, $i), $child_params, shared, merge))
    end
    return :(($(parts...),))
end

# A no-event marker carries no parameters, so `update` leaves it unchanged.
_update(d::NoEvent, ::NamedTuple, shared, ::Val) = d

# Leaf: in strict mode take the new concrete values in `leaf_param_names` order
# and rebuild (collapsing any uncertain leaf); in merge mode introduce/extend
# uncertainty via `_merge_leaf`. A shared-tagged leaf reads its entry from the
# top-level `shared` under its tag; in merge mode an absent tag entry is a no-op
# (an empty merge keeps the leaf), so a partial merge leaves untouched leaves
# be.
# A leaf's own parameters are given by name, and a new leaf by its path.
@noinline function _update(leaf, given, shared, ::Val)
    throw(
        ArgumentError(
            "update takes the parameters of a leaf by name, such as " *
                "`(; $(first(leaf_param_names(leaf))) = ...)`; got $(given). " *
                "To put another leaf in its place use " *
                "`update(tree, :name => leaf)`"
        )
    )
end
function _update(leaf, params::NamedTuple, shared, merge::Val)
    tag = shared_tag(leaf)
    if _is(merge)
        updates = tag === nothing ? params : get(shared, tag, NamedTuple())
        return _merge_leaf(_merge_pools(leaf, shared), updates)
    end
    leaf_params = tag === nothing ? params : _shared_entry(shared, tag, leaf)
    pnames = leaf_param_names(leaf)
    # A pooled leaf reconstructs each pooled parameter from the group's shared
    # hyperparameters (read from the top-level group entry, threaded like a
    # shared tag) and the member's own latent, rather than taking scalar values.
    pooled = _pool_specs(leaf)
    pooled === nothing || return _reconstruct_pooled_leaf(
        leaf, leaf_params, shared, pooled, pnames
    )
    _check_update_keys(leaf_params, pnames, nameof(typeof(leaf)))
    vals = ntuple(i -> leaf_params[pnames[i]], length(pnames))
    return _update_leaf(leaf, vals)
end

# Validate a merge NamedTuple: every key must be a parameter of the leaf, and
# every value a `Real` (fix) or a spec (`_is_spec_value`, `Uncertain.jl`: a
# `UnivariateDistribution`, a `pool(...)` group, or `no_prior()`). A missing
# key is fine (that parameter is left untouched).
function _check_merge_keys(updates::NamedTuple, expected::Tuple, what)
    for k in keys(updates)
        k in expected || throw(
            ArgumentError(
                "update($what, ...) has unexpected parameter $(repr(k)); " *
                    "expected $(collect(expected))"
            )
        )
    end
    for (k, v) in pairs(updates)
        v isa Real || _is_spec_value(v) ||
            throw(
            ArgumentError(
                "update($what, ...): the value for $(repr(k)) must be a " *
                    "number (a fixed value), a univariate distribution " *
                    "(its prior), `pool(...)` (partial pooling) or " *
                    "`no_prior()` (free, no prior yet); got a $(typeof(v))"
            )
        )
    end
    return nothing
end

# The top-level shared entry for a tag, erroring clearly when it is absent.
function _shared_entry(shared::NamedTuple, tag::Symbol, leaf)
    haskey(shared, tag) || throw(
        ArgumentError(
            "update(...) is missing the shared parameter $(repr(tag)) (a " *
                "`shared($(repr(tag)), ...)` leaf needs a top-level `$tag` " *
                "entry)"
        )
    )
    return shared[tag]
end

# Validate a composer node's child keys. A child key may be absent (a branch
# whose only params are shared carries no per-occurrence entry; the leaf reads
# the top-level shared entry), so missing names are tolerated; an unexpected key
# (not a child name, a shared tag, or an `optional`) errors. With no shared tags
# and no all-shared branch this is the same exact-cover check as before.
function _check_child_keys(
        params::NamedTuple, names::Tuple, what, shared;
        optional::Tuple = ()
    )
    allowed = (names..., optional..., keys(shared)...)
    extra_keys = filter(k -> !(k in allowed), keys(params))
    isempty(extra_keys) || throw(
        ArgumentError(
            "update($what, ...) has unexpected keys $(collect(extra_keys)); " *
                "expected $(collect(names))"
        )
    )
    return nothing
end

# Validate `params` covers exactly `expected` (plus any `optional` keys) at the
# current node, with a clear error naming the node.
function _check_update_keys(
        params::NamedTuple, expected::Tuple, what;
        optional::Tuple = ()
    )
    have = keys(params)
    missing_keys = filter(k -> !(k in have), expected)
    extra_keys = filter(k -> !(k in expected) && !(k in optional), have)
    isempty(missing_keys) || throw(
        ArgumentError(
            "update($what, ...) is missing $(collect(missing_keys)); " *
                "expected $(collect(expected))"
        )
    )
    isempty(extra_keys) || throw(
        ArgumentError(
            "update($what, ...) has unexpected keys $(collect(extra_keys)); " *
                "expected $(collect(expected))"
        )
    )
    return nothing
end

function _check_update_keys(params, ::Tuple, what; optional::Tuple = ())
    throw(
        ArgumentError(
            "update($what, ...) expects a NamedTuple; got $(typeof(params))"
        )
    )
end

@doc """

Rebuild a composer node around a new children tuple.

`node_rebuild(node, children)` returns a node of the same type and own fixed
structure (a `Choose`'s `selector`, a `Resolve`'s branch probabilities) as
`node`, with its children replaced by `children` (in the same order as
[`component_names`](@ref)`(node)`). Part of the public node-extension
contract, alongside [`node_children`](@ref); see
[Writing a new composer node](@ref new-composer-node). Required from every
composer node: only the node's own constructor knows how to put a new set of
children back together (a leaf recurses no further, so it needs no method).

# Arguments
- `node`: the composer node to rebuild.
- `children`: a `Tuple` of replacement children, one per
  [`component_names`](@ref)`(node)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.node_rebuild(node, (LogNormal(0.5, 0.4), Gamma(1.5, 1.0)))

# output

Parallel (2 branches)
├─ onset: LogNormal(0.5, 0.4)
└─ report: Gamma(1.5, 1.0)
```

# See also
- [`node_children`](@ref): the matching read accessor.
""" function node_rebuild end

# The composers (mirrors the extension's helper, kept core-side so `update`
# is Turing-free). Rebuilds a node of the same type and metadata around a new
# children tuple (steps/branches, one_of outcome delays, Choose
# alternatives); shared by the `update` / `prune` / `splice` structural edits.
function node_rebuild(::Sequential{names}, components::Tuple) where {names}
    return Sequential{names}(components)
end
function node_rebuild(::Parallel{names}, components::Tuple) where {names}
    return Parallel{names}(components)
end
function node_rebuild(c::Resolve, delays::Tuple)
    return Resolve(
        component_names(c), delays, c.branch_probs,
        c.branch_prob_prior
    )
end
node_rebuild(c::Compete, delays::Tuple) = Compete(component_names(c), delays)
function node_rebuild(d::Choose{names}, alts::Tuple) where {names}
    return Choose{names}(alts, d.selector, d.rules)
end

@doc """

The children of a composer node, positionally matching its names.

`node_children(node)` returns the `Tuple` of `node`'s children (steps,
branches, outcome delays or alternatives), in the same order as
[`component_names`](@ref)`(node)`. Part of the public node-extension
contract, alongside [`node_rebuild`](@ref); see
[Writing a new composer node](@ref new-composer-node). Required from every
composer node: only the node's own type knows which field holds them (a leaf
has no children, so it needs no method — every leaf's flat width is its own
free-parameter count, read from [`params`](@ref) instead). The built-ins each
hold their children in a differently-named field (`.components`, `.delays`,
`.alternatives`), which is exactly what this accessor is for: one uniform
name over that variation.

Defining it also gets [`has_varying`](@ref) and [`has_uncertain`](@ref) for
free: both walk a node generically as `any(f, node_children(node))`,
dispatching on the public `AbstractComposedDistribution` root rather than a
closed list of the built-in types, so a third-party node needs no
registration to answer either predicate.

# Arguments
- `node`: the composer node whose children are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.node_children(node)

# output

(Gamma(2.0, 1.0), Gamma(1.5, 1.0))
```

# See also
- [`node_rebuild`](@ref): the matching rebuild verb.
- [`component_names`](@ref): the matching names.
- [`has_varying`](@ref), [`has_uncertain`](@ref): the two generic walks built
  on this accessor.
""" function node_children end

node_children(d::Union{Sequential, Parallel}) = d.components
node_children(c::AbstractOneOf) = c.delays
node_children(d::Choose) = d.alternatives

# --- nested-tree assembly: flat table rows -> nested NamedTuple ------------
#
# Shared by `_table_to_nested_updates` (`update(d, table)`) and `_estimate_all`
# (bare `uncertain(tree)`, below): both walk a `composed_to_table`-shaped set
# of rows and assemble the identical nested-`NamedTuple` shape `update`/
# `uncertain` consume, differing only in which value each row contributes.

# Split a dotted edge `Symbol` (`:a.b`) back into its name path (`(:a, :b)`).
# The dotted ("." separator) parameter-path namespace (inverse of `_join_path`),
# distinct from the underscored event/value namespace (`_split_edge_name`).
Base.@assume_effects :foldable function _split_edge(edge::Symbol)
    parts = split(string(edge), '.')
    return Tuple(Symbol.(parts))
end

# Insert `value` at the `(path..., leaf)` location of a nested `Dict` tree,
# creating intermediate `Dict`s as needed. Used to assemble the nested prior
# structure from flat table rows before freezing to NamedTuples.
function _nest_insert!(tree::Dict, path::Tuple, leaf::Symbol, value)
    node = tree
    for k in path
        node = get!(node, k, Dict{Symbol, Any}())::Dict{Symbol, Any}
    end
    node[leaf] = value
    return nothing
end

# Freeze a nested `Dict{Symbol}` tree into nested `NamedTuple`s (leaves, the
# prior objects, are left untouched).
_freeze_tree(x) = x
function _freeze_tree(d::Dict{Symbol})
    ks = Tuple(keys(d))
    return NamedTuple{ks}(map(k -> _freeze_tree(d[k]), ks))
end

# A table `edge` as a name path: the empty `Symbol` (the root) is the empty
# tuple, everything else splits on the dots. `_split_edge` alone would give the
# root a spurious one-element `(Symbol(""),)` path.
_edge_path(edge::Symbol) = edge === Symbol("") ? () : _split_edge(edge)

# The node-level half of `update(d, table)` (see the header comment on
# `_table_to_nested_updates`): insert each pooled parameter's `pool(...)` spec
# and each uncertain `Resolve`'s simplex prior into `tree` from its own
# `:attribute` row, and return the set of edges whose `:param` rows the caller
# must therefore skip (an uncertain `Resolve`'s `<edge>.branch_probs` stick
# block; a pooled parameter's rows are skipped by their `node` column instead,
# which catches the group's hyperparameter rows too). A table with no
# `role`/`node` column carries no `:attribute` rows at all and gets an empty
# set, leaving a hand-built four/five-column table's handling unchanged.
function _node_level_updates!(
        tree, edges, params_col, role_col, node_col,
        values_col
    )
    skip = Set{Symbol}()
    (role_col === nothing || node_col === nothing || values_col === nothing) &&
        return skip
    for i in eachindex(edges)
        Symbol(role_col[i]) === :attribute || continue
        path = _edge_path(edges[i])
        if node_col[i] === Pool
            # `spec` is the `pool(...)` object itself: the group, the
            # parameterisation and the whole population in one value, which is
            # exactly what `update` takes at a leaf parameter.
            _nest_insert!(tree, path, params_col[i], values_col[i].spec)
        elseif node_col[i] === Resolve && params_col[i] === :branch_prob_prior
            _nest_insert!(tree, path, :branch_probs, values_col[i])
            push!(skip, _join_path((path..., :branch_probs)))
        end
    end
    return skip
end

# --- update(d, table): a Tables.jl table folded to a nested update NamedTuple

# `update(d, table)`'s reader: a `composed_to_table`-shaped Tables.jl table ->
# the nested NamedTuple `update`/`_update` consume, via the same
# `_split_edge`/`_nest_insert!`/`_freeze_tree` assembly `_estimate_all` uses
# below — only the per-row value picked differs (a row's own `prior`/`value`,
# a plain bulk write, not the estimate-everything marker). Requires
# `Tables.istable` and `edge`/`param` columns, erroring by column name on
# either miss so a
# differently-shaped row table (e.g. DistributionsInference's dotted-`name`
# `parameter_rows` convention) is refused loudly rather than silently
# misread — both shapes are `Tables.istable`, so this check is the only thing
# that tells them apart. A `role` column (a `composed_to_table`-shaped table,
# or a `DataFrame(tree)` of one) is filtered to its `:param` rows first, so a
# `:node`/`:attribute` row (whose `value`/`prior` are both absent) never
# reaches the "neither a usable prior nor value" error below; `Symbol(role)`
# so a String `"param"` (a CSV/DataFrame round trip) still matches. A table
# with no `role` column (a plain four/five-column hand-built shape) is
# unfiltered, exactly as before.
#
# Two kinds of parameter are NODE-LEVEL rather than leaf-level, and for those
# the `:param` rows are a projection `update` cannot consume directly. Both are
# read from their `:attribute` row instead and their `:param` rows skipped
# (`_node_level_updates!`):
#
#   - a POOLED parameter. `update` takes the `pool(...)` spec itself, but the
#     `:param` rows are the group's population hyperparameters, the member's
#     `Normal(0, 1)` `z` latent (non-centred) or a `CentredPoolPrior` marker
#     (centred) — none of which is a spec. Feeding them through set a latent as
#     if it were the leaf's own parameter, and BOTH parameterisations threw
#     (`update(Uncertain, ...): the value for :alpha must be a Real ...`
#     non-centred; `MethodError: no method matching Gamma(::CentredPoolPrior,
#     ...)` centred).
#   - an uncertain `Resolve`'s BRANCH PROBABILITIES. `update` takes the node's
#     simplex prior (a `Dirichlet` or the `no_prior()` marker), but the
#     `:param` rows are its K-1 stick coordinates carrying per-stick `Beta`s.
#     Feeding those through reached the stick-to-simplex reconstruction with
#     distributions where coordinates belong (`MethodError: no method matching
#     one(::Type{Beta{Float64}})`). A FIXED `Resolve` carries no such attribute
#     row and keeps its per-outcome value rows, unchanged.
#
# So `update(d, composed_to_table(d))` is an identity on every tree shape,
# which is the contract this table is built to keep. Both need the `node`
# column, so a `role`-less hand-built table is unaffected.
function _table_to_nested_updates(table)
    Tables.istable(table) || throw(
        ArgumentError(
            "update(d, table) needs a Tables.jl table " *
                "(composed_to_table-shaped: edge/param columns, plus value " *
                "and/or prior); got $(typeof(table)). Pass a NamedTuple for " *
                "a single targeted edit, or an AbstractVector{<:Real} for a " *
                "flat parameter vector."
        )
    )
    cols = Tables.columns(table)
    colnames = Tables.columnnames(cols)
    (:edge in colnames && :param in colnames) || throw(
        ArgumentError(
            "update(d, table) needs `edge` and `param` columns (as " *
                "produced by composed_to_table); got columns " *
                "$(collect(colnames))"
        )
    )
    edges = Tables.getcolumn(cols, :edge)
    params_col = Tables.getcolumn(cols, :param)
    has_role = :role in colnames
    role_col = has_role ? Tables.getcolumn(cols, :role) : nothing
    has_value = :value in colnames
    has_prior = :prior in colnames
    values_col = has_value ? Tables.getcolumn(cols, :value) : nothing
    prior_col = has_prior ? Tables.getcolumn(cols, :prior) : nothing
    node_col = :node in colnames ? Tables.getcolumn(cols, :node) : nothing
    tree = Dict{Symbol, Any}()
    skip_edges = _node_level_updates!(
        tree, edges, params_col, role_col, node_col, values_col
    )
    for i in eachindex(edges)
        has_role && Symbol(role_col[i]) !== :param && continue
        # A pooled parameter's own rows (the group's hyperparameters, the
        # member's `z` latent or its `CentredPoolPrior`-marked value) and an
        # uncertain `Resolve`'s stick coordinates: both already handled at
        # node level above, from their `:attribute` row.
        node_col === nothing || node_col[i] !== Pool || continue
        edges[i] in skip_edges && continue
        entry = if has_prior && prior_col[i] !== nothing
            prior_col[i]
        elseif has_value
            values_col[i]
        else
            throw(
                ArgumentError(
                    "update(d, table) row $(i) (edge=$(edges[i]), " *
                        "param=$(params_col[i])) has neither a usable " *
                        "`prior` nor a `value` entry"
                )
            )
        end
        _nest_insert!(tree, _split_edge(edges[i]), params_col[i], entry)
    end
    return _freeze_tree(tree)
end

# --- uncertain(tree): the estimate-everything front door -------------------
#
# ComposedDistributions does not choose priors (that is
# DistributionsInference.jl's job; see the package docstring), so bare
# `uncertain(tree)` (Uncertain.jl) needs a way to mark every currently-fixed
# free parameter estimated with no prior guessed. `_estimate_all` builds that
# nested NamedTuple: it walks the parameter rows and inserts a `NoPrior` marker
# for each unset row with `_nest_insert!`.

# One `no_prior()` marker per currently-fixed row (`prior === nothing`); an
# already-estimated row (a real prior, `pool(...)`, or an existing `no_prior()`
# marker) is left untouched, so the result promotes only what is left to
# promote. Reads `_param_rows` (the internal parameter-only projection), not
# the public `composed_to_table`, because the latter also carries `:node`/
# `:attribute` rows whose `prior` column is always `nothing` — walking those
# too would misfire this loop on non-parameter rows.
function _estimate_all(d::AbstractComposedDistribution)
    tbl = _param_rows(d)
    edges = Tables.getcolumn(tbl, :edge)
    params_col = Tables.getcolumn(tbl, :param)
    priors = Tables.getcolumn(tbl, :prior)
    tree = Dict{Symbol, Any}()
    for i in eachindex(edges)
        priors[i] === nothing || continue
        _nest_insert!(tree, _split_edge(edges[i]), params_col[i], NoPrior())
    end
    nt = _freeze_tree(tree)
    return _attach_branch_prob_estimates(nt, d)
end

# A `Resolve`'s `branch_probs` is a node-level parameter, not a leaf row: the
# generic per-row walk above marks its per-outcome informational rows
# individually (one `no_prior()` per outcome, mirroring how a fixed node's
# rows are laid out — see `_branch_prob_rows!`), which is the wrong SHAPE for
# `update`'s merge mode (it expects one marker/prior at the whole
# `branch_probs` slot, not a NamedTuple keyed by outcome). This pass walks the
# tree alongside the assembled NamedTuple and replaces that sub-object with
# the single `no_prior()` marker at each `Resolve` with no attached spec,
# leaving an already-uncertain node's spec (and hence no `branch_probs` key in
# `nt` at all, since none of its stick rows are unset) untouched. `Compete`
# (winning probability derived) and `Choose` (data-selected) have no
# node-level probability parameter, so nothing is touched for them.
function _attach_branch_prob_estimates(nt::NamedTuple, d)
    ks = keys(nt)
    vals = map(ks) do k
        if k === :branch_probs && d isa Resolve
            d.branch_prob_prior === nothing ? NoPrior() : nt[k]
        else
            child = _composer_child_node(d, k)
            child === nothing ? nt[k] :
                _attach_branch_prob_estimates(nt[k], child)
        end
    end
    return NamedTuple{ks}(vals)
end
_attach_branch_prob_estimates(x, d) = x

# The child tree node under name `k`, or `nothing` when `k` is a leaf
# parameter name (not a child node), so the estimate-everything walk above
# stops descending.
function _composer_child_node(d::Union{Sequential, Parallel}, k::Symbol)
    names = component_names(d)
    i = findfirst(==(k), names)
    return i === nothing ? nothing : d.components[i]
end
function _composer_child_node(c::AbstractOneOf, k::Symbol)
    i = findfirst(==(k), component_names(c))
    return i === nothing ? nothing : c.delays[i]
end
function _composer_child_node(d::Choose, k::Symbol)
    i = findfirst(==(k), component_names(d))
    return i === nothing ? nothing : d.alternatives[i]
end
_composer_child_node(::Any, ::Symbol) = nothing

# --- name introspection ----------------------------------------------------

@doc """

The *flat* event names of a composed distribution.

`event_names(d)` returns the tuple of event names in flat depth-first order: the
first event, then the event that each step ends in.
They are the fields of a record of event times.

A step names the event it ends in:
- `:onset_admit` runs from `:onset` to `:admit`
- any other name, such as `:report`, is the event itself
- a step with a default name, as in `sequential(a, b)`, ends in `:event_1`,
  `:event_2` and so on

The first event is `:origin`, unless a first step of the form `:onset_admit`
names it.
The steps of an inner tree are listed, and its own name is not.
Two steps that end in an event of one name are an error, because a record could
not tell them apart.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = LogNormal(1.5, 0.4),
    admit_death = Gamma(2.0, 1.0)))
event_names(tree)

# output

(:onset, :admit, :death)
```

```jldoctest
using ComposedDistributions, Distributions

tree = parallel(
    :report => LogNormal(1.0, 0.5),
    :path => sequential(:admit => LogNormal(1.5, 0.4), :death => Gamma(2.0, 1.0))
)
event_names(tree)

# output

(:origin, :report, :admit, :death)
```

# See also
- [`event_tree`](@ref): the *nested* tree of event names
- [`event`](@ref): fetch a child or subtree by name path
- [`composed_to_table`](@ref): the flat structural table
"""
function event_names(d::Union{Sequential, Parallel, AbstractOneOf})
    return _check_event_names(_flat_event_names(d))
end
# A `Choose` has no single flat layout (the active alternative is
# data-selected), so its flat event names are its alternative names.
event_names(d::Choose) = component_names(d)

@doc """

The *nested* tree of event names of a composed distribution.

`event_tree(d)` returns the event-name structure as data: a nested `NamedTuple`
keyed by child name down to the leaves, mirroring the tree. Its first level is
the top-level child names; a
[`Sequential`](@ref)/[`Parallel`](@ref)/[`Choose`](@ref) child recurses to its
own nested NamedTuple, a [`Resolve`](@ref) child to its outcome names, and a
leaf to its own name. Pair with [`event_names`](@ref) for the *flat* per-event
layout that matches `rand`/`mean`/`var`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((admit_path = compose((onset_admit = Gamma(2.0, 1.0),
        admit_death = LogNormal(0.5, 0.4))),
    onset_recover = Gamma(3.0, 1.0)))
event_tree(tree)

# output

(admit_path = (onset_admit = :onset_admit, admit_death = :admit_death), onset_recover = :onset_recover)
```

# See also
- [`event_names`](@ref): the *flat* per-event names
- [`event`](@ref): fetch a child or subtree by name path
"""
function event_tree(d::Union{Sequential, Parallel})
    names = component_names(d)
    vals = ntuple(
        i -> _event_tree_child(names[i], d.components[i]),
        length(names)
    )
    return NamedTuple{names}(vals)
end

function event_tree(c::AbstractOneOf)
    names = component_names(c)
    vals = ntuple(
        i -> _event_tree_child(names[i], c.delays[i]),
        length(names)
    )
    return NamedTuple{names}(vals)
end

function event_tree(d::Choose)
    names = component_names(d)
    vals = ntuple(
        i -> _event_tree_child(names[i], d.alternatives[i]),
        length(names)
    )
    return NamedTuple{names}(vals)
end

# A composer child recurses to its own nested NamedTuple; a leaf is keyed by its
# parent under its own name, so its value is just that name (the leaf event).
function _event_tree_child(
        ::Symbol, c::Union{Sequential, Parallel, AbstractOneOf, Choose}
    )
    return event_tree(c)
end
_event_tree_child(name::Symbol, ::Any) = name

# No child named `name` at this level: raise the same "no child named ...;
# have [...]" style `edit`/`prune`/`splice`/`_pick` use, rather than a bare
# `KeyError` with no hint about the valid alternatives.
function _no_event_child_error(d, name::Symbol, names::Tuple)
    throw(
        ArgumentError(
            "event($(nameof(typeof(d))), ...): no child named $(repr(name)); " *
                "have $(collect(names))"
        )
    )
end

# Direct-child lookup by a single (un-dotted) name, one child at a time so that
# the type of the child under a name known when compiled is known too.
Base.@constprop :aggressive function _event_child(
        d::AbstractComposedDistribution, name::Symbol
    )
    return _child_named(d, name, component_names(d), node_children(d))
end
_child_named(d, name, ::Tuple{}, ::Tuple{}) =
    _no_event_child_error(d, name, component_names(d))
Base.@constprop :aggressive function _child_named(
        d, name, names::Tuple, children::Tuple
    )
    first(names) === name && return first(children)
    return _child_named(d, name, Base.tail(names), Base.tail(children))
end

@doc """

Fetch a composed distribution's child (event/edge), or descend a name path.

`event(d, path...)` returns the sub-distribution of `d` at the named location: a
single `Symbol` fetches a direct child (a branch of a [`Parallel`](@ref), a step
of a [`Sequential`](@ref), an outcome delay of a [`Resolve`](@ref), or an
alternative of a [`Choose`](@ref)); multiple `Symbol`s, or a single dotted-path
`Symbol` (`:admit_path.admit_death`, as in [`composed_to_table`](@ref)'s `edge`
column), descend the tree one name per step. Throws an `ArgumentError` naming
the valid children if a name along the path is not a child at that level
(mirroring [`update`](@ref)/[`prune`](@ref)/[`splice`](@ref)).

# Arguments
- `d`: the composed distribution to look up a child of (or descend into).
- `path`: one or more edge/event names (`Symbol`s) from `d` down to the target,
  or a single dotted-path `Symbol`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event

tree = compose((admit_path = compose((onset_admit = Gamma(2.0, 1.0),
        admit_death = LogNormal(0.5, 0.4))),
    onset_recover = Gamma(3.0, 1.0)))
event(tree, :onset_recover)
event(tree, :admit_path, :admit_death)

# output

LogNormal distribution
Parameters:
  μ = 0.5
  σ = 0.4
```

# See also
- [`event_names`](@ref): list a node's flat event names
- [`event_tree`](@ref): the nested tree of event names
"""
function event(d)
    # No name is an error: `event` needs at least one name to fetch.
    throw(ArgumentError("event needs at least one name"))
end

# A single name: a dotted `Symbol` (`:a.b`) splits into its steps and descends;
# a bare name is a single direct-child lookup.
Base.@constprop :aggressive event(d, name::Symbol) =
    _event_below(d, _split_edge(name))
# Only a name that is not a child's is split. Enzyme's forward mode fails on a
# tree whose steps are all of one family when the splitting is compiled too.
Base.@constprop :aggressive function event(
        d::AbstractComposedDistribution, name::Symbol
    )
    _is_among(name, component_names(d)) && return _event_child(d, name)
    return _event_below(d, _split_edge(name))
end
_is_among(name, ::Tuple{}) = false
Base.@constprop :aggressive _is_among(name, names::Tuple) =
    first(names) === name || _is_among(name, Base.tail(names))

# Two or more names descend the tree one step per name.
Base.@constprop :aggressive event(
    d, name1::Symbol, name2::Symbol, rest::Symbol...
) = _event_below(d, (name1, name2, rest...))
_event_below(node, ::Tuple{}) = node
Base.@constprop :aggressive _event_below(node, names::Tuple) =
    _event_below(_event_child(node, first(names)), Base.tail(names))
