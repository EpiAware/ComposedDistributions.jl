# What `uncertain` gives a parameter is a type of InferenceAdapters. Here is how
# a leaf of a tree takes and loses it.

_is_spec_value(v) = is_prior(v)

@noinline function _unresolved_uncertain_error(specs::NamedTuple, f)
    throw(
        ArgumentError(
            "`$f` needs a value for every parameter, and " *
                "$(join(("`$name`" for name in keys(specs)), ", ")) " *
                "$(length(specs) == 1 ? "is" : "are") unknown. Fit the tree, " *
                "or set each with `uncertain`"
        )
    )
end

rewrap_leaf(d::Uncertain, inner) = rewrap_leaf(d.template, inner)
shared_tag(d::Uncertain) = shared_tag(d.template)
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

Scoring or summarising an `Uncertain` leaf is an error until it is collapsed
with [`update`](@ref)`(tree, params)`.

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
# A `Resolve` is also uncertain when its shares carry an attached
# simplex prior (a node-level uncertain parameter, not a leaf), so a tree with
# an uncertain share simplex but fully fixed delays is still seen.
function has_uncertain(c::Resolve)
    return c.share_prior !== nothing || any(has_uncertain, c.delays)
end
has_uncertain(leaf) = uncertain_specs(leaf) !== nothing
