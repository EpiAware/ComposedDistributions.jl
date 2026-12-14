# Distributions.jl's `censored(...)` wrapper (`Censored`) reaches full
# leaf-protocol parity with `Truncated` here, mirroring every hook Truncated
# already has across introspection.jl / Shared.jl / varying.jl / Uncertain.jl
# / codec_gen.jl, rather than adding a Censored branch inline to each of those
# files. Kept as its own file so it does not collide with the ongoing
# introspection.jl work elsewhere in the org (design-verbs' CD#202).
#
# Also hosts the tree-level guard: `truncated`/`censored` applied to a whole
# composed distribution's event tree, which is either impossible
# (`Sequential`/`Parallel` are multivariate; Distributions.jl's
# truncated/censored are univariate-only, so plain Julia dispatch already
# errors there) or ill-defined even though it type-checks (`Resolve`/`Compete`
# satisfy `UnivariateDistribution`, but their outcome is a structured named
# event, not the plain scalar the inverse-cdf machinery needs, so `rand` on
# the wrapped result would fail with an unrelated internal Distributions.jl
# error rather than anything informative). Guarded here instead: one clear
# error at construction time, for either wrapper, over any composed node.

# --- Censored leaf-protocol parity with Truncated ---------------------------

# The single-layer peel. Every read-through hook (`free_leaf`,
# `uncertain_specs`, `extra_leaf_params`, `shared_tag`) recurses through it,
# and `composed_to_table`'s per-layer node rows fold out of it, so `Censored`
# needs no forwarding method of its own for any of them.
inner_dist(d::Distributions.Censored) = d.uncensored

function rewrap_leaf(d::Distributions.Censored, inner)
    return censored(
        rewrap_leaf(d.uncensored, inner); lower = d.lower,
        upper = d.upper
    )
end

set_extra_leaf_params(d::Distributions.Censored, ::NamedTuple{()}) = d
function set_extra_leaf_params(d::Distributions.Censored, vals::NamedTuple)
    return censored(
        set_extra_leaf_params(d.uncensored, vals);
        lower = d.lower, upper = d.upper
    )
end

# Not a pure forward: `has_varying` is a tree predicate rather than a
# read-through leaf hook, so it stays explicit (mirroring `Truncated`).
has_varying(d::Distributions.Censored) = has_varying(d.uncensored)

# `Censored`'s bounds are fixed structure (an `:attribute` row, mirroring
# `Truncated`).
node_attributes(d::Distributions.Censored) = (; lower = d.lower, upper = d.upper)

function from_table(
        ::Type{<:Distributions.Censored}, inner,
        attrs::NamedTuple
    )
    return censored(inner; lower = attrs.lower, upper = attrs.upper)
end

# Upstream gives `Truncated` a one-line `show` but `Censored` only the generic
# multi-line struct dump (its `uncensored` field is a distribution), which broke
# out of the tree prefix when a censored leaf printed inline (#282). Label it
# the way `Truncated` labels itself; fixing this by pirating `show` on an
# upstream type is not ours to do.
function _leaf_label(d::Distributions.Censored)
    bounds = if d.lower === nothing
        "; upper=$(d.upper)"
    elseif d.upper === nothing
        "; lower=$(d.lower)"
    else
        "; lower=$(d.lower), upper=$(d.upper)"
    end
    return "Censored($(_leaf_label(d.uncensored))$(bounds))"
end

# --- `censored` pushed inside an `Uncertain` template, mirroring `truncated` -
#
# Without this, `censored(u::Uncertain, ...)` would nest as
# `Censored{Uncertain}`, and the generated codec (which only recognises
# `Uncertain` as the outermost wrapper, codec_gen.jl's `_leaf_unflatten_expr`)
# would silently treat the whole leaf as fixed, dropping the estimated
# parameter. Mirrors Uncertain.jl's `truncated(d::Uncertain, ...)` method set
# exactly, one method per upstream `censored` signature shape.

function Distributions.censored(
        d::Uncertain, lower::T,
        upper::T
    ) where {T <: Real}
    return Uncertain(censored(d.template, lower, upper), d.specs)
end
function Distributions.censored(d::Uncertain, lower::Real, ::Nothing)
    return Uncertain(censored(d.template, lower, nothing), d.specs)
end
function Distributions.censored(d::Uncertain, ::Nothing, upper::Real)
    return Uncertain(censored(d.template, nothing, upper), d.specs)
end
Distributions.censored(d::Uncertain, ::Nothing, ::Nothing) = d

# --- truncated()/censored() on a whole composed tree -----------------------
#
# A tree with a single observed time (a chain's total, or the time a
# `Resolve`/`Compete` resolves) is lowered to that time, which is then
# truncated or censored as an ordinary distribution; any other tree is refused
# (see `_scalar_marginal`). `truncated(tree; on = event)` is the record-scoring
# selection instead. One method per upstream signature shape (matching
# Distributions.jl's own `truncated`/`censored` dispatch table, with
# `AbstractComposedDistribution` in place of `UnivariateDistribution`), so each
# method is strictly more specific than its upstream counterpart and no
# ambiguity is introduced.

function Distributions.truncated(
        d::AbstractComposedDistribution, l::T, u::T
    ) where {T <: Real}
    return truncated(_scalar_marginal(d, "truncated"), l, u)
end
function Distributions.truncated(
        d::AbstractComposedDistribution, l::Real, u::Real
    )
    return truncated(_scalar_marginal(d, "truncated"), l, u)
end
function Distributions.truncated(
        d::AbstractComposedDistribution, ::Nothing, u::Real
    )
    return truncated(_scalar_marginal(d, "truncated"), nothing, u)
end
function Distributions.truncated(
        d::AbstractComposedDistribution, l::Real, ::Nothing
    )
    return truncated(_scalar_marginal(d, "truncated"), l, nothing)
end
function Distributions.truncated(
        d::AbstractComposedDistribution, ::Nothing, ::Nothing
    )
    return truncated(_scalar_marginal(d, "truncated"), nothing, nothing)
end
function Distributions.truncated(
        d::AbstractComposedDistribution;
        lower::Union{Real, Nothing} = nothing,
        upper::Union{Real, Nothing} = nothing,
        on::Union{Symbol, Nothing} = nothing
    )
    on === nothing && return truncated(d, lower, upper)
    (lower === nothing && upper === nothing) || throw(
        ArgumentError(
            "truncated(tree; on = $(repr(on))) takes its bound from each " *
                "record's obs_time; do not also pass `lower` or `upper`"
        )
    )
    return _truncated_tree(d, on)
end

function Distributions.censored(
        d::AbstractComposedDistribution, l::T, u::T
    ) where {T <: Real}
    return censored(_scalar_marginal(d, "censored"), l, u)
end
function Distributions.censored(
        d::AbstractComposedDistribution, l::Real, u::Real
    )
    return censored(_scalar_marginal(d, "censored"), l, u)
end
function Distributions.censored(
        d::AbstractComposedDistribution, ::Nothing, u::Real
    )
    return censored(_scalar_marginal(d, "censored"), nothing, u)
end
function Distributions.censored(
        d::AbstractComposedDistribution, l::Real, ::Nothing
    )
    return censored(_scalar_marginal(d, "censored"), l, nothing)
end
function Distributions.censored(
        d::AbstractComposedDistribution, ::Nothing, ::Nothing
    )
    return censored(_scalar_marginal(d, "censored"), nothing, nothing)
end
function Distributions.censored(
        d::AbstractComposedDistribution;
        lower::Union{Real, Nothing} = nothing,
        upper::Union{Real, Nothing} = nothing
    )
    return censored(d, lower, upper)
end
