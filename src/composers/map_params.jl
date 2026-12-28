# Each tree and leaf wrapper rebuilt around new parameters, for `map_params` of
# EpiAwareADTools. Its generic method rebuilds from `params`, which these do not
# round-trip through. `primal_distribution` follows from it, and so does the
# replay of a law inside a convolution on a ReverseDiff tape.

map_params(g::G, d::AbstractComposedDistribution) where {G} =
    node_rebuild(d, _map_each(g, node_children(d)))
_map_each(g::G, laws::Tuple) where {G} = map(d -> map_params(g, d), laws)

# A `Resolve`'s branch probabilities are parameters of the node itself.
function map_params(g::G, c::Resolve) where {G}
    return Resolve(
        component_names(c), _map_each(g, c.delays), map(g, c.branch_probs),
        c.branch_prob_prior
    )
end

function map_params(g::G, d::TruncatedTree{on}) where {G, on}
    tree = map_params(g, d.tree)
    return TruncatedTree{on, typeof(tree)}(tree)
end
map_params(::G, d::NoEvent) where {G} = d
map_params(g::G, d::Uncertain) where {G} =
    Uncertain(map_params(g, d.template), d.specs)
map_params(g::G, d::Varying) where {G} =
    Varying(d.f, d.covariate, map_params(g, d.reference))
map_params(g::G, d::Shared{tag}) where {G, tag} =
    Shared{tag}(map_params(g, d.dist))
map_params(g::G, d::FromEvent{name}) where {G, name} =
    FromEvent{name}(map_params(g, d.dist))

# The laws that a tree, or one outcome of it, is scored or censored as.
map_params(g::G, d::_HazardCauseDelay) where {G} =
    _HazardCauseDelay(map_params(g, d.node), d.cause)
map_params(g::G, d::_OutcomeLaw) where {G} =
    _OutcomeLaw(map_params(g, d.dist), g(d.p))
map_params(g::G, d::_OutcomeTime) where {G} =
    _outcome_time(map_params(g, d.node), d.cause)
map_params(g::G, d::_OneOfTime) where {G} = _OneOfTime(map_params(g, d.node))
map_params(g::G, d::_DefectiveTime) where {G} =
    _DefectiveTime(map_params(g, d.law))

# Their densities jump where those of the tree do.
density_breaks(d::_HazardCauseDelay) = density_breaks(d.node)
density_breaks(d::_OutcomeLaw) = density_breaks(d.dist)
density_breaks(d::_OutcomeTime) = density_breaks(d.node)
density_breaks(d::_OneOfTime) = density_breaks(d.node)
density_breaks(d::_DefectiveTime) = density_breaks(d.law)
