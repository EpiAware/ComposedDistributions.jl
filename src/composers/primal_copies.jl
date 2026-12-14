# AD-stripped copies of composed nodes and leaf wrappers.
#
# Quadrature elsewhere (ConvolvedDistributions' window bounds, which
# CensoredDistributions' primary censoring uses) evaluates on a copy with
# AD-stripped parameters through `EpiAwareADTools.primal_distribution`. Its
# generic method rebuilds from `params`, which a composed node and a leaf
# wrapper do not round-trip through, so each gets a method here that rebuilds
# its children (or inner law) from their own primal copies.

function EpiAwareADTools.primal_distribution(d::AbstractComposedDistribution)
    return node_rebuild(
        d, map(EpiAwareADTools.primal_distribution, node_children(d))
    )
end

# A `Resolve`'s branch probabilities are parameters of the node itself.
function EpiAwareADTools.primal_distribution(c::Resolve)
    return Resolve(
        component_names(c), map(EpiAwareADTools.primal_distribution, c.delays),
        map(primal, c.branch_probs), c.branch_prob_prior
    )
end

EpiAwareADTools.primal_distribution(d::NoEvent) = d

function EpiAwareADTools.primal_distribution(d::Uncertain)
    return Uncertain(EpiAwareADTools.primal_distribution(d.template), d.specs)
end

function EpiAwareADTools.primal_distribution(d::Varying)
    return Varying(
        d.f, d.covariate, EpiAwareADTools.primal_distribution(d.reference)
    )
end

# The observed-time laws a whole-tree censoring lowers to carry their tree or
# law, so their primal copies are rebuilt around its primal copy.
function EpiAwareADTools.primal_distribution(d::_OneOfTime)
    return _OneOfTime(EpiAwareADTools.primal_distribution(d.node))
end
function EpiAwareADTools.primal_distribution(d::_DefectiveTime)
    return _DefectiveTime(EpiAwareADTools.primal_distribution(d.law))
end
