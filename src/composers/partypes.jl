# The number type that the parameters of a tree carry, for `safe_partype`.
#
# Its default reads the fields of a law it has no method for, and the laws in
# them in turn. Julia does not infer that for laws as deep as these, so each
# that holds others has a method.

_joined_partype(laws::Tuple) = promote_type(Float64, map(safe_partype, laws)...)
EpiAwareADTools.safe_partype(d::AbstractComposedDistribution) =
    _joined_partype(node_children(d))
EpiAwareADTools.safe_partype(d::Resolve) =
    _joined_partype((d.delays..., d.branch_probs...))
EpiAwareADTools.safe_partype(d::Union{_HazardCauseDelay, _OneOfTime}) =
    safe_partype(d.node)
EpiAwareADTools.safe_partype(d::_DefectiveTime) = safe_partype(d.law)
EpiAwareADTools.safe_partype(d::_OutcomeTime) =
    _joined_partype((d.law, d.mass))
EpiAwareADTools.safe_partype(d::_OutcomeLaw) = _joined_partype((d.dist, d.p))
EpiAwareADTools.safe_partype(d::_Mixed) =
    _joined_partype((d.parts..., d.shares...))
