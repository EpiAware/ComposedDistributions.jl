# `T` without `Missing`. Read from the signature because a call of
# `nonmissingtype` can make Mooncake build a rule that stops Julia, with no
# error to catch, as it did for a vector with a missing value.
_present_type(::Type{Missing}) = Union{}
_present_type(::Type{Union{Missing, T}}) where {T} = T
_present_type(::Type{T}) where {T} = T

# The type of a record's log-likelihood, shared by the one_of nodes, the named
# outputs and `branching`: the promoted number type of every parameter the law
# holds (an AD number when it is being differentiated). The rows of a record
# can be known only at run time, so the score is accumulated in this type to
# keep its type known.
Base.@assume_effects :foldable function _score_type(::Type{B}) where {B}
    R = _promoted_real(B, 0)
    return R === Union{} ? Float64 : float(promote_type(R, Float64))
end

Base.@assume_effects :foldable function _promoted_real(
        T::Type, depth::Int
    )
    T = _present_type(T)
    T <: Real && return T
    depth > 16 && return Union{}
    T <: AbstractArray && return _promoted_real(eltype(T), depth + 1)
    isconcretetype(T) || return Union{}
    R = Union{}
    for F in fieldtypes(T)
        S = _promoted_real(F, depth + 1)
        R = S === Union{} ? R : R === Union{} ? S : promote_type(R, S)
    end
    return R
end
