# Calls that choose how to work from the values of the parameters: where the
# panels of an integral end, how far a search goes, which tail is taken.
#
# A compiled ReverseDiff tape keeps the choices made when it was recorded, and a
# replay far from there is wrong with no error. The ReverseDiff extension
# therefore records each of these calls as one instruction, which runs again,
# with its derivative, on every replay. Elsewhere they are plain calls.

# `f(d, args...)`, for a number.
function _chosen_again(f::F, d, args::Vararg{Any, N}) where {F, N}
    T = _score_type(Tuple{typeof(d), map(typeof, args)...})
    return _chosen_again_as(T, f, d, args...)
end
_chosen_again_as(::Type, f::F, d, args::Vararg{Any, N}) where {F, N} =
    f(d, args...)

# `f(d)`, for a tuple of `N` numbers.
_chosen_again_tuple(f::F, d, n::Val) where {F} =
    _chosen_again_tuple_as(_score_type(typeof(d)), f, d, n)
_chosen_again_tuple_as(::Type, f::F, d, ::Val) where {F} = f(d)

# `f(d, names, record)`, for a number. A time in the record can be fitted too.
function _chosen_again_on(f::F, d, names, record::NamedTuple) where {F}
    T = _score_type(Tuple{typeof(d), typeof(record)})
    return _chosen_again_on_as(T, f, d, names, record)
end
_chosen_again_on_as(::Type, f::F, d, names, record) where {F} =
    f(d, names, record)
