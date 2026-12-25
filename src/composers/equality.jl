# structural equality for the composers: two front-ends that build
# the same nested stack compare equal even if their node names differ. Names are
# metadata labelling the structure for `params`/`composed_to_table`/`show`, so
# the NamedTuple, table, and matrix `compose` forms stay structurally `==` while
# each carries its own names. `==`/`hash` therefore compare only `components`
# for `Sequential`/`Parallel` (ignoring the `names` field); use
# `component_names` to compare names explicitly. `Resolve` keeps its names in
# `==`/`hash`, as those names are intrinsic outcome identities, not relaxable
# structure metadata.

function Base.:(==)(a::Sequential, b::Sequential)
    return _same_law(a.components, b.components)
end
Base.:(==)(a::Parallel, b::Parallel) = _same_law(a.components, b.components)
function Base.:(==)(a::Resolve, b::Resolve)
    return component_names(a) == component_names(b) &&
        _same_law(a.delays, b.delays) &&
        a.branch_probs == b.branch_probs &&
        a.branch_prob_prior == b.branch_prob_prior
end
# A racing-hazard node has no branch probabilities (derived), so its identity is
# its names and racing delays. A mixture and a racing-hazard node are never
# equal.
function Base.:(==)(a::Compete, b::Compete)
    return component_names(a) == component_names(b) &&
        _same_law(a.delays, b.delays)
end
Base.:(==)(::Resolve, ::Compete) = false
Base.:(==)(::Compete, ::Resolve) = false
Base.:(==)(::NoEvent, ::NoEvent) = true
function Base.:(==)(a::Choose, b::Choose)
    return component_names(a) == component_names(b) &&
        _same_law(a.alternatives, b.alternatives) &&
        a.selector == b.selector && a.rules == b.rules
end

function Base.hash(d::Sequential, h::UInt)
    return _hash_law(d.components, hash(:Sequential, h))
end
Base.hash(d::Parallel, h::UInt) = _hash_law(d.components, hash(:Parallel, h))
function Base.hash(c::Resolve, h::UInt)
    return hash(
        c.branch_prob_prior,
        hash(
            c.branch_probs,
            _hash_law(c.delays, hash(component_names(c), hash(:Resolve, h)))
        )
    )
end
function Base.hash(c::Compete, h::UInt)
    return _hash_law(c.delays, hash(component_names(c), hash(:Compete, h)))
end
Base.hash(::NoEvent, h::UInt) = hash(:NoEvent, h)
function Base.hash(d::Choose, h::UInt)
    return hash(
        d.rules, hash(
            d.selector,
            _hash_law(
                d.alternatives, hash(component_names(d), hash(:Choose, h))
            )
        )
    )
end

# Whether two children are the same law. A truncated leaf also stores the mass
# between its bounds, which can differ in its last digit between two ways of
# building it, so it is compared by the law it truncates and its bounds, however
# deep in a leaf's wrappers it sits.
_same_law(a, b) = a == b
function _same_law(a::Tuple, b::Tuple)
    return length(a) == length(b) && all(map(_same_law, a, b))
end
function _same_law(a::Truncated, b::Truncated)
    return _same_law(a.untruncated, b.untruncated) && a.lower == b.lower &&
        a.upper == b.upper
end
function _same_law(a::D, b::D) where {D <: Distribution}
    return a == b || _holds_truncated(D) && all(1:nfields(a)) do i
        _same_law(getfield(a, i), getfield(b, i))
    end
end

_hash_law(x, h::UInt) = hash(x, h)
_hash_law(xs::Tuple, h::UInt) = foldr(_hash_law, xs; init = h)
function _hash_law(d::Truncated, h::UInt)
    bounds = hash((d.lower, d.upper), hash(:Truncated, h))
    return _hash_law(d.untruncated, bounds)
end
function _hash_law(d::D, h::UInt) where {D <: Distribution}
    _holds_truncated(D) || return hash(d, h)
    return _hash_law(ntuple(i -> getfield(d, i), nfields(d)), hash(D, h))
end

# Whether a leaf's wrappers hold a truncated law.
_holds_truncated(::Type) = false
_holds_truncated(::Type{<:Truncated}) = true
_holds_truncated(D::Type{<:Distribution}) = any(_holds_truncated, fieldtypes(D))
