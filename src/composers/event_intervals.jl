# The law of the time between two named events of a tree.

@doc """

Distribution of the time between two named events of a tree.

`elapsed_between(tree, from, to)` returns the law of the time from event `from`
to event `to` as a univariate distribution.
`elapsed_between(tree, to)` measures from the tree's first event.

When `from` comes before `to` on one path, the time is the sum of the delays
between them.
When they are on different branches of a [`Parallel`](@ref), it is the
difference of the two totals from the last event the branches share, and it can
be negative.
Delays before that shared event cancel, so they are left out.

It throws an `ArgumentError` when `to` is not after `from`, when either event is
an outcome of a branching node or follows one, and when the tree has
[`uncertain`](@ref) leaves, whose parameters should be set with [`update`](@ref)
first.

# Arguments
- `tree`: a [`Sequential`](@ref) or [`Parallel`](@ref) tree.
- `from`: the name of the event to measure from.
- `to`: the name of the event to measure to.

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:origin_onset => Gamma(2.0, 1.0),
    :onset_admit => LogNormal(0.5, 0.4),
    :admit_exit => Gamma(1.5, 1.0))

# Between two named events: the single intervening step.
law = elapsed_between(chain, :onset, :admit)
rand(law)

# Origin to a named intermediate event: the convolution of the prefix.
law0 = elapsed_between(chain, :admit)
mean(law0)

# output

3.7860384307500734
```

Between two branches: the time from report to death.

```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    onset_report = Gamma(2.0, 1.0),
    onset_death = Gamma(4.0, 2.0)))

mean(elapsed_between(tree, :report, :death))

# output

6.0
```

# See also
- `ConvolvedDistributions.convolved` and [`difference`](@ref): the sum and the
  difference this returns.
- [`event_names`](@ref): the event names of the tree.
"""
function elapsed_between end

const _Tree = Union{Sequential, Parallel}

Base.@constprop :aggressive function elapsed_between(tree::_Tree, to::Symbol)
    return elapsed_between(tree, first(event_names(tree)), to)
end

# Which delays to add is read from the type of the tree, so with literal event
# names the type of the result is known.
Base.@constprop :aggressive function elapsed_between(
        tree::_Tree, from::Symbol, to::Symbol
    )
    has_uncertain(tree) && throw(
        ArgumentError(
            "cannot read the time between events of a tree with uncertain " *
                "leaves; set the parameters with `update(tree, params)` first"
        )
    )
    has_varying(tree) && _unresolved_varying_error(tree, elapsed_between)
    before, after = _elapsed_paths(typeof(tree), from, to)
    before isa Tuple && after isa Tuple && !isempty(after) ||
        _throw_no_elapsed(tree, from, to)
    leaves = _tree_leaves(tree)
    total = _path_total(leaves, Val(after))
    isempty(before) && return total
    return difference(total, _path_total(leaves, Val(before)))
end

function elapsed_between(d, ::Symbol, ::Symbol...)
    throw(
        ArgumentError(
            "elapsed_between needs a `sequential` or `parallel` tree with " *
                "named events; got a $(nameof(typeof(d)))"
        )
    )
end

@noinline function _throw_no_elapsed(tree, from, to)
    enames = event_names(tree)
    for name in (from, to)
        path = _event_path(typeof(tree), name)
        path === missing && throw(
            ArgumentError(
                "elapsed_between: $(repr(name)) is not an event of this " *
                    "tree; the events in order are $(collect(enames))"
            )
        )
        path isa Tuple || throw(
            ArgumentError(
                "elapsed_between: $(repr(name)) is an outcome of a " *
                    "branching node, or follows one, so its time has no " *
                    "single law; use `outcome_time(tree, name)` for the time " *
                    "of an outcome"
            )
        )
    end
    throw(
        ArgumentError(
            "elapsed_between: `from` ($(repr(from))) must come before `to` " *
                "($(repr(to))), or be on another branch; the events in order " *
                "are $(collect(enames))"
        )
    )
end

function _path_total(leaves, ::Val{path}) where {path}
    length(path) == 1 && return leaves[only(path)]
    return convolved(map(i -> leaves[i], path))
end

# The delays of a tree in the order the walk below numbers them. A branching
# node takes one place.
_tree_leaves(d::_Tree) = _flat_tree_leaves(d.components...)
_tree_leaves(d) = (d,)
_flat_tree_leaves() = ()
function _flat_tree_leaves(c, rest...)
    return (_tree_leaves(c)..., _flat_tree_leaves(rest...)...)
end

# The numbers of the delays from the last event two events share to each.
Base.@assume_effects :foldable function _elapsed_paths(
        ::Type{T}, from::Symbol, to::Symbol
    ) where {T}
    before, after = _event_path(T, from), _event_path(T, to)
    before isa Tuple && after isa Tuple || return before, after
    shared = 0
    for (x, y) in zip(before, after)
        x === y || break
        shared += 1
    end
    return before[(shared + 1):end], after[(shared + 1):end]
end

# The numbers of the delays from the first event to `name`: `missing` when it is
# not an event, an `_OutcomePath` when it is of a branching node, as step `step`
# of the outcome numbered `outcome`, and `nothing` when it follows one.
struct _OutcomePath{N}
    steps::NTuple{N, Int}
    outcome::Int
    step::Int
end
Base.@assume_effects :foldable function _event_path(
        ::Type{T}, name::Symbol
    ) where {T}
    i = findfirst(==(name), _event_names_of(T))
    i === nothing && return missing
    paths = Any[()]
    _walk_paths!(paths, Ref(0), T, ())
    return paths[i]
end

# Add the path of each event below a node of type `T`, in the order of
# `event_names`, and return the path a following step continues from.
function _walk_paths!(paths, count, ::Type{T}, path) where {T <: Sequential}
    for C in _child_types(T)
        path = _walk_paths!(paths, count, C, path)
    end
    return path
end
function _walk_paths!(paths, count, ::Type{T}, path) where {T <: Parallel}
    foreach(C -> _walk_paths!(paths, count, C, path), _child_types(T))
    return path
end
function _walk_paths!(
        paths, count, ::Type{T}, path
    ) where {T <: Union{AbstractOneOf, Choose}}
    count[] += 1
    names = Symbol[]
    _walk_edge!(names, :outcome, T, :origin, Ref(0))
    reached = T <: Union{Resolve, Compete} && path !== nothing
    for event in eachindex(names)
        place = reached ? _outcome_step(T, event) : nothing
        push!(
            paths,
            place === nothing ? nothing :
                _OutcomePath((path..., count[]), place...)
        )
    end
    return nothing
end
# The outcome that a node's event numbered `event` is of, and its step in it.
function _outcome_step(::Type{T}, event) where {T <: AbstractOneOf}
    all(D -> _is_leaf_type(D) || D <: Sequential, _outcome_types(T)) ||
        return nothing
    for (k, block) in enumerate(_outcome_blocks(T))
        event in block && return k, event - first(block) + 1
    end
    return nothing
end
_is_leaf_type(D) = !(D <: AbstractComposedDistribution)
function _walk_paths!(paths, count, ::Type, path)
    count[] += 1
    here = path === nothing ? nothing : (path..., count[])
    push!(paths, here)
    return here
end
