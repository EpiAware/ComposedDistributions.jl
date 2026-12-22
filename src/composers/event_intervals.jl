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

function elapsed_between(tree::_Tree, to::Symbol)
    return elapsed_between(tree, first(event_names(tree)), to)
end

function elapsed_between(tree::_Tree, from::Symbol, to::Symbol)
    has_uncertain(tree) && throw(
        ArgumentError(
            "cannot read the time between events of a tree with uncertain " *
                "leaves; set the parameters with `update(tree, params)` first"
        )
    )
    before, after = _event_path(tree, from), _event_path(tree, to)
    shared = 0
    for (x, y) in zip(before, after)
        x === y || break
        shared += 1
    end
    before, after = before[(shared + 1):end], after[(shared + 1):end]
    isempty(after) && throw(
        ArgumentError(
            "elapsed_between: `from` ($(repr(from))) must come before `to` " *
                "($(repr(to))), or be on another branch; the events in order " *
                "are $(collect(event_names(tree)))"
        )
    )
    isempty(before) && return _path_total(after)
    return difference(_path_total(after), _path_total(before))
end

function elapsed_between(d, ::Symbol, ::Symbol...)
    throw(
        ArgumentError(
            "elapsed_between needs a `sequential` or `parallel` tree with " *
                "named events; got a $(nameof(typeof(d)))"
        )
    )
end

function _path_total(path)
    leaves = map(last, path)
    return length(leaves) == 1 ? only(leaves) : convolved(Tuple(leaves))
end

# The delays from the first event to `name`, each paired with its position in
# the tree so that two equal delays stay distinct.
function _event_path(tree, name::Symbol)
    enames = event_names(tree)
    i = findfirst(==(name), enames)
    i === nothing && throw(
        ArgumentError(
            "elapsed_between: $(repr(name)) is not an event of this tree; " *
                "the events in order are $(collect(enames))"
        )
    )
    paths = Any[Pair{Int, Any}[]]
    _walk_paths!(paths, tree, only(paths))
    paths[i] === nothing && throw(
        ArgumentError(
            "elapsed_between: $(repr(name)) is an outcome of a branching " *
                "node, or follows one, so its time has no single law; use " *
                "`outcome_time` for the time of an outcome"
        )
    )
    return paths[i]
end

# Add the path of each event of `d`, in the order of `event_names`, and return
# the path a following step continues from. A path is `nothing` once it passes
# a branching node.
function _walk_paths!(paths, d::Sequential, path)
    for c in d.components
        path = _walk_paths!(paths, c, path)
    end
    return path
end
function _walk_paths!(paths, d::Parallel, path)
    foreach(c -> _walk_paths!(paths, c, path), d.components)
    return path
end
function _walk_paths!(paths, d::Union{AbstractOneOf, Choose}, path)
    names = Symbol[]
    _walk_edge!(names, :outcome, typeof(d), :origin, Ref(0))
    append!(paths, map(_ -> nothing, names))
    return nothing
end
function _walk_paths!(paths, leaf, path)
    here = path === nothing ? nothing : [path; (length(paths) => leaf)]
    push!(paths, here)
    return here
end
