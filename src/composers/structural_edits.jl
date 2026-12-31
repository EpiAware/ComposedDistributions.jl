# --- path-walk core ---------------------------------------------------------

@doc raw"""
    _edit_at(node, path, op)

The path-walk core shared by [`update`](@ref), [`prune`](@ref) and
[`splice`](@ref): walks `path` from `node`, applying `op(target)` at the
addressed node and rebuilding the spine on the way back up. `path` is a tuple
of edge names, in the same forms [`event`](@ref) accepts. An empty path
applies `op` to `node` itself; otherwise `_edit_step` dispatches on the
composer type to find the named child, recurse, and rebuild with the edited
child swapped in.
"""
function _edit_at(node, path::Tuple, op)
    isempty(path) && return op(node)
    return _edit_step(node, path, op)
end

function _edit_step(d::Union{Sequential, Parallel}, path::Tuple, op)
    names = component_names(d)
    idx = _child_index(names, first(path), nameof(typeof(d)))
    parts = ntuple(length(names)) do i
        i == idx ? _edit_at(d.components[i], Base.tail(path), op) :
            d.components[i]
    end
    return node_rebuild(d, parts)
end

function _edit_step(c::Resolve, path::Tuple, op)
    names = component_names(c)
    idx = _child_index(names, first(path), :Resolve)
    delays = ntuple(length(names)) do i
        i == idx ? _edit_at(c.delays[i], Base.tail(path), op) : c.delays[i]
    end
    return node_rebuild(c, delays)
end

function _edit_step(c::Compete, path::Tuple, op)
    names = component_names(c)
    idx = _child_index(names, first(path), :Compete)
    delays = ntuple(length(names)) do i
        i == idx ? _edit_at(c.delays[i], Base.tail(path), op) : c.delays[i]
    end
    return Compete(names, delays)
end

function _edit_step(d::Choose, path::Tuple, op)
    names = component_names(d)
    idx = _child_index(names, first(path), :Choose)
    alts = ntuple(length(names)) do i
        i == idx ? _edit_at(d.alternatives[i], Base.tail(path), op) :
            d.alternatives[i]
    end
    return node_rebuild(d, alts)
end

# A leaf has no children: a non-empty path into it is an error.
function _edit_step(leaf, path::Tuple, op)
    throw(
        ArgumentError(
            "edit path runs past a leaf at $(repr(first(path))); " *
                "$(nameof(typeof(leaf))) has no named children"
        )
    )
end

# Index of `name` in a node's name tuple, erroring clearly when absent.
function _child_index(names::Tuple, name::Symbol, what)
    idx = findfirst(==(name), names)
    idx === nothing && throw(
        ArgumentError(
            "edit($what, ...): no child named $(repr(name)); " *
                "have $(collect(names))"
        )
    )
    return idx
end

# Normalise an edit-verb address to a name-path tuple, accepting the same forms
# as the read-side [`event`](@ref): a bare `Symbol` (a one-step path), a dotted
# `Symbol` (`:a.b`, split via `_split_edge` into `(:a, :b)`), or a tuple of edge
# names. So `event(d, addr)` reads and `update(d, addr => x)` writes the same
# address.
_as_path(p::Symbol) = _split_edge(p)
_as_path(p::Tuple) = p

# --- update: replace a node (structural edit) -------------------------------
#
# `update` is the single verb for both kinds of shape-preserving edit: a value
# update keyed by a nested NamedTuple (the `update(d, ::NamedTuple)` method in
# `introspection.jl`) and node replacement keyed by `path => new_node` pairs
# (here). The two methods dispatch on the second argument at the public
# boundary, so the type-stable scoring path (the NamedTuple worker `_update`) is
# untouched by the structural-edit path.

# Node-replacement form of `update`; documented on the umbrella docstring
# `@doc` on `function update end` in `introspection.jl` (see
# `update(d, path => new_node, ...)` there) so the bare `[`update`](@ref)`
# used throughout the docs resolves to one binding rather than being split
# across per-method docstrings.
function update(
        d::Union{Sequential, Parallel, Resolve, Choose},
        edits::Pair...
    )
    out = d
    for (path, new_node) in edits
        out = _edit_at(out, _as_path(path), _ -> _as_leaf(new_node))
    end
    return out
end

# --- prune: drop a Resolve arm / Choose alternative / step ----------------

@doc """

Drop a branch from a composed distribution (a topology edit).

`prune(d, path)` removes the node addressed by `path` from its parent, changing
the tree shape. A [`Resolve`](@ref) arm is removed and the remaining shares
are renormalised to sum to one, and a `Dirichlet` prior on them
keeps the weights that are left; a [`Choose`](@ref) alternative (and its rule) or
a [`Sequential`](@ref)/[`Parallel`](@ref) step is removed. The parent must keep
at least the minimum number of children (two for `Resolve`/`Choose`, one for
`Sequential`/`Parallel`). The result is a valid composed distribution that
scores and `rand`s. `path` accepts the same forms as [`event`](@ref): varargs
`Symbol`s, a dotted `Symbol`, or a tuple of edge names.

`prune` and [`splice`](@ref) are the two topology edits (they change the tree
shape); [`update`](@ref) keeps the same shape and replaces contents.

# Arguments
- `d`: the composed distribution to edit.
- `path`: the branch to drop, as varargs `Symbol`s, a dotted `Symbol`, or a
  tuple of edge names.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event, prune

node = resolve(
    :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5),
    :transfer => Gamma(1.0, 1.0);
    share = (death = 0.3, disch = 0.5, transfer = 0.2)
)
tree = compose((resolution = node, onset = Gamma(1.0, 1.0)))
tree2 = prune(tree, :resolution, :transfer)
event_names(event(tree2, :resolution))

# output

(:origin, :death, :disch)
```

# See also
- [`splice`](@ref): insert a before/after step at a node (the other topology edit)
- [`update`](@ref): replace a node or its values (keeps the shape)
"""
function prune(d::Union{Sequential, Parallel, Resolve, Choose}, path::Symbol)
    # A single `Symbol` goes through `_as_path` (so a dotted `:a.b` splits); two
    # or more `Symbol`s are the literal varargs path.
    return _prune_path(d, _as_path(path))
end

function prune(
        d::Union{Sequential, Parallel, Resolve, Choose},
        name1::Symbol, name2::Symbol, rest::Symbol...
    )
    return _prune_path(d, (name1, name2, rest...))
end

function prune(d::Union{Sequential, Parallel, Resolve, Choose}, path::Tuple)
    return _prune_path(d, _as_path(path))
end

function _prune_path(d, p::Tuple)
    isempty(p) && throw(ArgumentError("prune needs a non-empty path"))
    parent_path = p[1:(end - 1)]
    name = p[end]
    return _edit_at(d, parent_path, parent -> _drop_child(parent, name))
end

# Remove the child `name` from a composer, rebuilding the node without it.
function _drop_child(d::Union{Sequential, Parallel}, name::Symbol)
    names = component_names(d)
    idx = _child_index(names, name, nameof(typeof(d)))
    length(names) >= 2 || throw(
        ArgumentError(
            "prune: $(nameof(typeof(d))) needs at least one remaining child"
        )
    )
    keep = filter(!=(idx), 1:length(names))
    parts = Tuple(d.components[i] for i in keep)
    kept_names = Tuple(names[i] for i in keep)
    return _rebuild_named(d, parts, kept_names)
end

function _drop_child(c::Resolve, name::Symbol)
    names = component_names(c)
    idx = _child_index(names, name, :Resolve)
    length(names) >= 3 || throw(
        ArgumentError(
            "prune: Resolve needs at least two remaining outcomes"
        )
    )
    keep = filter(!=(idx), 1:length(names))
    kept_probs = Tuple(c.share[i] for i in keep)
    total = sum(kept_probs)
    total > 0 || throw(
        ArgumentError(
            "prune: remaining Resolve shares sum to zero"
        )
    )
    probs = map(p -> p / total, kept_probs)
    return Resolve(
        Tuple(names[i] for i in keep),
        Tuple(c.delays[i] for i in keep), probs,
        _keep_prior(c.share_prior, keep)
    )
end

# The prior of the outcomes that are kept, given that none of the others
# happens: a `Dirichlet` with the weights that are left.
_keep_prior(prior::Nothing, keep) = prior
_keep_prior(prior::DefaultPrior, keep) =
    DefaultPrior(_keep_prior(prior.law, keep))
_keep_prior(prior::Distributions.Dirichlet, keep) =
    Distributions.Dirichlet(prior.alpha[keep])
function _keep_prior(prior, keep)
    throw(
        ArgumentError(
            "prune: the shares of this Resolve have a " *
                "$(nameof(typeof(prior))) prior, which cannot be cut down to " *
                "the outcomes left; build the smaller node with its own prior"
        )
    )
end

function _drop_child(d::Choose, name::Symbol)
    names = component_names(d)
    idx = _child_index(names, name, :Choose)
    length(names) >= 3 || throw(
        ArgumentError(
            "prune: Choose needs at least two remaining alternatives"
        )
    )
    d.rules !== nothing && idx == length(names) && throw(
        ArgumentError(
            "prune: $(repr(name)) is what this Choose falls back to when no " *
                "rule picks another alternative, so it cannot be dropped"
        )
    )
    keep = filter(!=(idx), 1:length(names))
    rules = d.rules === nothing ? nothing : Tuple(d.rules[i] for i in keep)
    return Choose(
        Tuple(names[i] for i in keep),
        Tuple(d.alternatives[i] for i in keep), d.selector, rules
    )
end

function _drop_child(leaf, name::Symbol)
    throw(
        ArgumentError(
            "prune: $(nameof(typeof(leaf))) has no child to drop"
        )
    )
end

# `node_rebuild` taking explicit names (a dropped child changes the name set).
function _rebuild_named(::Sequential, parts::Tuple, names::Tuple)
    return Sequential(parts, names)
end
function _rebuild_named(::Parallel, parts::Tuple, names::Tuple)
    return Parallel(parts, names)
end

# --- splice: insert a before/after step at a node ---------------------------

@doc """

Splice before/after steps around a node in a composed distribution (a topology
edit).

`splice(d, path; before, after)` replaces the node at `path` with a
[`Sequential`](@ref) chain of `before`, the original node, then `after` (any of
which may be omitted). This inserts a change-point step around the addressed
node without rebuilding the rest of the tree, e.g. an extra delay before a
branch or a follow-up step after it, changing the tree shape. The result is a
valid composed distribution that scores and `rand`s. `path` accepts the same
forms as [`event`](@ref): varargs `Symbol`s, a dotted `Symbol`, or a tuple of
edge names.

`splice` and [`prune`](@ref) are the two topology edits (they change the tree
shape); [`update`](@ref) keeps the same shape and replaces contents.

# Arguments
- `d`: the composed distribution to edit.
- `path`: the node to wrap, as varargs `Symbol`s, a dotted `Symbol`, or a tuple
  of edge names.

# Keyword Arguments
- `before`: a `name => dist` step inserted before the node (default: none).
- `after`: a `name => dist` step inserted after the node (default: none).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event, splice

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tree2 = splice(tree, :admit_death; after = :death_report => Gamma(1.0, 2.0))
event_names(event(tree2, :admit_death))

# output

(:admit, :death, :report)
```

# See also
- [`prune`](@ref): drop a branch (the other topology edit)
- [`update`](@ref): replace a node or its values (keeps the shape)
"""
function splice(
        d::Union{Sequential, Parallel, Resolve, Choose},
        path::Symbol; before = nothing, after = nothing
    )
    return _splice_path(d, _as_path(path); before, after)
end

function splice(
        d::Union{Sequential, Parallel, Resolve, Choose},
        name1::Symbol, name2::Symbol, rest::Symbol...;
        before = nothing, after = nothing
    )
    return _splice_path(d, (name1, name2, rest...); before, after)
end

function splice(
        d::Union{Sequential, Parallel, Resolve, Choose},
        path::Tuple; before = nothing, after = nothing
    )
    return _splice_path(d, _as_path(path); before, after)
end

function _splice_path(d, p::Tuple; before, after)
    isempty(p) && throw(ArgumentError("splice needs a non-empty path"))
    name = p[end]
    (before === nothing && after === nothing) && throw(
        ArgumentError(
            "splice needs a `before` and/or `after` step"
        )
    )
    return _edit_at(d, p, node -> _spliced(node, name, before, after))
end

# Build the spliced Sequential around `node`, naming the original step `name`.
function _spliced(node, name::Symbol, before, after)
    pre = before === nothing ? () : (before,)
    post = after === nothing ? () : (after,)
    steps = (pre..., name => node, post...)
    dists = map(s -> s.second, steps)
    names = map(s -> s.first, steps)
    return Sequential(dists, names)
end
