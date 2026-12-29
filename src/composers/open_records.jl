# What a record that is still open says about the outcome to come.

const _HasRecords = Union{Sequential, Parallel, AbstractOneOf}

@doc """

The chance of each outcome for a person whose record is still open.

`record` is one that `logpdf(tree, record)` takes, with an `obs_time`: what is
`missing` in it had not happened by then.
The result has the names of the outcomes of the [`resolve`](@ref) or
[`compete`](@ref) node in `tree`.
The longer a person has waited, the less likely the quicker outcomes are.

- An outcome that was seen has chance one, and so has a chain that was entered.
- With no `obs_time` the wait is not known, and the chances are those of the
  node.
- The chances add up to one, or to less when it may be that no cause of a race
  ever happens.

A vector or a table of records gives a vector with the chances for each, and a
record's `count` changes nothing.

# Arguments
- `tree`: a tree with one `resolve` or `compete` node.
- `record`: a record of one person, or a vector or table of them.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ward = resolve(
    :death => Gamma(2.0, 2.0), :discharge => Gamma(2.0, 5.0);
    share = (; death = 0.2)
)
patient = (origin = 0.0, death = missing, discharge = missing, obs_time = 10.0)
map(p -> round(p; digits = 3), probs(ward, patient))

# output

(death = 0.024, discharge = 0.976)
```

# See also
- `logpdf`: the score of the same record.
- [`outcome_time`](@ref): the time to an outcome, for those it happens to.
"""
function probs(tree::_HasRecords, record::NamedTuple)
    Tables.istable(record) &&
        return probs(tree, Tables.namedtupleiterator(record))
    path = _only_split(tree)
    return _open_probs(tree, _child_at(tree, path), path, record)
end
probs(tree::_HasRecords, records) =
    [probs(tree, record) for record in records]

function _open_probs(tree, node, path, given)
    names, record = component_names(node), _without_count(given)
    events = _split_events(node)
    seen = _seen_outcome(node, events, path, record)
    seen === nothing ||
        return NamedTuple{names}(ntuple(k -> Float64(k == seen), length(names)))
    shares = values(probs(node))
    get(record, :obs_time, missing) === missing &&
        return NamedTuple{names}(shares)
    # With one outcome in place of the node, its chance is that share of those
    # for whom it would have shown nothing more by now.
    log_all = logpdf(tree, record)
    open = _without_events(record, events, path)
    chances = ntuple(length(names)) do k
        alone = _with_split(tree, path, _outcome_alone(node, k))
        shares[k] * exp(logpdf(alone, open) - log_all)
    end
    return NamedTuple{names}(chances)
end

# The path to the one node of a tree that has outcomes.
function _only_split(tree)
    paths = _split_paths(tree, ())
    length(paths) == 1 && return only(paths)
    throw(
        ArgumentError(
            "the chances of outcomes are for a tree with one `resolve` or " *
                "`compete` node, and this has $(length(paths))"
        )
    )
end
_split_paths(d, path) = ()
_split_paths(::AbstractOneOf, path) = (path,)
_split_paths(d::Union{Sequential, Parallel}, path) = _join_tuples(
    map(
        (c, name) -> _split_paths(c, (path..., name)), d.components,
        component_names(d)
    )...
)
_join_tuples() = ()
_join_tuples(first, rest...) = (first..., _join_tuples(rest...)...)
_child_at(tree, path) = isempty(path) ? tree : event(tree, path...)

# The names of the events of a node with outcomes, without its origin.
_split_events(node) = Base.tail(_flat_event_names(node))

# The outcome that was seen, by number, or `nothing`.
function _seen_outcome(node, events, path, record)
    _check_outcomes(node)
    slot = isempty(path) ? nothing :
        get(record, _join_value_path(path), nothing)
    given = slot isa NamedTuple ? slot : record
    was_seen(e) = any(
        k -> get(given, k, missing) !== missing,
        (e, Symbol(e, :_lower), Symbol(e, :_upper))
    )
    return findfirst(
        block -> any(i -> was_seen(events[i]), block),
        _outcome_blocks(typeof(node))
    )
end

# Outcome `k` as the only thing that can happen, up to its first event.
function _outcome_alone(node, k)
    steps = _first_steps(node)
    _is_no_event(steps.delays[k]) && return Dirac(Inf)
    steps isa Compete && return outcome_time(steps, component_names(node)[k])
    return steps.delays[k]
end
_with_split(tree, path, law) = isempty(path) ? sequential(:outcome => law) :
    _edit_at(tree, path, _ -> law)

# The record with one event, not seen, in place of those of the outcomes.
function _without_events(record, events, path)
    fields = _flat_fields(events)
    kept = NamedTuple{filter(!in(fields), keys(record))}(record)
    name = isempty(path) ? :outcome : last(path)
    slot = isempty(path) ? name : _join_value_path(path)
    haskey(record, slot) && return merge(kept, NamedTuple{(slot,)}((missing,)))
    return merge(kept, NamedTuple{(_event_after(name),)}((missing,)))
end
_flat_fields(events) = _join_tuples(
    map(e -> (e, Symbol(e, :_lower), Symbol(e, :_upper)), events)...
)
