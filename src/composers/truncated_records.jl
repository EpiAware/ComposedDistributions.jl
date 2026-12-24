# Truncation: a record set holding only the cases whose selection event `on`
# had happened by each record's `obs_time` (or, with `obs_window = δ`, happened
# in `[obs_time - δ, obs_time]`). Each record's likelihood is divided by the
# probability of that selection, given the record's own origin.
#
# The selection probability is the same anchored likelihood as a record's: a
# record whose origin is the real one, whose selection event is the window
# ending at `obs_time`, and whose other events are unseen.

@doc raw"""
A composed tree whose records are truncated on one event.

Built by `truncated(tree; on = event)`. Scoring a record divides the tree's
record likelihood by the probability that event `on` had happened by the
record's `obs_time`, given the record's origin, so a data set holding only
cases whose `on` event was seen by the cut-off is scored without bias. With
the reserved field `obs_window = δ`, the selection is instead that `on`
happened in `[obs_time - δ, obs_time]`. Every record needs an `obs_time`.

See also: [`reserved_record_fields`](@ref)
"""
struct TruncatedTree{on, T}
    tree::T
end

# Aggressive constant propagation keeps a literal `on` in the type.
Base.@constprop :aggressive function _truncated_tree(d, on::Symbol)
    on in event_names(d) || throw(
        ArgumentError(
            "truncated(tree; on = $(repr(on))): $(repr(on)) is not an " *
                "event of this tree; its events are " *
                "$(collect(event_names(d)))"
        )
    )
    on === first(event_names(d)) && throw(
        ArgumentError(
            "truncated(tree; on = $(repr(on))): the origin cannot be the " *
                "selection event"
        )
    )
    return TruncatedTree{on, typeof(d)}(d)
end

event_names(t::TruncatedTree) = event_names(t.tree)

function Base.show(io::IO, t::TruncatedTree{on}) where {on}
    print(io, "TruncatedTree(on = ", repr(on), ", ")
    show(io, t.tree)
    print(io, ")")
    return nothing
end

function logpdf(t::TruncatedTree{on}, row::NamedTuple) where {on}
    Tables.istable(row) && return _sum_rows(t, row)
    haskey(row, :count) && return _counted_logpdf(t, row)
    _has_open_field(typeof(row)) && return _settled_logpdf(t, row)
    D = _follow_up(row)
    D === nothing && _throw_truncation_needs_obs_time(on)
    E = Val(_flat_event_names(t.tree))
    return _record_loglik(t.tree, E, row) -
        _selection_logprob(t.tree, E, Val(on), row)
end
function logpdf(t::TruncatedTree, rows::AbstractVector{<:NamedTuple})
    return _sum_records(t, rows)
end

@noinline function _throw_truncation_needs_obs_time(on)
    throw(
        ArgumentError(
            "a record scored under truncated(tree; on = $(repr(on))) " *
                "needs an obs_time: the selection is that $(repr(on)) " *
                "happened by then"
        )
    )
end

# The tree's own record log-likelihood, by event time.
function _record_loglik(d::Sequential, E::Val, row::NamedTuple)
    return _sequential_record_logpdf(d, E, Val(_value_names(d)), row)
end
function _record_loglik(d::Parallel, E::Val, row::NamedTuple)
    return _parallel_record_logpdf(d, E, Val(_value_names(d)), row)
end
function _record_loglik(d::AbstractOneOf, E::Val, row::NamedTuple)
    return _one_of_event_logpdf(d, row)
end

# The log-probability of the selection: event `on` in `[lo, D]`, from the
# record's origin, where `lo` is `D - obs_window`, or the origin's start.
_selection_logprob(d, E::Val, on::Val, row::NamedTuple) =
    _chosen_again_on(_selected_logprob, d, (E, on), row)
function _selected_logprob(
        d, ::Tuple{Val{E}, Val{on}}, row::NamedTuple
    ) where {E, on}
    D = _follow_up(row)
    record_obs = _event_observations(Val(E), row)::Tuple
    origin = first(record_obs)
    origin isa _Unseen && _throw_truncation_needs_origin(on)
    _observation_of(Val(E), Val(on), record_obs) isa _Unseen &&
        _throw_unselected_record(on)
    lo = _selection_lower(row, origin, D)
    selected = _Window(lo, _until(D, d))
    obs = _selection_observations(Val(E), Val(on), origin, selected)
    return _loglik_of_observations(d, obs)
end

# The record's observation of event `on`.
@generated function _observation_of(
        ::Val{E}, ::Val{on}, obs::Tuple
    ) where {E, on}
    return :(obs[$(findfirst(==(on), E))])
end

@noinline function _throw_unselected_record(on)
    throw(
        ArgumentError(
            "a record scored under truncated(tree; on = $(repr(on))) must " *
                "have observed $(repr(on)): only records whose $(repr(on)) " *
                "was seen are selected"
        )
    )
end

@noinline function _throw_truncation_needs_origin(on)
    throw(
        ArgumentError(
            "a record scored under truncated(tree; on = $(repr(on))) " *
                "needs its origin observed, exactly or by a window"
        )
    )
end

function _selection_lower(row::NamedTuple{K}, origin, D::Real) where {K}
    :obs_window in K || return _start(origin)
    δ = row.obs_window
    δ === missing && return _start(origin)
    δ > 0 || throw(
        ArgumentError("the record's obs_window must be positive; got $δ")
    )
    return max(D - _as_time(δ), _start(origin))
end

# The synthetic observations of the selection: the record's origin, the
# selection window on event `on`, every other event unseen.
@generated function _selection_observations(
        ::Val{E}, ::Val{on}, origin, window
    ) where {E, on}
    exprs = map(enumerate(E)) do (i, e)
        i == 1 && return :origin
        e === on && return :window
        return :(_Unseen())
    end
    return :(($(exprs...),))
end

# A tree's log-likelihood of given observations (no follow-up time).
function _loglik_of_observations(d::Sequential, obs::Tuple)
    return _chain_event_logpdf(d, d.components[end], obs, nothing)
end
function _loglik_of_observations(d::Parallel, obs::Tuple)
    return _parallel_loglik(d.components, obs, nothing)
end
function _loglik_of_observations(c::AbstractOneOf, obs::Tuple)
    return _one_of_tail_logpdf((), c, (first(obs),), Base.tail(obs), nothing)
end

# The selection is timed from the origin too, so it shifts with the record.
function since_first_event(tree::TruncatedTree, record::NamedTuple)
    return since_first_event(tree.tree, record)
end
