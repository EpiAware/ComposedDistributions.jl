# What the records of a group share, found once from the data when they are
# grouped, so that a score works each part out once.
#
# The mass of a step between two windows is a difference of the cdf of its time
# from a uniform start. Records known to the day have few such times between
# them, and so do their selections under truncation.

# The score `sum(counts .* log.(F(edges[upper]) - F(edges[lower])))`, for `F`
# the cdf of a step's time from a start uniform on a window of `width`. A
# selection has a negative count. The numbers are data, kept apart from the law.
struct _SharedWindows
    width::Float64
    edges::Vector{Float64}
    upper::Vector{Int}
    lower::Vector{Int}
    counts::Vector{Int}
end

_tree_of(tree) = tree
_tree_of(t::TruncatedTree) = t.tree

# The step of a tree that has only one, or `nothing`.
_only_step(tree) = nothing
_only_step(t::TruncatedTree) = _only_step(_tree_of(t))
function _only_step(d::Union{Sequential, Parallel})
    length(d.components) == 1 || return nothing
    step = d.components[1]
    alone = _is_leaf_step(step) && !(step isa FromEvent)
    alone && !_spreads_start(step) || return nothing
    return _has_density(step) ? step : nothing
end

# The windows that `rows` share, or `nothing` when they are not all one step
# between two windows with a start of the same width.
function _shared_windows(tree, rows, counts)
    _only_step(tree) === nothing && return nothing
    has_varying(_tree_of(tree)) && return nothing
    masses = Dict{NTuple{2, Float64}, Int}()
    widths = Set{Float64}()
    for (row, n) in zip(rows, counts)
        found = _step_windows(tree, row)
        found === nothing && return nothing
        for (sign, (start, stop)) in found
            push!(widths, start.hi - start.lo)
            ends = (stop.hi - start.lo, stop.lo - start.lo)
            all(isfinite, ends) || return nothing
            masses[ends] = get(masses, ends, 0) + sign * n
        end
    end
    length(widths) == 1 || return nothing
    filter!(!iszero ∘ last, masses)
    isempty(masses) && return nothing
    windows = sort!(collect(keys(masses)))
    edges = sort!(unique!(collect(Iterators.flatten(windows))))
    place = Dict(edge => i for (i, edge) in enumerate(edges))
    return _SharedWindows(
        only(widths), edges, [place[hi] for (hi, _) in windows],
        [place[lo] for (_, lo) in windows], [masses[w] for w in windows]
    )
end

# The two windows whose mass scores `row`, with a sign of `1`, and those of its
# selection, with `-1`; or `nothing` when it is scored in another way.
function _step_windows(tree::Union{Sequential, Parallel}, row)
    E = Val(_flat_event_names(tree))
    _is_event_record(E, Val(_value_names(tree)), typeof(row)) || return nothing
    seen = _event_observations(E, row)::Tuple
    seen isa NTuple{2, _Window{Float64}} || return nothing
    D = _follow_up(row)
    D isa Union{Nothing, Float64} || return nothing
    _check_follow_up(seen, D)
    return ((1, _close_windows(seen, D)),)
end
function _step_windows(t::TruncatedTree, row)
    record = _step_windows(t.tree, row)
    D = _follow_up(row)
    (record === nothing || D === nothing) && return nothing
    start, _ = last(only(record))
    selected = _Window(_selection_lower(row, start, D), D)
    return (record..., (-1, (start, selected)))
end

function _score_windows(step, width, edges, upper, lower, counts)
    F = cdf(convolved(Uniform(0.0, width), step), edges)
    total = _score_window(step, width, edges, F, upper[1], lower[1], counts[1])
    for k in 2:length(counts)
        total += _score_window(
            step, width, edges, F, upper[k], lower[k], counts[k]
        )
    end
    return total
end
# Not a closure, as Enzyme's forward mode refuses one that holds the edges,
# which are data, with a fitted step.
function _score_window(step, width, edges, F, upper, lower, n)
    mass = _window_difference(
        step, width, edges[upper], edges[lower], F[upper], F[lower]
    )
    return _n_times(n, _log_chance_of(mass))
end

# The selections of a truncated tree's records, which depend only on when the
# record starts and ends: a record for each distinct one, and how many have it.
_shared_selections(tree, rows, counts) = nothing
function _shared_selections(t::TruncatedTree, rows, counts)
    any(row -> _follow_up(row) === nothing, rows) && return nothing
    E = Val(_flat_event_names(t.tree))
    seen = Dict{Any, Int}()
    shared, times = empty(rows), Int[]
    for (row, n) in zip(rows, counts)
        start = first(_event_observations(E, row)::Tuple)
        key = (start, _follow_up(row), get(row, :obs_window, missing))
        k = get!(seen, key) do
            push!(shared, row)
            push!(times, 0)
            length(times)
        end
        times[k] += n
    end
    return (; rows = shared, counts = times)
end
