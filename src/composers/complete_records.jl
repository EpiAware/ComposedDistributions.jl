# Drawing the rest of a record that is still open.

const _CanComplete = Union{Sequential, Parallel, AbstractOneOf}

@doc """

    rand([rng], tree, record)

Complete a record that is still open, by drawing what had not happened by its
`obs_time`.

`record` gives the times of the events, as [`event_names`](@ref) lists them, and
its `obs_time`: what is `missing` in it had not happened by then.
The result has a time for every event, `missing` for one that never happens, and
`obs_time = Inf`.

- Times that were seen are kept.
- An event known to a window, such as a day (`interval = 1`), is given a time in
  it, and one that was not seen but came before one that was is given a time
  between the events around it. Both are drawn given the rest of the record.
- An outcome that has not happened is drawn with its chance after this long, as
  `probs(tree, record)` gives, and its time after `obs_time`.

With a vector or a table of records the result is a vector of completed records,
where one with a `count` of `n` is completed `n` times.

# Arguments
- `rng`: a random number generator.
- `tree`: the tree that the record is of.
- `record`: a record of one person, or a vector or table of them.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

ward = resolve(:death => (Gamma(2.0, 2.0), 0.2), :discharge => Gamma(2.0, 5.0))
patient = (origin = 0.0, death = missing, discharge = missing, obs_time = 10.0)
done = rand(Xoshiro(1), ward, patient)
(done.discharge > 10, done.obs_time)

# output

(true, Inf)
```

See also: [`event_record`](@ref), [`probs`](@ref)
"""
function Base.rand(rng::AbstractRNG, tree::_CanComplete, record::NamedTuple)
    Tables.istable(record) &&
        return rand(rng, tree, collect(Tables.namedtupleiterator(record)))
    names = _flat_event_names(tree)
    D = _follow_up(record)
    D === nothing && throw(
        ArgumentError(
            "completing a record needs its `obs_time`, by which what is " *
                "missing had not happened"
        )
    )
    if tree isa Union{Sequential, Parallel}
        _check_event_tree(tree, first(names))
        _is_event_record(Val(names), Val(_value_names(tree)), typeof(record)) ||
            throw(
            ArgumentError(
                "completing a record needs the time of each event, by the " *
                    "names $(collect(names))"
            )
        )
    else
        _check_outcomes(tree)
    end
    seen = collect(Any, _event_observations(Val(names), record))
    first(seen) isa _Unseen && throw(
        ArgumentError("completing a record needs its first event to be seen")
    )
    _place_events!(rng, tree, names, seen, D)
    start = first(seen).t
    times, _, _ = _finish(rng, tree, start, Tuple(seen[2:end]), D)
    return NamedTuple{(names..., :obs_time)}((start, times..., Inf))
end
Base.rand(tree::_CanComplete, record::NamedTuple) =
    rand(default_rng(), tree, record)
Base.rand(tree::_CanComplete, records::AbstractVector{<:NamedTuple}) =
    rand(default_rng(), tree, records)
function Base.rand(
        rng::AbstractRNG, tree::_CanComplete,
        records::AbstractVector{<:NamedTuple}
    )
    return [
        rand(rng, tree, _without_count(record)) for record in records
            for _ in 1:_count_of(record)
    ]
end

# --- events that happened at a time not known exactly ------------------------

# Give each of them a time, in order: a draw from its law given the exact times
# before it and what is known of the others.
function _place_events!(rng, tree, names, seen, D)
    parents = _event_parents(tree)
    for i in eachindex(seen)
        seen[i] isa _Exact && continue
        later = _seen_after(i, parents, seen)
        seen[i] isa _Unseen && isempty(later) && continue
        ends = map(k -> _latest(seen[k]), later)
        after = i == 1 ? -Inf : seen[parents[i]].t
        lo, hi = seen[i] isa _Window ? (seen[i].lo, seen[i].hi) : (after, D)
        lo, hi = max(lo, after), min(hi, D, minimum(ends; init = Inf))
        seen[i] = _Exact(_draw_place(rng, tree, names, seen, i, lo, hi, D))
    end
    return seen
end
_latest(o::_Exact) = o.t
_latest(o::_Window) = o.hi

# The number of the event that each is timed from, with zero for the first.
_event_parents(tree) = (parents = [0]; _add_parents!(parents, tree, 1); parents)
_add_parents!(parents, d, from) = (push!(parents, from); length(parents))
_add_parents!(parents, d::Sequential, from) =
    foldl((at, c) -> _add_parents!(parents, c, at), d.components; init = from)
function _add_parents!(parents, d::Parallel, from)
    foreach(c -> _add_parents!(parents, c, from), d.components)
    return from
end
function _add_parents!(parents, d::AbstractOneOf, from)
    foreach(c -> _add_parents!(parents, c, from), d.delays)
    return from
end
# The events seen that follow event `i`.
function _seen_after(i, parents, seen)
    follows(k) = parents[k] == i || (parents[k] > i && follows(parents[k]))
    was_seen(k) = !(seen[k] isa _Unseen)
    return filter(k -> was_seen(k) && follows(k), (i + 1):length(seen))
end

# A draw from the law of event `i` between `lo` and `hi`, by its density at the
# middle of `_PLACES` cells and at random in one.
const _PLACES = 256
function _draw_place(rng, tree, names, seen, i, lo, hi, D)
    lo < hi || _throw_no_place(names[i])
    width = (hi - lo) / _PLACES
    logs = map(1:_PLACES) do cell
        at = _Exact(lo + (cell - 0.5) * width)
        return logpdf(tree, _record_with(names, seen, i, at, D))
    end
    top = maximum(logs)
    isfinite(top) || _throw_no_place(names[i])
    cell = _draw_weighted(rng, exp.(logs .- top))
    return lo + (cell - rand(rng)) * width
end
_throw_no_place(name) = throw(
    ArgumentError(
        "there is no time for `$name` that goes with the rest of the record"
    )
)
function _draw_weighted(rng, weights)
    left = rand(rng) * sum(weights)
    for (k, w) in enumerate(weights)
        left -= w
        left < 0 && return k
    end
    return something(findlast(>(0), weights))
end

# The record that `seen` came from, with event `i` seen as `at`.
function _record_with(names, seen, i, at, D)
    fields, values = Symbol[], Any[]
    for (k, name) in enumerate(names)
        o = k == i ? at : seen[k]
        if o isa _Window
            push!(fields, name, Symbol(name, :_lower), Symbol(name, :_upper))
            push!(values, missing, o.lo, o.hi)
        else
            push!(fields, name)
            push!(values, o isa _Exact ? o.t : missing)
        end
    end
    return NamedTuple{(fields..., :obs_time)}((values..., D))
end

# --- events that had not happened --------------------------------------------

# The times of a part's events, given that it started at `start` and that those
# not in `seen` had not happened by `D`: they, the time that the next part starts
# from and what is left of `seen`. A `start` of `missing` is one that never happens.
function _finish(rng, d, start, seen::Tuple, D)
    o, left = first(seen), Base.tail(seen)
    t = o isa _Exact ? o.t : start + _draw_after(rng, d, D - start)
    return (t,), t, left
end
function _finish(rng, d::Sequential, start, seen::Tuple, D)
    return _finish_steps(rng, d.components, start, seen, D)
end
function _finish_steps(rng, steps, start, seen, D)
    times = ()
    for step in steps
        more, start, seen = _finish(rng, step, start, seen, D)
        times = (times..., more...)
    end
    return times, start, seen
end
function _finish(rng, d::Parallel, start, seen::Tuple, D)
    times = ()
    for branch in d.components
        more, _, seen = _finish(rng, branch, start, seen, D)
        times = (times..., more...)
    end
    return times, start, seen
end
function _finish(rng, c::AbstractOneOf, start, seen::Tuple, D)
    blocks = _outcome_blocks(typeof(c))
    n = last(last(blocks))
    mine, left = seen[1:n], seen[(n + 1):end]
    times = Vector{Union{Missing, Float64}}(missing, n)
    start === missing && return Tuple(times), missing, left
    k = findfirst(b -> any(i -> mine[i] isa _Exact, b), blocks)
    first_time = nothing
    if k === nothing
        k, wait = _draw_outcome_after(rng, c, D - start)
        first_time = start + wait
    end
    d = c.delays[k]
    _is_no_event(d) && return Tuple(times), missing, left
    block = mine[blocks[k]]
    first_time === nothing || (block = (_Exact(first_time), block[2:end]...))
    first_time === missing && return Tuple(times), missing, left
    ended, t, _ = _finish(rng, d, start, block, D)
    times[blocks[k]] .= ended
    return Tuple(times), t, left
end

# An outcome and the time to its first event, given that nothing had happened
# by `h`.
function _draw_outcome_after(rng, c::AbstractOneOf, h)
    laws = ntuple(k -> _outcome_alone(c, k), length(c.delays))
    shares = values(probs(c))
    weights = map((p, law) -> h <= 0 ? p : p * ccdf(law, h), shares, laws)
    # The causes of a race may all never happen.
    never = c isa Resolve ? zero(h) :
        prod(d -> _never_happens(_first_step(d)), c.delays)
    k = _draw_weighted(rng, (weights..., never))
    k > length(laws) && return 1, missing
    return k, _draw_after(rng, laws[k], h)
end
_never_happens(d) = 1 - occurrence_probability(d)

# A draw of `d` given that it had not happened by `h`, or `missing` when it
# never does. It inverts the survival, so it works however far out `h` is.
_draw_after(rng, d, ::Missing) = missing
function _draw_after(rng, d, h::Real)
    h <= 0 && return rand(rng, d)
    d isa NoEvent && return missing
    never = _never_happens(d)
    never > 0 && rand(rng) * ccdf(d, h) < never && return missing
    target = log(rand(rng)) + _log_happens_after(d, h)
    before(x) = _log_happens_after(d, x) > target
    lo, step = float(h), one(float(h))
    while before(lo + step)
        lo, step = lo + step, 2 * step
        isfinite(lo) || return missing
    end
    hi = lo + step
    for _ in 1:100
        mid = (lo + hi) / 2
        lo < mid < hi || break
        before(mid) ? (lo = mid) : (hi = mid)
    end
    return hi
end
