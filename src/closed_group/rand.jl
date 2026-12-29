# --- drawing the history of a closed group -----------------------------------
#
# Event by event: after each event, each pair that can catch someone draws the
# time it would, given that it has not yet, each person who can move draws when
# they would, and each timed stay keeps the end it drew when it began. The
# earliest of these happens. Drawing a pair again after every event is exact,
# as each draw is given that the pair has not caught anyone by then.

@doc """

    rand(rng::AbstractRNG, d::ClosedGroup; start, obs_time)

Draw the history of a closed group from `d`, as `(; start, events, obs_time)`.
`start` gives each person's `(; state, group)` at time 0, as in a history.
"""
function Base.rand(rng::AbstractRNG, d::ClosedGroup; start, obs_time)
    T = Float64(obs_time)
    0 < T < Inf || throw(
        ArgumentError("`obs_time` is a finite time after 0; got $obs_time")
    )
    n = length(start)
    n > 0 || throw(ArgumentError("`start` has a row for each person"))
    laws = d.course.components
    m = length(laws)
    state = [_state_code(d, s.state) for s in start]
    group = Int[s.group for s in start]
    foreach(g -> _check_group(d, g), group)
    began = zeros(n)
    till = [_draw_stay(rng, laws, state[i]) for i in 1:n]
    events = _GroupEvent[]
    now = 0.0
    while true
        best, kind, who, by = Inf, 0, 0, 0
        for i in 1:n
            if till[i] < best
                best, kind, who = till[i], _OWN, i
            end
            out = -d.moves[group[i], group[i]]
            if out > 0
                t = now + randexp(rng) / out
                t < best && ((best, kind, who) = (t, _MOVED, i))
            end
            state[i] == 0 || continue
            for j in 1:n
                (j != i && state[j] == d.passing) || continue
                g = d.groups[group[i], group[j]]
                iszero(g) && continue
                t = _next_contact(rng, d.pair, began[j], now, g)
                t < best && ((best, kind, who, by) = (t, _OPEN, i, j))
            end
        end
        best > T && return (; start, events, obs_time = T)
        now = best
        if kind == _MOVED
            w = [
                k == group[who] ? 0.0 : d.moves[k, group[who]]
                    for k in axes(d.moves, 1)
            ]
            group[who] = findfirst(>=(rand(rng) * sum(w)), cumsum(w))
            push!(
                events,
                (time = now, person = who, event = :moved, group = group[who])
            )
        else
            # Caught by a pair (`_OPEN` here), or the end of a stay.
            event = _ending_event(d, state[who])
            state[who] = _next_state(d, state[who])
            began[who] = now
            till[who] = now + _draw_stay(rng, laws, state[who])
            push!(events, (time = now, person = who, event, group = group[who]))
        end
    end
    return
end
Base.rand(d::ClosedGroup; kwargs...) = rand(default_rng(), d; kwargs...)

# The length of stay `k`, or `Inf` for susceptible and for the stay with no end.
_draw_stay(rng, ::Tuple{}, k) = Inf
function _draw_stay(rng, laws::Tuple, k)
    k < 1 && return Inf
    k == 1 && return float(rand(rng, first(laws)))
    return _draw_stay(rng, Base.tail(laws), k - 1)
end

# When a pair whose rate is `g` times the hazard of `pair`, from `origin`,
# next catches someone after `now`: invert its cumulative hazard.
function _next_contact(rng, pair, origin, now, g)
    x = _pair_cumhaz(pair, now - origin) + randexp(rng) / g
    u = Distributions.invlogccdf(pair, -x)
    return isfinite(u) ? origin + u : Inf
end
