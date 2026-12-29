# --- drawing the history of a closed group -----------------------------------
#
# Event by event. Each pair that can catch someone keeps the time it would,
# each person the time they would move and each timed stay the end it drew when
# it began, and each susceptible person the time and the way they would leave
# by an exit; the earliest of these happens. A pair's time is drawn given that
# it has not caught anyone by then, so it stays right until one of the two
# changes state or group, and only the pairs of the person an event changes are
# drawn again.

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
    laws, exits = d.course.components, values(d.exits)
    state = [_state_code(d, s.state) for s in start]
    group = Int[s.group for s in start]
    types = _person_types(d.by_type, start)
    foreach(g -> _check_group(d, g), group)
    w = _GroupDraw(
        state, group, zeros(n), [_draw_stay(rng, laws, k) for k in state],
        [_draw_move(rng, d, g, 0.0) for g in group], fill(Inf, n, n),
        fill(Inf, n), zeros(Int, n), fill(Inf, n), zeros(Int, n), types
    )
    for i in 1:n
        state[i] == 0 && _draw_exit!(rng, w, exits, i, 0.0)
    end
    for i in 1:n
        _redraw_row!(rng, w, d, i, 0.0)
    end
    events = _GroupEvent[]
    while true
        now, kind, who = Inf, 0, 0
        for i in 1:n
            w.till[i] < now && ((now, kind, who) = (w.till[i], _OWN, i))
            w.move_at[i] < now && ((now, kind, who) = (w.move_at[i], _MOVED, i))
            w.first[i] < now && ((now, kind, who) = (w.first[i], _OWN, i))
            w.exit_at[i] < now && ((now, kind, who) = (w.exit_at[i], _EXIT, i))
        end
        now > T && return (; start, events, obs_time = T)
        if kind == _MOVED
            from = group[who]
            q = [k == from ? 0.0 : d.moves[k, from] for k in axes(d.moves, 1)]
            group[who] = findfirst(>=(rand(rng) * sum(q)), cumsum(q))
            w.move_at[who] = _draw_move(rng, d, group[who], now)
            event = :moved
        elseif kind == _EXIT
            out = w.exit_by[who]
            event = keys(d.exits)[out]
            state[who], w.exit_at[who] = -out, Inf
        else
            # Caught by a pair, or the end of a stay.
            event = _ending_event(d, state[who])
            state[who] = _next_state(d, state[who])
            w.began[who] = now
            w.till[who] = now + _draw_stay(rng, laws, state[who])
            w.exit_at[who] = Inf
            state[who] == 0 && _draw_exit!(rng, w, exits, who, now)
        end
        push!(events, (time = now, id = who, event, group = group[who]))
        _redraw_row!(rng, w, d, who, now)
        _redraw_column!(rng, w, d, who, now)
    end
    return
end

# What a draw keeps between events: each person's state and group, when their
# stay began and ends, when they would move, each pair's time to catch someone,
# the earliest such time and its pair for each person who can be caught, and
# when and by which exit each susceptible person would leave.
struct _GroupDraw{K}
    state::Vector{Int}
    group::Vector{Int}
    began::Vector{Float64}
    till::Vector{Float64}
    move_at::Vector{Float64}
    contact::Matrix{Float64}
    first::Vector{Float64}
    by::Vector{Int}
    exit_at::Vector{Float64}
    exit_by::Vector{Int}
    "Each person's type with `by_type`, or `nothing`."
    types::K
end

# How a draw's next event happens, besides `_MOVED` and `_OWN`.
const _EXIT = 3

# When and by which exit person `i`, susceptible from `now`, would leave: the
# first of a draw from each exit.
function _draw_exit!(rng, w, exits, i, now)
    u, k = _first_exit(rng, exits, 1)
    w.exit_at[i], w.exit_by[i] = now + u, k
    return nothing
end
_first_exit(rng, ::Tuple{}, k) = (Inf, 0)
function _first_exit(rng, laws::Tuple, k)
    u = float(rand(rng, first(laws)))
    v, j = _first_exit(rng, Base.tail(laws), k + 1)
    return u < v ? (u, k) : (v, j)
end

function _draw_move(rng, d, g, now)
    out = -d.moves[g, g]
    return out > 0 ? now + randexp(rng) / out : Inf
end

# The time at which `j` would catch `i`, given that they have not by `now`.
function _pair_time(rng, w, d, i, j, now)
    (i != j && w.state[i] == 0 && w.state[j] == d.passing) || return Inf
    g = d.groups[w.group[i], w.group[j]] *
        _break_value(_type_factor(d.by_type, w.types, j))
    iszero(g) && return Inf
    return _next_contact(rng, d.pair, w.began[j], now, g, d.by_date)
end

function _redraw_row!(rng, w, d, i, now)
    for j in axes(w.contact, 2)
        w.contact[i, j] = _pair_time(rng, w, d, i, j, now)
    end
    return _row_first!(w, i)
end

function _row_first!(w, i)
    t, j = findmin(@view w.contact[i, :])
    w.first[i], w.by[i] = t, j
    return nothing
end

function _redraw_column!(rng, w, d, j, now)
    for i in axes(w.contact, 1)
        i == j && continue
        old = w.contact[i, j]
        new = _pair_time(rng, w, d, i, j, now)
        w.contact[i, j] = new
        if new < w.first[i]
            w.first[i], w.by[i] = new, j
        elseif w.by[i] == j && new > old
            _row_first!(w, i)
        end
    end
    return nothing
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
function _next_contact(rng, pair, origin, now, g, ::Nothing)
    # Past the end of a contact law with an end, the pair holds no contact.
    _pair_open(pair, now - origin) || return Inf
    x = _pair_cumhaz(pair, now - origin) + randexp(rng) / g
    u = Distributions.invlogccdf(pair, -x)
    return isfinite(u) ? origin + u : Inf
end
# With a date factor, stretch by stretch between breaks: the draw is spent on
# each stretch's cumulative hazard times its factor until one holds the rest.
function _next_contact(rng, pair, origin, now, g, d::_ByDate)
    left = randexp(rng) / g
    k = searchsortedlast(d.breaks, now) + 1
    while true
        _pair_open(pair, now - origin) || return Inf
        stop = k <= length(d.breaks) ? d.breaks[k] : Inf
        f = _break_value(d.multipliers[k])
        if f > 0
            H = _pair_cumhaz(pair, now - origin)
            held = f * (_pair_cumhaz(pair, stop - origin) - H)
            if left < held
                u = Distributions.invlogccdf(pair, -(H + left / f))
                return isfinite(u) ? origin + u : Inf
            end
            left -= held
        end
        isfinite(stop) || return Inf
        now, k = stop, k + 1
    end
    return
end
