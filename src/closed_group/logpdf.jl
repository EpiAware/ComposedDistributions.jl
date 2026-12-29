# --- scoring a closed group by pairs ------------------------------------------
#
# A history is read into spells: a stretch of time in which a person is in one
# state and one group. State 0 is susceptible, state 1 the stay that starts when
# they are caught, state `k + 1` the stay that starts with the `k`th event of
# the course, and the state after the last event, when people do not return, is
# a stay with no end. State `-k` is having left by the `k`th exit, for good.
#
# The log score is the sum of
# 1. for each susceptible spell of `i` from `a` to `b`, and each spell of `j`
#    passing it on, minus the pair's cumulative hazard over the time they
#    overlap, measured from when `j` started passing it on, and the log of the
#    total hazard at `b` when `i` is caught then, each pair's times the
#    factors by group, date and the type of `j`;
# 2. for each timed stay with `u` since it began, `log f(u)` if it ended and
#    `log S(u)` if not; a move does not restart `u`;
# 3. for each spell, its rate of moving times its length, and the log of the
#    rate of each move;
# 4. for each susceptible spell and each exit, minus the exit's cumulative
#    hazard over the spell, measured from when the person became susceptible,
#    and the log of its hazard at `b` when they leave by it then.

# How a spell ends: still under way at `obs_time`, by a move, or by the
# person's own next event. A spell that ends when the person leaves by the
# `k`th exit ends by `-k`.
const _OPEN, _MOVED, _OWN = 0, 1, 2

struct _Spell
    a::Float64
    b::Float64
    person::Int
    state::Int
    group::Int
    "When the stay began, which a move does not change."
    entered::Float64
    how::Int
end

# The spell of person `i` that ends at `t`, from what is known of them.
_spell(since, t, i, state, group, began, how) =
    _Spell(since[i], t, i, state[i], group[i], began[i], how)

const _GroupEvent = NamedTuple{
    (:time, :id, :event, :group), Tuple{Float64, Int, Symbol, Int},
}

function _state_code(d::ClosedGroup, state::Symbol)
    names = _value_names(d.course)
    state === :susceptible && return 0
    state === _BIRTH && return 1
    out = findfirst(==(state), keys(d.exits))
    out === nothing || return -out
    k = findfirst(==(state), names)
    k === nothing && throw(
        ArgumentError(
            "a state is `:susceptible`, `:birth`, an event of the course, " *
                "$(names), or an exit, $(keys(d.exits)); got `:$state`"
        )
    )
    k == length(names) && d.returns && throw(
        ArgumentError(
            "with `returns = true` a person whose course has ended is " *
                "`:susceptible`, not `:$state`"
        )
    )
    return k + 1
end

_check_group(d::ClosedGroup, g) =
    g isa Integer && 1 <= g <= size(d.groups, 1) || throw(
    ArgumentError(
        "a group is a whole number from 1 to $(size(d.groups, 1)); got $g"
    )
)

# The state after the person's own next event from `state`.
_next_state(d::ClosedGroup, state) =
    state == length(d.course.components) && d.returns ? 0 : state + 1

# The event that ends `state`: `:birth` from susceptible, else the next event
# of the course.
_ending_event(d::ClosedGroup, state) =
    state == 0 ? _BIRTH : _value_names(d.course)[state]

function _group_spells(d::ClosedGroup, x)
    hasproperty(x, :start) && hasproperty(x, :events) &&
        hasproperty(x, :obs_time) || throw(
        ArgumentError(
            "a history of a closed group is `(; start, events, obs_time)`"
        )
    )
    T = _data_float(x.obs_time)
    0 < T < Inf || throw(
        ArgumentError("`obs_time` is a finite time after 0; got $(x.obs_time)")
    )
    n = length(x.start)
    n > 0 || throw(ArgumentError("`start` has a row for each person"))
    m = length(d.course.components)
    state = Vector{Int}(undef, n)
    group = Vector{Int}(undef, n)
    since = zeros(n)
    began = zeros(n)
    for (i, s) in enumerate(x.start)
        any(ismissing, values(s)) && _throw_unseen()
        state[i] = _state_code(d, s.state)
        _check_group(d, s.group)
        group[i] = s.group
    end
    spells = _Spell[]
    rows = collect(x.events)
    any(e -> any(ismissing, values(e)), rows) && _throw_unseen()
    order = sortperm(rows; by = e -> _data_float(e.time))
    types = _person_types(d.by_type, x.start)
    for k in order
        e = rows[k]
        t, i = _data_float(e.time), e.id
        i isa Integer && 1 <= i <= n || throw(
            ArgumentError("an `id` is a whole number from 1 to $n; got $i")
        )
        0 < t <= T || throw(
            ArgumentError(
                "an event is after time 0 and by `obs_time` $T; person $i " *
                    "has one at $t"
            )
        )
        _check_group(d, e.group)
        if e.event === :moved
            e.group == group[i] && throw(
                ArgumentError(
                    "person $i moves at $t to group $(e.group), the one " *
                        "they are in"
                )
            )
            push!(spells, _spell(since, t, i, state, group, began, _MOVED))
            group[i], since[i] = e.group, t
        elseif (out = findfirst(==(e.event), keys(d.exits))) !== nothing
            state[i] == 0 || throw(
                ArgumentError(
                    "person $i has `:$(e.event)` at $t, an exit, and is not " *
                        "susceptible"
                )
            )
            _check_own_group(e, group, i, t)
            push!(spells, _spell(since, t, i, state, group, began, -out))
            state[i], since[i] = -out, t
        else
            state[i] < 0 && throw(
                ArgumentError(
                    "person $i has `:$(e.event)` at $t after they left by " *
                        "`:$(keys(d.exits)[-state[i]])`, which is final"
                )
            )
            expected = _ending_event(d, state[i])
            state[i] == m + 1 && throw(
                ArgumentError(
                    "person $i has `:$(e.event)` at $t after their course " *
                        "ended, and `returns = false`"
                )
            )
            e.event === expected || throw(
                ArgumentError(
                    "person $i has `:$(e.event)` at $t, and their next event " *
                        "is `:$expected`"
                )
            )
            _check_own_group(e, group, i, t)
            push!(spells, _spell(since, t, i, state, group, began, _OWN))
            state[i] = _next_state(d, state[i])
            since[i], began[i] = t, t
        end
    end
    for i in 1:n
        push!(spells, _spell(since, T, i, state, group, began, _OPEN))
    end
    return spells, T, types
end

_check_own_group(e, group, i, t) = e.group == group[i] || throw(
    ArgumentError(
        "person $i is in group $(group[i]) and has `:$(e.event)` at $t in " *
            "group $(e.group); a move is its own row"
    )
)

_throw_unseen() = throw(
    ArgumentError(
        "a closed group is scored when every event is seen; a `missing` " *
            "event, time or group is not supported"
    )
)

# The pair's cumulative hazard at `u` since the one passing it on started.
_pair_cumhaz(pair, u) =
    u > 0 ? -logccdf_ad_safe(pair, u) : zero(-logccdf_ad_safe(pair, 1.0))
_pair_hazard(pair, u) = exp(logpdf(pair, u) - logccdf_ad_safe(pair, u))
# Whether the pair can still catch someone at `u`: a contact law with an end
# has caught them by then.
_pair_open(pair, u) = isfinite(_break_value(_pair_cumhaz(pair, u)))

# The pair's cumulative hazard from `lo` to `hi` since the one passing it on
# started. A window that starts after the end of a contact law with an end
# holds no contact, and one that runs past that end is `Inf`.
function _pair_exposure(pair, lo, hi)
    H = _pair_cumhaz(pair, max(lo, zero(lo)))
    (lo < hi && _pair_open(pair, lo)) || return zero(H)
    return _pair_cumhaz(pair, hi) - H
end

# The date factor at `t`.
_date_factor(::Nothing, t) = true
_date_factor(d::_ByDate, t) = d.multipliers[searchsortedlast(d.breaks, t) + 1]

# The pair's cumulative hazard from date `lo` to date `hi`, for someone who
# started passing it on at `origin`, times the date factor over each stretch
# between breaks. A stretch with a factor of zero holds no contact.
_dated_exposure(pair, ::Nothing, lo, hi, origin) =
    _pair_exposure(pair, lo - origin, hi - origin)
function _dated_exposure(pair, d::_ByDate, lo, hi, origin)
    k = searchsortedlast(d.breaks, lo) + 1
    total = zero(first(d.multipliers)) * _pair_exposure(pair, lo, lo)
    while lo < hi
        stop = k <= length(d.breaks) ? min(d.breaks[k], hi) : hi
        f = d.multipliers[k]
        if !iszero(f)
            exposure = _pair_exposure(pair, lo - origin, stop - origin)
            isfinite(_break_value(exposure)) || return f * exposure
            total += f * exposure
        end
        lo, k = stop, k + 1
    end
    return total
end

# A timed stay's term, by recursion over the course so that its type is known.
_stay_term(::Type{T}, ::Tuple{}, k, u, how) where {T} = zero(T)
function _stay_term(::Type{T}, laws::Tuple, k, u, how) where {T}
    k == 1 || return _stay_term(T, Base.tail(laws), k - 1, u, how)
    how == _OWN && return T(logpdf(first(laws), u))
    how == _OPEN && return T(logccdf_ad_safe(first(laws), u))
    return zero(T)
end

# The exits' term for a susceptible spell from `lo` to `hi` since the person
# became susceptible, which ends by the `k`th exit, or by none when `k < 1`.
_exit_term(::Type{T}, ::Tuple{}, k, lo, hi) where {T} = zero(T)
function _exit_term(::Type{T}, laws::Tuple, k, lo, hi) where {T}
    law = first(laws)
    exposure = _pair_exposure(law, lo, hi)
    # Nobody still susceptible past the end of an exit law with an end.
    isfinite(_break_value(exposure)) || return T(-Inf)
    term = T(-exposure)
    if k == 1
        _pair_open(law, hi) || return T(-Inf)
        term += T(log(_pair_hazard(law, hi)))
    end
    return term + _exit_term(T, Base.tail(laws), k - 1, lo, hi)
end

function Distributions.logpdf(d::ClosedGroup, x)
    spells, _, types = _group_spells(d, x)
    T = _score_type(typeof(d))
    return _group_logpdf(T, d, spells, types)
end

function _group_logpdf(::Type{T}, d::ClosedGroup, spells, types) where {T}
    (; pair, groups, moves, passing, by_date, by_type) = d
    exits = values(d.exits)
    laws = d.course.components
    m = length(laws)
    passers = filter(s -> s.state == passing, spells)
    total = zero(T)
    for (k, s) in enumerate(spells)
        # 3. moves: the rate out of the group over the spell, and each move
        total += moves[s.group, s.group] * (s.b - s.a)
        if s.how == _MOVED
            to = _next_group(spells, k)
            total += log(moves[to, s.group])
        end
        if s.state == 0
            # 4. the other ways out of susceptible
            total += _exit_term(
                T, exits, -s.how, s.a - s.entered, s.b - s.entered
            )
            # 1. the pairs that could catch this person while susceptible
            h, passed_on = zero(T), false
            for q in passers
                q.person == s.person && continue
                by_q = s.how == _OWN && q.a < s.b <= q.b
                passed_on |= by_q
                g = groups[s.group, q.group] *
                    _type_factor(by_type, types, q.person)
                iszero(g) && continue
                exposure = _dated_exposure(
                    pair, by_date, max(s.a, q.a), min(s.b, q.b), q.entered
                )
                # Nobody caught by the end of a contact law with an end.
                isfinite(_break_value(exposure)) || return T(-Inf)
                total -= g * exposure
                if by_q && _pair_open(pair, s.b - q.entered)
                    h += g * _date_factor(by_date, s.b) *
                        _pair_hazard(pair, s.b - q.entered)
                end
            end
            if s.how == _OWN
                passed_on || throw(
                    ArgumentError(
                        "person $(s.person) is caught at $(s.b) with nobody " *
                            "passing it on to them; people caught from " *
                            "outside the group are not supported"
                    )
                )
                # A hazard of zero, from a parameter, is a score of -Inf.
                total += log(h)
            end
        elseif s.state <= m
            # 2. a timed stay
            total += _stay_term(T, laws, s.state, s.b - s.entered, s.how)
        end
    end
    return total
end

# The group a person moves to: that of their next spell.
function _next_group(spells, k)
    p = spells[k].person
    for j in (k + 1):length(spells)
        spells[j].person == p && spells[j].a == spells[k].b &&
            return spells[j].group
    end
    error("no spell after a move")
end
