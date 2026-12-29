# --- scoring a closed group by pairs ------------------------------------------
#
# A history is read into spells: a stretch of time in which a person is in one
# state and one group. State 0 is susceptible, state 1 the stay that starts when
# they are caught, state `k + 1` the stay that starts with the `k`th event of
# the course, and the state after the last event, when people do not return, is
# a stay with no end.
#
# The log score is the sum of
# 1. for each susceptible spell of `i` from `a` to `b`, and each spell of `j`
#    passing it on, minus the pair's cumulative hazard over the time they
#    overlap, measured from when `j` started passing it on, and the log of the
#    total hazard at `b` when `i` is caught then;
# 2. for each timed stay with `u` since it began, `log f(u)` if it ended and
#    `log S(u)` if not; a move does not restart `u`;
# 3. for each spell, its rate of moving times its length, and the log of the
#    rate of each move.

# How a spell ends: still under way at `obs_time`, by a move, or by the
# person's own next event.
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
    state === _CAUGHT && return 1
    k = findfirst(==(state), names)
    k === nothing && throw(
        ArgumentError(
            "a state is `:susceptible`, `:caught` or an event of the course, " *
                "$(names); got `:$state`"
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

# The event that ends `state`: `:caught` from susceptible, else the next event
# of the course.
_ending_event(d::ClosedGroup, state) =
    state == 0 ? _CAUGHT : _value_names(d.course)[state]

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
        else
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
            e.group == group[i] || throw(
                ArgumentError(
                    "person $i is in group $(group[i]) and has `:$(e.event)` " *
                        "at $t in group $(e.group); a move is its own row"
                )
            )
            push!(spells, _spell(since, t, i, state, group, began, _OWN))
            state[i] = _next_state(d, state[i])
            since[i], began[i] = t, t
        end
    end
    for i in 1:n
        push!(spells, _spell(since, T, i, state, group, began, _OPEN))
    end
    return spells, T
end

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

# A timed stay's term, by recursion over the course so that its type is known.
_stay_term(::Type{T}, ::Tuple{}, k, u, how) where {T} = zero(T)
function _stay_term(::Type{T}, laws::Tuple, k, u, how) where {T}
    k == 1 || return _stay_term(T, Base.tail(laws), k - 1, u, how)
    how == _OWN && return T(logpdf(first(laws), u))
    how == _OPEN && return T(logccdf_ad_safe(first(laws), u))
    return zero(T)
end

function Distributions.logpdf(d::ClosedGroup, x)
    spells, _ = _group_spells(d, x)
    T = _score_type(typeof(d))
    return _group_logpdf(T, d, spells)
end

function _group_logpdf(::Type{T}, d::ClosedGroup, spells) where {T}
    (; pair, groups, moves, passing) = d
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
            # 1. the pairs that could catch this person while susceptible
            h = zero(T)
            for q in passers
                q.person == s.person && continue
                g = groups[s.group, q.group]
                iszero(g) && continue
                lo, hi = max(s.a, q.a), min(s.b, q.b)
                if lo < hi
                    total -= g * (
                        _pair_cumhaz(pair, hi - q.entered) -
                            _pair_cumhaz(pair, lo - q.entered)
                    )
                end
                if s.how == _OWN && q.a < s.b <= q.b
                    h += g * _pair_hazard(pair, s.b - q.entered)
                end
            end
            if s.how == _OWN
                _break_value(h) > 0 || throw(
                    ArgumentError(
                        "person $(s.person) is caught at $(s.b) with nobody " *
                            "passing it on to them; people caught from " *
                            "outside the group are not supported"
                    )
                )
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
