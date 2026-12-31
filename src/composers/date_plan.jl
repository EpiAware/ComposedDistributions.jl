# Scoring records of dates that are known to a day (or any one width), or to a
# range of whole days, from a plan, which is made once from the records.
#
# A date is a day with `_DAY_POINTS` fixed points in it, and a step from one day
# to another is a matrix from the points of one to those of the other. It
# depends only on the step's law and on how many days apart they are, so each
# distinct distance is worked out once in a score, however many records have it.
# The tree is scored from its ends to its start: each event holds, for each
# distinct way the record can go on from it, the likelihood of that at the
# points of its day. Steps that leave one event are multiplied. A missing date
# with one seen after it is a sum over the days it could be, and an event not
# seen by the follow-up time is the step's survival.
#
# The plan holds only what the records say, so nothing in it is differentiated.
#
# The points are fixed, so a plan is only for delays that they resolve.
# `_is_resolved` is the rule for that.
#
# For example, take a chain of an onset, an admission and a death, with the
# records
#
#     onset 0, admission 2, death 9
#     onset 4, admission 6, death 13
#     onset 0, admission 1, death missing
#
# The admission has two states: "death 7 days later", which the first two
# records share, and "no death by follow-up". The onset has two as well: "2 days
# to the first state of the admission", which two people are in, and "1 day to
# the second". Each of these states is a factor of one term. A missing admission
# would give its factor a term for each day the admission could be, as does one
# known to a range of days. An event that branches start at has a factor for
# each branch. A record whose onset is known to a range of days is the average
# of a state of the onset for each.

# The points in a day. With 24 a score is within 1e-6 a record, or 1e-5 for a
# very unlikely one with all its dates on one day. 12 take half the time, and
# are not.
const _DAY_POINTS = 24

# --- the plan ----------------------------------------------------------------

# The distances of one step, in days: from a day to a day that has events after
# it, to a day that ends the branch, and to the end of follow-up.
struct _StepDays
    days::Vector{Int}
    last_days::Vector{Int}
    waits::Vector{Float64}
end

# What the records say follows one event. State `k` is a product of the factors
# `factor_from[k]:(factor_from[k + 1] - 1)`. A factor is one step, and is a sum
# of the terms `term_from[f]:(term_from[f + 1] - 1)`. A term is a distance of
# the step and the state of the event it leads to, `_ENDS` or `_WAITS`.
struct _EventStates
    factor_from::Vector{Int}
    step::Vector{Int}
    term_from::Vector{Int}
    distance::Vector{Int}
    next::Vector{Int}
end
const _ENDS = 0
const _WAITS = -1
_n_states(s::_EventStates) = length(s.factor_from) - 1

# `steps[s]` is the step that leads to event `s + 1`. `counts[r]` people start
# with each of `n_days[r]` days as likely, and `starts[r]` are the states of the
# first event on those that can happen, of which one can be there twice.
struct _DatePlan
    width::Float64
    steps::Vector{_StepDays}
    events::Vector{_EventStates}
    starts::Vector{Vector{Int}}
    n_days::Vector{Int}
    counts::Vector{Int}
end

# A record as the first and the last whole day that each event can be on, from
# the start of its first event's window, and its follow-up in days, `NaN`
# without one.
struct _DayRecord
    first::Vector{Int}
    last::Vector{Int}
    follow_up::Float64
end
_is_seen(r::_DayRecord, e) = r.first[e] != _NO_DAY
const _NO_DAY = typemin(Int)

# The event each event of a tree follows, in the order of `_flat_event_names`,
# or `nothing` when a step is not a single delay. Read from the type.
function _events_before(::Type{T}) where {T}
    T <: Union{Sequential, Parallel} || return nothing
    before = [0]
    return _add_events!(before, T, 1) === nothing ? nothing : before
end
# These return the event that a next step starts from.
function _add_events!(before, ::Type{T}, from) where {T}
    T <: Union{AbstractComposedDistribution, FromEvent, Varying} &&
        return nothing
    push!(before, from)
    return length(before)
end
function _add_events!(before, ::Type{T}, from) where {T <: Sequential}
    for C in _child_types(T)
        from = _add_events!(before, C, from)
        from === nothing && return nothing
    end
    return from
end
# Nothing follows branches, as the check of the tree sees to.
function _add_events!(before, ::Type{T}, from) where {T <: Parallel}
    ends = [_add_events!(before, C, from) for C in _child_types(T)]
    return any(isnothing, ends) ? nothing : from
end

# A record whose type does not say which fields are missing, without its count.
# Neither this nor what reads it compiles again for each pattern of missing
# dates, of which there can be hundreds.
function _loose(@nospecialize(record))
    names = filter(!=(:count), fieldnames(typeof(record)))
    fields = Any[getfield(record, k) for k in names]
    return NamedTuple{names, NTuple{length(names), Any}}(Tuple(fields))
end
function _count_of(@nospecialize(record))
    :count in fieldnames(typeof(record)) || return 1
    return _checked_count(getfield(record, :count))
end

# The windows of `record`'s events and its follow-up, or `nothing` when a plan
# cannot hold it whatever the width of a day, as one with an exact time.
function _record_windows(
        tree::Union{Sequential, Parallel}, @nospecialize(record)
    )
    names = _flat_event_names(tree)
    row = _loose(record)
    _is_event_record(Val(names), Val(_value_names(tree)), typeof(row)) ||
        return nothing
    size = get(row, :interval, missing)
    seen = Any[
        _event_obs(
            e, get(row, e, missing), get(row, Symbol(e, :_lower), missing),
            get(row, Symbol(e, :_upper), missing), size
        ) for e in names
    ]
    D = _follow_up(row)
    D isa Union{Nothing, Float64} || return nothing
    first(seen) isa _Window{Float64} || return nothing
    D === nothing || (seen = Any[_close_window(o, D) for o in seen])
    all(o -> o isa _Unseen || _is_finite_window(o), seen) || return nothing
    foreach(o -> _check_follow_up((o,), D), seen)
    return seen, D
end
_is_finite_window(o) = false
_is_finite_window(o::_Window{Float64}) = isfinite(o.lo) && isfinite(o.hi)
_shortest_window((seen, _)) =
    minimum(o.hi - o.lo for o in seen if o isa _Window)

# Those windows in days of `width`, or `nothing` when they are not whole days.
function _day_record((seen, D), width)
    start = first(seen).lo
    follow_up = D === nothing ? NaN : (D - start) / width
    isinf(follow_up) && return nothing
    from, to = Int[], Int[]
    for o in seen
        days = _whole_days(o, start, width)
        days === nothing && return nothing
        lo, hi = days
        if lo != _NO_DAY
            hi - lo < _MOST_DAYS || return nothing
            # In a day that the follow-up ends in, what follows has a corner
            # between the points.
            part = follow_up - floor(follow_up)
            inside = lo < follow_up < hi + 1
            inside && _SAME_DAY < part < 1 - _SAME_DAY && return nothing
        end
        push!(from, lo)
        push!(to, hi)
    end
    return _DayRecord(from, to, follow_up)
end
_whole_days(::_Unseen, start, width) = _NO_DAY, _NO_DAY
function _whole_days(o::_Window{Float64}, start, width)
    from, to = (o.lo - start) / width, (o.hi - start) / width
    _is_whole(from) && _is_whole(to) || return nothing
    return round(Int, from), round(Int, to) - 1
end
# A wider range has more terms than its own mesh has points.
const _MOST_DAYS = 31
# Dates are divided by the width of a day, which rounds.
const _SAME_DAY = 1.0e-9
_is_whole(n) = isapprox(n, round(n); atol = _SAME_DAY)

# The plan of `records`, `counts[i]` people having record `i`.
function _date_plan(before, records, counts, width)
    n = length(before)
    follow = [findall(==(e), before) for e in 1:n]
    below = [_events_below(follow, e) for e in 1:n]
    known = [Dict{Tuple{Vector{Int}, Float64}, Int}() for _ in 1:n]
    steps = [_StepDays(Int[], Int[], Float64[]) for _ in 2:n]
    places = [(Dict(), Dict(), Dict()) for _ in 2:n]
    events = [_EventStates([1], Int[], [1], Int[], Int[]) for _ in 1:n]
    parts = (; follow, below, known, steps, places, events)
    people = Dict{Tuple{Vector{Int}, Int}, Int}()
    for (r, m) in zip(records, counts)
        days = first(r.first):first(r.last)
        starts = [_state!(parts, 1, day, r) for day in days]
        all(==(_ENDS), starts) && continue
        key = (sort!(starts), length(days))
        people[key] = get(people, key, 0) + m
    end
    lots = sort!(collect(people))
    return _DatePlan(
        width, steps, events, [first(k) for (k, _) in lots],
        [last(k) for (k, _) in lots], [m for (_, m) in lots]
    )
end
# The state of event `e` on `day` in record `r`, or `_ENDS` when the record says
# nothing of what follows.
function _state!(parts, e, day, r)
    (; follow, below, known, events) = parts
    relative = [
        d == _NO_DAY ? d : d - day
            for days in (r.first, r.last) for d in days[below[e]]
    ]
    key = (relative, r.follow_up - day)
    haskey(known[e], key) && return known[e][key]
    factors = Pair{Int, Vector{NTuple{2, Int}}}[]
    for next in follow[e]
        terms = _terms!(parts, next, day, r)
        isempty(terms) || push!(factors, next - 1 => terms)
    end
    isempty(factors) && return known[e][key] = _ENDS
    states = events[e]
    for (step, terms) in factors
        push!(states.step, step)
        for (distance, next) in terms
            push!(states.distance, distance)
            push!(states.next, next)
        end
        push!(states.term_from, length(states.next) + 1)
    end
    push!(states.factor_from, length(states.step) + 1)
    return known[e][key] = _n_states(states)
end
# The distances from `day` that event `e` can have in record `r`, each with the
# state it leads to.
function _terms!(parts, e, day, r)
    list, place = parts.steps[e - 1], parts.places[e - 1]
    after = filter(!=(_NO_DAY), r.last[parts.below[e]])
    seen = _is_seen(r, e)
    if !seen && isempty(after)
        isnan(r.follow_up) && return NTuple{2, Int}[]
        return [(_place!(list.waits, place[3], r.follow_up - day), _WAITS)]
    end
    # A date before that of the event it follows has no days, and `day - 1`
    # stands for them, as it cannot happen either.
    days = seen ? (max(day, r.first[e]):r.last[e]) : (day:minimum(after))
    isempty(days) && (days = (day - 1):(day - 1))
    return map(days) do d
        next = _state!(parts, e, d, r)
        next == _ENDS &&
            return _place!(list.last_days, place[2], d - day), next
        return _place!(list.days, place[1], d - day), next
    end
end
function _place!(list, known, x)
    return get!(known, x) do
        push!(list, x)
        length(list)
    end
end
function _events_below(follow, e)
    return reduce(
        vcat, (vcat(c, _events_below(follow, c)) for c in follow[e]);
        init = Int[]
    )
end

# --- the points in a day -----------------------------------------------------

# The `points` of a day, as parts of it, and their weights. What follows an
# event can change like a root near either end of its day, so the points are
# those of a Gauss rule in `t`, for a time `sin(pi * t / 2)^2`, which crowd to
# the ends. `places` are their `t`. Between the points a value is the polynomial
# in `t` through them.
struct _DayRule
    places::NTuple{_DAY_POINTS, Float64}
    points::NTuple{_DAY_POINTS, Float64}
    weights::NTuple{_DAY_POINTS, Float64}
    # For a step that ends on the day it starts, whose density begins between
    # the points: the times since its start to take the density at, from each
    # point, and what each adds to the matrix. `steep` is for a density that is
    # infinite at zero, for a step to the same day and to the next.
    near::Tuple{Matrix{Float64}, Array{Float64, 3}}
    steep::NTuple{2, Tuple{Matrix{Float64}, Array{Float64, 3}}}
end
_day_part(t) = sin(pi * t / 2)^2
_day_place(v) = 2 / pi * asin(sqrt(clamp(v, 0.0, 1.0)))

function _day_rule()
    x, w = gausslegendre(_DAY_POINTS)
    ts = (x .+ 1) ./ 2
    points = _day_part.(ts)
    weights = w ./ 2 .* (pi / 2) .* sin.(pi .* ts)
    near = _near_matrix(ts, points, 0, false)
    steep = ntuple(h -> _near_matrix(ts, points, h - 1, true), 2)
    return _DayRule(Tuple(ts), Tuple(points), Tuple(weights), near, steep)
end
function _near_matrix(ts, points, days, steep)
    N = length(ts)
    rules = map(u -> _near_times(days - u, steep), points)
    Q = length(first(first(rules)))
    times = [rules[i][1][q] for q in 1:Q, i in 1:N]
    adds = zeros(Q, N, N)
    for j in 1:N, i in 1:N, q in 1:Q
        t = _day_place(times[q, i] + points[i] - days)
        adds[q, i, j] = rules[i][2][q] * _through_points(j, t, ts)
    end
    return times, adds
end
# At `t`, the polynomial that is one at point `j` and zero at the others.
function _through_points(j, t, ts = _DAY_RULE.places)
    value = one(t)
    for k in eachindex(ts)
        k == j || (value *= (t - ts[k]) / (ts[j] - ts[k]))
    end
    return value
end
# Times since a step's start over a day that begins `from` after it, in two
# halves so that they crowd to the start and to the end of the day.
function _near_times(from, steep)
    start, stop = max(from, 0.0), from + 1
    middle = (start + stop) / 2
    xs, ws = _near_nodes(start, middle, steep)
    gaps, parts = _root_nodes(0.0, stop - middle, Val(2), _PANEL_RULE)
    return [xs..., (stop .- gaps)...], [ws..., parts...]
end

const _DAY_RULE = _day_rule()

# --- a mixture as plain numbers ----------------------------------------------

# `MixtureModel` holds its parts in an array, and `Any` of them when they differ
# in type. This holds them as numbers, so its values are differentiated forward
# as those of any other law are.
struct _Mixed{C <: Tuple, P <: Tuple} <: UnivariateDistribution{Continuous}
    parts::C
    shares::P
end
_as_numbers(law) = law
_as_numbers(law::MixtureModel) =
    _Mixed(Tuple(components(law)), Tuple(probs(law)))
map_params(g::G, d::_Mixed) where {G} =
    _Mixed(map(c -> map_params(g, c), d.parts), map(g, d.shares))
minimum(d::_Mixed) = minimum(map(minimum, d.parts))
maximum(d::_Mixed) = maximum(map(maximum, d.parts))
insupport(d::_Mixed, x::Real) = any(c -> insupport(c, x), d.parts)
_share_sum(f::F, d::_Mixed) where {F} =
    sum(map((c, p) -> p * f(c), d.parts, d.shares))
pdf(d::_Mixed, x::Real) = _share_sum(c -> pdf_ad_safe(c, x), d)
cdf(d::_Mixed, x::Real) = _share_sum(c -> cdf_ad_safe(c, x), d)
logpdf(d::_Mixed, x::Real) =
    _log_share_sum(map(c -> logpdf_ad_safe(c, x), d.parts), d.shares)
logcdf(d::_Mixed, x::Real) =
    _log_share_sum(map(c -> logcdf_ad_safe(c, x), d.parts), d.shares)
logccdf(d::_Mixed, x::Real) =
    _log_share_sum(map(c -> logccdf_ad_safe(c, x), d.parts), d.shares)
function _log_share_sum(logs, shares)
    top = maximum(map(_break_value, logs))
    top == -Inf && return oftype(first(shares) * first(logs), -Inf)
    # A part that cannot be is left out, as its log has no derivative.
    part(l, p) = _break_value(l) == -Inf ? zero(p * l) : p * exp(l - top)
    return top + log(sum(map(part, logs, shares)))
end
_is_steep(d::_Mixed) = any(map(_is_steep, d.parts))

# --- a step's matrices -------------------------------------------------------

# Every number a step gives to a score, in one vector: a matrix for each of its
# `days`, a column for each of its `last_days` and `waits`, and then the log of
# the scale of each of those. The scales keep far tails from underflowing.
function _step_values(law, width, step::_StepDays)
    N, points = _DAY_POINTS, _DAY_RULE.points
    (; days, last_days, waits) = step
    log_density(x) = logpdf_ad_safe(law, width * x) + log(width)
    out = zeros(typeof(log_density(1.0)), _value_count(step))
    scales = N * N * length(days) + N * (length(last_days) + length(waits))
    near, steep = _near_days(_plain(law), width)
    for (s, day) in enumerate(days)
        cells = view(out, (N * N * (s - 1) + 1):(N * N * s))
        jump = _jump_on(eltype(out), law, width, day)
        out[scales + s] = if !isnan(_break_value(jump))
            _cut_cells!(cells, jump, log_density, day)
        elseif 0 <= day < near
            _near_cells!(cells, log_density, day, steep)
        else
            _far_cells!(cells, log_density, day)
        end
    end
    from = N * N * length(days)
    for (s, day) in enumerate(last_days)
        cells = view(out, (from + N * (s - 1) + 1):(from + N * s))
        for i in 1:N
            start = day - points[i]
            cells[i] = logmass(law, width * start, width * (start + 1))
        end
        out[scales + length(days) + s] = _over_peak!(cells)
    end
    from += N * length(last_days)
    for (s, wait) in enumerate(waits)
        cells = view(out, (from + N * (s - 1) + 1):(from + N * s))
        for i in 1:N
            cells[i] = logccdf_ad_safe(law, width * (wait - points[i]))
        end
        out[scales + length(days) + length(last_days) + s] = _over_peak!(cells)
    end
    return out
end
# How many days from its start a step needs `_near_cells!` on, and whether its
# density is infinite at zero. One next to nothing there needs none. The sums at
# the points are then all of positive terms, which keeps an unlikely record's
# score from being lost.
function _near_days(law, width)
    _is_steep(law) && return 2, true
    early = cdf(law, width / 2) < _EARLY_SHARE * cdf(law, width)
    return early ? 0 : 1, false
end
const _EARLY_SHARE = 0.01
function _value_count(step::_StepDays)
    N = _DAY_POINTS
    vectors = length(step.last_days) + length(step.waits)
    return (N * N + 1) * length(step.days) + (N + 1) * vectors
end

# Logs turned into numbers over the largest, whose log is returned.
function _over_peak!(out)
    peak = -Inf
    for x in out
        peak = max(peak, _break_value(x))
    end
    for i in eachindex(out)
        out[i] = _break_value(out[i]) == -Inf ? zero(out[i]) :
            exp(out[i] - peak)
    end
    return peak
end
function _far_cells!(out, log_density::F, day) where {F}
    N, (; points, weights) = _DAY_POINTS, _DAY_RULE
    for j in 1:N, i in 1:N
        x = day + points[j] - points[i]
        out[i + N * (j - 1)] = x > 0 ? log_density(x) :
            oftype(log_density(1.0), -Inf)
    end
    peak = _over_peak!(out)
    for j in 1:N, i in 1:N
        out[i + N * (j - 1)] *= weights[j]
    end
    return peak
end
function _near_cells!(out, log_density::F, day, steep) where {F}
    times, adds = steep ? _DAY_RULE.steep[day + 1] : _DAY_RULE.near
    densities = similar(out, size(times))
    for q in eachindex(times)
        densities[q] = log_density(times[q])
    end
    peak = _over_peak!(densities)
    Q, N = size(times)
    for j in 1:N, i in 1:N
        total = zero(eltype(out))
        for q in 1:Q
            total += densities[q, i] * adds[q, i, j]
        end
        out[i + N * (j - 1)] = total
    end
    return peak
end

# `f(x, edge)` over the times at which a law's density jumps, its ends included,
# with `x` the last result.
function _over_jumps(f::F, x, law) where {F}
    for edges in (_inner_edges(law)..., _shortest(law), _longest(law))
        # A law's edges can be numbers or a vector of them.
        for edge in edges
            0 < _break_value(edge) < Inf && (x = f(x, edge))
        end
    end
    return x
end
_over_jumps(f::F, x, law::_Mixed) where {F} = _over_jumps(f, x, law.parts...)
_over_jumps(f::F, x, law, others...) where {F} =
    _over_jumps(f, _over_jumps(f, x, law), others...)
# The jump `day` days after the start, in days, or `NaN` without one. It is made
# from the law's own number, so it carries the law's derivative.
function _jump_on(::Type{T}, law, width, day) where {T}
    return _over_jumps(T(NaN), law) do found, edge
        on = isapprox(_break_value(edge) / width, day; atol = _SAME_DAY)
        on ? T(edge / width) : found
    end
end

# A day in which the density jumps, on the day's own distance, so each point's
# times are cut in two there. They crowd to the start of the second part, where
# the density may begin.
function _cut_cells!(out, jump::T, log_density::F, day) where {T, F}
    N, (; points, weights) = _DAY_POINTS, _DAY_RULE
    cuts = map(points) do u
        half = (day + 1 - u - jump) / 2
        xs, ws = _near_nodes(zero(T), half, false)
        before = jump - (day - u)
        times = (
            map(x -> day - u + before * x, points)...,
            map(x -> jump + x, xs)...,
            map(x -> jump + half * (1 + x), points)...,
        )
        times, (before .* weights..., ws..., half .* weights...)
    end
    logs = map(((times, _),) -> map(log_density, times), cuts)
    peak = maximum(l -> maximum(_break_value, l), logs)
    peak == -Inf && return peak
    for (i, (times, adds)) in enumerate(cuts), q in eachindex(times)
        density = adds[q] * exp(logs[i][q] - peak)
        t = _day_place(times[q] + points[i] - day)
        for j in 1:N
            out[i + N * (j - 1)] += density * _through_points(j, t)
        end
    end
    return peak
end

# --- the score ---------------------------------------------------------------

# Where a step's matrices, columns and scales are in its vector of values.
function _places(step::_StepDays)
    N = _DAY_POINTS
    n, m, k = length(step.days), length(step.last_days), length(step.waits)
    columns = N * N * n
    scales = columns + N * (m + k)
    return (; columns, waits = columns + N * m, scales, m, n)
end
# The first of a term's cells, less one, and its scale.
function _cells(at, distance, next)
    N = _DAY_POINTS
    next > 0 && return N * N * (distance - 1), at.scales + distance
    next == _ENDS && return at.columns + N * (distance - 1),
        at.scales + at.n + distance
    return at.waits + N * (distance - 1), at.scales + at.n + at.m + distance
end

# The value of each state at the points, a column a state, over a scale; and of
# each factor, which the gradient needs again.
function _state_values(plan::_DatePlan, values)
    N = _DAY_POINTS
    T = eltype(first(values))
    places = map(_places, plan.steps)
    states = Vector{Matrix{T}}(undef, length(plan.events))
    factors = similar(states)
    scales = Vector{Vector{Float64}}(undef, length(plan.events))
    tops = similar(scales)
    for e in length(plan.events):-1:1
        event = plan.events[e]
        states[e] = ones(T, N, _n_states(event))
        factors[e] = zeros(T, N, length(event.step))
        scales[e] = zeros(_n_states(event))
        tops[e] = zeros(length(event.step))
        for f in eachindex(event.step)
            s = event.step[f]
            tops[e][f] = _factor!(
                view(factors[e], :, f), values[s], places[s], event, f,
                states[s + 1], scales[s + 1]
            )
        end
        for k in 1:_n_states(event)
            for f in event.factor_from[k]:(event.factor_from[k + 1] - 1)
                scales[e][k] += tops[e][f]
                for i in 1:N
                    states[e][i, k] *= factors[e][i, f]
                end
            end
            peak = 0.0
            for i in 1:N
                peak = max(peak, abs(_break_value(states[e][i, k])))
            end
            peak > 0 || continue
            scales[e][k] += log(peak)
            for i in 1:N
                states[e][i, k] /= peak
            end
        end
    end
    return states, scales, factors, tops
end
function _factor!(out, values, at, event, f, later, scales)
    N = _DAY_POINTS
    top = -Inf
    for t in _term_range(event, f)
        top = max(top, _term_scale(values, at, event, t, scales))
    end
    _over_terms(values, at, event, f, top, scales) do from, part, next
        if next > 0
            for j in 1:N
                x = part * later[j, next]
                for i in 1:N
                    out[i] += values[from + i + N * (j - 1)] * x
                end
            end
        else
            for i in 1:N
                out[i] += part * values[from + i]
            end
        end
        return nothing
    end
    return top
end
_term_range(event, f) = event.term_from[f]:(event.term_from[f + 1] - 1)
# `g(from, part, next)` for each term of factor `f` that adds to it: its first
# cell, less one, what its cells are multiplied by, and the state it leads to.
function _over_terms(g::G, values, at, event, f, top, scales) where {G}
    top == -Inf && return nothing
    for t in _term_range(event, f)
        next = event.next[t]
        part = exp(_term_scale(values, at, event, t, scales) - top)
        from, _ = _cells(at, event.distance[t], next)
        part > 0 && g(from, part, next)
    end
    return nothing
end
function _term_scale(values, at, event, t, scales)
    next = event.next[t]
    _, place = _cells(at, event.distance[t], next)
    scale = _break_value(values[place])
    return next > 0 ? scale + scales[next] : scale
end

# The log-likelihood of the records of `plan` under each step's law. A law's few
# numbers are taken forward to its values, and the reverse backends come back
# through the plan by `_plan_gradient`, so a gradient costs a few scores however
# many numbers are fitted.
function _score_plan(laws::Tuple, plan::_DatePlan)
    values = ntuple(Val(length(laws))) do s
        forward_differentiated(
            _step_values, laws[s], Constant(plan.width), Constant(plan.steps[s])
        )
    end
    T = promote_type(map(eltype, values)...)
    return _run_plan(map(v -> convert(Vector{T}, v), values), plan)
end
# Mooncake and Enzyme have rules for `_run_plan`, and ForwardDiff a method.
_run_plan(values::Tuple, plan::_DatePlan) = first(_plan_score(values, plan))
function _plan_score(values, plan::_DatePlan)
    states, scales, factors, tops = _state_values(plan, values)
    weights = _DAY_RULE.weights
    means = zeros(eltype(first(values)), length(scales[1]))
    for k in eachindex(means), i in eachindex(weights)
        means[k] += weights[i] * states[1][i, k]
    end
    total = zero(eltype(means))
    for (starts, days, n) in zip(plan.starts, plan.n_days, plan.counts)
        mean, top = _start_mean(means, scales[1], starts, days)
        total += _n_times(n, _log_chance_of(max(mean, 0)) + top)
    end
    return total, (; states, scales, factors, tops, means)
end
# The mean of a record over the `days` it can start on, over the scale returned.
function _start_mean(means, scales, starts, days)
    top = maximum(k -> scales[k], starts)
    total = zero(eltype(means))
    top == -Inf && return total, top
    for k in starts
        total += means[k] * exp(scales[k] - top)
    end
    return total / days, top
end

# The score and its derivative in each step's values, by going back over the
# plan. A scale has none: it cancels.
function _plan_gradient(values, plan::_DatePlan)
    N = _DAY_POINTS
    total, (; states, scales, factors, tops, means) = _plan_score(values, plan)
    slopes = map(v -> zeros(eltype(v), length(v)), values)
    isfinite(total) || return total, slopes
    places = map(_places, plan.steps)
    weights = _DAY_RULE.weights
    back = map(m -> zeros(eltype(m), size(m)), states)
    for (starts, days, n) in zip(plan.starts, plan.n_days, plan.counts)
        mean, top = _start_mean(means, scales[1], starts, days)
        for k in starts, i in 1:N
            share = exp(scales[1][k] - top) / days
            back[1][i, k] += n * weights[i] * share / mean
        end
    end
    slope = zeros(eltype(means), N)
    for e in eachindex(plan.events)
        event = plan.events[e]
        for k in 1:_n_states(event)
            fs = event.factor_from[k]:(event.factor_from[k + 1] - 1)
            top = sum(f -> tops[e][f], fs)
            top > -Inf || continue
            over = exp(top - scales[e][k])
            for f in fs
                for i in 1:N
                    slope[i] = over * back[e][i, k]
                    for g in fs
                        g == f || (slope[i] *= factors[e][i, g])
                    end
                end
                s = event.step[f]
                _factor_back!(
                    slopes[s], back[s + 1], slope, values[s], places[s],
                    event, f, tops[e][f], states[s + 1], scales[s + 1]
                )
            end
        end
    end
    return total, slopes
end
function _factor_back!(
        slopes, back, slope, values, at, event, f, top, later, scales
    )
    N = _DAY_POINTS
    _over_terms(values, at, event, f, top, scales) do from, part, next
        if next > 0
            for j in 1:N
                x = part * later[j, next]
                total = zero(x)
                for i in 1:N
                    c = from + i + N * (j - 1)
                    slopes[c] += slope[i] * x
                    total += slope[i] * values[c]
                end
                back[j, next] += part * total
            end
        else
            for i in 1:N
                slopes[from + i] += part * slope[i]
            end
        end
        return nothing
    end
    return nothing
end

# --- planned records of a tree -----------------------------------------------

# The records of a tree that a plan holds. `groups` are the same records in the
# form that scores one at a time, for a law the plan is not right for. The
# numbers are for `show`.
struct _DayRecords{G <: Tuple}
    plan::_DatePlan
    groups::G
    n_people::Int
    n_distinct::Int
    n_patterns::Int
end

# The distinct records of dates in whole days among `records`, how many people
# have each, and which of `records` are held; or `nothing` when none are. A day
# is the shortest window of some record, and the one that holds most records.
_day_records(tree, records, counts) = nothing
function _day_records(
        tree::Union{Sequential, Parallel}, records, counts
    )
    before = _events_before(typeof(tree))
    before === nothing && return nothing
    read = Any[_record_windows(tree, record) for record in records]
    widths = Float64[_shortest_window(r) for r in read if r !== nothing]
    isempty(widths) && return nothing
    found = map(_distinct_widths(widths)) do width
        width, Any[r === nothing ? r : _day_record(r, width) for r in read]
    end
    width, days = argmax(((_, days),) -> count(!isnothing, days), found)
    held = Bool[d !== nothing for d in days]
    any(held) || return nothing
    people = Dict{Tuple{Vector{Int}, Vector{Int}, Float64}, Int}()
    for i in findall(held)
        key = (days[i].first, days[i].last, days[i].follow_up)
        people[key] = get(people, key, 0) + counts[i]
    end
    distinct = sort!(collect(keys(people)); lt = isless)
    return (;
        held, before, width, records = [_DayRecord(d...) for d in distinct],
        counts = [people[d] for d in distinct],
    )
end
# The widths, the commonest first, without repeats that only differ by rounding.
function _distinct_widths(widths)
    kept = Float64[]
    for w in sort(unique(widths); by = w -> -count(==(w), widths))
        any(≈(w), kept) || push!(kept, w)
    end
    return kept
end

# The plan of those records. `groups` are the same ones, scored one at a time.
function _planned_records(found, groups)
    (; before, records, counts, width) = found
    plan = _date_plan(before, records, counts, width)
    patterns = length(unique(map(r -> r.first .== _NO_DAY, records)))
    return _DayRecords(plan, groups, sum(counts), length(records), patterns)
end

# The laws of a tree's steps, in the order of the events they lead to.
# Generated, as recursion is not inferred for a longer tree.
@generated function _step_laws(tree)
    laws = Any[]
    _add_laws!(laws, tree, :tree)
    return :(($(laws...),))
end
function _add_laws!(laws, ::Type{T}, law) where {T}
    push!(laws, :(_as_numbers($law)))
    return nothing
end
_add_laws!(laws, ::Type{T}, law) where {T <: Shared} =
    _add_laws!(laws, fieldtype(T, :dist), :($law.dist))
function _add_laws!(
        laws, ::Type{T}, law
    ) where {T <: Union{Sequential, Parallel}}
    for (i, C) in enumerate(_child_types(T))
        _add_laws!(laws, C, :($law.components[$i]))
    end
    return nothing
end

@doc raw"""
    density_scale(law)

The width over which the density of `law` changes, or `0.0` when it is not
known.

Grouped records of dates are scored faster when every delay has one (see
[`group_records`](@ref)).
It is known for a `Gamma`, `Exponential`, `Weibull`, `LogNormal`, `Normal` and
`Uniform`, for one of these that is truncated, shifted or scaled, and for a
mixture of any of them.
Any other law gives `0.0`, and its records are scored one at a time.

Add a method for a law of your own whose density is smooth between its ends and
its `density_breaks`, and is not infinite except at zero.
Its standard deviation will do for a law with one peak and no sharp start.

# Arguments
- `law`: the delay.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.density_scale(Normal(5.0, 2.0)),
ComposedDistributions.density_scale(Beta(2.0, 3.0))

# output

(2.0, 0.0)
```

See also: [`group_records`](@ref)
"""
density_scale(law) = 0.0
const _SmoothLaw = Union{Exponential, Gamma, LogNormal, Uniform, Weibull}
density_scale(law::_SmoothLaw) = _law_scale(law)
density_scale(law::Normal) = _break_value(std(law))
density_scale(law::Truncated) = density_scale(law.untruncated)
# A density that is infinite at zero would be so at another time.
density_scale(law::Distributions.AffineDistribution) =
    iszero(law.μ) && law.σ > 0 || !_is_steep(law.ρ) ?
    _break_value(abs(law.σ)) * density_scale(law.ρ) : 0.0
density_scale(law::_Mixed) = minimum(map(density_scale, law.parts))

# Whether a plan is right for a law's step. The points in a day see a density
# that changes over `_RESOLVED` of a day or more, and they crowd to the ends of
# a day, so they see a jump after a whole number of days and a density that is
# infinite at zero.
function _is_resolved(law, width)::Bool
    density_scale(law) >= _RESOLVED * width || return false
    plain = _plain(law)
    _shortest(plain) >= 0 || return false
    # A density that is infinite at zero is not smooth on the next day either.
    first_jump = _is_steep(plain) ? 1.5 : 0.5
    whole = _over_jumps(true, plain) do so_far, edge
        n = edge / width
        so_far && _is_whole(n) && n > first_jump
    end
    # A shape close to zero has much of its mass right after the start.
    return whole && cdf(plain, _SAME_DAY * width) < _AT_ONCE
end
const _RESOLVED = 0.15
const _AT_ONCE = 0.15

# A sampler can try a delay that the plan is not right for, so the records are
# then scored one at a time. A compiled tape chooses again on every replay.
_sum_days(tree, days::_DayRecords) = _chosen_again(_sum_days_now, tree, days)
function _sum_days_now(tree, days::_DayRecords)
    _check_event_tree(tree, first(_flat_event_names(tree)))
    laws = _step_laws(tree)
    resolved = all(map(law -> _is_resolved(law, days.plan.width), laws))
    resolved || return _sum_groups(tree, days.groups)
    # How many parts a mixture has is not in its type, so the type of its score
    # is given.
    T = _score_type(typeof(tree))
    return convert(T, _score_plan(laws, days.plan))::T
end
