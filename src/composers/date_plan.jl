# Scoring records of dates that are known to a day (or any one width) from a
# plan, which is made once from the records.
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
# `_plan_gap` is the rule for that.
#
# For example, take an onset, then an admission, then a test and a death, with
# the records
#
#     onset 0, admission 2, test 3, death 9
#     onset 4, admission 6, test 7, death 13
#     onset 0, admission 1, test 2, death missing
#
# The admission has two states: "test 1 day later and death 7 later", which the
# first two records share, and "test 1 day later and no death by follow-up".
# Each has a factor for the test and one for the death. The onset has two states
# as well, each with one factor of one term: 2 days to the first state of the
# admission, or 1 day to the second. Two people are in the first state of the
# onset and one is in the second. A missing admission would give its factor a
# term for each day the admission could be.

# The points in a day. With 24 a score is within 1e-6 a record, also when all of
# a record's dates are on one day; 12 take half the time, and are not.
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

# `steps[s]` is the step that leads to event `s + 1`, and `counts[k]` how many
# people are in state `k` of the first event.
struct _DatePlan
    width::Float64
    steps::Vector{_StepDays}
    events::Vector{_EventStates}
    counts::Vector{Int}
end

# A record as whole days from its first event, and its follow-up in days, `NaN`
# without one.
struct _DayRecord
    days::Vector{Int}
    follow_up::Float64
end
const _NO_DAY = typemin(Int)

# The event each event of a tree follows, in the order of `_flat_event_names`,
# or `nothing` when some step is not one a plan holds. Read from the type.
function _events_before(::Type{T}) where {T}
    T <: Union{Sequential, Parallel} || return nothing
    before = [0]
    _add_events!(before, T, 1) === nothing && return nothing
    return before
end
# These return the event a following step starts from, `_SEVERAL` when there is
# no one such event, or `nothing` when the tree has no plan.
const _SEVERAL = 0
function _add_events!(before, ::Type{T}, from) where {T}
    from == _SEVERAL && return nothing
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
function _add_events!(before, ::Type{T}, from) where {T <: Parallel}
    from == _SEVERAL && return nothing
    for C in _child_types(T)
        _add_events!(before, C, from) === nothing && return nothing
    end
    return _SEVERAL
end

# A tree with a split after an event other than its first, which only a plan
# scores.
function _splits_later(::Type{T}) where {T}
    before = _events_before(T)
    before === nothing && return false
    return any(e -> e > 1 && count(==(e), before) > 1, before)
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

# `record` in whole days, and the width of a day, or why a plan cannot hold it.
function _day_record(
        tree::Union{Sequential, Parallel}, @nospecialize(record)
    )
    names = _flat_event_names(tree)
    row = _loose(record)
    _is_event_record(Val(names), Val(_value_names(tree)), typeof(row)) ||
        return "it does not hold the dates of the tree's events"
    size = get(row, :interval, missing)
    seen = Any[
        _event_obs(
            e, get(row, e, missing), get(row, Symbol(e, :_lower), missing),
            get(row, Symbol(e, :_upper), missing), size
        ) for e in names
    ]
    D = _follow_up(row)
    D isa Union{Nothing, Float64} || return "its `obs_time` is not a number"
    first(seen) isa _Unseen && return "its first date is missing"
    uneven = "its dates are not all windows of one width, a whole number of " *
        "them apart"
    first(seen) isa _Window{Float64} || return uneven
    start, width = first(seen).lo, first(seen).hi - first(seen).lo
    isfinite(start) && isfinite(width) || return uneven
    follow_up = D === nothing ? NaN : (D - start) / width
    isinf(follow_up) && return "its `obs_time` is infinite; leave it out"
    days = Int[]
    for (e, o) in zip(names, seen)
        day = _whole_days(o, start, width)
        day === nothing && return uneven
        push!(days, day)
        day == _NO_DAY && continue
        _check_follow_up((o,), D)
        # What follows then has a corner between the points of the day.
        day + _SAME_DAY < follow_up < day + 1 - _SAME_DAY &&
            return "its `obs_time` is part of the way through the window of " *
            "$(repr(e))"
    end
    return width, _DayRecord(days, follow_up)
end
_whole_days(::_Unseen, start, width) = _NO_DAY
_whole_days(o, start, width) = nothing
function _whole_days(o::_Window{Float64}, start, width)
    n = (o.lo - start) / width
    isfinite(n) && isfinite(o.hi) || return nothing
    same = isapprox((o.hi - o.lo) / width, 1.0; atol = _SAME_DAY)
    return same && _is_whole(n) ? round(Int, n) : nothing
end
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
    people = Int[]
    for (r, m) in zip(records, counts)
        k = _state!(parts, 1, first(r.days), r)
        k == _ENDS && continue
        append!(people, zeros(Int, max(0, k - length(people))))
        people[k] += m
    end
    return _DatePlan(width, steps, events, people)
end
# The state of event `e` on `day` in record `r`, or `_ENDS` when the record says
# nothing of what follows.
function _state!(parts, e, day, r)
    (; follow, below, known, events) = parts
    relative = [d == _NO_DAY ? d : d - day for d in r.days[below[e]]]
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
    after = filter(!=(_NO_DAY), r.days[parts.below[e]])
    on = r.days[e]
    if on == _NO_DAY && isempty(after)
        isnan(r.follow_up) && return NTuple{2, Int}[]
        return [(_place!(list.waits, place[3], r.follow_up - day), _WAITS)]
    end
    # A date before that of the event it follows has no days, and `day - 1`
    # stands for them, as it cannot happen either.
    days = on != _NO_DAY ? (on:on) : (day:minimum(after))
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
_law_scale(d::_Mixed) = minimum(map(_law_scale, d.parts))

# --- a step's matrices -------------------------------------------------------

# Every number a step gives to a score, in one vector: a matrix for each of its
# `days`, a column for each of its `last_days` and `waits`, and then the log of
# the scale of each of those. The scales keep far tails from underflowing.
function _step_values(law, width, step::_StepDays)
    # A compiled tape comes here again with other parameters.
    gap = _plan_gap(law, width)
    gap === nothing || _throw_no_plan(gap)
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
    return _run_plan_as(T, values, plan)
end
# ReverseDiff has a method of this, and Mooncake and Enzyme rules for the next.
_run_plan_as(::Type{T}, values, plan) where {T} =
    _run_plan(map(v -> convert(Vector{T}, v), values), plan)
_run_plan(values::Tuple, plan::_DatePlan) = first(_plan_score(values, plan))
function _plan_score(values, plan::_DatePlan)
    states, scales, factors, tops = _state_values(plan, values)
    weights = _DAY_RULE.weights
    means = zeros(eltype(first(values)), length(plan.counts))
    total = zero(eltype(means))
    for k in eachindex(plan.counts)
        for i in eachindex(weights)
            means[k] += weights[i] * states[1][i, k]
        end
        total += plan.counts[k] * (log(max(means[k], 0)) + scales[1][k])
    end
    return total, (; states, scales, factors, tops, means)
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
    for k in eachindex(plan.counts), i in 1:N
        back[1][i, k] = plan.counts[k] * weights[i] / means[k]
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
# form that scores one at a time, for a law the plan is not right for. A tree
# that splits `later` has none, as only a plan scores it. The numbers are
# for `show`.
struct _DayRecords{later, G <: Tuple}
    plan::_DatePlan
    groups::G
    n_people::Int
    n_distinct::Int
    n_patterns::Int
end

# The distinct records of dates in whole days among `records`, and how many
# people have each. `gaps` says why a record is not one of them, or is `nothing`
# for one that is. A table can mix widths of a day, and the commonest is taken.
_day_records(tree, records, counts) = nothing
function _day_records(
        tree::Union{Sequential, Parallel}, records, counts
    )
    before = _events_before(typeof(tree))
    before === nothing && return nothing
    found = Any[_day_record(tree, record) for record in records]
    widths = Float64[first(f) for f in found if !(f isa String)]
    width = isempty(widths) ? NaN : _commonest(widths)
    gaps = Union{Nothing, String}[
        f isa String ? f : first(f) ≈ width ? nothing :
            "its dates are known to $(first(f)), and others to $width"
            for f in found
    ]
    people = Dict{Tuple{Vector{Int}, Float64}, Int}()
    for i in findall(isnothing, gaps)
        (; days, follow_up) = last(found[i])
        key = (days, follow_up)
        people[key] = get(people, key, 0) + counts[i]
    end
    distinct = sort!(collect(keys(people)); lt = isless)
    return (;
        gaps, before, width, records = [_DayRecord(d...) for d in distinct],
        counts = [people[d] for d in distinct],
    )
end
_commonest(widths) = argmax(w -> count(≈(w), widths), unique(widths))

# The plan of those records. `groups` are the same ones, scored one at a time.
function _planned_records(tree, found, groups)
    (; before, records, counts, width) = found
    plan = _date_plan(before, records, counts, width)
    patterns = length(unique(map(r -> r.days .== _NO_DAY, records)))
    return _DayRecords{_splits_later(typeof(tree)), typeof(groups)}(
        plan, groups, sum(counts), length(records), patterns
    )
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

# Why a plan is not right for a law's step, or `nothing` when it is. The points
# in a day see a density that changes over `_RESOLVED` of a day or more, and
# they crowd to the ends of a day, so they see a jump after a whole number of
# days and a density that is infinite at zero.
function _plan_gap(law, width)
    law isa Union{Uncertain, Varying} &&
        return "has a parameter or covariate still to be set"
    _has_density(law) || return "takes whole values"
    plain = _plain(law)
    _shortest(plain) >= 0 || return "can be negative"
    steep = _is_steep(plain)
    # A density that is infinite at zero is not smooth on the next day either.
    _all_parts(plain) do part
        !_is_steep(part) || _shortest(part) == 0
    end || return "has a density that is infinite at a time other than zero"
    whole = _over_jumps(true, plain) do so_far, edge
        n = edge / width
        so_far && _is_whole(n) && n > (steep ? 1.5 : 0.5)
    end
    whole || return "has a density that jumps part of the way " *
        "through a window"
    # A shape close to zero has much of its mass right after the start.
    resolved = _law_scale(plain) >= _RESOLVED * width &&
        cdf(plain, _SAME_DAY * width) < _AT_ONCE
    return resolved ? nothing :
        "is too narrow for the windows of its dates"
end
_all_parts(f::F, law) where {F} = f(law)
_all_parts(f::F, law::_Mixed) where {F} = all(map(f, law.parts))
const _RESOLVED = 0.15
const _AT_ONCE = 0.15

function _sum_days(tree, days::_DayRecords{later}) where {later}
    laws = _step_laws(tree)
    gaps = map(law -> _plan_gap(law, days.plan.width), laws)
    if all(isnothing, gaps)
        # How many parts a mixture has is not in its type, so the type of its
        # score is given.
        T = _score_type(typeof(tree))
        return convert(T, _score_plan(laws, days.plan))::T
    end
    later && _throw_no_plan(first(filter(!isnothing, gaps)))
    return _sum_groups(tree, days.groups)
end
@noinline function _throw_no_plan(gap)
    throw(
        ArgumentError(
            "these records are scored from points within the window of " *
                "each date, and a step of the tree $gap"
        )
    )
end
@noinline function _throw_not_held(row, gap)
    throw(
        ArgumentError(
            "a tree that splits after a later event is scored for dates " *
                "known to one width, with the first of them seen; record " *
                "$row cannot be, as $gap"
        )
    )
end
