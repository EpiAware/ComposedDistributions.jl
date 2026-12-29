# The births of a child that reads the time of one of its parent's events.
#
# Given that time `c`, the child is a race or a split as any other. Its births
# are the average of that over `c`, so their density at `y` is an integral of
#
#   (density of the event at c) * (density of a birth at y, given c)
#
# plus the case in which the event never happens. The masses on lags then come
# from the same single pass as a race's.

# --- a child as a product ----------------------------------------------------

# The density of a birth is a product: the birth's own density, the survival of
# each cause that would block it, and the chance of its outcome. A law or a
# chance here can still read the event.
struct _Wins{D}
    law::D
end
struct _Waits{D}
    law::D
end
struct _Chance{P}
    p::P
end
_factor(f::_Wins, y) = pdf_ad_safe(f.law, y)
_factor(f::_Waits, y) = exp(_cause_logsurvival(f.law, y))
_factor(f::_Chance, y) = f.p
_product(::Tuple{}, y) = true
_product(fs::Tuple, y) = _factor(first(fs), y) * _product(Base.tail(fs), y)

# The chance of outcome `i` of a split whose chances read the event.
struct _ReadChance{C}
    split::C
    outcome::Int
end

# The place of the birth, `i`, is in a type because it sets the types of these.
_birth_factors(d, i) = (_Wins(_time_or_read(d)),)
function _birth_factors(c::Compete, ::Val{i}) where {i}
    return ntuple(Val(length(c.delays))) do k
        d = _time_or_read(c.delays[k])
        k == i ? _Wins(d) : _Waits(d)
    end
end
_birth_factors(c::Resolve, ::Val{i}) where {i} =
    (_Chance(c.branch_probs[i]), _Wins(_time_or_read(c.delays[i])))
_birth_factors(c::_CovariateResolve, ::Val{i}) where {i} =
    (_Chance(_ReadChance(c, i)), _Wins(_time_or_read(c.delays[i])))
# An outcome that is a tree stands for its total time, once nothing in it
# varies. A race comes here with the first step of each chain.
_time_or_read(d) = has_varying(d) ? d : _one_time(d)
_time_or_read(d::Varying) = _Read(d.f)

# A cause that is a function of the event's time. It holds the function alone,
# so that a child is plain numbers where its laws are.
struct _Read{F}
    f::F
end
# A type, such as `Dirac`, is not plain bits in a field.
struct _Makes{T} end
(::_Makes{T})(c) where {T} = T(c)
_Read(::Type{T}) where {T} = _Read(_Makes{T}())
has_varying(::_Read) = true
map_params(::G, d::_Read) where {G} = d

_reads(f::Union{_Wins, _Waits}) = has_varying(f.law)
_reads(f::_Chance) = f.p isa _ReadChance

# The time of the one event a child reads, whatever name it reads it by. The
# name is known only at run time, so a `Context` would hide the types.
struct _EventTime{C <: Real} <: AbstractContext
    time::C
end
_covariate(ctx::_EventTime, ::Symbol) = ctx.time

# Each factor at the time `c` of the event.
_factor_at(f::_Wins, c) = _Wins(_law_at(f.law, c))
_factor_at(f::_Waits, c) = _Waits(_law_at(f.law, c))
_factor_at(f::_Chance, c) = _Chance(_chance_at(f.p, c))
function _law_at(d, c)
    law = instantiate(d, _EventTime(c))
    return law isa AbstractComposedDistribution ? observed_distribution(law) :
        law
end
_law_at(d::_Read, c) = _one_time(_as_leaf(d.f(c)))
_one_time(d) = d
_one_time(d::AbstractComposedDistribution) = observed_distribution(d)
_chance_at(p, c) = p
_chance_at(p::_ReadChance, c) =
    _resolve_at(p.split, c).branch_probs[p.outcome]

# The factors that read the event, and those that do not.
_split_factors(::Tuple{}) = (), ()
function _split_factors(fs::Tuple)
    read, fixed = _split_factors(Base.tail(fs))
    f = first(fs)
    return _reads(f) ? ((f, read...), fixed) : (read, (f, fixed...))
end

# --- the parent's event ------------------------------------------------------

# The steps from birth to each event of a course, in the order of its event
# names, and the steps to where a chain goes on from.
@generated function _event_steps(course::AbstractOneOf)
    laws = [
        :((_outcome_sublaw(course, Val($i)),))
            for i in eachindex(_node_names(course))
    ]
    return :(($(laws...),))
end
_event_steps(course) = first(_steps_to(course, ()))
_steps_to(d, before) = (steps = (before..., d); ((steps,), steps))
_steps_to(d::Sequential, before) = _chain_steps_to(d.components, before)
_chain_steps_to(::Tuple{}, before) = (), before
function _chain_steps_to(steps::Tuple, before)
    here, stop = _steps_to(first(steps), before)
    later, last_stop = _chain_steps_to(Base.tail(steps), stop)
    return (here..., later...), last_stop
end
function _steps_to(d::Parallel, before)
    branches = map(b -> first(_steps_to(b, before)), d.components)
    return _joined_steps(branches...), before
end
_joined_steps() = ()
_joined_steps(a, rest...) = (a..., _joined_steps(rest...)...)

_total_law(steps::Tuple{Any}) = _one_time(only(steps))
_total_law(steps::Tuple) = convolved(map(_one_time, steps)...)

# `f` of the law of the time to the event `name`, by recursion: which event a
# child reads is known only at run time.
function _with_event(f::F, names::Tuple, steps::Tuple, name) where {F}
    first(names) === name && return f(_total_law(first(steps)))
    return _with_event(f, Base.tail(names), Base.tail(steps), name)
end
function _with_event(f::F, names::Tuple{Any}, steps::Tuple{Any}, name) where {F}
    return f(_total_law(only(steps)))
end

# The points that stand for the event's time. A time with a density has panels
# between `breaks`, with the density at the points of each. One on whole days,
# or fixed, has a point for each of its values and no panels.
struct _EventTimes{C <: Real, T <: Real}
    breaks::Vector{Float64}
    times::Matrix{C}
    masses::Matrix{T}
    never::T
    steep::Bool
end
const _NEAR_START = ntuple(k -> 0.2^k, 8)
const _EVENT_LEVELS = (0.002, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 0.9999)

function _event_times(g)
    never = 1 - occurrence_probability(g)
    at = _point_mass(g)
    at === nothing || return _on_points([at], [1 - never], never)
    if _takes_points(g)
        days = _own_numbers(_event_days(g))
        return _on_points(days, map(k -> pdf_ad_safe(g, k), days), never)
    end
    breaks = _own_numbers(_event_breaks(g))
    xs = _PANEL_POINTS.nodes
    times = [
        breaks[p] + (breaks[p + 1] - breaks[p]) * (xs[i] + 1) / 2
            for i in eachindex(xs), p in 1:(length(breaks) - 1)
    ]
    masses = map(c -> pdf_ad_safe(g, c), times)
    steep = _is_steep(g)
    steep && _steep_start!(times, masses, g, breaks)
    return _EventTimes(
        breaks, times, masses, oftype(first(masses), never), steep
    )
end
# The first panel of a law whose density is infinite at its start, on points
# that crowd there. The density at each is scaled to go with the weights of the
# points it takes the place of.
function _steep_start!(times, masses, g, breaks)
    start, width = breaks[1], breaks[2] - breaks[1]
    least = _least_gap(start, width)
    xs, ws = _root_nodes(least, width, Val(60), _PANEL_POINTS)
    for i in eachindex(xs)
        mass = pdf_ad_safe(g, start + xs[i]) * ws[i]
        # What is before the first point goes with it.
        i == 1 && (mass += cdf_ad_safe(g, start + least))
        times[i, 1] = start + xs[i]
        masses[i, 1] = mass / (width / 2 * _PANEL_POINTS.weights[i])
    end
    return nothing
end
const _PANEL_POINTS = _NARROW_RULE
function _on_points(times, masses, never)
    T = promote_type(eltype(masses), typeof(never))
    return _EventTimes(
        Float64[], reshape(times, :, 1), reshape(T.(masses), :, 1), T(never),
        false
    )
end
# A copy of what the functions below return. Enzyme takes that for constant
# memory, which cannot be kept beside numbers that are fitted.
_own_numbers(xs) = Float64[_break_value(x) for x in xs]
# These choose where to look, and carry no derivative.
@noinline function _event_days(g)
    grid, plain = _grid(g), _plain(g)
    last_day = _plain_quantile(plain, 1 - 1.0e-12)
    return Float64[
        k * grid for k in ceil(Int, minimum(plain) / grid):floor(
                Int, last_day / grid
            )
    ]
end
@noinline function _event_breaks(g)
    plain = _plain(g)
    level(p) = _plain_quantile(plain, _mass_level(plain, p))
    start, stop = _shortest(plain), level(1 - 1.0e-9)
    inside = map(level, _EVENT_LEVELS)
    parts = _part_breaks(plain, start, stop)
    _is_steep(plain) ||
        return sort!(unique!(Float64[start, inside..., parts..., stop]))
    # A density that is infinite at the start needs short panels beside it, as
    # its low quantiles are too close to the start and too far from each other.
    middle = inside[findfirst(==(0.5), _EVENT_LEVELS)]
    near = start .+ (middle - start) .* _NEAR_START
    later = filter(>=(middle), inside)
    return _within_ratio(
        sort!(unique!(Float64[start, near..., later..., parts..., stop]))
    )
end
# `breaks` with more between any two of them, past the first, whose distances
# from the start differ by more than a factor of 8. A power of that distance,
# which a steep density is close to, is then smooth on each panel.
function _within_ratio(breaks)
    start = breaks[1]
    out = breaks[1:2]
    for b in @view breaks[3:end]
        last_gap, gap = out[end] - start, b - start
        n = ceil(Int, log(gap / last_gap) / log(8.0))
        for k in 1:(n - 1)
            push!(out, start + last_gap * (gap / last_gap)^(k / n))
        end
        push!(out, b)
    end
    return out
end
# The breaks for each part of a mixture, which its quantiles say little of, and
# for a law that is narrow beside how far it is from `start`.
function _part_breaks(plain, start, stop)
    parts = _law_parts(plain)
    far = any(((centre, scale),) -> centre - start > 16 * scale, parts)
    length(parts) > 1 || far || return Float64[]
    return filter!(b -> start < b < stop, _law_points(plain, 5))
end

# --- an event not seen by a time ---------------------------------------------

# The points for an event's time `t > from`, and the chance that it never
# happens, for an event not seen by `from`. Their masses are the event's
# density, not divided by the chance it had not happened by then, so an average
# over them is the joint chance of what was seen and what follows. The breaks
# are plain numbers; the first panel starts at `from`, which can carry a
# derivative, as the points in it then do.
struct _EventsAfter{S <: Real, L, E <: _EventTimes}
    start::S
    law::L
    times::E
end
function _event_times_after(g, from::Real)
    never = 1 - occurrence_probability(g)
    at = _point_mass(g)
    if at !== nothing || _takes_points(g)
        points = at === nothing ? _own_numbers(_event_days(g)) : [at]
        kept = filter(c -> _break_value(c) > _break_value(from), points)
        masses = at === nothing ? map(c -> pdf_ad_safe(g, c), kept) :
            fill(1 - never, length(kept))
        return _EventsAfter(from, g, _on_points(kept, masses, never))
    end
    breaks = _own_numbers(_event_breaks_after(g, _break_value(from)))
    xs = _PANEL_POINTS.nodes
    lows = [
        p == 1 ? from + zero(breaks[1]) : oftype(from + 0.0, breaks[p])
            for p in 1:(length(breaks) - 1)
    ]
    times = [
        lows[p] + (breaks[p + 1] - lows[p]) * (xs[i] + 1) / 2
            for i in eachindex(xs), p in 1:(length(breaks) - 1)
    ]
    masses = map(c -> pdf_ad_safe(g, c), times)
    steep = breaks[1] == _shortest(_plain(g)) && _is_steep(g)
    steep && _steep_start!(times, masses, g, breaks)
    # Not the type of `masses`, which is not known where no time is left.
    T = _score_type(Tuple{typeof(g), typeof(from)})
    return _EventsAfter(
        from, g,
        _EventTimes(
            breaks, times, convert(Matrix{T}, masses), convert(T, never), steep
        )
    )
end
# Called with the points of an average and where what reads the event starts and
# ends, from the event. A compiled ReverseDiff tape keeps the points, so its
# extension checks on each replay that they still serve.
_watch_points(::Type, after, offsets) = nothing
# The breaks past `from`, by the quantiles of what is left of the law there.
@noinline function _event_breaks_after(g, from::Float64)
    plain = _plain(g)
    from <= _shortest(plain) && return _event_breaks(g)
    # What is left of the law past `from`, without the chance it never
    # happens; the tail is found from the top when it always happens, which
    # keeps its far end.
    occurs = occurrence_probability(plain)
    left = occurs == 1 ? ccdf(plain, from) : occurs - cdf(plain, from)
    left > 0 || return [from]
    level(q) = occurs == 1 ?
        _plain_quantile(plain, left * q, Distributions.cquantile) :
        _plain_quantile(plain, occurs - left * q)
    inside = map(p -> level(1 - p), _EVENT_LEVELS)
    stop = level(1.0e-9)
    # A density that is infinite at its start is still steep just past it.
    near = _is_steep(plain) ? from .+ (level(0.5) - from) .* _NEAR_START : ()
    parts = _part_breaks(plain, from, stop)
    later = Float64[near..., inside..., parts..., stop]
    sort!(unique!(filter!(b -> b > from, later)))
    return vcat(from, later)
end

# The log of the average of `exp(log_factor(t, args...))` over the times of an
# event not seen by `after.start`, with the chance that it never happens at
# `t = Inf`. The `args` are passed on rather than held in a closure, so that a
# backend can tell what is data from what is fitted. A panel is cut at each of
# `cuts` inside it, where what reads the event can start or stop, and its
# points crowd towards the cut from below. The largest term is taken out as a
# plain number before the sum.
@inline function _log_average(
        log_factor::F, after::_EventsAfter, cuts, args::Vararg{Any, N}
    ) where {F, N}
    logs = _average_logs(log_factor, after, cuts, args...)
    never = after.times.never
    missed = _break_value(never) > 0 ?
        log(never) + log_factor(Inf, args...) : oftype(log(never), -Inf)
    T = promote_type(typeof(missed), eltype(logs))
    top = max(_break_value(missed), maximum(_break_value, logs; init = -Inf))
    isfinite(top) || return convert(T, -Inf)
    # A term that is impossible is left out, as the derivative of
    # `exp(-Inf - top)` can be `NaN`.
    total = _term(missed, top) + sum(l -> _term(l, top), logs; init = 0.0)
    return top + log(total)
end
_term(l, top) = isfinite(_break_value(l)) ? exp(l - top) : zero(l)
@inline function _average_logs(
        log_factor::F, after, cuts, args::Vararg{Any, N}
    ) where {F, N}
    (; start, law, times) = after
    breaks = times.breaks
    # No time past `start` is left, as far into a tail: only the chance that
    # the event never happens.
    if isempty(times.times)
        L = typeof(log(one(eltype(times.masses))) + log_factor(start, args...))
        return L[]
    end
    if isempty(breaks)
        return [
            _log_chance_of(m) + log_factor(c, args...)
                for (c, m) in zip(times.times, times.masses)
        ]
    end
    logs = typeof(
        log(times.masses[1]) + log_factor(times.times[1], args...)
    )[]
    for p in 1:(length(breaks) - 1)
        lo = p == 1 ? start : oftype(start + 0.0, breaks[p])
        hi = breaks[p + 1]
        inside = _cuts_in(cuts, _break_value(lo), hi)
        if isempty(inside)
            width = hi - lo
            for i in axes(times.times, 1)
                c = times.times[i, p]
                push!(
                    logs, _log_chance_of(
                        width / 2 * _PANEL_POINTS.weights[i] *
                            times.masses[i, p]
                    ) + log_factor(c, args...)
                )
            end
        else
            from = lo
            for to in (inside..., hi)
                if times.steep && p == 1 && from == start
                    half = (to - from) / 2
                    _logs_from!(logs, from, 1, half, law, log_factor, args...)
                    from += half
                end
                width = to - from
                if to < hi && _rises_to(to, width, log_factor, args...)
                    _logs_from!(logs, to, -1, width, law, log_factor, args...)
                else
                    for (gap, w) in zip(_CUT_GAPS...)
                        c = to - width * gap
                        push!(
                            logs, _log_chance_of(
                                width * w * pdf_ad_safe(law, c)
                            ) + log_factor(c, args...)
                        )
                    end
                end
                from = oftype(from, to)
            end
        end
    end
    return logs
end
# Whether the factor goes to infinity just before `cut`, as where a birth's
# density is infinite at its start.
@inline function _rises_to(
        cut, width, log_factor::F, args::Vararg{Any, N}
    ) where {F, N}
    least = _least_gap(cut, width)
    near = _break_value(log_factor(cut - least, args...))
    next = _break_value(log_factor(cut - 2least, args...))
    return isfinite(near) && isfinite(next) && near - next > 1.0e-3
end
# The logs of the terms over the times within `width` of `place`, after it or,
# with `side = -1`, before it, by the rules of `_over_power`.
@inline function _logs_from!(
        logs, place, side, width, law, log_factor::F, args::Vararg{Any, N}
    ) where {F, N}
    least = _least_gap(place, width)
    _break_value(width) > least || return nothing
    near = _log_beside(place + side * least, law, log_factor, args...)
    next = _log_beside(place + side * 2least, law, log_factor, args...)
    isfinite(_break_value(near)) && isfinite(_break_value(next)) &&
        push!(logs, near + log(least) - log(1 + (next - near) / log(2)))
    for (lo, hi, power) in _power_panels(oftype(width, least), width)
        hi > lo || continue
        for (x, w) in zip(_root_nodes(lo, hi, power, _PANEL_RULE)...)
            c = place + side * x
            push!(logs, log(w) + _log_beside(c, law, log_factor, args...))
        end
    end
    return nothing
end
@inline _log_beside(c, law, log_factor::F, args::Vararg{Any, N}) where {F, N} =
    _log_chance_of(pdf_ad_safe(law, c)) + log_factor(c, args...)
# The cuts strictly inside `(lo, hi)`, in order.
function _cuts_in(cuts, lo, hi)
    inside = [c for c in cuts if lo < _break_value(c) < hi]
    return sort!(inside, by = _break_value)
end

# --- the average -------------------------------------------------------------

# A child's births, averaged over the time of a parent's event, whose law is
# `event`.
struct _ParentAverage{F <: Tuple, G}
    factors::F
    event::G
end
map_params(g::G, d::_Wins) where {G} = _Wins(map_params(g, d.law))
map_params(g::G, d::_Waits) where {G} = _Waits(map_params(g, d.law))
map_params(g::G, d::_Chance) where {G} = _Chance(g(d.p))
map_params(g::G, d::_Chance{<:_ReadChance}) where {G} =
    _Chance(_ReadChance(map_params(g, d.p.split), d.p.outcome))
map_params(g::G, d::_ParentAverage) where {G} = _ParentAverage(
    map(f -> map_params(g, f), d.factors), map_params(g, d.event)
)

occurrence_probability(d::_OutcomeLaw) = d.p * occurrence_probability(d.dist)
quantile(d::_OutcomeLaw, p::Real) = quantile(d.dist, p / d.p)

# How far a law's `edge` is from the time `c` it was read at, when it moves one
# for one with that time, as a cause at the event does. Otherwise `NaN`: an edge
# that stays put is no reason to split the times.
function _offset(edge::F, low, high, c, d) where {F}
    a, b = edge(low), edge(high)
    moves = isfinite(_break_value(a)) &&
        abs(_break_value(b - a) - (d - c)) <= 1.0e-9 * max(1.0, abs(d))
    return moves ? a - c : oftype(a - c, NaN)
end
_edge_offsets(low::_Chance, high, c, d) = ()
function _edge_offsets(low, high, c, d)
    return (
        _offset(_shortest, low.law, high.law, c, d),
        _offset(_longest, low.law, high.law, c, d),
    )
end
_all_offsets(::Tuple{}, ::Tuple{}, c, d) = ()
function _all_offsets(low::Tuple, high::Tuple, c, d)
    return (
        _edge_offsets(first(low), first(high), c, d)...,
        _all_offsets(Base.tail(low), Base.tail(high), c, d)...,
    )
end

# How far the points of a birth's law are from the event's time, when the law
# moves with the event and is narrow beside the event's.
@noinline function _moving_points(low, high, c, d, event)
    # From plain numbers, as in `_factor_scale`.
    first, second = _plain(low), _plain(high)
    2 * _law_scale(first) < _law_scale(_plain(event)) || return Float64[]
    before, after = _law_points(first, 5), _law_points(second, 5)
    length(before) == length(after) || return Float64[]
    moves(a, b) = abs((b - a) - (d - c)) <= 1.0e-9 * max(1.0, abs(d))
    return Float64[a - c for (a, b) in zip(before, after) if moves(a, b)]
end

_factor_scale(f::_Chance) = Inf
# From plain numbers: a moment on a ReverseDiff tape can have an infinite
# derivative, which makes every gradient `NaN` even though none is used.
_factor_scale(f) = (s = _law_scale(_plain(f.law)); s > 0 ? s : Inf)
_factor_edges(f::_Chance) = ()
_factor_edges(f) = _cause_edges(f.law)
_waiting_laws(f::_Waits) = (f.law,)
_waiting_laws(f) = ()
# The birth's own law, and the factors without it.
_birth_law(fs::Tuple) = _birth_law(first(fs), Base.tail(fs))
_birth_law(f::_Wins, rest) = f.law
_birth_law(f, rest) = _birth_law(rest)
_without_birth(::Tuple{}) = ()
_without_birth(fs::Tuple) =
    first(fs) isa _Wins ? Base.tail(fs) :
    (first(fs), _without_birth(Base.tail(fs))...)

_given(reading, c) = map(f -> _factor_at(f, c), reading)

# What places the panels, as for a race: an edge that moves with the event is
# put where the event can start.
function _cause_panels(Y::_ParentAverage)
    reading, fixed = _split_factors(Y.factors)
    event = _event_times(Y.event)
    c = _break_value(event.times[(end + 1) ÷ 2])
    d = c + max(1.0, abs(c))
    low, high = _given(reading, c), _given(reading, d)
    births = _birth_law((low..., fixed...))
    later = _birth_law((high..., fixed...))
    offsets = _all_offsets(low, high, c, d)
    narrow = _own_numbers(_moving_points(births, later, c, d, Y.event))
    lag = _offset(_shortest, births, later, c, d)
    first_event = _shortest(Y.event)
    missed = _missed_start(Y, reading, fixed, event)
    exact = _point_mass(births) !== nothing
    earliest, together = _birth_starts(reading, fixed, event, lag, exact)
    exact && !(together && missed == Inf) && _reads_birth(reading) &&
        _throw_not_with_event()
    # Births that start at some other function of the event's time can start
    # anywhere after zero, or before it, which is refused.
    start = together ? first_event + lag :
        _reads_birth(reading) ? oftype(first_event + lag, min(earliest, 0)) :
        oftype(first_event + lag, earliest)
    # Just past the start, `earliest` would cut its panel next to the start.
    edges = (
        first_event, map(o -> first_event + o, offsets)..., missed,
        together ? start : oftype(start, earliest),
        _flatten_edges(map(_factor_edges, fixed)...)...,
    )
    T = promote_type(
        eltype(event.masses), _product_type(low, Float64(c)),
        _product_type(fixed, Float64(c))
    )
    return (;
        reading, fixed, event, offsets, narrow, lag, births, exact, edges,
        shortest = missed < start ? oftype(start, missed) : start,
        longest = _reads_birth(reading) ? Inf : _longest(births),
        steep = _is_steep(exact ? Y.event : births), none = zero(T),
        scale = min(
            _law_scale(_plain(Y.event)),
            minimum(map(_factor_scale, (low..., fixed...)))
        ),
        jumping = _flatten_edges(map(_waiting_laws, fixed)...),
        shift = zero(lag),
    )
end
# The number a product is. A mixture of different families does not say, so one
# is worked out.
function _product_type(factors, t)
    T = Base.promote_op(_product, typeof(factors), typeof(t))
    return isconcretetype(T) ? T : typeof(_product(factors, t))
end
_reads_birth(reading) = any(f -> f isa _Wins, reading)
# The first time a birth can come over all the event's times, and whether it is
# always `lag` after the event. Two times cannot tell that: births may start
# with the event only once it is late enough.
function _birth_starts(reading, fixed, event, lag, exact)
    earliest, together = Inf, _reads_birth(reading)
    for c in event.times
        births = _birth_law((_given(reading, _break_value(c))..., fixed...))
        start = _break_value(_shortest(births))
        gap = start - _break_value(c) - _break_value(lag)
        together &= abs(gap) <= 1.0e-9 * max(1.0, abs(start))
        together &= (_point_mass(births) !== nothing) == exact
        earliest = min(earliest, start)
    end
    return earliest, together
end
# Where births can start when the event never happens.
function _missed_start(Y, reading, fixed, event)
    _reads_birth(reading) && _break_value(event.never) > 0 || return Inf
    births = _birth_law(_given(reading, Inf))
    at = _point_mass(births)
    return at === nothing ? _shortest(births) : at
end
_mass_none(Y::_ParentAverage, at, a, b) = zero(
    promote_type(typeof(at.none), typeof(a), typeof(b))
)

function _cause_density(Y::_ParentAverage, at, y)
    if at.exact
        # Here `y` is the event's own time, and births are `at.lag` after it.
        birth = y + at.lag
        rest = _given(_without_birth(at.reading), y)
        return _product(at.fixed, birth) * pdf_ad_safe(Y.event, y) *
            _product(rest, birth)
    end
    return _product(at.fixed, y) * _averaged(Y, at, y)
end

# The factors that read the event, at `y`, averaged over the event's time.
function _averaged(Y, at, y)
    (; event, reading, none) = at
    given(c) = _product(_given(reading, c), y)
    total = none
    _break_value(event.never) > 0 && (total += event.never * given(Inf))
    if isempty(event.breaks)
        for (c, mass) in zip(event.times, event.masses)
            total += mass * given(c)
        end
        return total
    end
    for p in 1:(length(event.breaks) - 1)
        lo, hi = event.breaks[p], event.breaks[p + 1]
        split = _next_split(at, y, lo, hi)
        births_start = y - at.lag
        if at.steep && hi <= _break_value(births_start) < 2hi - lo
            total += _before_cut(given, Y, at, births_start, p, none)
        elseif _break_value(split) >= hi
            for i in axes(event.times, 1)
                total += (hi - lo) / 2 * _PANEL_POINTS.weights[i] *
                    event.masses[i, p] * given(event.times[i, p])
            end
        else
            total += _split_panel(given, Y, at, y, p, none)
        end
    end
    return total
end

# The first time in `(lo, hi)` where the child changes at `y`, or where its
# narrow birth law does, or `hi`.
function _next_split(at, y, lo, hi)
    split = _next_split(at.offsets, y, lo, hi)
    for o in at.narrow
        c = _break_value(y) - _break_value(o)
        lo < c < _break_value(split) && (split = oftype(split, c))
    end
    return split
end
_next_split(::Tuple{}, y, lo, hi) = hi
function _next_split(offsets::Tuple, y, lo, hi)
    c = y - first(offsets)
    later = _next_split(Base.tail(offsets), y, lo, hi)
    inside = lo < _break_value(c) < _break_value(later)
    return inside ? promote(c, later)[1] : promote(c, later)[2]
end

# A panel cut where the child changes. A birth's density can start there, so
# the points crowd towards each cut from below.
@noinline function _split_panel(given::F, Y, at, y, p, none) where {F}
    lo, hi = at.event.breaks[p], at.event.breaks[p + 1]
    total, from = none, lo + zero(none)
    while _break_value(from) < hi
        to = oftype(from, _next_split(at, y, _break_value(from), hi))
        early, from = _steep_part(given, Y, at, from, to, p, none)
        total += early + _towards(given, Y, at, y, to, from, to, p, none)
        from = to
    end
    return total
end
# A panel a little before the cut at which births start, where their density is
# infinite.
@noinline function _before_cut(given::F, Y, at, cut, p, none) where {F}
    lo, hi = at.event.breaks[p], at.event.breaks[p + 1]
    early, from = _steep_part(given, Y, at, oftype(cut, lo), hi, p, none)
    return early + _towards(
        given, Y, at, cut + at.lag, cut, from, oftype(cut, hi), p, none
    )
end
# The half of `[from, to]` next to the start of an event whose density is
# infinite there, and where the rest begins.
function _steep_part(given::F, Y, at, from, to, p, none) where {F}
    at.event.steep && p == 1 || return none, from
    start, mid = at.event.breaks[1], (from + to) / 2
    f(x) = pdf_ad_safe(Y.event, start + x) * given(start + x)
    return none + _over_power(f, from - start, mid - start, start), mid
end
# The integral over times in `[from, to]`, by how long before `cut` each is.
function _towards(given::F, Y, at, y, cut, from, to, p, none) where {F}
    function f(gap)
        c = cut - gap
        density = at.event.steep && p == 1 ? pdf_ad_safe(Y.event, c) :
            _event_density(at.event, p, c)
        return density * given(c)
    end
    at.steep && _is_start(at, y, cut) &&
        return none + _over_power(f, cut - to, cut - from, cut)
    gaps, ws = _CUT_GAPS
    width, total = to - from, none
    for (gap, w) in zip(gaps, ws)
        total += width * w * f(width * gap)
    end
    return total
end

# Whether births at `y` start with an event at `cut`.
_is_start(at, y, cut) = abs(_break_value(y - at.lag - cut)) <=
    1.0e-12 * max(1.0, abs(_break_value(y)))

# The integral of `f` over `[from, to]`, where `f(x)` goes as a power of `x`
# next to zero. A small `x` is lost when it is added to `place`, so the part
# next to zero comes from the power itself, found from two values of `f`.
function _over_power(f::F, from, to, place) where {F}
    least = _least_gap(place, to)
    total = zero(to * f(to))
    if _break_value(from) < least
        near, next = f(least), f(2least)
        _break_value(near) > 0 && _break_value(next) > 0 &&
            (total += near * least / (1 + log2(next / near)))
        from = oftype(to, least)
    end
    for (a, b, power) in _power_panels(from, to)
        b > a || continue
        xs, ws = _root_nodes(a, b, power, _PANEL_RULE)
        for (x, w) in zip(xs, ws)
            total += w * f(x)
        end
    end
    return total
end
const _LEAST_GAP = 1.0e-9
_least_gap(place, width) =
    _LEAST_GAP * max(abs(_break_value(place)), _break_value(width))
function _power_panels(from, to)
    middle = max(from, to / 1024)
    return (from, middle, Val(30)), (middle, to, Val(6))
end

# How far below a cut each point is, on an interval of length one.
const _CUT_GAPS = _root_nodes(0.0, 1.0, Val(6), _NARROW_NEAR_RULE)

# The event's density between the points of panel `p`, by interpolation, since
# it can be an integral of its own.
function _event_density(event, p, c)
    lo, hi = event.breaks[p], event.breaks[p + 1]
    z = (2c - lo - hi) / (hi - lo)
    top, bottom = zero(z * event.masses[1]), zero(z)
    for (i, x) in enumerate(_PANEL_POINTS.nodes)
        _break_value(z) == x && return oftype(top, event.masses[i, p])
        r = _BARYCENTRIC[i] / (z - x)
        top += r * event.masses[i, p]
        bottom += r
    end
    return top / bottom
end
const _BARYCENTRIC = let x = _PANEL_POINTS.nodes
    ntuple(j -> prod(1 / (x[j] - x[k]) for k in eachindex(x) if k != j), 8)
end

# --- masses on lags ----------------------------------------------------------

# The masses of a child's births on lags of width `w`, averaged over the event
# `event` of its parent's course.
function _parent_masses(child, i, course, event, w, lags)
    factors = _birth_factors(child, i)
    return _with_event(_course_events(course), _event_steps(course), event) do g
        Y = _ParentAverage(factors, g)
        # One step for a reverse pass, which would otherwise record every point.
        return EpiAwareADTools.forward_differentiated(
            _masses_on_lags, Y, w, lags
        )
    end
end
function _masses_on_lags(Y::_ParentAverage, w, lags)
    at = _cause_panels(Y)
    _check_births(at)
    at.exact || return _split_on_lags(Y, at, w, lags)
    # Births at fixed times: at one time whatever the event, or at a fixed time
    # after an event that is on points itself.
    if !_reads_birth(at.reading)
        point = _point_mass(at.births)
        mass = _product(_without_birth(at.fixed), point) *
            _averaged(Y, at, point)
        return [_on_lag(point, w, l) * mass for l in 0:(lags - 1)]
    end
    isempty(at.event.breaks) ||
        return _split_on_lags(Y, _by_event(at), w, lags)
    kernel = zeros(typeof(at.none + at.lag), lags)
    rest = _without_birth(at.reading)
    for (c, mass) in zip(at.event.times, at.event.masses)
        y = c + at.lag
        wins = mass * _product(_given(rest, c), y) * _product(at.fixed, y)
        for l in 0:(lags - 1)
            kernel[l + 1] += _on_lag(y, w, l) * wins
        end
    end
    return kernel
end
# The panels of births at a fixed time after the event, by the event's own time.
# The difference of the two would be lost to rounding where the event's density
# is infinite.
function _by_event(at)
    before(x) = x - at.lag
    return merge(
        at, (;
            shortest = before(at.shortest), longest = before(at.longest),
            edges = map(before, at.edges), shift = at.lag,
        )
    )
end
# The share of starts on a lag that put a time `y` later on lag `l`.
_on_lag(y, w, l) = _overlap(y, w, (l + 1) * w, l * w) / w

function _check_births(at)
    _break_value(at.shortest) < 0 && throw(
        ArgumentError(
            "a birth cannot come before its parent's, and this child's can " *
                "start at $(_break_value(at.shortest)); truncate it at zero"
        )
    )
    _has_no_density(at.births) && throw(
        ArgumentError(
            "a birth on whole days cannot be averaged over its parent's " *
                "event; use a delay with a density"
        )
    )
    return nothing
end
@noinline function _throw_not_with_event()
    throw(
        ArgumentError(
            "a birth at a fixed time that reads its parent's event has to " *
                "move one for one with it, as `t -> Dirac(t + 1)` does"
        )
    )
end
