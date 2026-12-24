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

_birth_factors(d, i) = (_Wins(_time_or_read(d)),)
function _birth_factors(c::Compete, i)
    return ntuple(Val(length(c.delays))) do k
        d = _time_or_read(c.delays[k])
        k == i ? _Wins(d) : _Waits(d)
    end
end
_birth_factors(c::Resolve, i) =
    (_Chance(c.branch_probs[i]), _Wins(_time_or_read(c.delays[i])))
_birth_factors(c::_CovariateResolve, i) =
    (_Chance(_ReadChance(c, i)), _Wins(_time_or_read(c.delays[i])))
# A cause that is a tree stands for its total time, once nothing in it varies.
_time_or_read(d) = has_varying(d) ? d : _one_time(d)

_reads(f::Union{_Wins, _Waits}) = has_varying(f.law)
_reads(f::_Chance) = f.p isa _ReadChance

# Each factor at the time `c` of the event `name`.
_factor_at(f::_Wins, name, c) = _Wins(_law_at(f.law, name, c))
_factor_at(f::_Waits, name, c) = _Waits(_law_at(f.law, name, c))
_factor_at(f::_Chance, name, c) = _Chance(_chance_at(f.p, name, c))
function _law_at(d, name, c)
    law = instantiate(d, Context(NamedTuple{(name,)}((c,))))
    return law isa AbstractComposedDistribution ? observed_distribution(law) :
        law
end
_law_at(d::Varying, name, c) = _one_time(d.f(c))
_one_time(d) = d
_one_time(d::AbstractComposedDistribution) = observed_distribution(d)
_chance_at(p, name, c) = p
_chance_at(p::_ReadChance, name, c) =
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
_event_steps(course::AbstractOneOf) = ntuple(
    i -> (_outcome_sublaw(course, Val(i)),), Val(length(course.delays))
)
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
end
const _EVENT_LEVELS = (0.002, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 0.9999)

function _event_times(g)
    never = 1 - occurrence_probability(g)
    at = _point_mass(g)
    at === nothing || return _on_points([at], [1 - never], never)
    if _takes_points(g)
        days = _event_days(g)
        return _on_points(days, map(k -> pdf_ad_safe(g, k), days), never)
    end
    breaks = _event_breaks(g)
    xs = _PANEL_POINTS.nodes
    times = [
        breaks[p] + (breaks[p + 1] - breaks[p]) * (xs[i] + 1) / 2
            for i in eachindex(xs), p in 1:(length(breaks) - 1)
    ]
    masses = map(c -> pdf_ad_safe(g, c), times)
    return _EventTimes(breaks, times, masses, oftype(first(masses), never))
end
const _PANEL_POINTS = _NARROW_RULE
function _on_points(times, masses, never)
    T = promote_type(eltype(masses), typeof(never))
    return _EventTimes(
        Float64[], reshape(times, :, 1), reshape(T.(masses), :, 1), T(never)
    )
end
# These choose where to look, and carry no derivative.
@noinline function _event_days(g)
    grid, plain = _grid(g), _plain(g)
    last_day = quantile(plain, 1 - 1.0e-12)
    return Float64[
        k * grid for k in ceil(Int, minimum(plain) / grid):floor(
                Int, last_day / grid
            )
    ]
end
@noinline function _event_breaks(g)
    plain = _plain(g)
    level(p) = Float64(quantile(plain, _mass_level(plain, p)))
    ends = (_shortest(plain), level(1 - 1.0e-9))
    inside = map(level, _EVENT_LEVELS)
    return sort!(unique!(Float64[ends..., inside...]))
end

# --- the average -------------------------------------------------------------

# A child's births, averaged over the time of the parent's event `name`, whose
# law is `event`.
struct _ParentAverage{F <: Tuple, G}
    factors::F
    name::Symbol
    event::G
end
map_params(g::G, d::_Wins) where {G} = _Wins(map_params(g, d.law))
map_params(g::G, d::_Waits) where {G} = _Waits(map_params(g, d.law))
map_params(g::G, d::_Chance) where {G} = _Chance(g(d.p))
map_params(g::G, d::_Chance{<:_ReadChance}) where {G} =
    _Chance(_ReadChance(map_params(g, d.p.split), d.p.outcome))
map_params(g::G, d::_ParentAverage) where {G} = _ParentAverage(
    map(f -> map_params(g, f), d.factors), d.name, map_params(g, d.event)
)

_occurs(d) = occurrence_probability(d)
_occurs(d::_OutcomeLaw) = d.p * _occurs(d.dist)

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

_factor_scale(f::_Chance) = Inf
_factor_scale(f) = (s = _law_scale(f.law); s > 0 ? s : Inf)
_factor_edges(f::_Chance) = ()
_factor_edges(f) = _cause_edges(f.law)
_factor_law(f::_Chance) = ()
_factor_law(f) = (f.law,)
_birth_law(fs::Tuple) = _birth_law(first(fs), Base.tail(fs))
_birth_law(f::_Wins, rest) = f.law
_birth_law(f, rest) = _birth_law(rest)

# What places the panels: as for a race, with the edges that move with the
# event put where the event can start.
function _cause_panels(Y::_ParentAverage)
    reading, fixed = _split_factors(Y.factors)
    event = _event_times(Y.event)
    spread = length(event.times) > 1
    c = _break_value(event.times[(end + 1) ÷ 2])
    d = spread ? _break_value(event.times[end]) : c + 1
    given(t) = map(f -> _factor_at(f, Y.name, t), reading)
    low, high = given(c), given(d)
    whole = (low..., fixed...)
    births = _birth_law(whole)
    offsets = _all_offsets(low, high, c, d)
    # A birth at a fixed time from the event has no density of its own.
    exact = _point_mass(births) !== nothing
    lag = exact ? _birth_offset(low, high, c, d) : first((offsets..., NaN))
    first_event = _shortest(Y.event)
    moved = map(o -> first_event + o, offsets)
    fixed_edges = _flatten_edges(map(_factor_edges, fixed)...)
    edges = (first_event, moved..., fixed_edges..., _missed_edges(Y, event)...)
    shortest = _first_birth(births, _shortest(births), edges, event)
    return (;
        reading, fixed, event, offsets, exact, lag, shortest, edges,
        longest = Inf, steep = _is_steep(exact ? Y.event : births),
        scale = min(_law_scale(Y.event), minimum(map(_factor_scale, whole))),
        jumping = _flatten_edges(map(_factor_law, fixed)...),
    )
end
