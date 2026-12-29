# Event-time records for a chain: a record keyed by the chain's event names
# (`event_names(chain)`), not by its steps. Each event is an exact time, a
# window `[e_lower, e_upper)`, or `missing`; the reserved `interval` turns every
# exact time into the window `[t, t + interval)`, and `obs_time` is the record's
# follow-up time.
#
# The likelihood is built from the observed events (the anchors). A windowed
# anchor's time is integrated over its window, with the first anchor's time
# uniform on its window, and an event missing between two anchors is integrated
# over all the times it could have been. After the last anchor, a record with a
# follow-up time adds the probability that the next event had not happened by
# then. Each anchor passes a message back to the one before it: a number for an
# exact anchor, values on Gauss-Legendre nodes for a windowed one; the common
# cases use closed-form cdf differences instead.
#
# A record's shape (which events are exact, windowed or missing, and whether it
# carries `interval` or `obs_time`) is read from its field names and types, so
# every step below dispatches on concrete observation types: the scorer is
# type-stable and does no string work on the differentiated path.

# One event's observation.
struct _Unseen end
struct _Exact{T}
    t::T
end
# `mesh` holds the nodes a window is integrated on and their weights, or
# `nothing` until they are placed (see event_mesh.jl).
struct _Window{T, M}
    lo::T
    hi::T
    mesh::M
end
_Window(lo, hi) = _Window(promote(lo, hi)..., nothing)
const _Anchor = Union{_Exact, _Window}
_start(o::_Exact) = o.t
_start(o::_Window) = o.lo

# --- reading a record --------------------------------------------------------

# The observation of each event in `E`, in order, read from `row`. Which fields
# exist is settled from the record's type when the method is compiled; the
# values are read at run time.
@generated function _event_observations(
        ::Val{E}, row::NamedTuple{K}
    ) where {E, K}
    width = :interval in K ? :(row.interval) : :(missing)
    exprs = map(E) do e
        lk = Symbol(e, :_lower)
        uk = Symbol(e, :_upper)
        v = e in K ? :(row.$e) : :(missing)
        lo = lk in K ? :(row.$lk) : :(missing)
        hi = uk in K ? :(row.$uk) : :(missing)
        :(_event_obs($(QuoteNode(e)), $v, $lo, $hi, $width))
    end
    return :(($(exprs...),))
end

_event_obs(e, v, ::Missing, ::Missing, width) = _value_obs(v, width)
_event_obs(e, v, lo::Real, hi::Real, width) = _window_obs(e, v, lo, hi)
_event_obs(e, v, lo, hi, width) = _throw_half_window(e)

# A time as a `Float64`, or as the AD number it is when it is being fitted.
_as_time(t::Union{AbstractFloat, Integer, Rational}) = Float64(t)
_as_time(t::Real) = float(t)

_value_obs(::Missing, width) = _Unseen()
_value_obs(v::Real, ::Missing) = _Exact(_as_time(v))
function _value_obs(v::Real, width::Real)
    width > 0 || _throw_bad_interval(width)
    t = _as_time(v)
    return _Window(t, t + _as_time(width))
end

function _window_obs(e, v, lo::Real, hi::Real)
    lo < hi || _throw_empty_window(e, lo, hi)
    v === missing || lo <= v < hi || _throw_outside_window(e, v, lo, hi)
    return _Window(_as_time(lo), _as_time(hi))
end

@noinline function _throw_half_window(e)
    throw(
        ArgumentError(
            "event $(repr(e)) has only one window bound; give both " *
                "$(repr(Symbol(e, :_lower))) and $(repr(Symbol(e, :_upper)))"
        )
    )
end
@noinline function _throw_bad_interval(width)
    throw(ArgumentError("the record's interval must be positive; got $width"))
end
@noinline function _throw_empty_window(e, lo, hi)
    throw(ArgumentError("event $(repr(e)) has an empty window [$lo, $hi)"))
end
@noinline function _throw_outside_window(e, v, lo, hi)
    throw(
        ArgumentError(
            "event $(repr(e)) is observed at $v, outside its window [$lo, $hi)"
        )
    )
end

# The record's follow-up time, or `nothing`.
function _follow_up(row::NamedTuple{K}) where {K}
    return :obs_time in K ? _time_or_nothing(row.obs_time) : nothing
end
_time_or_nothing(::Missing) = nothing
_time_or_nothing(t::Real) = _as_time(t)

# Every anchor must start by the follow-up time.
_check_follow_up(obs::Tuple, ::Nothing) = nothing
function _check_follow_up(obs::Tuple, D::Real)
    foreach(obs) do o
        o isa _Unseen && return nothing
        _break_value(_start(o)) <= _break_value(D) ||
            _throw_after_follow_up(_start(o), D)
        return nothing
    end
    return nothing
end
# A window with no upper end stops at the follow-up time, by which every
# observed event had happened. The first observed event is uniform on its
# window, which needs both ends.
function _close_windows(obs::Tuple, D)
    _check_first_window(obs)
    return map(o -> _close_window(o, D), obs)
end
_close_window(o, D) = o
function _close_window(o::_Window{<:Any, Nothing}, D::Real)
    return isinf(o.hi) ? _Window(o.lo, D) : o
end
# The windows after the first, each cut to where the events seen before and
# after it leave a time for it, so that no nodes are spent on times with no
# chance. The first keeps its length, which its own time is uniform on. The
# events of a `fork` all come after the last of `obs`.
function _cut_windows(obs::Tuple, steps::Tuple, fork)
    links = (steps..., _fork_branches(fork)...)
    all(_only_forward, links) || return obs
    # Whether an event can be at exactly the time of the next one.
    ties = _any_points(links)
    before = _earliest(first(obs), -Inf)
    after = _latest(_fork_events(fork), Inf, ties)
    return (first(obs), _cut_from(before, Base.tail(obs), after, ties)...)
end
_fork_branches(::Nothing) = ()
_fork_branches(fork) = fork.branches
_fork_events(::Nothing) = ()
_fork_events(fork) = fork.rest
_only_forward(::NoEvent) = true
_only_forward(d::AbstractComposedDistribution) =
    all(_only_forward, node_children(d))
_only_forward(step) = _break_value(_shortest(step)) >= 0
_earliest(::_Unseen, before) = before
_earliest(o, before) = max(_start(o), before)
# When an event before all of these was, at the latest. A window does not hold
# its own end, so one that may tie with an exact time ends just after it.
_latest(::Tuple{}, after, ties) = after
_latest(obs::Tuple, after, ties) =
    _latest(first(obs), _latest(Base.tail(obs), after, ties), ties)
_latest(::_Unseen, after, ties) = after
_latest(o::_Exact, after, ties) = min(ties ? _just_after(o.t) : o.t, after)
_latest(o::_Window, after, ties) = min(o.hi, after)
_cut_from(before, ::Tuple{}, last, ties) = ()
function _cut_from(before, obs::Tuple, last, ties)
    o, later = first(obs), Base.tail(obs)
    after = _latest(later, last, ties)
    return (
        _cut(o, before, after, ties),
        _cut_from(_earliest(o, before), later, last, ties)...,
    )
end
_cut(o, before, after, ties) = o
function _cut(o::_Window, before, after, ties)
    lo, hi = max(o.lo, before), min(o.hi, after)
    # A tie at the very start of a window needs times before it, from which the
    # next event can follow.
    ties && 0 < hi - lo < 4 * _nudge(lo) && (lo -= 2 * _nudge(lo))
    # With no time left the record has no chance, as it is found further on.
    return lo < hi ? _Window(lo, hi) : o
end
_check_first_window(::Tuple{}) = nothing
_check_first_window(obs::Tuple{_Unseen, Vararg}) =
    _check_first_window(Base.tail(obs))
_check_first_window(obs::Tuple{_Exact, Vararg}) = nothing
function _check_first_window(obs::Tuple{_Window, Vararg})
    o = first(obs)
    isfinite(o.lo) && isfinite(o.hi) || throw(
        ArgumentError(
            "the first observed event of a record needs a window with two " *
                "finite ends; got [$(o.lo), $(o.hi))"
        )
    )
    return nothing
end
@noinline function _throw_after_follow_up(t, D)
    throw(
        ArgumentError(
            "an event is observed at $t, after the record's obs_time $D; an " *
                "event is only observed by its follow-up time"
        )
    )
end

# Whether a record is keyed by events (`E`) rather than by steps (`V`): every
# key is reserved, an event or an event's window bound, and some key is an event
# or a bound that is not also a step name.
@generated function _is_event_record(
        ::Val{E}, ::Val{V}, ::Type{<:NamedTuple{K}}
    ) where {E, V, K}
    bounds = Set{Symbol}()
    for e in E
        push!(bounds, Symbol(e, :_lower), Symbol(e, :_upper))
    end
    distinctive = false
    for k in K
        k in _RESERVED_ROW_FIELDS && continue
        (k in E || k in bounds) || return false
        k in V || (distinctive = true)
    end
    repeated = _repeated_events(E)
    distinctive && !isempty(repeated) &&
        return :(_throw_repeated_events($repeated))
    return distinctive
end

# A record that names an event (or an event's window bound) is meant to be
# scored by event time. When it also carries a key that is neither reserved, an
# event, a window bound nor a step, the key is reported here, with the closest
# valid key, rather than being read as a malformed step record.
@generated function _check_event_record_keys(
        ::Val{E}, ::Val{V}, ::Type{<:NamedTuple{K}}
    ) where {E, V, K}
    bounds = Symbol[]
    for e in E
        push!(bounds, Symbol(e, :_lower), Symbol(e, :_upper))
    end
    any(k -> k in E || k in bounds, K) || return :(nothing)
    valid = (_RESERVED_ROW_FIELDS..., E..., bounds...)
    dated = findfirst(k -> (k in E || k in bounds) && !(k in V), K)
    timed = findfirst(k -> k in V && !(k in E || k in bounds), K)
    if dated !== nothing && timed !== nothing
        event, step = QuoteNode(K[dated]), QuoteNode(K[timed])
        return :(_throw_mixed_record($event, $step))
    end
    for k in K
        (k in valid || k in V) && continue
        near = _closest_key(k, valid)
        key, hint = QuoteNode(k), QuoteNode(near)
        return :(_throw_unknown_record_key($key, $hint, $E))
    end
    return :(nothing)
end

# The valid key a mistyped key is closest to (edit distance <= 2), or `nothing`.
function _closest_key(k::Symbol, valid)
    best, bestd = nothing, typemax(Int)
    for v in valid
        dd = _edit_distance(String(k), String(v))
        dd < bestd && ((best, bestd) = (v, dd))
    end
    return bestd <= 2 ? best : nothing
end

@noinline function _throw_mixed_record(event, step)
    throw(
        ArgumentError(
            "this record gives the time of the event $(repr(event)) and the " *
                "duration of the step $(repr(step)); give the time of every " *
                "event, or the duration of every step"
        )
    )
end

@noinline function _throw_unknown_record_key(k, near, events)
    throw(
        ArgumentError(
            "record field $(repr(k)) is not an event, an event window " *
                "bound (`<event>_lower`/`<event>_upper`) or a reserved " *
                "field; events are $(collect(events)) and reserved fields " *
                "are $(collect(reserved_record_fields()))" *
                (near === nothing ? "" : ". Did you mean $(repr(near))?")
        )
    )
end

# Whether a one_of record uses windows or an interval width.
@generated function _uses_event_windows(
        ::Val{E}, ::Type{<:NamedTuple{K, T}}
    ) where {E, K, T}
    for (k, t) in zip(K, T.parameters)
        t === Missing && continue
        k === :interval && return true
        for e in E
            k in (Symbol(e, :_lower), Symbol(e, :_upper)) && return true
        end
    end
    return false
end

# --- quadrature on a panel ----------------------------------------------------

# The Gauss-Legendre rule on `[-1, 1]` that every panel of a window uses, held
# as tuples so the node maps keep a concrete type.
_legendre(n) = NamedTuple{(:nodes, :weights)}(map(Tuple, gausslegendre(n)))
const _PANEL_RULE = _legendre(16)

# Gauss-Legendre nodes and weights mapped onto `[lo, hi)`.
function _on_rule(lo::Real, hi::Real, rule)
    h = (hi - lo) / 2
    m = (lo + hi) / 2
    return m .+ h .* rule.nodes, h .* rule.weights
end

# --- laws between anchors -----------------------------------------------------

# Outcome `i` of a Resolve: its delay scaled by its branch probability.
struct _OutcomeLaw{D, P} <: UnivariateDistribution{Continuous}
    dist::D
    p::P
end
pdf(d::_OutcomeLaw, x::Real) = d.p * pdf_ad_safe(d.dist, x)
logpdf(d::_OutcomeLaw, x::Real) = log(d.p) + logpdf_ad_safe(d.dist, x)
cdf(d::_OutcomeLaw, x::Real) = d.p * cdf_ad_safe(d.dist, x)
function _uniform_window_mass(L::_OutcomeLaw, w::Real, hi::Real, lo::Real)
    return L.p * _uniform_window_mass(L.dist, w, hi, lo)
end

function _outcome_sublaw(c::Resolve, ::Val{i}) where {i}
    return _OutcomeLaw(c.delays[i], c.branch_probs[i])
end
_outcome_sublaw(c::Compete, ::Val{i}) where {i} = _HazardCauseDelay(c, i)

# The law between two anchors. Events hidden between them are integrated over
# like windows (see event_mesh.jl), so it is a single step unless one beside a
# hidden event has no density: a step that takes whole values is convolved.
_segment_law(steps::Tuple{Any}) = only(steps)
function _segment_law(steps::Tuple)
    foreach(_check_convolves, steps)
    return _convolve_segment(Base.front(steps), last(steps))
end
_convolve_segment(leading::Tuple, last) = convolved(leading..., last)
function _convolve_segment(leading::Tuple, last::_OutcomeLaw)
    return _OutcomeLaw(convolved(leading..., last.dist), last.p)
end
_check_convolves(d) = nothing
_check_convolves(d::_OutcomeLaw) = _check_convolves(d.dist)
_check_convolves(d::Distributions.Censored) = _throw_hidden_step("censored")
_check_convolves(d::_HazardCauseDelay) = _throw_hidden_step("race")
@noinline function _throw_hidden_step(kind)
    throw(
        ArgumentError(
            "a record is missing the time of an event beside a $kind step, " *
                "and the steps around it cannot be integrated over; give the " *
                "event a time or a window"
        )
    )
end

# The mass of a step from a start uniform on `[0, w)` to a window, by
# Gauss-Legendre over the start.
function _quadrature_window_mass(L, w::Real, hi::Real, lo::Real)
    near, far = _shortest(L), _longest(L)
    inner = _inner_edges(L)
    kinks = (
        lo - near, hi - near, lo - far, hi - far,
        map(e -> lo .- e, inner)..., map(e -> hi .- e, inner)...,
    )
    mass = u -> _window_mass(L, lo - u, hi - u)
    return _mesh_integral(
        mass, zero(w), w, kinks, _law_scale(L), _is_steep(L)
    ) / w
end

# The mass of `L` on `(a, b]`: a difference of cdfs or, past the median, of
# survivals, which do not both round to one far from the delay. They are taken
# from their logs, which are right in the tail.
function _window_mass(L, a, b)
    below = cdf_ad_safe(L, a)
    _break_value(below) > 0.5 || return cdf_ad_safe(L, b) - below
    after = logccdf_ad_safe(L, a)
    # Nothing is left past the end, where the log would be infinite.
    _break_value(b) >= _break_value(_longest(L)) && return exp(after)
    return -exp(after) * expm1(logccdf_ad_safe(L, b) - after)
end
_window_mass(L::_OutcomeLaw, a, b) = L.p * _window_mass(L.dist, a, b)

# The integral over a panel `[a, b]` of a step's density, which starts at its
# `shortest` time and changes over about `scale`. A narrow panel needs half the
# points.
function _step_panel(f::F, shortest, scale, steep, a, b) where {F}
    start, stop = a - shortest, b - shortest
    narrow = !steep && _break_value(b - a) <= _NARROW_SCALES * scale
    if _break_value(start) >= _CLEAR_START * _break_value(b - a)
        narrow || return _shifted_sum(f, zero(a), _on_rule(a, b, _PANEL_RULE))
        return _shifted_sum(f, zero(a), _on_rule(a, b, _NARROW_RULE))
    end
    narrow || return _shifted_sum(f, shortest, _near_nodes(start, stop, steep))
    from = _break_value(start) > 0 ? start : zero(stop)
    return _shifted_sum(
        f, shortest, _root_nodes(from, stop, Val(6), _NARROW_NEAR_RULE)
    )
end
function _shifted_sum(f::F, shift, (xs, ws)) where {F}
    total = ws[1] * f(shift + xs[1])
    for n in 2:length(xs)
        total += ws[n] * f(shift + xs[n])
    end
    return total
end

# Nodes and weights for an integral from `start`, or from zero when that is
# later, to `stop`, of what may be infinite (when `steep`) or not smooth at
# zero. A steep one needs a high root close to zero and a lower one further out,
# so it is split at a small part of its length. There are as many nodes either
# way, so the type does not depend on which it is.
function _near_nodes(start, stop, steep)
    from = _break_value(start) > 0 ? start : zero(stop)
    steep && _break_value(start) <= 0 ||
        return _root_nodes(from, stop, Val(6), _NEAR_RULE)
    split = stop * _STEEP_SPLIT
    xs, ws = _root_nodes(from, split, Val(30), _NARROW_RULE)
    ys, vs = _root_nodes(split, stop, Val(6), _PANEL_RULE)
    return (xs..., ys...), (ws..., vs...)
end
# Nodes even in the `P`-th root, which crowds them towards zero.
function _root_nodes(from, stop, ::Val{P}, rule) where {P}
    first_root = _break_value(from) > 0 ? from^(1 / P) : zero(stop)
    width = stop^(1 / P) - first_root
    roots = map(x -> first_root + width * (x + 1) / 2, rule.nodes)
    return map(r -> r^P, roots),
        map((r, w) -> P * r^(P - 1) * width * w / 2, roots, rule.weights)
end

# A panel that starts this part of its width or more after a step's shortest
# time is clear of where the density starts, and needs no root.
const _CLEAR_START = 0.1
# Up to this many scales of the step wide, a panel takes half the points.
const _NARROW_SCALES = 1.5
# The part of a steep panel given to the 30th root. The 6th root alone is wrong
# for a shape of 0.1.
const _STEEP_SPLIT = 1 / 1024

# The rules `_root_nodes` uses, and the one for a narrow panel. The tests hold
# all of these to direct sums ("a hidden event before a race" and "events on one
# day").
const _NEAR_RULE = _legendre(24)
const _NARROW_NEAR_RULE = _legendre(12)
const _NARROW_RULE = _legendre(8)

# `P(lo <= U + X < hi)` for `U ~ Uniform(0, w)` independent of `X ~ L`: the
# mass of a step between a windowed start and a windowed end.
function _uniform_window_mass(L, w::Real, hi::Real, lo::Real)
    _takes_points(L) && return _point_window_mass(L, w, hi, lo)
    G = convolved(Uniform(0.0, w), L)
    return _window_difference(
        L, w, hi, lo, cdf_ad_safe(G, hi), cdf_ad_safe(G, lo)
    )
end
# The same from the cdf at each end, `above` and `below`.
function _window_difference(L, w, hi, lo, above, below)
    mass = above - below
    _break_value(mass) > _FAR_MASS && return mass
    # The difference is mostly rounding this far from the delay. The type is
    # given because it is not inferred when `L` is itself a sum.
    return oftype(mass, _quadrature_window_mass(L, w, hi, lo))::typeof(mass)
end
const _FAR_MASS = 1.0e-8

# --- messages between anchors -------------------------------------------------

# The message an anchor sends back, which is the likelihood of what follows it:
# `_One` when nothing does, its log for an exact anchor, and values on the
# window's nodes otherwise.
struct _One end
# `exp(scale) .* values` on a window's nodes. `values` is a tuple or a vector,
# as the quadrature rule gives. `scale` holds the log-likelihood of exact
# events, whose densities could underflow if they were multiplied.
struct _Nodes{V <: Union{Tuple, AbstractVector}, S <: Real}
    values::V
    scale::S
end
# A message with its series on each panel, one after another as the values are.
struct _Series{V, S}
    values::V
    series::S
end
# The log of a chance that may be zero, as for events in an impossible order.
# The derivative of `log` there is infinite, and times the zero of a chance that
# cannot change it would be `NaN`, so that score is a constant.
_log_chance_of(p) = iszero(_break_value(p)) ? oftype(log(one(p)), -Inf) : log(p)
# Whether a step cannot end after `gap`, as that is before its shortest time or
# is that time, and its density starts from zero. The derivative of its log
# density there can be `NaN`.
function _is_too_short(L, gap)
    shortest = _break_value(_shortest(L))
    _break_value(gap) > shortest && return false
    return _break_value(gap) < shortest ||
        iszero(_break_value(pdf(L, shortest)))
end
# The density of a step that may be seen to end sooner than it can.
function _gap_logpdf(L, gap, density::F = logpdf) where {F}
    T = _score_type(Tuple{typeof(L), typeof(gap)})
    _is_too_short(L, gap) && return T(-Inf)
    return density(L, gap)
end
_branch_gap_logpdf(L, gap) = _gap_logpdf(L, gap, branch_logdensity)
# The same wherever a leaf is scored at how long it took. Such a score is not
# part of one instruction on a ReverseDiff tape, which would keep the choice
# made here (see the extension).
function _step_logpdf(L, gap, density::F = logpdf) where {F}
    T = _score_type(Tuple{typeof(L), typeof(gap)})
    return _step_logpdf_as(T, L, gap, density)
end
_step_logpdf_as(::Type{T}, L, gap, density::F) where {T, F} =
    _gap_logpdf(L, gap, density)
_safe_step_logpdf(L, gap) = _step_logpdf(L, gap, logpdf_ad_safe)
# These start at zero, which `logpdf_ad_safe` allows for. Without a test of the
# time, the compiler works out what depends on the law alone once for a tree.
_safe_step_logpdf(L::Union{Exponential, Gamma, LogNormal, Weibull}, gap) =
    logpdf_ad_safe(L, gap)
function _gap_pdf(L, gap)
    T = _score_type(Tuple{typeof(L), typeof(gap)})
    _is_too_short(L, gap) && return zero(T)
    return pdf(L, gap)
end

_log_scale(::_One) = false
_log_scale(m::Real) = m
_log_scale(m::_Nodes) = m.scale

# The message at anchor `o` from the next anchor `nxt` (message `m`), with `L`
# the law between them.
function _anchor_message(L, o::_Exact, nxt::_Exact, m)
    return _gap_logpdf(L, nxt.t - o.t) + _log_scale(m)
end
function _anchor_message(L, o::_Exact, nxt::_Window, m)
    return _log_chance_of(_value_at(L, o.t, nxt, _with_series(m))) +
        _log_scale(m)
end
function _anchor_message(L, o::_Window, nxt, m)
    _check_start(L)
    nxt isa _Exact && _takes_points(L) && _throw_exact_after_points()
    us, ws = o.mesh
    later = _with_series(m)
    points = _own_points(L, nxt, later)
    values = _values_near(L, us, nxt, later, points)
    _smooth_end!(values, L, us, ws, nxt)
    return _Nodes(values, _log_scale(m))
end

# The message at each of `us`. A loop, as Enzyme's forward mode refuses a
# closure that holds `points`.
function _values_near(L, us, nxt, m, points)
    start = _value_near(L, us[1], nxt, m, points)
    values = similar(us, typeof(start))
    values[1] = start
    for i in 2:length(us)
        values[i] = _value_near(L, us[i], nxt, m, points)
    end
    return values
end
_value_near(L, u, nxt, m, ::Nothing) = _value_at(L, u, nxt, m)
function _value_near(L, u, nxt, m, points)
    isempty(points) && return _value_at(L, u, nxt, m)
    return _value_by_points(L, u, nxt, m, points)
end

# The points of a delay much narrower than the panels it can end in, which are
# wherever it starts, and otherwise none.
_own_points(L, nxt, m) = nothing
function _own_points(L, nxt::_Window, m::_Series)
    _takes_points(L) && return Float64[]
    _, ws = nxt.mesh
    N, w = length(_PANEL_RULE.nodes), first(_PANEL_RULE.weights)
    widest = maximum(i -> _break_value(ws[i]), 1:N:length(ws)) * 2 / w
    narrow = widest > 4 * _PANEL_SCALES * _law_scale(L)
    return narrow ? _law_points(L, 5) : Float64[]
end
# The message at `u`, with a rule between each two of the delay's points, at
# `times`. The later message is a series on a panel.
function _value_by_points(L, u, nxt, m, times)
    vs, ws = nxt.mesh
    N = length(_PANEL_RULE.nodes)
    total = _panel_by_points(L, u, vs, ws, m, times, 1)
    for i in (N + 1):N:length(vs)
        total += _panel_by_points(L, u, vs, ws, m, times, i)
    end
    return total
end
function _panel_by_points(L, u, vs, ws, m, times, i)
    half = ws[i] / _PANEL_RULE.weights[1]
    start = vs[i] - half * (1 + _PANEL_RULE.nodes[1]) - u
    stop, series = start + 2 * half, _series_at(m, i)
    # A panel far from the delay sees no more than its smooth tail.
    (stop < first(times) || start > last(times)) &&
        return _far_panel(L, u, vs, ws, m.values, i)
    from = max(start, oftype(start, _shortest(L)))
    total = zero(half * pdf_ad_safe(L, stop) * m.values[i])
    for k in 0:length(times)
        a = k == 0 ? from : max(from, oftype(from, times[k]))
        b = k == length(times) ? stop : min(stop, oftype(stop, times[k + 1]))
        b > a && (total += _between(L, series, start, half, a, b))
    end
    # As in `_panel_value`, with the chance of the step only where it matters.
    miss = _misfit(m, i)
    _break_value(total) >= miss && return total
    size = _break_value(cdf_ad_safe(L, stop) - cdf_ad_safe(L, from))
    return _break_value(total) >= size * miss ? total :
        _far_panel(L, u, vs, ws, m.values, i)
end
# The integral over delays between two times, on the panel that a start puts at
# `start` to `start + 2 * half`.
function _between(L, series, start, half, from, to)
    shortest = _shortest(L)
    if from > shortest
        term(x) = pdf_ad_safe(L, x) *
            _series_value(series, (x - start) / half - 1)
        return _shifted_sum(term, zero(from), _on_rule(from, to, _PANEL_RULE))
    end
    xs, ws = _near_nodes(zero(from), to - from, _is_steep(L))
    return sum(
        _near_term(L, start - shortest, half, series, xs[k], ws[k])
            for k in eachindex(xs)
    )
end

# Where a delay ends at an exact time and its density starts as a power, the
# values on the panel before that time are those whose weighted sum with any
# smooth function is right.
_smooth_end!(values, L, us, ws, nxt) = nothing
function _smooth_end!(values, L, us, ws, nxt::_Exact)
    N, x, w = length(_PANEL_RULE.nodes), _PANEL_RULE.nodes, _PANEL_RULE.weights
    shortest = _shortest(L)
    for first in 1:N:length(us)
        half = ws[first] / w[1]
        stop = us[first] + half * (1 - x[1])
        abs(_break_value(stop - nxt.t + shortest)) <=
            1.0e-9 * _break_value(half) || continue
        steep = _is_steep(L)
        steep || _starts_as_power(L, _break_value(half)) || return nothing
        for n in 1:N
            values[first + n - 1] = zero(values[first])
        end
        early = steep ?
            _early_share(
                L, half * _STEEP_SPLIT / 32, half .* _END_GAPS,
                half .* _END_WEIGHTS
            ) : one(half)
        for (q, gap, shares) in zip(1:length(_END_GAPS), _END_GAPS, _END_SHARES)
            density = _pdf_after_start(L, half * gap)
            q <= _EARLY && (density *= early)
            for n in 1:N
                values[first + n - 1] += shares[n] * density
            end
        end
    end
    return nothing
end
# The message at a time `u`, without the scale of `m`.
_value_at(L, u::Real, nxt::_Exact, m) = _gap_pdf(L, nxt.t - u)
function _value_at(L, u::Real, nxt::_Window, ::_One)
    return _mass_in(L, nxt.lo - u, nxt.hi - u)
end
function _value_at(L, u::Real, nxt::_Window, m::_Series)
    _takes_points(L) && return _point_value(L, u, nxt, m)
    vs, ws = nxt.mesh
    shortest = _shortest(L)
    N = length(_PANEL_RULE.nodes)
    total = _panel_value(L, u, shortest, vs, ws, m, 1)
    for first in (N + 1):N:length(vs)
        total += _panel_value(L, u, shortest, vs, ws, m, first)
    end
    return total
end
# The part of it from the panel whose nodes begin at index `first`.
function _panel_value(L, u, shortest, vs, ws, m, first)
    half = ws[first] / _PANEL_RULE.weights[1]
    start = vs[first] - half * (1 + _PANEL_RULE.nodes[1]) - u - shortest
    # Zero but for rounding, which would hide that a steep delay starts here.
    abs(_break_value(start)) < 1.0e-12 * (_break_value(half) + abs(u)) &&
        (start -= _break_value(start))
    -2 < _break_value(start) / _break_value(half) < 2 * _CLEAR_START ||
        return _far_panel(L, u, vs, ws, m.values, first)
    total, size = _near_panel(L, shortest, start, half, _series_at(m, first))
    # The series misses the values it goes through by a small share of the
    # highest. Where the step mostly ends where the values are far below that,
    # the miss can be larger than what the panel adds.
    miss = size * _misfit(m, first)
    _break_value(total) >= 1.0e3 * miss && return total
    # The sum over the panel's own points sees such values as they are, but not
    # a step that starts between two points or whose density starts as a power.
    # The series is then kept for as long as it says anything.
    rough = _break_value(start) < -1.0e-9 * _break_value(half) ||
        _starts_as_power(L, 2 * _break_value(half))
    rough && _break_value(total) >= miss && return total
    return _far_panel(L, u, vs, ws, m.values, first)
end
function _far_panel(L, u, vs, ws, values, first)
    total = _node_term(L, u, vs, ws, values, first)
    for n in (first + 1):(first + length(_PANEL_RULE.nodes) - 1)
        total += _node_term(L, u, vs, ws, values, n)
    end
    return total
end
# Without the point at which the step's density is infinite.
function _node_term(L, u, vs, ws, values, n)
    density = pdf_ad_safe(L, vs[n] - u)
    return isinf(density) ? zero(density) : ws[n] * density * values[n]
end

# A panel that the step can end in after close to its shortest time, as when two
# events share a day. The later message, which is smooth on a panel, is taken as
# a series at the nodes the step's density needs. The panel runs from `start` to
# `start + 2 * half` past the shortest time. With it comes the chance of the
# step ending in the panel.
function _near_panel(L, shortest, start, half, series)
    steep = _is_steep(L) && _break_value(start) <= 0
    xs, ws = _near_nodes(start, start + 2 * half, steep)
    split = (start + 2 * half) * _STEEP_SPLIT
    share = steep ? _early_share(L, split, xs, ws) : one(ws[1])
    density = share * ws[1] * _pdf_after_start(L, xs[1])
    total = density * _series_value(series, (xs[1] - start) / half - 1)
    size = _break_value(density)
    for k in 2:length(xs)
        density = ws[k] * _pdf_after_start(L, xs[k])
        k <= _EARLY && (density *= share)
        total += density * _series_value(series, (xs[k] - start) / half - 1)
        size += _break_value(density)
    end
    return total, size
end
# What the points of a steep delay up to `split` after its start are scaled by,
# so that together they have its chance of ending there. Much of that can be
# closer to the start than the first point.
function _early_share(L, split, xs, ws)
    seen = ws[1] * _pdf_after_start(L, xs[1])
    for k in 2:_EARLY
        seen += ws[k] * _pdf_after_start(L, xs[k])
    end
    return cdf_ad_safe(L, _shortest(L) + split) / seen
end
const _EARLY = length(_NARROW_RULE.nodes)
# How far a panel's series is from the values it goes through: about its last
# two terms, or its rounding.
function _misfit(m::_Series, first)
    N = length(_PANEL_RULE.nodes)
    term(k) = abs(_break_value(m.series[first + k - 1]))
    return term(N - 1) + term(N) + 1.0e-14 * term(1)
end
function _near_term(L, start, half, series, x, w)
    return w * _pdf_after_start(L, x) *
        _series_value(series, (x - start) / half - 1)
end

# The Legendre series through a panel's `values`, the first of which is at index
# `first`: coefficient `k` is their sum weighted by row `k` of the matrix.
const _TO_SERIES = let N = length(_PANEL_RULE.nodes)
    ntuple(N) do k
        ntuple(N) do n
            p, q = 1.0, 0.0
            for i in 1:(k - 1)
                next = (2i - 1) * _PANEL_RULE.nodes[n] * p - (i - 1) * q
                p, q = next / i, p
            end
            (2k - 1) / 2 * _PANEL_RULE.weights[n] * p
        end
    end
end
_with_series(m) = m
function _with_series(m::_Nodes)
    N = length(_TO_SERIES)
    series = similar(m.values)
    for first in 1:N:length(series), k in 1:N
        row = _TO_SERIES[k]
        total = row[1] * m.values[first]
        for n in 2:N
            total += row[n] * m.values[first + n - 1]
        end
        series[first + k - 1] = total
    end
    return _Series(m.values, series)
end
_series_at(m::_Series, first) = (m.series, first)
# The series at `z` in `[-1, 1]`, by the recurrence of the polynomials.
const _RECURRENCE = ntuple(
    k -> ((2k - 1) / k, (k - 1) / k), length(_PANEL_RULE.nodes) - 1
)
function _series_value((series, first), z)
    p, q = one(z), zero(z)
    total = series[first] * p
    for k in eachindex(_RECURRENCE)
        a, b = _RECURRENCE[k]
        p, q = a * z * p - b * q, p
        total += series[first + k] * p
    end
    return total
end

# Times before the end of a panel of half-width one, crowded to it, and what the
# density at each adds to the value at each of the panel's nodes.
const _END_GAPS, _END_SHARES, _END_WEIGHTS = let N = length(_PANEL_RULE.nodes)
    rules = (
        _near_nodes(0.0, 1 / 32, true),
        map(a -> _on_rule(a, 4a, _PANEL_RULE), (1 / 32, 1 / 8, 1 / 2))...,
    )
    gaps = _flatten_edges(map(first, rules)...)
    parts = _flatten_edges(map(last, rules)...)
    shares = ntuple(length(gaps)) do q
        ntuple(N) do n
            alone = map(row -> row[n], _TO_SERIES)
            parts[q] / _PANEL_RULE.weights[n] *
                _series_value((alone, 1), 1 - gaps[q])
        end
    end
    gaps, shares, parts
end

# The last anchor's message from what follows it: nothing, or (with a
# follow-up time) the next step had not happened by then.
_tail_message(o, ::Nothing, after) = _One()
function _tail_message(o, D::Real, after)
    after === nothing && return _One()
    return _at_risk(after, o, D)
end
_at_risk(T, o::_Exact, D::Real) = logccdf_ad_safe(T, D - o.t)
function _at_risk(T, o::_Window, D::Real)
    us, _ = o.mesh
    return _Nodes(map(u -> ccdf_ad_safe(T, D - u), us), false)
end

# The first anchor's log-likelihood: its time is exact, or uniform on its
# window.
_first_total(o, m) = _log_scale(m)
function _first_total(o::_Window, m::_Nodes)
    _, ws = o.mesh
    total = sum(ws[n] * m.values[n] for n in eachindex(ws))
    return _log_chance_of(total / (o.hi - o.lo)) + _log_scale(m)
end

# The first anchor with its next anchor, using a closed form where nothing
# later depends on the windowed times.
_first_segment(L, o::_Exact, nxt, m) = _log_scale(_anchor_message(L, o, nxt, m))
function _first_segment(L, o::_Window, nxt::_Exact, m)
    _check_start(L)
    mass = _window_mass(L, nxt.t - o.hi, nxt.t - o.lo)
    return _log_chance_of(mass / (o.hi - o.lo)) + _log_scale(m)
end
function _first_segment(L, o::_Window, nxt::_Window, ::_One)
    _check_start(L)
    return _log_chance_of(
        _uniform_window_mass(L, o.hi - o.lo, nxt.hi - o.lo, nxt.lo - o.lo)
    )
end
function _first_segment(L, o::_Window, nxt::_Window, m::_Nodes)
    _check_start(L)
    # The start is uniform on its window, so it integrates out exactly and only
    # the next event's time is left to the nodes.
    vs, ws = nxt.mesh
    total = sum(
        ws[n] * _window_mass(L, vs[n] - o.hi, vs[n] - o.lo) * m.values[n]
            for n in eachindex(vs)
    )
    return _log_chance_of(total / (o.hi - o.lo)) + _log_scale(m)
end

# --- the walk from the last event back to the first --------------------------

# The log-likelihood of events `obs` linked in order by `steps` (step `k` runs
# from event `k` to event `k + 1`), with follow-up time `D` (`nothing` for
# none).
function _anchored_loglik(steps::Tuple, obs::Tuple, D, fork = nothing)
    _check_follow_up(obs, D)
    closed = _cut_windows(_close_windows(obs, _until(D, steps)), steps, fork)
    return _on_mesh(steps, closed, D, fork) do placed
        _from_end(placed, steps, D, fork, _Total())
    end
end

# Where the walk ends: the record's log-likelihood, or the message at the
# first event (an anchor), for a branch that shares its first event with others.
struct _Total end
struct _AtFirst end

# The message at the first event of a branch: the branch's events `obs` (the
# shared origin first) linked by `steps`.
function _message_to_first(steps::Tuple, obs::Tuple, D, fork = nothing)
    _check_follow_up(obs, D)
    until = _until(D, steps)
    closed = _cut_windows(map(o -> _close_window(o, until), obs), steps, fork)
    return _on_mesh(steps, closed, D, fork) do placed
        _from_end(placed, steps, D, fork, _AtFirst())
    end
end

# From the last event, or from the one that branches start at, whose message is
# the product of theirs.
_from_end(obs::Tuple, steps::Tuple, D, ::Nothing, fin) =
    _from_tail(obs, steps, D, nothing, fin)
function _from_end(obs::Tuple, steps::Tuple, D, fork, fin)
    m = _branch_messages(fork.branches, last(obs), fork.rest, D)
    return _back(Base.front(obs), steps, last(obs), m, (), fin)
end

# Before the last anchor is reached: a trailing missing event drops its step,
# remembering it as the step that follows the anchor.
function _from_tail(obs::Tuple, steps::Tuple, D, after, fin)
    return _from_tail(last(obs), obs, steps, D, after, fin)
end
function _from_tail(::_Unseen, obs::Tuple, steps::Tuple, D, after, fin)
    length(obs) == 1 && return false
    return _from_tail(Base.front(obs), Base.front(steps), D, last(steps), fin)
end
function _from_tail(o::_Anchor, obs::Tuple, steps::Tuple, D, after, fin)
    return _back(Base.front(obs), steps, o, _tail_message(o, D, after), (), fin)
end

# Before each earlier anchor: collect the steps back to it, then pass the
# message on.
_back(::Tuple{}, ::Tuple{}, nxt, m, pending, ::_Total) = _first_total(nxt, m)
_back(::Tuple{}, ::Tuple{}, nxt, m, pending, ::_AtFirst) = m
function _back(obs::Tuple, steps::Tuple, nxt, m, pending, fin)
    return _back(
        last(obs), Base.front(obs), Base.front(steps), nxt, m,
        (last(steps), pending...), fin
    )
end
function _back(::_Unseen, obs::Tuple, steps::Tuple, nxt, m, pending, fin)
    fin isa _Total && _all_unseen(obs) && return _first_total(nxt, m)
    return _back(obs, steps, nxt, m, pending, fin)
end
function _back(o::_Anchor, obs::Tuple, steps::Tuple, nxt, m, pending, fin)
    L = _segment_law(pending)
    fin isa _Total && _all_unseen(obs) && return _first_segment(L, o, nxt, m)
    return _back(obs, steps, o, _anchor_message(L, o, nxt, m), (), fin)
end

_all_unseen(::Tuple{Vararg{_Unseen}}) = true
_all_unseen(::Tuple) = false

# --- chains -------------------------------------------------------------------

_chain_event_logpdf(d::Sequential, E::Val, row::NamedTuple) =
    _chosen_again_on(_chain_events_logpdf, d, E, row)
function _chain_events_logpdf(
        d::Sequential, ::Val{E}, row::NamedTuple
    ) where {E}
    obs = _event_observations(Val(E), row)::Tuple
    c = _anchor_chain(d, obs, _record_clock(Val(E), obs))
    return _chain_event_logpdf(c, c.components[end], obs, _follow_up(row))
end
function _chain_event_logpdf(d::Sequential, last, obs::Tuple, D)
    return _anchored_loglik(Tuple(d.components), obs, D)
end

# A chain whose last step is a Resolve or Compete: the observed outcome's
# sub-law is the chain's final step, or the node itself is left at risk when no
# outcome is observed. An observed non-occurrence scores its probability on top
# of the leaf steps.
function _chain_event_logpdf(d::Sequential, node::AbstractOneOf, obs::Tuple, D)
    leaves = Base.front(Tuple(d.components))
    chain_obs, outcome_obs = _split_block(obs, Val(length(leaves) + 1))
    return _one_of_tail_logpdf(leaves, node, chain_obs, outcome_obs, D)
end

# A chain whose last step is a Parallel tree, whose branches start at the event
# before it.
function _chain_event_logpdf(d::Sequential, ::Parallel, obs::Tuple, D)
    path = _forked_path(d, obs, D)
    return _anchored_loglik(path.steps, path.obs, path.D, path.fork)
end
function _forked_path(d::Sequential, obs::Tuple, D)
    leaves = Base.front(Tuple(d.components))
    branches = Tuple(last(d.components).components)
    chain_obs, rest = _split_block(obs, Val(length(leaves) + 1))
    # Nothing is known of the branches when they are not seen to have started.
    last(chain_obs) isa _Unseen && _all_unseen(rest) &&
        return _path(leaves, chain_obs, D)
    return _path(leaves, chain_obs, D, nothing, (; branches, rest))
end

# The first `N` of a tuple, and the rest.
function _split_block(xs::Tuple, ::Val{N}) where {N}
    return ntuple(i -> xs[i], Val(N)),
        ntuple(i -> xs[N + i], Val(length(xs) - N))
end

# The index of the observed outcome, settled from the observation types: `0`
# when none is observed. An outcome that is a chain has an event for each step.
@generated function _observed_outcome(node::AbstractOneOf, outcome_obs::Tuple)
    seen = [T !== _Unseen for T in outcome_obs.parameters]
    outcomes = findall(block -> any(seen[block]), _outcome_blocks(node))
    length(outcomes) <= 1 || return :(_throw_two_outcomes())
    return :(Val($(isempty(outcomes) ? 0 : only(outcomes))))
end
# Which of a node's events each outcome has.
function _outcome_blocks(::Type{T}) where {T}
    stop = 0
    return map(collect(_outcome_types(T))) do D
        from = stop + 1
        stop += D <: Sequential ? length(_child_types(D)) : 1
        return from:stop
    end
end
# What was seen of outcome `i`.
@generated function _outcome_block(
        node::AbstractOneOf, outcome_obs::Tuple, ::Val{i}
    ) where {i}
    return :(($((:(outcome_obs[$k]) for k in _outcome_blocks(node)[i])...),))
end
@noinline function _throw_two_outcomes()
    throw(
        ArgumentError(
            "a record may observe at most one outcome of a one_of node"
        )
    )
end

function _one_of_tail_logpdf(leaves, node, chain_obs, outcome_obs, D)
    path = _outcome_path(
        leaves, node, chain_obs, outcome_obs, D,
        _observed_outcome(node, outcome_obs)
    )
    return _add_log(_anchored_loglik(path.steps, path.obs, path.D), path.logp)
end

# What a record says about a run of steps from one event: the `steps`, the
# observations `obs` they link, the follow-up time and, when the run is known
# to end with no event, the log of that outcome's probability. Where branches
# start at the last event, `fork` holds them and the observations of theirs.
_path(steps, obs, D, logp = nothing, fork = nothing) =
    (; steps, obs, D, logp, fork)
_add_log(total, ::Nothing) = total
_add_log(total, logp::Real) = total + logp

function _outcome_path(leaves, node, chain_obs, outcome_obs, D, ::Val{0})
    return _path((leaves..., _first_steps(node)), (chain_obs..., _Unseen()), D)
end
function _outcome_path(
        leaves, node, chain_obs, outcome_obs, D, ::Val{i}
    ) where {i}
    node isa Resolve && node.delays[i] isa NoEvent &&
        return _path(leaves, chain_obs, nothing, log(node.branch_probs[i]))
    seen = (chain_obs..., _outcome_block(node, outcome_obs, Val(i))...)
    outcome = node.delays[i]
    if outcome isa Sequential && node isa Compete
        won = _outcome_sublaw(_first_steps(node), Val(i))
        return _path((leaves..., won, _later_steps(outcome)...), seen, D)
    elseif outcome isa Sequential
        # As for a single delay, an outcome with no event before it to time it
        # from says nothing of its probability.
        logp = _all_unseen(chain_obs) ? nothing : log(node.branch_probs[i])
        return _path((leaves..., outcome.components...), seen, D, logp)
    end
    law = _outcome_sublaw(_first_steps(node), Val(i))
    return _path((leaves..., law), seen, D)
end

# A chain of leaves, optionally ending in a terminal Resolve or Compete or in
# branches, is scored by event times here; any other nested node is not.
# Both checks take the steps one by one, so that they are settled by the types
# and a gradient does not pay for them.
function _check_event_tree(d, origin)
    d isa Sequential && return _check_flat_chain(d)
    d isa Parallel && return _check_parallel_branches(d, origin)
    return nothing
end
function _check_flat_chain(d::Sequential)
    steps = Tuple(d.components)
    last(steps) isa Parallel && length(steps) > 1 ||
        return _check_flat_steps(steps)
    # A leaf in place of the branches, which are checked by themselves.
    _check_flat_steps((Base.front(steps)..., NoEvent()))
    event = _event_after(component_names(d)[length(steps) - 1])
    return _check_parallel_branches(last(steps), event)
end
# The event a step leads to, by its name.
function _event_after(name::Symbol)
    split = _split_edge_name(name)
    return split === nothing ? name : last(split)
end
_check_flat_steps(::Tuple{}) = nothing
function _check_flat_steps(steps::Tuple)
    c, later = first(steps), Base.tail(steps)
    _check_resolved_node(c)
    flat = isempty(later) ? _is_ending(c) : _is_leaf_step(c)
    flat || _throw_nested_step(c)
    return _check_flat_steps(later)
end
_throw_nested_step(c::AbstractOneOf) = _check_outcomes(c)
_throw_nested_step(c) = _throw_nested_kind(nameof(typeof(c)))
@noinline function _throw_nested_kind(kind)
    throw(
        ArgumentError(
            "an event-time record is scored for a chain of leaf " *
                "delays; this chain has a nested $kind step. Score it with a " *
                "record of step values instead."
        )
    )
end

# A covariate-indexed node is a node only once it is instantiated at a record's
# covariates; before that its outcomes and their probabilities are unknown.
_check_resolved_node(c) = nothing
function _check_resolved_node(c::Varying)
    _has_one_of_slot(c) || return nothing
    throw(
        ArgumentError(
            "this tree has a covariate-indexed outcome node; instantiate it " *
                "at the record's covariates first, e.g. " *
                "`logpdf(instantiate(tree; age = a), record)`"
        )
    )
end

# --- parallel trees
# ------------------------------------------------------------
#
# A Parallel tree's branches all start at its shared origin: a leaf delay, a
# one_of node, or a chain of leaf delays that may end in one. Each branch passes
# its message back to the origin, and the origin combines them; its own time is
# exact, or uniform on its window. The origin must be observed (exactly or by
# window), because branches that share an unseen origin are not independent.

_parallel_event_logpdf(d::Parallel, E::Val, row::NamedTuple) =
    _chosen_again_on(_parallel_events_logpdf, d, E, row)
function _parallel_events_logpdf(
        d::Parallel, ::Val{E}, row::NamedTuple
    ) where {E}
    obs = _event_observations(Val(E), row)::Tuple
    origin = first(obs)
    origin isa _Unseen && _throw_unseen_origin()
    branches = _anchor_parallel(d, obs, _record_clock(Val(E), obs))
    return _parallel_loglik(branches, obs, _follow_up(row))
end

@noinline function _throw_unseen_origin()
    throw(
        ArgumentError(
            "a Parallel event-time record needs its origin observed, " *
                "exactly or by a window: its branches share the origin's time"
        )
    )
end

function _parallel_loglik(branches::Tuple, obs::Tuple, D)
    _check_first_window(obs)
    rest = Base.tail(obs)
    reaches = _branch_reaches(branches, first(obs), rest, D)
    origin = _with_panels(first(obs), reaches)
    return _first_total(origin, _branch_messages(branches, origin, rest, D))
end

# What each branch's events say about when the origin was.
_branch_reaches(::Tuple{}, origin, rest::Tuple{}, D) = ()
function _branch_reaches(branches::Tuple, origin, rest::Tuple, D)
    b = first(branches)
    block, others = _split_block(rest, Val(_branch_nevents(b)))
    path = _branch_path(b, origin, block, D)
    return (
        _first_reach(path.steps, path.obs, path.D, path.fork),
        _branch_reaches(Base.tail(branches), origin, others, D)...,
    )
end

# A branch's steps and what is seen of them, from the shared origin on.
_branch_path(b, origin, block::Tuple, D) = _path((b,), (origin, block...), D)
function _branch_path(b::AbstractOneOf, origin, block::Tuple, D)
    return _outcome_path(
        (), b, (origin,), block, D, _observed_outcome(b, block)
    )
end
function _branch_path(b::Sequential, origin, block::Tuple, D)
    return _chain_path(b, b.components[end], (origin, block...), D)
end
_chain_path(b, last, obs::Tuple, D) = _path(Tuple(b.components), obs, D)
_chain_path(b, ::Parallel, obs::Tuple, D) = _forked_path(b, obs, D)
function _chain_path(b, node::AbstractOneOf, obs::Tuple, D)
    leaves = Base.front(Tuple(b.components))
    chain_obs, outcome_obs = _split_block(obs, Val(length(leaves) + 1))
    return _outcome_path(
        leaves, node, chain_obs, outcome_obs, D,
        _observed_outcome(node, outcome_obs)
    )
end

# What the events after the first say about when it was.
_first_reach(::Tuple{}, obs::Tuple, D, fork) = _no_reach(Float64)
function _first_reach(steps::Tuple, obs::Tuple, D, fork)
    ends = fork === nothing ? () :
        _branch_reaches(fork.branches, last(obs), fork.rest, D)
    T = promote_type(_reach_type(steps, obs, D), map(_reach_number, ends)...)
    ending = _nearest_reach(T, ends)
    reach = first(_reach_back(T, obs, steps, D, ending))
    return _with_jumps(reach, first(steps), -1)
end

# The product of every branch's message at the origin.
_branch_messages(::Tuple{}, origin, rest::Tuple{}, D) = _One()
function _branch_messages(branches::Tuple, origin, rest::Tuple, D)
    b = first(branches)
    block, others = _split_block(rest, Val(_branch_nevents(b)))
    path = _branch_path(b, origin, block, D)
    m = _message_to_first(path.steps, path.obs, path.D, path.fork)
    return _combine(
        _combine(m, _log_message(path.logp)),
        _branch_messages(Base.tail(branches), origin, others, D)
    )
end
_log_message(::Nothing) = _One()
_log_message(logp::Real) = logp

_branch_nevents(b) = 1
_branch_nevents(b::AbstractOneOf) = sum(_branch_nevents, b.delays)
_branch_nevents(b::Union{Sequential, Parallel}) =
    sum(_branch_nevents, b.components)

# The same message with its largest value at one, so that a product of two does
# not underflow. The largest value is a plain number: it cancels, so it needs no
# derivative, and its square, which one would divide by, does underflow.
function _rescaled(m::_Nodes)
    peak = _peak(m.values)
    peak > 0 || return _Nodes(m.values, m.scale + 0.0)
    return _Nodes(m.values ./ peak, m.scale + log(peak))
end
# A loop, because the type of a `maximum` nested in the sums around it is not
# inferred.
@noinline function _peak(values)::Float64
    peak = 0.0
    for v in values
        peak = max(peak, _break_value(v))
    end
    return peak
end

# Two messages at one anchor, multiplied.
_combine(::_One, ::_One) = _One()
_combine(::_One, b) = b
_combine(a, ::_One) = a
_combine(a::Real, b::Real) = a + b
function _combine(a::_Nodes, b::_Nodes)
    x, y = _rescaled(a), _rescaled(b)
    return _Nodes(x.values .* y.values, x.scale + y.scale)
end
_combine(a::Real, b::_Nodes) = _Nodes(b.values, a + b.scale)
_combine(a::_Nodes, b::Real) = _Nodes(a.values, a.scale + b)

# Only branches starting at the shared origin are scored by event time here. A
# leaf edge named for another event (`admit_death` beside `onset_admit`) would
# hang off that event, not the origin, so it is refused.
function _check_parallel_branches(d::Parallel, origin::Symbol)
    return _check_branches(component_names(d), Tuple(d.components), origin)
end
_check_branches(::Tuple{}, ::Tuple{}, origin) = nothing
function _check_branches(names::Tuple, branches::Tuple, origin)
    name, b = first(names), first(branches)
    _check_resolved_node(b)
    if b isa Sequential
        _check_flat_chain(b)
    elseif !_is_ending(b)
        _throw_parallel_branch(name)
    elseif _is_leaf_step(b)
        _starts_elsewhere(name, origin) && _throw_parallel_edge(name, origin)
    end
    return _check_branches(Base.tail(names), Base.tail(branches), origin)
end
# Both names are known from the tree's type, so this is worked out when the code
# compiles rather than for each record.
Base.@assume_effects :foldable function _starts_elsewhere(
        name::Symbol, origin::Symbol
    )
    split = _split_edge_name(name)
    return split !== nothing && split[1] !== origin
end
_is_leaf_step(c) = !(c isa AbstractComposedDistribution)
# What a run of steps can end in: a leaf, or a one_of node whose
# outcomes are leaves and chains of leaves.
_is_ending(c) = _is_leaf_step(c)
_is_ending(c::AbstractOneOf) = all(_is_outcome_run, c.delays)
_is_outcome_run(d) = _is_leaf_step(d)
_is_outcome_run(d::AbstractOneOf) = false
_is_outcome_run(d::Sequential) = all(_is_leaf_step, d.components)
@noinline function _throw_parallel_branch(name)
    throw(
        ArgumentError(
            "an event-time record is scored for a Parallel tree whose " *
                "branches are leaf delays, one_of nodes, or chains of leaf " *
                "delays that may end in a one_of node or in branches; branch " *
                "$(repr(name)) is another tree"
        )
    )
end
@noinline function _throw_parallel_edge(name, origin)
    throw(
        ArgumentError(
            "branch $(repr(name)) of this Parallel tree starts at another " *
                "event, not at the shared origin $(repr(origin)); nest a " *
                "chain with `sequential` to score it by event time"
        )
    )
end

function _parallel_record_logpdf(
        d::Parallel, ::Val{E}, ::Val{V}, x::NamedTuple
    ) where {E, V}
    _check_event_record_keys(Val(E), Val(V), typeof(x))
    if _is_event_record(Val(E), Val(V), typeof(x))
        _check_parallel_branches(d, first(E))
        return _parallel_event_logpdf(d, Val(E), x)
    end
    _has_anchor(d) && _throw_anchored_step_record()
    haskey(x, :obs_time) && return _step_follow_up_logpdf(d, x)
    _slot_scorable(d, x) && return _slot_record_logpdf(d, Val(V), x)
    return logpdf(d, named_value_vector(d, x))
end

@noinline function _throw_anchored_step_record()
    throw(
        ArgumentError(
            "a tree with a from_event leaf is scored from event times; key " *
                "the record by event name (see `event_names`), not by step"
        )
    )
end

# A step-keyed or event-keyed chain record: the record's keys decide which.
function _sequential_record_logpdf(
        d::Sequential, ::Val{E}, ::Val{V}, x::NamedTuple
    ) where {E, V}
    _check_event_record_keys(Val(E), Val(V), typeof(x))
    if _is_event_record(Val(E), Val(V), typeof(x))
        _check_flat_chain(d)
        return _chain_event_logpdf(d, Val(E), x)
    end
    _has_anchor(d) && _throw_anchored_step_record()
    haskey(x, :obs_time) && return _step_follow_up_logpdf(d, x)
    _slot_scorable(d, x) && return _slot_record_logpdf(d, Val(V), x)
    return logpdf(d, named_value_vector(d, x))
end

# --- step-keyed records with follow-up
# ------------------------------------------
#
# A step-keyed record holds each step's (or branch's) own delay. `missing` means
# the value was not observed. With `obs_time = D` the record was followed up to
# `D` (measured from the origin), so a missing value means the event had not
# happened by `D`: it scores the step's survival there. `obs_time = Inf` means
# followed up for ever, so a missing value of a defective step (one that may not
# happen) scores the probability that it never happens.

function _step_follow_up_logpdf(d::Union{Sequential, Parallel}, x::NamedTuple)
    _check_leaf_steps(d)
    rest = Base.structdiff(x, NamedTuple{(:obs_time,)})
    _check_record_slots(Val(_value_names(d)), rest)
    vals = values(NamedTuple{component_names(d)}(rest))
    return _step_follow_up_terms(d, Tuple(d.components), vals, x.obs_time)
end

# Parallel branches all start at the origin, so each is scored on its own.
function _step_follow_up_terms(::Parallel, steps::Tuple, vals::Tuple, D)
    return _branch_terms(steps, vals, D)
end
_branch_terms(::Tuple{}, ::Tuple{}, D) = false
function _branch_terms(steps::Tuple, vals::Tuple, D)
    return _branch_term(first(steps), first(vals), D) +
        _branch_terms(Base.tail(steps), Base.tail(vals), D)
end
function _branch_term(step, v, D)
    _unrealised(v) && return _step_survival(step, D)
    t = _step_time(v)
    t <= D || _throw_after_follow_up(t, D)
    return _followed_logpdf(step, v, D)
end

# A step's own time: that of the outcome seen, for a nested outcome record.
_step_time(v::Real) = v
_step_time(v::NamedTuple) = _occurred(values(v))
_step_survival(step, t) = logccdf_ad_safe(step, t)
_step_survival(step::AbstractOneOf, t) =
    _one_of_logsurvival(_first_steps(step), t)
# A step seen to happen, `D` after it began. An outcome that is a chain can have
# steps left.
_followed_logpdf(step, v, D) = _value_logpdf(step, nothing, v)
function _followed_logpdf(c::AbstractOneOf, v::NamedTuple, D)
    _is_nonterminal(c) || return _value_logpdf(c, nothing, v)
    return _event_record_logpdf(c, v, (obs_time = D,))
end

# A chain's steps run one after another: the steps before the first missing one
# are observed, that step had not finished by `D` (less the time already
# spent), and every later step is missing with it.
function _step_follow_up_terms(::Sequential, steps::Tuple, vals::Tuple, D)
    return _chain_terms(steps, vals, D, false)
end
_chain_terms(::Tuple{}, ::Tuple{}, D, spent) = false
function _chain_terms(steps::Tuple, vals::Tuple, D, spent)
    v = first(vals)
    if _unrealised(v)
        all(_unrealised, Base.tail(vals)) || _throw_gap_in_steps()
        return _step_survival(first(steps), D - spent)
    end
    left = D - spent
    spent += _step_time(v)
    spent <= D || _throw_after_follow_up(spent, D)
    here = _followed_logpdf(first(steps), v, left)
    if !_has_ended(first(steps), v)
        all(_unrealised, Base.tail(vals)) || _throw_gap_in_steps()
        return here
    end
    return here + _chain_terms(Base.tail(steps), Base.tail(vals), D, spent)
end

# Follow-up on a step-keyed record needs each step to be a leaf delay, or a
# one_of node whose outcomes are.
function _check_leaf_steps(d::Union{Sequential, Parallel})
    all(_is_ending, d.components) || throw(
        ArgumentError(
            "obs_time on a step-keyed record needs every step to be a leaf " *
                "delay, or a resolve or compete node whose outcomes are " *
                "delays or chains of them; this " *
                "$(nameof(typeof(d))) has another nested node. Score it with " *
                "an event-keyed record instead"
        )
    )
    return nothing
end

@noinline function _throw_gap_in_steps()
    throw(
        ArgumentError(
            "a step-keyed record with obs_time has an unobserved step " *
                "between observed ones; its time is then known only through " *
                "the steps around it. Score it with an event-keyed record " *
                "(keyed by event_names), which integrates over the " *
                "unobserved event"
        )
    )
end

@doc raw"""
Convert a drawn record of per-step values into an event-time record.

The result is keyed by [`event_names`](@ref): the origin at `origin` and each
later event at its absolute time. It is the record shape that
`logpdf(tree, record)` scores by event time, where an event may also be
`missing` or given as a window `<event>_lower`/`<event>_upper`.

The branches of a [`Parallel`](@ref) tree all start at the same event: the
origin, or the last event of a chain that ends in them.
A chain or branch ending in a [`Resolve`](@ref) or [`Compete`](@ref) node draws
a nested record for that node; each of its outcomes, or each step of an outcome
that is a chain, becomes an event, at its time if it occurred and `missing`
otherwise.

For a `Resolve` or `Compete` node by itself the times of its record are moved to
start at `origin`, and for one delay the result is the date of its event.

# Arguments
- `d`: the tree the draw came from: a chain of leaf delays that may end in a
  `Resolve`, a `Compete` or a `Parallel` tree, or a `Parallel` tree of such
  chains, leaf delays and `Resolve` or `Compete` nodes.
- `draw`: a drawn record of per-step values, as `rand(d)` returns.

# Keyword arguments
- `origin`: the time of the tree's first event (default `0.0`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_death => Gamma(1.0, 1.0))
event_record(chain, (onset_admit = 2.5, admit_death = 1.0))

# output

(onset = 0.0, admit = 2.5, death = 3.5)
```

# See also
- [`event_times`](@ref): absolute times keyed by step.
"""
function event_record(
        d::Union{Sequential, Parallel}, draw::NamedTuple; origin::Real = 0.0
    )
    E = _flat_event_names(d)
    _check_event_tree(d, first(E))
    times = NamedTuple{_value_names(d)}(event_times(d, draw))
    t0 = float(origin)
    return NamedTuple{E}((t0, _after_origin(t0, values(times)...)...))
end
# A node's own draw is a record already, and that of one delay is a time.
event_record(::AbstractOneOf, draw::NamedTuple; origin::Real = 0.0) =
    map(t -> t + float(origin), draw)
event_record(
    d::UnivariateDistribution, draw::Union{Real, Missing}; origin::Real = 0.0
) = draw + float(origin)
# A nested outcome record gives each outcome's time, `missing` for those that
# did not occur.
_after_origin(t0) = ()
_after_origin(t0, t, later...) = (t0 + t, _after_origin(t0, later...)...)
_after_origin(t0, t::NamedTuple, later...) =
    (map(x -> t0 + x, values(t))..., _after_origin(t0, later...)...)

# --- one_of records with windows ----------------------------------------------
#
# A Resolve or Compete record whose times are windowed (or carry `interval`)
# is scored with the same anchors: the origin and the observed outcome, linked
# by that outcome's sub-law (its density and cdf already carry the outcome's
# probability). With no outcome, the node itself is the step left at risk.

_one_of_event_logpdf(c::AbstractOneOf, row::NamedTuple) = _chosen_again_on(
    _one_of_events_logpdf, c, Val(_flat_event_names(c)), row
)
function _one_of_events_logpdf(c::AbstractOneOf, E::Val, row::NamedTuple)
    obs = _event_observations(E, row)::Tuple
    origin = (first(obs),)
    outcome_obs = Base.tail(obs)
    return _one_of_tail_logpdf((), c, origin, outcome_obs, _follow_up(row))
end

# --- a record measured from its first event -----------------------------------

@doc raw"""
    since_first_event(tree, record)

The record with its times measured from the tree's first event.

A tree's score of a record depends only on the time between events, so the
score does not change, up to rounding.
Two people with the same delays on different dates then have the same record,
which a caller can score once and count twice.

The first event's time is subtracted from every event, window bound and
`obs_time`.
Where the first event has only a window, the start of the window is subtracted.
Durations (`interval`, `obs_window`) and the `count` do not change.
A column table is shifted row by row, each row by its own first event.

A record is returned as it is where the shift could change its score or its
meaning:
- it is keyed by steps rather than events
- its first event is missing
- it has a field that is neither an event nor a
  [reserved field](@ref reserved_record_fields)
- the tree still has covariates to read ([`has_varying`](@ref))
- the tree is not built from `sequential`, `parallel`, `resolve` or `compete`,
  or a truncation of these

# Arguments
- `tree`: the tree that scores the record.
- `record`: a `NamedTuple` keyed by the tree's events, or a column table of
  such records.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(
    :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
)
record = (onset = 103.0, admit = 105.0, death = missing, obs_time = 110.0)
ComposedDistributions.since_first_event(tree, record)

# output

(onset = 0.0, admit = 2.0, death = missing, obs_time = 7.0)
```

See also: [`event_record`](@ref), [`event_names`](@ref)
"""
since_first_event(tree, record) = record
function since_first_event(
        tree::Union{Sequential, Parallel, AbstractOneOf}, record::NamedTuple
    )
    E = Val(_flat_event_names(tree))
    _is_event_record(E, Val(_step_keys(tree)), typeof(record)) || return record
    has_varying(tree) && return record
    Tables.istable(record) && return _shift_columns(E, record)
    origin = _first_event_time(E, record)
    return origin === missing ? record : _shift_times(E, record, origin)
end

# The keys that would make a record one of steps. A one_of record has none.
_step_keys(tree::Union{Sequential, Parallel}) = _value_names(tree)
_step_keys(::AbstractOneOf) = ()

# The start of the first event's window, or its time where it has none.
function _first_event_time(::Val{E}, record::NamedTuple) where {E}
    start = get(record, Symbol(first(E), :_lower), missing)
    return start === missing ? get(record, first(E), missing) : start
end

# The columns of a table with each row's own first event subtracted. A row
# whose first event is missing is left as it is.
function _shift_columns(E::Val, table::NamedTuple{K}) where {K}
    origins = [
        _first_event_time(E, row) for row in Tables.namedtupleiterator(table)
    ]
    all(ismissing, origins) && return table
    times = _time_fields(E)
    none = zero(nonmissingtype(eltype(origins)))
    return NamedTuple{K}(
        map(K, values(table)) do k, column
            k in times || return column
            [t - (o === missing ? none : o) for (t, o) in zip(column, origins)]
        end
    )
end

# The fields of a record that hold a time.
function _time_fields(::Val{E}) where {E}
    bounds = [Symbol(e, end_) for e in E for end_ in (:_lower, :_upper)]
    return (:obs_time, E..., bounds...)
end

# Subtract `origin` from the fields that hold a time. A field that may be
# `missing` keeps a type that says so, as a table of records needs.
@generated function _shift_times(
        ::Val{E}, record::NamedTuple{K, T}, origin
    ) where {E, K, T}
    times = _time_fields(Val(E))
    shifted = [k in times ? :(record.$k - origin) : :(record.$k) for k in K]
    all(isconcretetype, fieldtypes(T)) &&
        return :(NamedTuple{K}(($(shifted...),)))
    types = map(K, fieldtypes(T)) do k, F
        k in times && F !== Missing || return F
        S = Base.promote_op(-, nonmissingtype(F), origin)
        return Missing <: F ? Union{Missing, S} : S
    end
    return :(NamedTuple{K, $(Tuple{types...})}(($(shifted...),)))
end
