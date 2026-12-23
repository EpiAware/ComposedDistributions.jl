# Event-time records for a chain: a record keyed by the chain's event names
# (`event_names(chain)`), not by its steps. Each event is an exact time, a
# window `[e_lower, e_upper)`, or `missing`; the reserved `interval` turns every
# exact time into the window `[t, t + interval)`, and `obs_time` is the record's
# follow-up time.
#
# The likelihood is built from the observed events (the anchors). Between two
# consecutive anchors the steps, including any whose events are missing, act as
# one law: their convolution. A windowed anchor's time is integrated over its
# window, with the first anchor's time uniform on its window. After the last
# anchor, a record with a follow-up time adds the probability that the next
# event had not happened by then. Each anchor passes a message back to the one
# before it: a number for an exact anchor, values on Gauss-Legendre nodes for a
# windowed one; the common cases use closed-form cdf differences instead.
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
# `mesh` is `nothing` for a window on one quadrature rule, or its nodes, their
# weights and where they start (see event_mesh.jl).
struct _Window{T, M}
    lo::T
    hi::T
    mesh::M
end
_Window(lo, hi) = _Window(promote(lo, hi)..., nothing)
const _PlainWindow = _Window{<:Any, Nothing}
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
function _close_window(o::_PlainWindow, D::Real)
    return isinf(o.hi) ? _Window(o.lo, D) : o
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

# The law of the steps between two anchors: the single step, or the
# convolution of the steps in between.
_segment_law(steps::Tuple{Any}) = only(steps)
_segment_law(steps::Tuple) = _convolve_segment(Base.front(steps), last(steps))

# A plain final step convolves with ConvolvedDistributions; a Resolve outcome's
# sub-law scales the convolution of its delay; a race outcome or a whole one_of
# node (left at risk) is convolved by quadrature.
_convolve_segment(leading::Tuple, last) = convolved(leading..., last)
function _convolve_segment(leading::Tuple, last::_OutcomeLaw)
    return _OutcomeLaw(convolved(leading..., last.dist), last.p)
end
function _convolve_segment(
        leading::Tuple, last::Union{AbstractOneOf, _HazardCauseDelay}
    )
    return _QuadratureConvolution(_segment_law(leading), last)
end

# `X + Y` for a leaf law `X` and a one_of law `Y`, by Gauss-Legendre over the
# leaf's time. Only the density and cdf are needed by the record scorer.
struct _QuadratureConvolution{A, B} <: UnivariateDistribution{Continuous}
    first::A
    second::B
end
logpdf(d::_QuadratureConvolution, x::Real) = log(pdf(d, x))
function pdf(d::_QuadratureConvolution, x::Real)
    return _over_first(u -> pdf_ad_safe(d.second, x - u), d, x)
end
cdf(d::_QuadratureConvolution, x::Real) = _quadrature_cdf(d, x)
function _quadrature_cdf(d::_QuadratureConvolution, x::Real)
    return _over_first(u -> cdf_ad_safe(d.second, x - u), d, x)
end
# `∫ f_X(u) g(u) du` over the times `u` of the first law that leave the second
# at least its shortest time by `x`.
function _over_first(g::F, d::_QuadratureConvolution, x::Real) where {F}
    X, Y = d.first, d.second
    kinks = (
        x - _shortest(Y), x - _longest(Y), _longest(X),
        map(e -> x - e, _inner_edges(Y))...,
    )
    a = _first_from(X, kinks[1])
    b = min(first(kinks), _longest(X), _far_quantile(X))
    f = u -> pdf_ad_safe(X, u) * g(u)
    scale = min(_law_scale(X), _law_scale(Y))
    a < b || return zero(f(a))
    return _mesh_integral(f, a, b, kinks, scale, _is_steep(X) || _is_steep(Y))
end
# The earliest time that matters of a first step that must end by `stop`: where
# its support starts, or, for one with no start, where its density has died
# away.
function _first_from(X, stop)
    start = _shortest(X)
    isfinite(start) && return start
    return min(_deep_quantile(X), _break_value(stop) - 10 * _law_scale(X))
end
@noinline _deep_quantile(X) = _break_value(quantile(X, 1.0e-16))
@noinline function _far_quantile(X)
    isfinite(_break_value(_shortest(X))) && return Inf
    return _break_value(quantile(X, 1 - 1.0e-16))
end

function _uniform_window_mass(
        L::Union{_QuadratureConvolution, _HazardCauseDelay},
        w::Real, hi::Real, lo::Real
    )
    return _quadrature_window_mass(L, w, hi, lo)
end
# The same mass by Gauss-Legendre over the uniform start.
function _quadrature_window_mass(L, w::Real, hi::Real, lo::Real)
    near, far = _shortest(L), _longest(L)
    inner = _inner_edges(L)
    kinks = (
        lo - near, hi - near, lo - far, hi - far,
        map(e -> lo - e, inner)..., map(e -> hi - e, inner)...,
    )
    mass = u -> _window_mass(L, lo - u, hi - u)
    return _mesh_integral(
        mass, zero(w), w, kinks, _law_scale(L), _is_steep(L)
    ) / w
end

_with_breaks(d::_QuadratureConvolution) =
    _QuadratureConvolution(d.first, _with_breaks(d.second))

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

# A race outcome's cdf is itself an integral of its density, so laws built on
# it integrate that density instead, once, over the window.
_window_mass(Y::_HazardCauseDelay, a, b) = _against_cause(_ -> true, Y, a, b)
function cdf(d::_QuadratureConvolution{<:Any, <:_HazardCauseDelay}, x::Real)
    return _against_cause(y -> cdf_ad_safe(d.first, x - y), d.second, -Inf, x)
end
function _window_mass(
        d::_QuadratureConvolution{<:Any, <:_HazardCauseDelay}, a, b
    )
    g = y -> _window_mass(d.first, a - y, b - y)
    return _against_cause(g, d.second, -Inf, b, a)
end
function _uniform_window_mass(
        L::_QuadratureConvolution{<:Any, <:_HazardCauseDelay},
        w::Real, hi::Real, lo::Real
    )
    g = y -> _uniform_window_mass(L.first, w, hi - y, lo - y)
    return _against_cause(g, L.second, -Inf, hi, lo - w, lo, hi - w)
end

# A convolved leading law has no cheap cdf, so it keeps the quadrature over its
# own density.
const _ConvolvedThenCause = _QuadratureConvolution{
    <:Convolved, <:_HazardCauseDelay,
}
cdf(d::_ConvolvedThenCause, x::Real) = _quadrature_cdf(d, x)
_window_mass(d::_ConvolvedThenCause, a, b) = cdf(d, b) - cdf(d, a)
function _uniform_window_mass(
        L::_ConvolvedThenCause, w::Real, hi::Real, lo::Real
    )
    return _quadrature_window_mass(L, w, hi, lo)
end

# `∫ g(y) dF_Y(y)` over `(a, b]` for a race outcome `Y`, panelled like its cdf
# and split at the `kinks` where `g` is not smooth.
function _against_cause(g::F, Y::_HazardCauseDelay, a, b, kinks...) where {F}
    c, j = Y.node, Y.cause
    point = _point_mass(c.delays[j])
    if point !== nothing
        mass = exp(_others_logsurvival(c, j, point)) * g(point)
        return a < point <= b ? mass : zero(mass)
    end
    lo, hi, all_breaks =
        Y.breaks === nothing ? _window_and_breaks(c) : Y.breaks
    left, right = max(a, lo), min(b, hi)
    right > left || return zero(float(right))
    breaks = _breaks_between(
        all_breaks, _break_value(left), _break_value(right),
        map(_break_value, kinks)
    )
    starts = _hazard_starts(c)
    f = y -> exp(_hazard_cause_logpdf(c, j, y)) * g(y)
    return _hazard_integrate_over_breaks(
        f, left, right, breaks, starts, _density_edges(c), starts[j]
    )
end

# `P(lo <= U + X < hi)` for `U ~ Uniform(0, w)` independent of `X ~ L`: the
# mass of a step between a windowed start and a windowed end.
function _uniform_window_mass(L, w::Real, hi::Real, lo::Real)
    G = convolved(Uniform(0.0, w), L)
    mass = cdf_ad_safe(G, hi) - cdf_ad_safe(G, lo)
    _break_value(mass) > _FAR_MASS && return mass
    # The difference is mostly rounding this far from the delay. The type is
    # given because it is not inferred when `L` is itself a sum.
    return oftype(mass, _quadrature_window_mass(L, w, hi, lo))::typeof(mass)
end
const _FAR_MASS = 1.0e-8

# The 32-point Gauss-Legendre rule on `[-1, 1]`, held as tuples so the node
# maps keep a concrete type.
const _EVENT_RECORD_RULE = let (nodes, weights) = gausslegendre(32)
    (nodes = Tuple(nodes), weights = Tuple(weights))
end

# Gauss-Legendre nodes and weights mapped onto `[lo, hi)`.
function _window_nodes(lo::Real, hi::Real)
    rule = _EVENT_RECORD_RULE
    h = (hi - lo) / 2
    m = (lo + hi) / 2
    return m .+ h .* rule.nodes, h .* rule.weights
end
_window_nodes(o::_PlainWindow) = _window_nodes(o.lo, o.hi)
_window_nodes(o::_Window) = (o.mesh[1], o.mesh[2])
_nodes_start(o::_PlainWindow) = o.lo
_nodes_start(o::_Window) = o.mesh[3]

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
_log_scale(::_One) = false
_log_scale(m::Real) = m
_log_scale(m::_Nodes) = m.scale

# The message at anchor `o` from the next anchor `nxt` (message `m`), with `L`
# the law between them.
function _anchor_message(L, o::_Exact, nxt::_Exact, m)
    return logpdf(L, nxt.t - o.t) + _log_scale(m)
end
function _anchor_message(L, o::_Exact, nxt::_Window, m)
    return log(_value_at(L, o.t, nxt, m)) + _log_scale(m)
end
# A panel starts where the step from an exact time can first end, so its density
# is smooth, or has its infinite start in the short panels, on every panel.
function _anchor_message(L, o::_Exact, nxt::_Window, m::_Nodes)
    return log(_node_value(L, o.t, nxt, m)) + _log_scale(m)
end
function _anchor_message(L, o::_Window, nxt, m)
    us, _ = _window_nodes(o)
    law = _with_breaks(L)
    return _Nodes(_node_map(u -> _value_at(law, u, nxt, m), us), _log_scale(m))
end

# `map` over the window's nodes: over a tuple as long as the rule, `map`
# infers only `Tuple`, so build it with `ntuple` to keep the element type.
function _node_map(f::F, us::NTuple{N, Any}) where {F, N}
    return ntuple(i -> f(us[i]), Val(N))
end
_node_map(f::F, us::AbstractVector) where {F} = map(f, us)

# The message at a time `u`, without the scale of `m`.
_value_at(L, u::Real, nxt::_Exact, m) = pdf(L, nxt.t - u)
function _value_at(L, u::Real, nxt::_Window, ::_One)
    return _window_mass(L, nxt.lo - u, nxt.hi - u)
end
function _value_at(L, u::Real, nxt::_Window, m::_Nodes)
    u >= nxt.lo && return _overlap_value(L, u, nxt, m)
    return _node_value(L, u, nxt, m)
end
function _node_value(L, u::Real, nxt::_Window, m::_Nodes)
    vs, ws = _window_nodes(nxt)
    # Two windows on the same day share nodes, so a gap can be exactly zero:
    # the AD-safe density is zero there with a zero derivative, not NaN.
    return sum(
        ws[n] * pdf_ad_safe(L, vs[n] - u) * m.values[n] for n in eachindex(vs)
    )
end

# The same integral when the step starts inside the next window, as when two
# events share a day. The step's density jumps, or is infinite, at a gap of
# zero, so each node stands for its own cell of the window and is weighted by
# the probability that the step ends in that cell. The cells follow epidisttree
# (https://github.com/epinowcast/epidisttree).
function _overlap_value(L, u::Real, nxt::_Window, m::_Nodes)
    _, ws = _window_nodes(nxt)
    edge = _nodes_start(nxt)
    below = cdf_ad_safe(L, edge - u)
    total = zero(below * first(m.values))
    for n in eachindex(ws)
        edge += ws[n]
        upto = cdf_ad_safe(L, edge - u)
        total += (upto - below) * m.values[n]
        below = upto
    end
    return total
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
    us, _ = _window_nodes(o)
    return _Nodes(_node_map(u -> ccdf_ad_safe(T, D - u), us), false)
end

# The first anchor's log-likelihood: its time is exact, or uniform on its
# window.
_first_total(o, m) = _log_scale(m)
function _first_total(o::_Window, m::_Nodes)
    _, ws = _window_nodes(o)
    total = sum(ws[n] * m.values[n] for n in eachindex(ws))
    return log(total / (o.hi - o.lo)) + _log_scale(m)
end

# The first anchor with its next anchor, using a closed form where nothing
# later depends on the windowed times.
_first_segment(L, o::_Exact, nxt, m) = _log_scale(_anchor_message(L, o, nxt, m))
function _first_segment(L, o::_Window, nxt::_Exact, m)
    mass = _window_mass(L, nxt.t - o.hi, nxt.t - o.lo)
    return log(mass / (o.hi - o.lo)) + _log_scale(m)
end
function _first_segment(L, o::_Window, nxt::_Window, ::_One)
    return log(
        _uniform_window_mass(L, o.hi - o.lo, nxt.hi - o.lo, nxt.lo - o.lo)
    )
end
function _first_segment(L, o::_Window, nxt::_Window, m::_Nodes)
    # The start is uniform on its window, so it integrates out exactly and only
    # the next event's time is left to the nodes.
    vs, ws = _window_nodes(nxt)
    total = sum(
        ws[n] * _window_mass(L, vs[n] - o.hi, vs[n] - o.lo) * m.values[n]
            for n in eachindex(vs)
    )
    return log(total / (o.hi - o.lo)) + _log_scale(m)
end

# --- the walk from the last event back to the first --------------------------

# The log-likelihood of events `obs` linked in order by `steps` (step `k` runs
# from event `k` to event `k + 1`), with follow-up time `D` (`nothing` for
# none).
function _anchored_loglik(steps::Tuple, obs::Tuple, D)
    _check_follow_up(obs, D)
    return _on_mesh(steps, _close_windows(obs, D), D) do placed
        _from_tail(placed, steps, D, nothing, _Total())
    end
end

# Where the walk ends: the record's log-likelihood, or the message at the
# first event (an anchor), for a branch that shares its first event with others.
struct _Total end
struct _AtFirst end

# The message at the first event of a branch: the branch's events `obs` (the
# shared origin first) linked by `steps`.
function _message_to_first(steps::Tuple, obs::Tuple, D)
    _check_follow_up(obs, D)
    # The first event is shared with other branches, so its nodes are kept.
    return _on_mesh(steps, _close_windows(obs, D), D) do placed
        shared = (first(obs), Base.tail(placed)...)
        _from_tail(shared, steps, D, nothing, _AtFirst())
    end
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

function _chain_event_logpdf(d::Sequential, ::Val{E}, row::NamedTuple) where {E}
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
    K = length(leaves) + 1
    chain_obs = ntuple(i -> obs[i], Val(K))
    outcome_obs = ntuple(i -> obs[K + i], Val(length(obs) - K))
    return _one_of_tail_logpdf(
        leaves, node, chain_obs, outcome_obs, D, _observed_outcome(outcome_obs)
    )
end

# The index of the observed outcome, settled from the observation types: `0`
# when none is observed.
@generated function _observed_outcome(outcome_obs::Tuple)
    seen = findall(T -> T !== _Unseen, collect(outcome_obs.parameters))
    length(seen) <= 1 || return :(_throw_two_outcomes())
    return :(Val($(isempty(seen) ? 0 : only(seen))))
end
@noinline function _throw_two_outcomes()
    throw(
        ArgumentError(
            "a record may observe at most one outcome of a one_of node"
        )
    )
end

function _one_of_tail_logpdf(leaves, node, chain_obs, outcome_obs, D, ::Val{0})
    steps, obs = (leaves..., node), (chain_obs..., _Unseen())
    return _anchored_loglik(steps, obs, D)
end
function _one_of_tail_logpdf(
        leaves, node, chain_obs, outcome_obs, D, ::Val{i}
    ) where {i}
    if node isa Resolve && node.delays[i] isa NoEvent
        return _anchored_loglik(leaves, chain_obs, nothing) +
            log(node.branch_probs[i])
    end
    law = _outcome_sublaw(node, Val(i))
    steps, obs = (leaves..., law), (chain_obs..., outcome_obs[i])
    return _anchored_loglik(steps, obs, D)
end

# A chain of leaves, optionally ending in a terminal Resolve or Compete, is
# scored by event times here; any other nested node is not.
function _check_flat_chain(d::Sequential)
    for (k, c) in enumerate(d.components)
        _check_resolved_node(c)
        terminal = k == length(d.components) && c isa AbstractOneOf
        terminal && !_is_nonterminal(c) && continue
        c isa AbstractComposedDistribution && throw(
            ArgumentError(
                "an event-time record is scored for a chain of leaf " *
                    "delays; this chain has a nested $(nameof(typeof(c))) " *
                    "step. Score it with a record of step values instead."
            )
        )
    end
    return nothing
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
# chain of leaf delays, or a one_of node. Each branch passes its message back to
# the origin, and the origin combines them; its own time is exact, or uniform on
# its window. The origin must be observed (exactly or by window), because
# branches that share an unseen origin are not independent.

function _parallel_event_logpdf(
        d::Parallel, ::Val{E}, row::NamedTuple
    ) where {E}
    obs = _event_observations(Val(E), row)::Tuple
    origin = first(obs)
    origin isa _Unseen && _throw_unseen_origin()
    D = _follow_up(row)
    branches = _anchor_parallel(d, obs, _record_clock(Val(E), obs))
    rest = Base.tail(obs)
    reaches = _branch_reaches(branches, origin, rest, D)
    # Called in two places so that each is compiled for one kind of window.
    return _needs_panels(origin, reaches) ?
        _parallel_total(branches, _with_panels(origin, reaches), rest, D) :
        _parallel_total(branches, origin, rest, D)
end

@noinline function _throw_unseen_origin()
    throw(
        ArgumentError(
            "a Parallel event-time record needs its origin observed, " *
                "exactly or by a window: its branches share the origin's time"
        )
    )
end

function _parallel_total(branches::Tuple, origin, rest::Tuple, D)
    msg = _branch_messages(branches, origin, rest, D)
    return _first_total(origin, msg)
end

# What each branch's events say about when the origin was.
_branch_reaches(::Tuple{}, origin, rest::Tuple{}, D) = ()
function _branch_reaches(branches::Tuple, origin, rest::Tuple, D)
    b = first(branches)
    n = _branch_nevents(b)
    block = ntuple(i -> rest[i], Val(n))
    others = ntuple(i -> rest[n + i], Val(length(rest) - n))
    return (
        _branch_reach(b, origin, block, D),
        _branch_reaches(Base.tail(branches), origin, others, D)...,
    )
end
function _branch_reach(b, origin, block::Tuple, D)
    steps = _branch_steps(b)
    return _first_reach(steps, (origin, block...), D)
end
function _branch_reach(b::AbstractOneOf, origin, block::Tuple, D)
    return _one_of_reach(b, origin, block, D, _observed_outcome(block))
end
function _one_of_reach(b, origin, block, D, ::Val{0})
    return _first_reach((b,), (origin, _Unseen()), D)
end
function _one_of_reach(b, origin, block, D, ::Val{i}) where {i}
    b isa Resolve && b.delays[i] isa NoEvent && return _no_reach(Float64)
    steps = (_outcome_sublaw(b, Val(i)),)
    return _first_reach(steps, (origin, block[i]), D)
end
# What the events after the first say about when it was.
function _first_reach(steps::Tuple, obs::Tuple, D)
    reach = first(_reach_back(_reach_type(steps, obs, D), obs, steps, D))
    return _with_jumps(reach, first(steps), -1)
end

# The product of every branch's message at the origin.
_branch_messages(::Tuple{}, origin, rest::Tuple{}, D) = _One()
function _branch_messages(branches::Tuple, origin, rest::Tuple, D)
    b = first(branches)
    n = _branch_nevents(b)
    block = ntuple(i -> rest[i], Val(n))
    others = ntuple(i -> rest[n + i], Val(length(rest) - n))
    m = _branch_message(b, origin, block, D)
    return _combine(m, _branch_messages(Base.tail(branches), origin, others, D))
end

# One branch's message at the origin. A one_of branch is one step to the
# observed outcome, or the node left at risk when no outcome is observed.
function _branch_message(b, origin, block::Tuple, D)
    return _message_to_first(_branch_steps(b), (origin, block...), D)
end
function _branch_message(b::AbstractOneOf, origin, block::Tuple, D)
    return _one_of_message(b, origin, block, D, _observed_outcome(block))
end
function _one_of_message(b, origin, block, D, ::Val{0})
    return _message_to_first((b,), (origin, _Unseen()), D)
end
function _one_of_message(b, origin, block, D, ::Val{i}) where {i}
    b isa Resolve && b.delays[i] isa NoEvent && return log(b.branch_probs[i])
    law = _outcome_sublaw(b, Val(i))
    return _message_to_first((law,), (origin, block[i]), D)
end

_branch_nevents(b) = 1
_branch_nevents(b::Sequential) = length(b.components)
_branch_nevents(b::AbstractOneOf) = length(b.delays)
_branch_steps(b) = (b,)
_branch_steps(b::Sequential) = Tuple(b.components)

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

# Only branches starting at the shared origin are scored by event time here: a
# leaf delay, or a chain of leaf delays. A leaf edge named for another event
# (`admit_death` beside `onset_admit`) would hang off that event, not the
# origin, so it is refused.
function _check_parallel_branches(d::Parallel, origin::Symbol)
    names = component_names(d)
    for (k, c) in enumerate(d.components)
        _check_resolved_node(c)
        if c isa Sequential
            any(x -> x isa AbstractComposedDistribution, c.components) &&
                _throw_parallel_branch(names[k])
        elseif c isa AbstractOneOf
            _is_nonterminal(c) && _throw_parallel_branch(names[k])
        elseif c isa AbstractComposedDistribution
            _throw_parallel_branch(names[k])
        else
            split = _split_edge_name(names[k])
            split === nothing || split[1] === origin ||
                _throw_parallel_edge(names[k], origin)
        end
    end
    return nothing
end
@noinline function _throw_parallel_branch(name)
    throw(
        ArgumentError(
            "an event-time record is scored for a Parallel tree whose " *
                "branches are leaf delays, chains of leaf delays or " *
                "one_of nodes; branch $(repr(name)) is another node"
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
    return _value_logpdf(step, nothing, v)
end

# A step's own time: that of the outcome seen, for a nested outcome record.
_step_time(v::Real) = v
_step_time(v::NamedTuple) = coalesce(values(v)...)
_step_survival(step, t) = logccdf_ad_safe(step, t)
_step_survival(step::AbstractOneOf, t) = _one_of_logsurvival(step, t)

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
    spent += _step_time(v)
    spent <= D || _throw_after_follow_up(spent, D)
    return _value_logpdf(first(steps), nothing, v) +
        _chain_terms(Base.tail(steps), Base.tail(vals), D, spent)
end

# Follow-up on a step-keyed record needs each step to be a leaf delay, or a
# one_of node whose outcomes are.
_is_one_step(c) = !(c isa AbstractComposedDistribution)
_is_one_step(c::AbstractOneOf) = !_is_nonterminal(c)
function _check_leaf_steps(d::Union{Sequential, Parallel})
    all(_is_one_step, d.components) || throw(
        ArgumentError(
            "obs_time on a step-keyed record needs every step to be a leaf " *
                "delay, or a resolve or compete node of leaf delays; this " *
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
`logpdf(chain, record)` scores by event time, where an event may also be
`missing` or given as a window `<event>_lower`/`<event>_upper`.

A chain ending in a [`Resolve`](@ref) or [`Compete`](@ref) node draws a nested
record for that node; each of its outcomes becomes an event, at its time if it
occurred and `missing` otherwise.

# Arguments
- `d`: the chain (`Sequential` of leaf delays, optionally ending in a
  `Resolve` or `Compete`) the draw came from.
- `draw`: a drawn record of per-step values, as `rand(d)` returns.

# Keyword arguments
- `origin`: the time of the chain's first event (default `0.0`).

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
function event_record(d::Sequential, draw::NamedTuple; origin::Real = 0.0)
    _check_flat_chain(d)
    steps = values(NamedTuple{component_names(d)}(draw))
    t0 = float(origin)
    times = (t0, _step_event_times(t0, steps)...)
    return NamedTuple{_flat_event_names(d)}(times)
end

# Each step's end time from the time `t` it starts; a final nested outcome
# record gives each outcome's time, `missing` for those that did not occur.
_step_event_times(t, ::Tuple{}) = ()
function _step_event_times(t, steps::Tuple{NamedTuple})
    return map(v -> t + v, values(only(steps)))
end
function _step_event_times(t, steps::Tuple)
    next = t + first(steps)
    return (next, _step_event_times(next, Base.tail(steps))...)
end

# --- one_of records with windows ----------------------------------------------
#
# A Resolve or Compete record whose times are windowed (or carry `interval`)
# is scored with the same anchors: the origin and the observed outcome, linked
# by that outcome's sub-law (its density and cdf already carry the outcome's
# probability). With no outcome, the node itself is the step left at risk.

function _one_of_event_logpdf(c::AbstractOneOf, row::NamedTuple)
    obs = _event_observations(Val(_flat_event_names(c)), row)::Tuple
    origin = (first(obs),)
    outcome_obs = Base.tail(obs)
    D = _follow_up(row)
    return _one_of_tail_logpdf(
        (), c, origin, outcome_obs, D, _observed_outcome(outcome_obs)
    )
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
Durations (`interval`, `obs_window`), weights and branch probabilities do not
change.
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
