# Where the quadrature points of a windowed or hidden event go.
#
# A window that is narrow beside the delays on each side of it is integrated on
# one Gauss-Legendre rule. A wide one is cut where the events around it make it
# impossible, split where a delay's density can jump, and then split into
# panels no wider than a few times the scale of the narrowest delay beside it.

# What the events on one side of an event say about its time: the earliest and
# latest time of the nearest observed one, moved by the shortest (`lo`, `hi`)
# and by the longest (`lo_far`, `hi_far`) that the delays in between can be, and
# the scale of those delays. `NaN` when no event on that side is observed.
struct _Reach{T}
    lo::T
    hi::T
    lo_far::T
    hi_far::T
    scale::Float64
end
_no_reach(::Type{T}) where {T} = _Reach{T}(NaN, NaN, NaN, NaN, NaN)
_reach_at(::Type{T}, o::_Exact) where {T} = _Reach{T}(o.t, o.t, o.t, o.t, 0.0)
function _reach_at(::Type{T}, o::_Window) where {T}
    return _Reach{T}(o.lo, o.hi, o.lo, o.hi, 0.0)
end

# The reach of an event one step after (`sign = 1`) or before (`sign = -1`) it.
function _step_reach(r::_Reach{T}, law, sign) where {T}
    near, far = _shortest(law), _longest(law)
    return _Reach{T}(
        r.lo + sign * near, r.hi + sign * near,
        r.lo_far + sign * far, r.hi_far + sign * far,
        hypot(r.scale, _law_scale(law))
    )
end
_shortest(d) = _has_edge(minimum, d) ? float(minimum(d)) : -Inf
_longest(d) = _has_edge(maximum, d) ? float(maximum(d)) : Inf
_shortest(d::_OutcomeLaw) = _shortest(d.dist)
_longest(d::_OutcomeLaw) = _longest(d.dist)

# The width over which a delay's density changes. It is well below the standard
# deviation for a skewed delay, whose mass sits near its start.
@noinline function _law_scale(d)
    s = _try_or(() -> _break_value(std(d)), NaN)
    isfinite(s) && s > 0 || return _spread(d)
    m = _try_or(() -> _break_value(mean(d) - minimum(d)), NaN)
    return isfinite(m) && m > 0 ? s * m / (s + m) : s
end
_law_scale(d::_OutcomeLaw) = _law_scale(d.dist)
_law_scale(d::_HazardCauseDelay) = _law_scale(d.node)
function _law_scale(c::AbstractOneOf)
    scales = map(d -> _is_no_event(d) ? Inf : _law_scale(d), c.delays)
    return minimum(scales)
end
function _spread(d)
    q(p) = _try_or(() -> _break_value(quantile(d, _mass_level(d, p))), NaN)
    return q(0.75) - q(0.25)
end

# The reach of each event from the events before it, and from those after it.
# Without an observed event after it, the last observed event is held by the
# follow-up time, by which the next one had not happened.
function _reach_forward(::Type{T}, obs::Tuple, steps::Tuple, r) where {T}
    here = first(obs) isa _Unseen ? r : _reach_at(T, first(obs))
    isempty(steps) && return (r,)
    next = _step_reach(here, first(steps), 1)
    return (r, _reach_forward(T, Base.tail(obs), Base.tail(steps), next)...)
end
function _reach_back(::Type{T}, obs::Tuple, steps::Tuple, D) where {T}
    isempty(steps) && return (_no_reach(T),)
    later = _reach_back(T, Base.tail(obs), Base.tail(steps), D)
    o = obs[2]
    from = if !(o isa _Unseen)
        _reach_at(T, o)
    elseif _all_unseen(Base.tail(obs))
        D === nothing ? _no_reach(T) : _Reach{T}(D, Inf, D, Inf, 0.0)
    else
        first(later)
    end
    return (_step_reach(from, first(steps), -1), later...)
end

# The number type of the reaches: that of the ends of the delays' supports.
_reach_type(steps::Tuple) = promote_type(
    Float64, map(d -> typeof(_shortest(d)), steps)...,
    map(d -> typeof(_longest(d)), steps)...
)

_kinks(r::_Reach) = (r.lo, r.hi, r.lo_far, r.hi_far)

# The ends of a window once the events around it are taken into account.
function _cut_window(lo, hi, reaches::Tuple)
    a, b = lo, hi
    for r in reaches
        early, late = _break_value(min(r.lo, r.lo_far)), max(r.hi, r.hi_far)
        a = early > a ? early : a
        b = _break_value(late) < b ? _break_value(late) : b
    end
    return a < b ? (a, b) : (lo, hi)
end

# How many times the scale of the narrowest delay beside it a panel may be.
const _PANEL_SCALES = 4.0
const _MAX_PANELS = 64

function _narrowest(reaches::Tuple)
    return minimum(map(r -> isnan(r.scale) ? Inf : r.scale, reaches))
end
_all_kinks(reaches::Tuple) = _flatten_edges(map(_kinks, reaches)...)

# Whether one rule over the window would miss something.
_needs_panels(o, reaches::Tuple) = false
@noinline function _needs_panels(o::_Window, reaches::Tuple)
    lo, hi = o.lo, o.hi
    _cut_window(lo, hi, reaches) == (lo, hi) || return true
    any(k -> lo < _break_value(k) < hi, _all_kinks(reaches)) && return true
    return hi - lo > _PANEL_SCALES * _narrowest(reaches)
end

# The panel edges on `[a, b]`: the kinks inside it, short panels beside each of
# them, where a density can rise steeply, and even panels between.
@noinline function _panel_edges(a, b, kinks, scale)
    inside = Float64[_break_value(k) for k in kinks if a < _break_value(k) < b]
    points = sort!(unique!([_break_value(a); inside; _break_value(b)]))
    edges = [first(points)]
    for (p, q) in zip(points, Iterators.drop(points, 1))
        step = min(isfinite(scale) && scale > 0 ? scale : q - p, q - p)
        near = (step / 16, step / 2)
        n = ceil(Int, (q - p - 2 * last(near)) / (_PANEL_SCALES * step))
        inner = range(
            p + last(near), q - last(near); length = clamp(n, 1, _MAX_PANELS) + 1
        )
        append!(edges, p .+ Base.front(near), inner, q .- Base.front(near), q)
    end
    return sort!(unique!(edges))
end

const _PANEL_RULE = let (nodes, weights) = gausslegendre(16)
    (nodes = Tuple(nodes), weights = Tuple(weights))
end

# The nodes and weights on the panels, each edge that sits on a kink taking the
# kink's derivative.
function _panel_nodes(edges::Vector{Float64}, kinks::Tuple)
    T = typeof(_follow_edge(first(edges), kinks))
    N = length(_PANEL_RULE.nodes)
    us = Vector{T}(undef, N * (length(edges) - 1))
    ws = similar(us)
    for i in 1:(length(edges) - 1)
        a, b = _follow_edge(edges[i], kinks), _follow_edge(edges[i + 1], kinks)
        h, m = (b - a) / 2, (a + b) / 2
        for j in 1:N
            us[N * (i - 1) + j] = m + h * _PANEL_RULE.nodes[j]
            ws[N * (i - 1) + j] = h * _PANEL_RULE.weights[j]
        end
    end
    return us, ws
end

# A window with its nodes placed by the events around it.
_with_panels(o, reaches::Tuple) = o
function _with_panels(o::_Window, reaches::Tuple)
    kinks = _all_kinks(reaches)
    a, b = _cut_window(o.lo, o.hi, reaches)
    edges = _panel_edges(a, b, kinks, _narrowest(reaches))
    us, ws = _panel_nodes(edges, kinks)
    return _Window(o.lo, o.hi, (us, ws, _follow_edge(first(edges), kinks)))
end

# The likelihood `f(obs)` of a chain's events, with panels where a window needs
# them. `f` is called in two places so that each is compiled for one kind of
# window.
function _on_mesh(f::F, steps::Tuple, obs::Tuple, D) where {F}
    any(o -> o isa _Window, obs) || return f(obs)
    T = _reach_type(steps)
    reaches = map(
        tuple, _reach_forward(T, obs, steps, _no_reach(T)),
        _reach_back(T, obs, steps, D)
    )
    any(map(_needs_panels, obs, reaches)) || return f(obs)
    return f(map(_with_panels, obs, reaches))
end

# The integral of `f` over `[a, b]`, with `kinks` where it is not smooth and
# `scale` the narrowest width it changes over.
function _mesh_integral(f::F, a, b, kinks::Tuple, scale) where {F}
    lo, hi = _break_value(a), _break_value(b)
    if hi - lo <= _PANEL_SCALES * scale && !any(k -> lo < _break_value(k) < hi, kinks)
        us, ws = _window_nodes(a, b)
        return sum(ws[n] * f(us[n]) for n in eachindex(us))
    end
    us, ws = _panel_nodes(_panel_edges(a, b, kinks, scale), (a, b, kinks...))
    return sum(ws[n] * f(us[n]) for n in eachindex(us))
end
