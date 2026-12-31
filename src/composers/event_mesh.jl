# Where the quadrature points of a windowed or hidden event go.
#
# A window that is narrow beside the delays on each side of it is integrated on
# one Gauss-Legendre rule. A wide one is cut where the events around it make it
# impossible, split where a delay's density can jump, and then split into
# panels no wider than a few times the scale of the narrowest delay beside it.

# What the events on one side of an event say about its time: the earliest and
# latest time of the nearest observed one, moved by the shortest (`lo`, `hi`)
# and by the longest (`lo_far`, `hi_far`) that the delays in between can be, the
# scale of those delays, whether a density is infinite where one of them starts,
# and where between its ends the density of the last one jumps. `NaN` when no
# event on that side is observed. `beside` is the delay next to the event, with
# the times and the side it is on.
struct _Reach{T, J <: Tuple, B}
    lo::T
    hi::T
    lo_far::T
    hi_far::T
    scale::Float64
    steep::Bool
    jumps::J
    beside::B
end
_Reach{T, J}(fields...) where {T, J} =
    _Reach{T, J, Nothing}(fields..., nothing)
function _no_reach(::Type{T}) where {T}
    return _Reach{T, NTuple{2, T}}(NaN, NaN, NaN, NaN, NaN, false, (NaN, NaN))
end
_reach_at(::Type{T}, o::_Exact) where {T} = _reach_from(T, o.t, o.t)
_reach_at(::Type{T}, o::_Window) where {T} = _reach_from(T, o.lo, o.hi)
function _reach_from(::Type{T}, lo, hi) where {T}
    return _Reach{T, NTuple{2, T}}(lo, hi, lo, hi, 0.0, false, (lo, hi))
end

# The reach of an event one step after (`sign = 1`) or before (`sign = -1`) it.
# `jumps` holds where the step starts until `_with_jumps` moves it.
function _step_reach(r::_Reach{T}, law, sign) where {T}
    near, far = _near_end(law), _longest(law)
    return _Reach{T, NTuple{2, T}}(
        r.lo + sign * near, r.hi + sign * near,
        r.lo_far + sign * far, r.hi_far + sign * far,
        hypot(r.scale, _law_scale(law)), r.steep || _needs_short_panels(law),
        (r.lo, r.hi)
    )
end

# A reach with the jumps of the last delay in it, `law`. They are found once the
# reaches of all events are known, because a type that grows from step to step
# is not inferred.
function _with_jumps(r::_Reach{T}, law, sign) where {T}
    from, to = r.jumps
    jumps = _flatten_edges(
        map(_inner_edges(law)) do e
            (_as_edge(T, from .+ sign .* e), _as_edge(T, to .+ sign .* e))
        end...
    )
    beside = (; law, from, to, sign)
    return _Reach{T, typeof(jumps), typeof(beside)}(
        r.lo, r.hi, r.lo_far, r.hi_far, r.scale, r.steep, jumps, beside
    )
end
# The times that cut a window where a narrow delay from an observed event ends,
# and the scale the panels between them need for the other delays.
@noinline function _narrow_cuts(reaches::Tuple)
    cuts = Float64[]
    scales = map(r -> _add_cuts!(cuts, r), reaches)
    return cuts, minimum(scales)
end
function _add_cuts!(cuts, r)
    isnan(r.scale) && return Inf
    beside = r.beside
    beside === nothing && return r.scale
    (; law, from, to, sign) = beside
    # Wider than its delay, a reach has other missing events within it.
    r.scale <= 1.001 * _law_scale(law) || return r.scale
    points = sign .* _law_points(law)
    isempty(points) && return r.scale
    for t in unique((_break_value(from), _break_value(to)))
        isfinite(t) && append!(cuts, t .+ points)
    end
    return Inf
end
_as_edge(::Type{T}, e::Real) where {T} = T(e)
_as_edge(::Type{T}, e::AbstractVector) where {T} = convert(Vector{T}, e)
_shortest(d) = _has_edge(minimum, d) ? float(minimum(d)) : -Inf
_longest(d) = _has_edge(maximum, d) ? float(maximum(d)) : Inf
# The shortest a delay can be or, for one with no start, a time before which
# almost none of its mass is, so that it closes an open window too.
function _near_end(d)
    near = _shortest(d)
    isfinite(_break_value(near)) && return near
    return oftype(near, _deep_start(d))
end
# A race or a split is no earlier than the earliest of its delays. Its own
# quantile is a search that takes Enzyme minutes to compile.
@noinline _deep_quantile(d) = _plain_quantile(d, 1.0e-16)
@noinline _deep_start(d)::Float64 = _try_or(() -> _deep_quantile(d), -Inf)
_deep_start(::NoEvent) = Inf
_deep_start(d::_OutcomeLaw) = _deep_start(d.dist)
_deep_start(d::_HazardCauseDelay) = _deep_start(d.node.delays[d.cause])
_deep_start(c::AbstractOneOf) = minimum(map(_deep_start, c.delays))
_shortest(d::_OutcomeLaw) = _shortest(d.dist)
_longest(d::_OutcomeLaw) = _longest(d.dist)

# Where a law's density can jump other than at its ends: where any delay of a
# race or a split starts or stops. `NaN` for one with no such end.
_inner_edges(d) = _live_breaks(d)
_inner_edges(d::_OutcomeLaw) = _inner_edges(d.dist)
_inner_edges(d::_HazardCauseDelay) = _inner_edges(d.node)
_inner_edges(c::AbstractOneOf) = (_density_edges(c)..., _count_days(c)...)

# Whether a delay's density is infinite where it starts, as for a `Gamma` with a
# shape below one. Read from plain parameters, because the derivative there
# would put a `NaN` on a ReverseDiff tape.
@noinline function _is_steep(d)
    return _try_or(() -> _starts_infinite(_plain(d)), false)
end
_plain(d) = EpiAwareADTools.primal_distribution(d)
# The density at a time `z` after a delay's start. A small `z` is lost when it
# is added to a start other than zero, so a shifted law is asked without its
# shift. Where it is lost all the same, an infinite density is left out.
function _pdf_after_start(d, z)
    density = pdf_ad_safe(d, _shortest(d) + z)
    return isinf(density) ? zero(density) : density
end
function _pdf_after_start(d::Distributions.AffineDistribution, z)
    d.σ > 0 || return pdf_ad_safe(d, _shortest(d) + z)
    return _pdf_after_start(d.ρ, z / d.σ) / d.σ
end
# Whether a density goes as a low power of the time since its start, as for a
# `Gamma` or a `Weibull`, over a panel of about `size`. No polynomial follows
# one such as 0.3, nor its derivative in the power at a whole number.
_starts_as_power(d::Union{LogNormal, Normal}, size) = false
@noinline function _starts_as_power(d, size)
    start, h = _shortest(d), 1.0e-6 * size
    density(z) = _break_value(pdf_ad_safe(d, start + z))
    return log2(density(2h) / density(h)) < 6
end
_starts_infinite(d) = isinf(pdf(d, minimum(d)))
# A wide one has a spike close to zero, which needs the same points. A cut in
# the middle, as for a power, is enough for the rest of it.
_is_steep(d::LogNormal) = _break_value(d.σ) > 1.2
_needs_short_panels(d) = _is_steep(d)
_needs_short_panels(d::LogNormal) = false
_is_steep(d::_OutcomeLaw) = _is_steep(d.dist)
_is_steep(d::_HazardCauseDelay) = _is_steep(d.node.delays[d.cause])
function _is_steep(c::AbstractOneOf)
    return any(d -> !_is_no_event(d) && _is_steep(d), c.delays)
end

# The width over which a delay's density changes. It is well below the standard
# deviation for a skewed delay, whose mass sits near its start, and for a
# mixture with a narrow part.
@noinline _law_scale(d) =
    _holds_mixture(d) ? minimum(last, _law_parts(d)) : _whole_scale(d)
_law_scale(d::_OutcomeLaw) = _law_scale(d.dist)
_law_scale(d::_HazardCauseDelay) = _law_scale(d.node)
function _law_scale(c::AbstractOneOf)
    scales = map(d -> _is_no_event(d) ? Inf : _law_scale(d), c.delays)
    return minimum(scales)
end
function _whole_scale(d)
    s = _try_or(() -> _break_value(std(d)), NaN)
    isfinite(s) && s > 0 || return _spread(d)
    m = _try_or(() -> _break_value(mean(d) - minimum(d)), NaN)
    return isfinite(m) && m > 0 ? s * m / (s + m) : s
end
# Distributions has no mean for some laws, such as a truncated `Gamma`.
function _centre(d)
    m = _try_or(() -> _break_value(mean(d)), NaN)
    isfinite(m) && return m
    return _try_or(() -> _plain_quantile(d, _mass_level(d, 0.5)), NaN)
end

# Where the parts of a delay are, and the scale of each: one part, or those of
# a mixture, which can be inside another law.
@noinline function _law_parts(d)
    parts = NTuple{2, Float64}[]
    _add_parts!(parts, d)
    return parts
end
_add_parts!(parts, d::MixtureModel) =
    foreach(c -> _add_parts!(parts, c), components(d))
_add_parts!(parts, d::_OutcomeLaw) = _add_parts!(parts, d.dist)
_add_parts!(parts, d::_HazardCauseDelay) = _add_parts!(parts, d.node)
function _add_parts!(parts, c::AbstractOneOf)
    return foreach(d -> _is_no_event(d) || _add_parts!(parts, d), c.delays)
end
function _add_parts!(parts, d)
    _holds_mixture(d) || return push!(parts, (_centre(d), _whole_scale(d)))
    inner = _inner_law(d)
    from = length(parts) + 1
    _add_parts!(parts, inner)
    # A law that moves or stretches another does so to its parts.
    d isa Truncated && return parts
    stretch = _try_or(() -> _break_value(std(d) / std(inner)), 1.0)
    shift = _centre(d) - stretch * _centre(inner)
    isfinite(stretch) && isfinite(shift) || return parts
    for i in from:length(parts)
        centre, scale = parts[i]
        parts[i] = (shift + stretch * centre, stretch * scale)
    end
    return parts
end
_inner_law(d) = get_dist(d)
_inner_law(d::Distributions.AffineDistribution) = d.ρ
_holds_mixture(d::MixtureModel) = true
function _holds_mixture(d)
    inner = _inner_law(d)
    return inner isa UnivariateDistribution && inner !== d &&
        _holds_mixture(inner)
end
# Times that cut a delay into panels a rule resolves: close together where each
# part is, and further apart away from it, out to `2^steps` times its scale.
@noinline function _law_points(d, steps = 13)
    points = Float64[]
    for (centre, scale) in _law_parts(d)
        # Without a place for every part, there are no points.
        isfinite(centre) && isfinite(scale) || return Float64[]
        push!(points, centre)
        for k in 1:steps
            append!(points, (centre - 2.0^k * scale, centre + 2.0^k * scale))
        end
    end
    return sort!(points)
end
function _spread(d)
    q(p) = _try_or(() -> _plain_quantile(d, _mass_level(d, p)), NaN)
    return q(0.75) - q(0.25)
end

# The reach of each event from the events before it, and from those after it.
# Without an observed event after it, the last observed event is held by the
# follow-up time, by which the next one had not happened. Where the last event
# has branches after it, `ending` is what they say about when it was.
function _reach_forward(::Type{T}, obs::Tuple, steps::Tuple, r) where {T}
    here = first(obs) isa _Unseen ? r : _reach_at(T, first(obs))
    isempty(steps) && return (r,)
    next = _step_reach(here, first(steps), 1)
    return (r, _reach_forward(T, Base.tail(obs), Base.tail(steps), next)...)
end
function _reach_back(
        ::Type{T}, obs::Tuple, steps::Tuple, D, ending = nothing
    ) where {T}
    isempty(steps) && return (something(ending, _no_reach(T)),)
    later = _reach_back(T, Base.tail(obs), Base.tail(steps), D, ending)
    o = obs[2]
    from = if !(o isa _Unseen)
        _reach_at(T, o)
    elseif ending === nothing && _all_unseen(Base.tail(obs))
        D === nothing ? _no_reach(T) : _reach_from(T, D, Inf)
    else
        first(later)
    end
    return (_step_reach(from, first(steps), -1), later...)
end

# The number type of the reaches: that of the observed times, the follow-up time
# and the ends of the delays' supports.
_reach_type(steps::Tuple, obs::Tuple, D) = promote_type(
    _time_type(D), map(_time_type, obs)...,
    map(d -> typeof(_shortest(d)), steps)...,
    map(d -> typeof(_longest(d)), steps)...,
    map(d -> _edge_type(_inner_edges(d)), steps)...
)

_time_type(_) = Float64
_time_type(::T) where {T <: Real} = T
_time_type(::_Exact{T}) where {T} = T
_time_type(::_Window{T}) where {T} = T

_kinks(r::_Reach) = (r.lo, r.hi, r.lo_far, r.hi_far, r.jumps...)

# The ends of a window once the events around it are taken into account.
function _cut_window(lo, hi, reaches::Tuple)
    a, b = _break_value(lo), _break_value(hi)
    for r in reaches
        early, late = _break_value(min(r.lo, r.lo_far)), max(r.hi, r.hi_far)
        a = early > a ? early : a
        b = _break_value(late) < b ? _break_value(late) : b
    end
    a < b && return a, b
    isfinite(_break_value(lo)) && return _break_value(lo), _break_value(hi)
    # The events around a missing one leave it no time to happen, so its record
    # scores `-Inf` whatever the window. A day is given so that it has nodes.
    return b, max(a, b + 1)
end

# How many times the scale of the narrowest delay beside it a panel may be.
const _PANEL_SCALES = 4.0
const _MAX_PANELS = 64
# Whether the delay after an event ends at an exact time and starts as a power,
# so that `_smooth_end!` changes the last panel. It cannot be the first too,
# whose rule needs a smooth later message. A wide `LogNormal` on either side of
# the event needs the two panels as well.
_any_ends_as_power(::Tuple{}, size) = false
_any_ends_as_power(reaches::Tuple, size) =
    _ends_as_power(first(reaches), size) ||
    _any_ends_as_power(Base.tail(reaches), size)
function _ends_as_power(r::_Reach, size)
    beside = r.beside
    beside === nothing && return false
    (; law, from, to, sign) = beside
    # Wider than its delay, a reach has other missing events within it.
    from == to && 0 < r.scale <= 1.001 * _law_scale(law) || return false
    law isa LogNormal && return _is_steep(law)
    return sign == -1 && _starts_as_power(law, size)
end
# With more even panels than this, a narrow delay has its own.
const _MANY_PANELS = 16

function _narrowest(reaches::Tuple)
    return minimum(map(r -> isnan(r.scale) ? Inf : r.scale, reaches))
end
_all_kinks(reaches::Tuple) = _flatten_edges(map(_kinks, reaches)...)

# Where the short panels beside a kink end, in steps from it, when a delay's
# density is infinite where it starts.
const _STEEP_STEPS = (1 / 256, 1 / 16, 1 / 4)

# The panel edges on `[a, b]`: the kinks inside it and even panels between them,
# with short panels beside each when a density is infinite there.
@noinline function _panel_edges(a, b, kinks, scale, steep)
    steep || _splits(a, b, kinks, scale) ||
        return [_break_value(a), _break_value(b)]
    inside = Float64[
        _break_value(k) for ks in kinks for k in ks if a < _break_value(k) < b
    ]
    points = sort!(unique!([_break_value(a); inside; _break_value(b)]))
    edges = [first(points)]
    for (p, q) in zip(points, Iterators.drop(points, 1))
        width = isfinite(scale) && scale > 0 ? _PANEL_SCALES * scale : q - p
        # Limited first: a very narrow delay needs more than an `Int` can hold.
        n = Int(clamp(ceil((q - p) / width), 1, _MAX_PANELS))
        append!(edges, range(p, q; length = n + 1))
        steep || continue
        near = ((q - p) / n / 2) .* _STEEP_STEPS
        append!(edges, p .+ near, q .- near)
    end
    return sort!(unique!(edges))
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

# A window with its nodes placed by the events around it. One that has nodes, as
# branches share the event they start at, keeps them.
_with_panels(o, reaches::Tuple) = o
function _with_panels(o::_Window{<:Any, Nothing}, reaches::Tuple)
    kinks = _all_kinks(reaches)
    a, b = _cut_window(o.lo, o.hi, reaches)
    moving = (o.lo, o.hi, kinks...)
    isfinite(a) && isfinite(b) || _throw_open_event()
    scale, steep = _narrowest(reaches), any(r -> r.steep, reaches)
    edges = if b - a > _MANY_PANELS * _PANEL_SCALES * scale
        cuts, others = _narrow_cuts(reaches)
        _panel_edges(a, b, (kinks..., cuts), others, steep)
    elseif _any_ends_as_power(reaches, b - a)
        _panel_edges(a, b, (kinks..., ((a + b) / 2,)), scale, steep)
    else
        _panel_edges(a, b, kinks, scale, steep)
    end
    return _Window(o.lo, o.hi, _panel_nodes(edges, moving))
end

@noinline function _throw_open_event()
    throw(
        ArgumentError(
            "nothing in the record or its delays bounds the time of an event " *
                "that is missing or has an open window; give it a window " *
                "with two ends"
        )
    )
end

# The log-likelihood `f(obs)` of a chain's events, with the nodes of each window
# placed.
function _on_mesh(f::F, steps::Tuple, obs::Tuple, D, ::Nothing) where {F}
    opened = _open_hidden(obs, steps)
    noded = _needing_nodes(opened, D)
    _none_needed(noded) && return f(opened)
    T = _reach_type(steps, obs, D)
    before = _reach_forward(T, obs, steps, _no_reach(T))
    after = _reach_back(T, obs, steps, D)
    return f(
        _place_nodes(
            opened, noded, before, after, (nothing, steps...),
            (steps..., nothing)
        )
    )
end
# The same where branches start at the last event, which is integrated over with
# them. It can be missing, as an event between two others can.
function _on_mesh(f::F, steps::Tuple, obs::Tuple, D, fork) where {F}
    seen = Base.front(obs)
    node = last(obs)
    if node isa _Unseen
        _all_unseen(seen) && _throw_unseen_origin()
        beside = map(b -> b isa Sequential ? b.components[1] : b, fork.branches)
        _any_points((last(steps), beside...)) &&
            _throw_hidden_step("whole-valued")
        node = _Window(-Inf, Inf)
    end
    ends = _branch_reaches(fork.branches, node, fork.rest, D)
    T = promote_type(_reach_type(steps, obs, D), map(_reach_number, ends)...)
    before = _reach_forward(T, obs, steps, _no_reach(T))
    after = _reach_back(T, obs, steps, D, _nearest_reach(T, ends))
    opened = Base.front(_open_hidden((seen..., node), steps))
    placed = _place_nodes(
        opened, Base.front(_needing_nodes((opened..., node), D)),
        Base.front(before), Base.front(after),
        (nothing, Base.front(steps)...), steps
    )
    reaches = (_with_jumps(last(before), last(steps), 1), ends...)
    meshed = _with_panels(node, reaches)
    return f((placed..., last(obs) isa _Unseen ? _closed(meshed) : meshed))
end
# A window with no ends of its own, given those of its panels, as what follows
# is timed from them.
function _closed(o)
    us, ws = o.mesh
    x, w = first(_PANEL_RULE.nodes), first(_PANEL_RULE.weights)
    lo = first(us) - (1 + x) * first(ws) / w
    return _Window(lo, last(us) + (1 + x) * last(ws) / w, o.mesh)
end
_reach_number(::_Reach{T}) where {T} = T
# Of what several branches say about when they started, the one that needs it to
# be earliest.
_nearest_reach(::Type, ::Tuple{}) = nothing
function _nearest_reach(::Type{T}, ends::Tuple) where {T}
    latest(r) = isnan(r.hi) ? Inf : _break_value(r.hi)
    r = argmin(latest, ends)
    return _Reach{T, NTuple{2, T}}(
        r.lo, r.hi, r.lo_far, r.hi_far, _narrowest(ends),
        any(r -> r.steep, ends), (r.lo, r.hi)
    )
end
_none_needed(noded::Tuple) = false
_none_needed(::Tuple{Vararg{Union{Nothing, _Unseen, _Exact}}}) = true

# Event by event rather than by `map` with a closure, which makes a Mooncake
# gradient several times slower.
_place_nodes(::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) =
    ()
function _place_nodes(
        obs::Tuple, noded::Tuple, before::Tuple, after::Tuple,
        steps_in::Tuple, steps_out::Tuple
    )
    here = _placed(
        first(obs), first(noded), first(before), first(after),
        first(steps_in), first(steps_out)
    )
    later = _place_nodes(
        Base.tail(obs), Base.tail(noded), Base.tail(before), Base.tail(after),
        Base.tail(steps_in), Base.tail(steps_out)
    )
    return (here, later...)
end
_placed(o, ::Nothing, before, after, step_in, step_out) = o
function _placed(o, _, before, after, step_in, step_out)
    reaches = (
        _with_jumps(before, step_in, 1), _with_jumps(after, step_out, -1),
    )
    return _with_panels(o, reaches)
end

# The events whose windows are integrated over by nodes, and `nothing` for the
# others. The first and the last event seen have closed forms, except that the
# next step may be at risk after the last.
_needing_nodes(::Tuple{}, D) = ()
function _needing_nodes(obs::Tuple, D)
    o, later = first(obs), Base.tail(obs)
    o isa _Unseen && return (nothing, _needing_nodes(later, D)...)
    return (_at_end(o, later, D), _nodes_after(later, D)...)
end
_nodes_after(::Tuple{}, D) = ()
function _nodes_after(obs::Tuple, D)
    o, later = first(obs), Base.tail(obs)
    here = _all_unseen(later) ? _at_end(o, later, D) : o
    return (here, _nodes_after(later, D)...)
end
_at_end(o, later::Tuple, D) = nothing
_at_end(o, later::Tuple{_Unseen, Vararg{_Unseen}}, D::Real) = o

# A missing event between two observed ones happened at some time between them,
# so it is a window with no ends of its own: the events around it close it.
# It stays missing, and its two steps are convolved, when either has no density.
function _open_hidden(obs::Tuple, steps::Tuple)
    first(obs) isa _Unseen && return isempty(steps) ? obs :
        (first(obs), _open_hidden(Base.tail(obs), Base.tail(steps))...)
    return (first(obs), _open_after(Base.tail(obs), steps)...)
end
_open_after(::Tuple{}, ::Tuple{}) = ()
function _open_after(obs::Tuple, steps::Tuple)
    o, later = first(obs), Base.tail(obs)
    hidden = o isa _Unseen && !_all_unseen(later) &&
        _has_density(steps[1]) && _has_density(steps[2])
    here = hidden ? _Window(-Inf, Inf) : o
    return (here, _open_after(later, Base.tail(steps))...)
end

_has_density(d) = Distributions.value_support(typeof(d)) === Continuous
_has_density(::Distributions.Censored) = false
_has_density(d::Truncated) = _has_density(d.untruncated)
_has_density(d::Shared) = _has_density(d.dist)
_has_density(d::_OutcomeLaw) = _has_density(d.dist)
_has_density(d::_HazardCauseDelay) = _has_density(d.node.delays[d.cause])

# Whether an integral over `[a, b]` needs more than one panel.
function _splits(a, b, kinks::Tuple, scale)
    lo, hi = _break_value(a), _break_value(b)
    return hi - lo > _PANEL_SCALES * scale ||
        any(ks -> any(k -> lo < _break_value(k) < hi, ks), kinks)
end

# The integral of `f` over `[a, b]`, with `kinks` where it is not smooth and
# `scale` the narrowest width it changes over.
function _mesh_integral(
        f::F, a, b, kinks::Tuple, scale, steep
    ) where {F}
    edges = _panel_edges(a, b, kinks, scale, steep)
    return _weighted_sum(f, _panel_nodes(edges, (a, b, kinks...)))
end
function _weighted_sum(f::F, (us, ws)) where {F}
    return sum(ws[n] * f(us[n]) for n in eachindex(us))
end
