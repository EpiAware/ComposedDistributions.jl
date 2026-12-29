# Steps that take only certain values: a fixed time, or a delay on whole days.
#
# Such a step has no density, so where a step with one is integrated over, this
# one is summed over its values. A window `[lo, hi)` holds a value on its lower
# end and not one on its upper end.

# Whether a law takes only certain values, known from its type.
_takes_points(d) = Distributions.value_support(typeof(d)) === Discrete
_takes_points(d::Shared) = _takes_points(d.dist)
_takes_points(d::Truncated) = _takes_points(d.untruncated)
_takes_points(d::_OutcomeLaw) = _takes_points(d.dist)
_takes_points(d::_HazardCauseDelay) = _takes_points(d.node.delays[d.cause])

# A little before or after a time, past the rounding of dates that were
# subtracted, so that a value on the end of a window falls on the right side.
_nudge(x) = 1.0e-9 * max(1.0, abs(_break_value(x)))
_just_before(x) = isfinite(_break_value(x)) ? x - _nudge(x) : x
# Twice as far, as the end of a window is moved back when it is compared.
_just_after(x) = isfinite(_break_value(x)) ? x + 2 * _nudge(x) : x

# The end of a window that closes at the time `D` a record was followed to. What
# happened at `D` had happened by then, which matters to a step that can take
# exactly that long.
_until(::Nothing, steps) = nothing
_until(D::Real, steps) = _any_points(steps) ? _just_after(D) : D
_any_points(d) = _takes_points(d)
_any_points(::NoEvent) = false
_any_points(d::AbstractComposedDistribution) = _any_points(node_children(d))
_any_points(::Tuple{}) = false
_any_points(d::Tuple) = _any_points(first(d)) || _any_points(Base.tail(d))

# The mass of `L` on `[a, b)`, the gaps that end in a window.
function _mass_in(L, a, b)
    _takes_points(L) || return _window_mass(L, a, b)
    return _window_mass(L, _just_before(a), _just_before(b))
end

# The sum of `f(x)` times the mass at `x`, over the values of `L` in `[a, b)`.
# A fixed time has one value, and carries its derivative.
function _sum_points(f::F, L, a, b) where {F}
    at = _point_mass(L)
    at === nothing && return _sum_grid(f, L, _grid(L), a, b)
    inside = _just_before(a) <= at < _just_before(b)
    return inside ? f(at) : zero(f(at))
end
_sum_points(f::F, L::_OutcomeLaw, a, b) where {F} =
    L.p * _sum_points(f, L.dist, a, b)

# Over the multiples of `grid`, from the first in `[a, b)`.
function _sum_grid(f::F, L, grid, a, b) where {F}
    from, to = max(a, minimum(L)), min(b, _just_after(maximum(L)))
    i = ceil(Int, _break_value(_just_before(from)) / grid)
    last = ceil(Int, _break_value(_just_before(to)) / grid) - 1
    total = pdf_ad_safe(L, i * grid) * f(float(i * grid))
    i > last && return zero(total)
    for k in (i + 1):last
        total += pdf_ad_safe(L, k * grid) * f(float(k * grid))
    end
    return total
end

# The step between the values of a law, which are its multiples.
function _grid(d)
    eltype(d) <: Integer && return 1
    throw(
        ArgumentError(
            "a $(nameof(typeof(d))) step takes values that are not on a " *
                "regular grid, so a record cannot sum over them; give the " *
                "events on each side of it exact times"
        )
    )
end
_grid(d::Shared) = _grid(d.dist)
_grid(d::Truncated) = _grid(d.untruncated)
_grid(d::_HazardCauseDelay) = _grid(d.node.delays[d.cause])

# `P(lo <= U + X < hi)` for `U` uniform on `[0, w)`: the overlap of `[x, x + w)`
# with the window, summed over the values `x`.
function _point_window_mass(L, w, hi, lo)
    share(x) = _overlap(x, w, hi, lo) / w
    isfinite(_break_value(hi)) && return _sum_points(share, L, lo - w, hi)
    return _sum_points(share, L, lo - w, lo) + _mass_in(L, lo, hi)
end
# At a tie both ends move as they do for a later `x`, so the derivative is that
# of one side.
function _overlap(x, w, hi, lo)
    from = x >= lo ? x : oftype(x, lo)
    to = x + w >= hi ? oftype(x, hi) : x + w
    return to > from ? to - from : zero(to - from)
end

# The message at `u` from a window with a series on each panel: that series at
# every time the step can end.
function _point_value(L, u, nxt::_Window, m::_Series)
    return _sum_points(L, nxt.lo - u, nxt.hi - u) do x
        _series_at_time(m, nxt.mesh, u + x)
    end
end
#
# The panels hold every time that the later events leave a chance, so there is
# none outside them. Where two meet the value can jump to zero, and as a delay
# can take the ends of its range, a time there has the larger of the two.
function _series_at_time(m, (vs, ws), v)
    N = length(_PANEL_RULE.nodes)
    first = length(vs) - N + 1
    at, near = _break_value(v), _nudge(v)
    at > _panel_end(vs, ws, first) + near &&
        return zero(_on_panel(m, vs, ws, v, 1))
    while first > 1 && at < _panel_start(vs, ws, first) - near
        first -= N
    end
    value = _on_panel(m, vs, ws, v, first)
    start = _panel_start(vs, ws, first)
    at < start - near && return zero(value)
    first > 1 && at <= start + near || return value
    return max(value, _on_panel(m, vs, ws, v, first - N))
end
function _on_panel(m, vs, ws, v, first)
    half = ws[first] / _PANEL_RULE.weights[1]
    middle = vs[first] - half * _PANEL_RULE.nodes[1]
    return _series_value(_series_at(m, first), (v - middle) / half)
end
function _panel_start(vs, ws, first)
    half = ws[first] / _PANEL_RULE.weights[1]
    return _break_value(vs[first] - half * (1 + _PANEL_RULE.nodes[1]))
end
function _panel_end(vs, ws, first)
    half = ws[first] / _PANEL_RULE.weights[1]
    return _panel_start(vs, ws, first) + 2 * _break_value(half)
end

@noinline function _throw_exact_after_points()
    throw(
        ArgumentError(
            "a record gives an exact time after a step on whole days or of a " *
                "fixed time, and only a window for the event before it; give " *
                "the later event a window, or the earlier one an exact time"
        )
    )
end

# --- a step whose start is spread already ------------------------------------

# Whether a law spreads its own start over a window, as CensoredDistributions'
# `primary_censored` does. A windowed start would spread it a second time.
_spreads_start(d) = false
_spreads_start(d::Shared) = _spreads_start(d.dist)
_spreads_start(d::Truncated) = _spreads_start(d.untruncated)
_spreads_start(d::_OutcomeLaw) = _spreads_start(d.dist)
_spreads_start(d::_HazardCauseDelay) = _spreads_start(d.node.delays[d.cause])
_check_start(L) = _spreads_start(L) ? _throw_spread_start() : nothing
@noinline function _throw_spread_start()
    throw(
        ArgumentError(
            "a PrimaryCensored delay, or a truncation of one, has had its " *
                "primary event censored, so a window or an `interval` on " *
                "the event it starts from would censor that event a second " *
                "time; pass the delay it censors, or give that event an " *
                "exact time"
        )
    )
end
