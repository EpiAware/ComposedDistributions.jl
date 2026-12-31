# The mass of one cause of a race in a window.
#
# A cause's cdf is itself an integral of its density, so a mass is one integral
# of the density over the window. When the start is uniform on a window of its
# own, a time `y` after its lower end counts for the share of starts that put
# the end in the window. That share is a straight line between the ends of the
# windows, so the mass is still one integral, on panels between those ends.

# The integral of a density over `[a, b]`, split by two weights that add to
# one: `rise`, which goes from zero at `a` to one at `b`, and `fall`.
struct _Split{T <: Real}
    fall::T
    rise::T
end
Base.:+(x::_Split, y::_Split) = _Split(x.fall + y.fall, x.rise + y.rise)
Base.:*(w::Real, x::_Split) = _Split(w * x.fall, w * x.rise)

# What places the panels of a cause, worked out once for all of its windows.
function _cause_panels(Y::_HazardCauseDelay)
    return (;
        shortest = _shortest(Y), longest = _longest(Y), steep = _is_steep(Y),
        scale = _law_scale(Y), edges = _density_edges(Y.node),
        jumping = Y.node.delays, shift = false,
    )
end
_open_end(Y::_HazardCauseDelay) = last(_hazard_window(Y.node))

# The integral of `f` over `[a, b]`, or `none` when the cause has no time there.
function _cause_integral(f::F, Y, at, a, b, none) where {F}
    left, right = max(a, at.shortest), min(b, at.longest)
    isfinite(_break_value(left)) || (left = oftype(left, _deep_start(Y)))
    isfinite(_break_value(right)) ||
        (right = oftype(right, _open_end(Y)))
    right > left || return none
    jumps = _survival_jumps(at.jumping, left + at.shift, right + at.shift)
    edges = (at.edges..., map(x -> x .- at.shift, jumps)...)
    panel(a, b) = _step_panel(f, at.shortest, at.scale, at.steep, a, b)
    _splits(left, right, edges, at.scale) || return panel(left, right)
    ends = (left, right, edges...)
    panels = _panel_edges(left, right, edges, at.scale, false)
    total = panel(_follow_edge(panels[1], ends), _follow_edge(panels[2], ends))
    for i in 2:(length(panels) - 1)
        total += panel(
            _follow_edge(panels[i], ends), _follow_edge(panels[i + 1], ends)
        )
    end
    return total
end

# Where a cause on whole days could win: the survival of the others drops there.
_survival_jumps(::Tuple{}, a, b) = ()
function _survival_jumps(delays::Tuple, a, b)
    later = _survival_jumps(Base.tail(delays), a, b)
    _has_no_density(first(delays)) || return later
    grid = _grid(first(delays))
    from, to = _break_value(a) / grid, _break_value(b) / grid
    return (Float64[k * grid for k in ceil(Int, from):floor(Int, to)], later...)
end

# On `[a, b)`: a cause on whole days is summed over the days it can win on.
function _mass_in(Y::_HazardCauseDelay, a, b)
    _has_no_density(Y.node.delays[Y.cause]) &&
        return _sum_points(one, Y, a, min(b, last(_hazard_window(Y.node))))
    _takes_points(Y) || return _window_mass(Y, a, b)
    return _window_mass(Y, _just_before(a), _just_before(b))
end

function _window_mass(Y::_HazardCauseDelay, a, b)
    point = _point_mass(Y.node.delays[Y.cause])
    if point !== nothing
        mass = _waits_until(Y, point)
        return a < point <= b ? mass : zero(mass)
    end
    return _cause_mass(Y, _cause_panels(Y), a, b)
end
function _cause_mass(Y, at, a, b)
    none = _mass_none(Y, at, a, b)
    return _cause_integral(y -> _cause_density(Y, at, y), Y, at, a, b, none)
end
function _split_mass(Y, at, a, b)
    none = _mass_none(Y, at, a, b)
    return _cause_integral(Y, at, a, b, _Split(none, none)) do y
        mass, share = _cause_density(Y, at, y), (y - a) / (b - a)
        return _Split(mass * (1 - share), mass * share)
    end
end
_cause_density(Y::_HazardCauseDelay, at, y) =
    exp(_hazard_cause_logpdf(Y.node, Y.cause, y))
_mass_none(Y, at, a, b) = zero(
    float(promote_type(_score_type(typeof(Y)), typeof(a), typeof(b)))
)

# The chance that every other cause still waits at the fixed time of this one.
_waits_until(Y, point) = exp(_others_logsurvival(Y.node, Y.cause, point))

# From a start uniform on `[0, w)` to the window `[lo, hi)`.
function _uniform_window_mass(
        L::_HazardCauseDelay, w::Real, hi::Real, lo::Real
    )
    return _chosen_again(_cause_window_mass, L, w, hi, lo)
end
function _cause_window_mass(Y::_HazardCauseDelay, w, hi, lo)
    point = _point_mass(Y.node.delays[Y.cause])
    point === nothing || return _waits_until(Y, point) *
        _overlap(point, w, hi, lo) / w
    _takes_points(Y) && return _point_window_mass(Y, w, hi, lo)
    at = _cause_panels(Y)
    # The share of starts rises up to `up`, is `most` until `down`, then falls.
    up, down, most = hi - lo > w ? (lo, hi - w, one(w / w)) :
        (hi - w, lo, (hi - lo) / w)
    return most * (
        _split_mass(Y, at, lo - w, up).rise + _cause_mass(Y, at, up, down) +
            _split_mass(Y, at, down, hi).fall
    )
end

# The same on each of the first `lags` windows of width `w`. The times between
# two windows' ends count for both windows, so one pass gives every mass.
_cause_masses(Y::_HazardCauseDelay, w, lags) =
    _chosen_again(_masses_on_lags, Y, w, lags)
function _masses_on_lags(Y::_HazardCauseDelay, w, lags)
    point = _point_mass(Y.node.delays[Y.cause])
    if point !== nothing
        mass = _waits_until(Y, point)
        return [
            mass * _overlap(point, w, (l + 1) * w, l * w) / w
                for l in 0:(lags - 1)
        ]
    end
    _takes_points(Y) && return [
        _point_window_mass(Y, w, (l + 1) * w, l * w) for l in 0:(lags - 1)
    ]
    return _split_on_lags(Y, _cause_panels(Y), w, lags)
end
function _split_on_lags(Y, at, w, lags)
    from(l) = l * w - at.shift
    parts = [_split_mass(Y, at, from(l), from(l + 1)) for l in 0:(lags - 1)]
    return [
        l == 1 ? parts[1].fall : parts[l].fall + parts[l - 1].rise
            for l in 1:lags
    ]
end
