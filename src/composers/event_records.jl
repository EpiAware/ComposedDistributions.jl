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

const _EVENT_RECORD_NODES = 32
const _EVENT_RECORD_RULE = GaussLegendre(n = _EVENT_RECORD_NODES).rule

# One event's observation: `kind` 0 missing, 1 exact (`lo == hi`), 2 window.
struct _EventObs
    lo::Float64
    hi::Float64
    kind::UInt8
end
_is_window(o::_EventObs) = o.kind == 0x02

# Window keys are `<event>_lower` / `<event>_upper`.
function _window_key(name::Symbol, side::Symbol)
    return Symbol(name, :_, side)
end

# Whether a record is keyed by events rather than by steps: every key is a
# reserved field, an event, or an event's window bound, and at least one key
# is an event or a bound.
function _is_event_record(enames::Tuple, row::NamedTuple)
    any_event = false
    for k in keys(row)
        k in _RESERVED_ROW_FIELDS && continue
        if k in enames || _window_event(enames, k) !== nothing
            any_event = true
        else
            return false
        end
    end
    return any_event
end

# The event a window key bounds, or `nothing`.
function _window_event(enames::Tuple, k::Symbol)
    s = string(k)
    for side in ("_lower", "_upper")
        endswith(s, side) || continue
        e = Symbol(s[1:(end - length(side))])
        e in enames && return e
    end
    return nothing
end

function _parse_event_obs(enames::Tuple, row::NamedTuple)
    width = haskey(row, :interval) && row.interval !== missing ?
        Float64(row.interval) : nothing
    width === nothing || width > 0 || throw(
        ArgumentError("the record's interval must be positive; got $width")
    )
    return map(enames) do e
        lk = _window_key(e, :lower)
        uk = _window_key(e, :upper)
        has_lo = haskey(row, lk) && row[lk] !== missing
        has_hi = haskey(row, uk) && row[uk] !== missing
        has_lo == has_hi || throw(
            ArgumentError(
                "event $(repr(e)) has only one window bound; give both " *
                    "$(repr(lk)) and $(repr(uk))"
            )
        )
        v = haskey(row, e) ? row[e] : missing
        if has_lo
            lo = Float64(row[lk])
            hi = Float64(row[uk])
            lo < hi || throw(
                ArgumentError(
                    "event $(repr(e)) has an empty window [$lo, $hi)"
                )
            )
            v === missing || lo <= v < hi || throw(
                ArgumentError(
                    "event $(repr(e)) is observed at $v, outside its window " *
                        "[$lo, $hi)"
                )
            )
            return _EventObs(lo, hi, 0x02)
        end
        v === missing && return _EventObs(NaN, NaN, 0x00)
        t = Float64(v)
        width === nothing && return _EventObs(t, t, 0x01)
        return _EventObs(t, t + width, 0x02)
    end
end

# Outcome `i` of a Resolve: its delay scaled by its branch probability.
struct _OutcomeLaw{D, P} <: UnivariateDistribution{Continuous}
    dist::D
    p::P
end
pdf(d::_OutcomeLaw, x::Real) = d.p * pdf(d.dist, x)
cdf(d::_OutcomeLaw, x::Real) = d.p * cdf_ad_safe(d.dist, x)
function _uniform_window_mass(L::_OutcomeLaw, w::Real, hi::Real, lo::Real)
    return L.p * _uniform_window_mass(L.dist, w, hi, lo)
end

# The law of the steps between anchors `i` and `j` (event indices, 1-based):
# the single step itself, or the convolution of the steps in between.
function _segment_law(steps::Tuple, i::Int, j::Int)
    j == i + 1 && return steps[i]
    return _convolve_segment(steps[i:(j - 2)], steps[j - 1])
end

# The convolution of leaf steps `leading` with a final step `last`. A plain
# final step convolves with ConvolvedDistributions; a Resolve outcome's sub-law
# scales the convolution of its delay; a race outcome or a whole one_of node
# (left at risk) is convolved by quadrature.
function _convolve_segment(leading::Tuple, last)
    return convolved(leading..., last)
end
function _convolve_segment(leading::Tuple, last::_OutcomeLaw)
    return _OutcomeLaw(convolved(leading..., last.dist), last.p)
end
function _convolve_segment(
        leading::Tuple, last::Union{AbstractOneOf, _HazardCauseDelay}
    )
    prev = length(leading) == 1 ? only(leading) : convolved(leading...)
    return _QuadratureConvolution(prev, last)
end

# `X + Y` for a leaf law `X` and a one_of law `Y`, by Gauss-Legendre over the
# leaf's time. Only the density and cdf are needed by the record scorer.
struct _QuadratureConvolution{A, B} <: UnivariateDistribution{Continuous}
    first::A
    second::B
end
function pdf(d::_QuadratureConvolution, x::Real)
    x <= 0 && return zero(float(x))
    us, ws = _window_nodes(0.0, Float64(x))
    return sum(
        ws[n] * pdf(d.first, us[n]) * pdf(d.second, x - us[n]) for n in eachindex(us)
    )
end
function cdf(d::_QuadratureConvolution, x::Real)
    x <= 0 && return zero(float(x))
    us, ws = _window_nodes(0.0, Float64(x))
    return sum(
        ws[n] * pdf(d.first, us[n]) * cdf(d.second, x - us[n]) for n in eachindex(us)
    )
end
function _uniform_window_mass(L::_QuadratureConvolution, w::Real, hi::Real, lo::Real)
    us, ws = _window_nodes(0.0, Float64(w))
    return sum(
        ws[n] * (cdf(L, hi - us[n]) - cdf(L, lo - us[n])) for n in eachindex(us)
    ) / w
end

# Gauss-Legendre nodes and weights mapped onto `[lo, hi)`.
function _window_nodes(lo::Float64, hi::Float64)
    rule = _EVENT_RECORD_RULE
    h = (hi - lo) / 2
    m = (lo + hi) / 2
    return m .+ h .* rule.nodes, h .* rule.weights
end

# The message an anchor sends back: `one` when nothing after it constrains it,
# a number for an exact anchor, values on its window's nodes otherwise.
struct _OneMessage end

# The message at anchor `j` (its time `u`, or its window) from what follows it.
# `next` is the next anchor's message and `L` the law between them.
function _anchor_message(L, obs_j::_EventObs, obs_next::_EventObs, m_next)
    if obs_j.kind == 0x01
        return _message_at(L, obs_j.lo, obs_next, m_next)
    end
    us, _ = _window_nodes(obs_j.lo, obs_j.hi)
    return map(u -> _message_at(L, u, obs_next, m_next), us)
end

# The message value at a single start time `u`.
function _message_at(L, u::Real, obs_next::_EventObs, m_next)
    if obs_next.kind == 0x01
        return pdf(L, obs_next.lo - u) * _scalar_message(m_next)
    end
    if m_next isa _OneMessage
        return cdf(L, obs_next.hi - u) - cdf(L, obs_next.lo - u)
    end
    vs, ws = _window_nodes(obs_next.lo, obs_next.hi)
    return sum(ws[n] * pdf(L, vs[n] - u) * m_next[n] for n in eachindex(vs))
end
_scalar_message(::_OneMessage) = true
_scalar_message(m::Real) = m

# The at-risk message of the last anchor: the next step had not happened by
# the follow-up time `D`.
function _at_risk_message(T, obs_j::_EventObs, D::Float64)
    surv(u) = 1 - cdf(T, D - u)
    obs_j.kind == 0x01 && return surv(obs_j.lo)
    us, _ = _window_nodes(obs_j.lo, obs_j.hi)
    return map(surv, us)
end

# The first anchor: its time is exact, or uniform on its window.
function _first_anchor_total(obs::_EventObs, m)
    obs.kind == 0x01 && return _scalar_message(m)
    m isa _OneMessage && return true
    _, ws = _window_nodes(obs.lo, obs.hi)
    return sum(ws[n] * m[n] for n in eachindex(ws)) / (obs.hi - obs.lo)
end

# Closed forms for a windowed first anchor whose next anchor needs no
# quadrature: an exact next anchor, or a windowed one with nothing after it.
function _first_window_closed_form(L, first::_EventObs, next::_EventObs, m_next)
    w = first.hi - first.lo
    if next.kind == 0x01
        t = next.lo
        mass = cdf(L, t - first.lo) - cdf(L, t - first.hi)
        return mass / w * _scalar_message(m_next)
    end
    m_next isa _OneMessage || return nothing
    return _uniform_window_mass(L, w, next.hi - first.lo, next.lo - first.lo)
end

# `P(lo <= U + X < hi)` for `U ~ Uniform(0, w)` independent of `X ~ L`: the
# mass of a step between a windowed start and a windowed end.
function _uniform_window_mass(L, w::Real, hi::Real, lo::Real)
    G = convolved(Uniform(0.0, w), L)
    return cdf(G, hi) - cdf(G, lo)
end

function _chain_event_logpdf(d::Sequential, row::NamedTuple)
    enames = _flat_event_names(d)
    obs = _parse_event_obs(enames, row)
    D = _row_obs_time(row)
    last = d.components[end]
    last isa AbstractOneOf || return _anchored_logpdf(Tuple(d.components), obs, D, enames)
    return _chain_one_of_logpdf(d, last, obs, D, enames)
end

# A chain whose last step is a Resolve or Compete: the observed outcome's
# sub-law is the chain's final step, or the node itself is left at risk when no
# outcome is observed. An observed non-occurrence scores its probability on top
# of the leaf steps.
function _chain_one_of_logpdf(
        d::Sequential, node::AbstractOneOf, obs::Tuple, D, enames::Tuple
    )
    leaves = Tuple(d.components[1:(end - 1)])
    k = length(leaves) + 1
    chain_obs = obs[1:k]
    names = component_names(node)
    obs_i = 0
    for i in 1:_n_branches(node)
        obs[k + i].kind == 0x00 && continue
        obs_i == 0 || throw(
            ArgumentError(
                "a record may observe at most one outcome of a one_of node; " *
                    "got outcomes $(names[obs_i]) and $(names[i])"
            )
        )
        obs_i = i
    end
    chain_names = enames[1:k]
    if obs_i == 0
        missing_obs = _EventObs(NaN, NaN, 0x00)
        return _anchored_logpdf(
            (leaves..., node), (chain_obs..., missing_obs), D,
            (chain_names..., :outcome)
        )
    end
    if node isa Resolve && _is_no_event(node.delays[obs_i])
        return _anchored_logpdf(leaves, chain_obs, nothing, chain_names) +
            log(node.branch_probs[obs_i])
    end
    return _anchored_logpdf(
        (leaves..., _outcome_sublaw(node, obs_i)), (chain_obs..., obs[k + obs_i]),
        D, (chain_names..., enames[k + obs_i])
    )
end

# The likelihood of events `obs` linked in order by `steps` (step `k` runs from
# event `k` to event `k + 1`), with follow-up time `D` (`nothing` for none).
function _anchored_logpdf(steps::Tuple, obs::Tuple, D, enames::Tuple)
    anchors = findall(o -> o.kind != 0x00, collect(obs))
    isempty(anchors) && return 0.0
    if D !== nothing
        for a in anchors
            obs[a].lo <= D || throw(
                ArgumentError(
                    "event $(repr(enames[a])) starts at $(obs[a].lo), after " *
                        "the record's obs_time $D"
                )
            )
        end
    end
    last = anchors[end]
    m = if D !== nothing && last < length(obs)
        _at_risk_message(steps[last], obs[last], D)
    else
        _OneMessage()
    end
    length(anchors) == 1 && return log(_first_anchor_total(obs[last], m))
    for k in (length(anchors) - 1):-1:2
        i = anchors[k]
        j = anchors[k + 1]
        m = _anchor_message(_segment_law(steps, i, j), obs[i], obs[j], m)
    end
    i = anchors[1]
    j = anchors[2]
    L = _segment_law(steps, i, j)
    if _is_window(obs[i])
        closed = _first_window_closed_form(L, obs[i], obs[j], m)
        closed === nothing || return log(closed)
    end
    return log(_first_anchor_total(obs[i], _anchor_message(L, obs[i], obs[j], m)))
end

# A chain of leaves, optionally ending in a terminal Resolve or Compete, is
# scored by event times here; any other nested node is not.
function _check_flat_chain(d::Sequential)
    for (k, c) in enumerate(d.components)
        k == length(d.components) && c isa AbstractOneOf && !_is_nonterminal(c) &&
            continue
        c isa AbstractComposedDistribution && throw(
            ArgumentError(
                "an event-time record is scored for a chain of leaf delays; " *
                    "this chain has a nested $(nameof(typeof(c))) step. Score " *
                    "it with a record of step values instead."
            )
        )
    end
    return nothing
end

@doc raw"
Convert a drawn record of per-step values into an event-time record.

The result is keyed by [`event_names`](@ref): the origin at `origin` and each
later event at its absolute time. It is the record shape that
`logpdf(chain, record)` scores by event time, where an event may also be
`missing` or given as a window `<event>_lower`/`<event>_upper`.

# Arguments
- `d`: the chain (`Sequential` of leaf delays) the draw came from.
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
"
function event_record(d::Sequential, draw::NamedTuple; origin::Real = 0.0)
    any(c -> c isa AbstractComposedDistribution, d.components) && throw(
        ArgumentError(
            "event_record converts a draw from a chain of leaf delays; this " *
                "chain has a nested node"
        )
    )
    vals = named_value_vector(d, draw)
    times = accumulate(+, vals; init = float(origin))
    return NamedTuple{_flat_event_names(d)}((float(origin), times...))
end

# --- one_of records with windows ------------------------------------------
#
# A Resolve or Compete record whose times are windowed (or carry `interval`)
# is scored with the same anchors: the origin and the observed outcome, linked
# by that outcome's sub-law (its density and cdf already carry the outcome's
# probability). With no outcome, the node itself is the step left at risk.

_outcome_sublaw(c::Resolve, i::Int) = _OutcomeLaw(c.delays[i], c.branch_probs[i])
_outcome_sublaw(c::Compete, i::Int) = _HazardCauseDelay(c, i)

# A cause-resolved race delay has no closed form against a uniform window, so
# its window mass is integrated directly.
function _uniform_window_mass(L::_HazardCauseDelay, w::Real, hi::Real, lo::Real)
    us, ws = _window_nodes(0.0, Float64(w))
    return sum(
        ws[n] * (cdf(L, hi - us[n]) - cdf(L, lo - us[n])) for n in eachindex(us)
    ) / w
end

# Whether a one_of record uses the event-time features (windows or interval).
function _uses_event_windows(enames::Tuple, row::NamedTuple)
    haskey(row, :interval) && row.interval !== missing && return true
    return any(k -> _window_event(enames, k) !== nothing, keys(row))
end

function _one_of_event_logpdf(c::AbstractOneOf, row::NamedTuple)
    enames = _flat_event_names(c)
    obs = _parse_event_obs(enames, row)
    D = _row_obs_time(row)
    names = component_names(c)
    obs_i = 0
    for i in 1:_n_branches(c)
        obs[i + 1].kind == 0x00 && continue
        obs_i == 0 || throw(
            ArgumentError(
                "a standalone one_of record may observe at most one outcome; " *
                    "got outcomes $(names[obs_i]) and $(names[i])"
            )
        )
        obs_i = i
    end
    missing_obs = _EventObs(NaN, NaN, 0x00)
    if obs_i == 0
        return _anchored_logpdf((c,), (obs[1], missing_obs), D, (enames[1], :outcome))
    end
    if c isa Resolve && _is_no_event(c.delays[obs_i])
        return log(c.branch_probs[obs_i])
    end
    law = _outcome_sublaw(c, obs_i)
    return _anchored_logpdf(
        (law,), (obs[1], obs[obs_i + 1]), D, (enames[1], enames[obs_i + 1])
    )
end
