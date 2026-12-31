@doc """

Resolve risks by racing hazards: the dual of `convolved`
under minimum instead of sum.

Given cause-specific delay distributions `D_1, ..., D_n`, `Compete`
represents the first-event time `T = min_k D_k` together with which cause won.
The marginal `any-event` survival is `∏_k S_k(t)` and density
`∑_j f_j(t) ∏_{k≠j} S_k(t)`, so it nests as a univariate leaf. Observing a
resolved `(cause j, time t)` scores `f_j(t) ∏_{k≠j} S_k(t)`. The winning
probability of each cause is *derived* from the hazards
(`P(cause = j) = ∫ f_j ∏_{k≠j} S_k`), *not* a free parameter — this is the key
difference from the fixed-probability mixture [`Resolve`](@ref).

Build it with the [`compete`](@ref) constructor by giving bare delays
(no shares): `compete(:death => D1, :recover => D2)`.

A cause may be a defective law: one that occurs only with probability
`p = occurrence_probability(D)` below one. Following the ecosystem convention
(owned by ConvolvedDistributions), a defective law's `cdf` and `pdf` are
already scaled by `p`, so `cdf(D, ∞) = p`, and its `rand` returns `missing`
with probability `1 - p`. The race uses each cause's own survival
`1 - cdf(D, t)` and density as they are. The race is then defective too:
with probability `∏_k (1 - p_k)` no cause fires, and `occurrence_probability`
of the node is one minus that. ModifiedDistributions' `thin` and `gate` are
defective laws of this kind, so either is a race cause. A point-mass cause
such as `Dirac(c)` is a deterministic cut-off: it wins when every other cause
is still waiting at `c`, with probability `∏_k S_k(c)` over the other causes.
An outcome can also be a chain of delays.
The race then decides which chain is entered, by the first step of each, and the rest of that chain follows; a record holds only its steps.

A race takes at most one other discrete delay, because two can tie, and then
scores records but has no [`probs`](@ref) or [`outcome_time`](@ref).
A custom cause type also defines `EpiAwareADTools.map_params` when its `params`
do not match its constructor, because censoring the race on a grid rebuilds each
cause from plain parameters (see the extending guide).

Three views must agree: `rand` draws a latent time per cause (a
`missing` draw is a cause that does not fire) and returns the winning cause's
named event record, with every time `missing` when no cause fires;
[`logpdf`](@ref) is the one_of-risks likelihood (marginal or cause-resolved);
and each outcome's sub-density integrates to the probability that it wins. Any
continuous univariate distribution can race.

# Fields
- the one_of outcome names (`Symbol`s) live in the `names` type parameter
  (read with [`component_names`](@ref)).
- `delays`: tuple of the cause-specific delay distributions.

# See also
- [`compete`](@ref): the constructor (bare delays; no shares).
- [`Resolve`](@ref): the fixed-probability mixture sibling.
- `Distributions.probs`: the derived per-cause winning probabilities.
- [`outcome_time`](@ref): the winning time given the cause.
- `convolved`: the sum dual (events in series).
"""
struct Compete{names, D <: Tuple} <: AbstractOneOf
    "Tuple of the cause-specific delay distributions."
    delays::D

    function Compete{names}(given::Tuple) where {names}
        delays = map(_as_leaf, given)
        length(names) >= 2 ||
            throw(ArgumentError("Compete needs at least two outcomes"))
        length(names) == length(delays) || throw(
            ArgumentError(
                "Compete names and delays must have equal length; got " *
                    "$(length(names)) and $(length(delays))"
            )
        )
        all(n -> n isa Symbol, names) ||
            throw(ArgumentError("each one_of outcome name must be a Symbol"))
        allunique(names) ||
            throw(ArgumentError("Compete outcome names must be unique"))
        any(_is_no_event, delays) && throw(
            ArgumentError(
                "a racing-hazard one_of node has no no-event branch: the " *
                    "no-event probability is derived as the survival ∏ " *
                    "S_k(horizon). Use the fixed-probability `Resolve` for " *
                    "an explicit no-event mass"
            )
        )
        # An outcome that is a chain races with its first step.
        racing = map(_first_step, delays)
        # `count(_can_tie, racing)` inside a `sum` over records stops inference.
        sum(map(_can_tie, racing)) > 1 && throw(
            ArgumentError(
                "a race takes at most one discrete delay, because two can " *
                    "tie. Race continuous delays, and mark daily records " *
                    "with `interval = 1`"
            )
        )
        _check_no_fixed_tie(map(_fixed_time, racing), names)
        return new{names, typeof(delays)}(delays)
    end
end

# Two causes fixed at one time tie, which leaves no winner. Causes fixed at
# `Inf` never fire, so they do not.
function _check_no_fixed_tie(times::Tuple, names)
    for i in eachindex(times), j in 1:(i - 1)
        isfinite(times[i]) && times[i] == times[j] && throw(
            ArgumentError(
                "outcomes $(repr(names[j])) and $(repr(names[i])) of this " *
                    "race are both fixed at $(times[i]), so neither wins; " *
                    "give them different times"
            )
        )
    end
    return nothing
end
function _fixed_time(d)
    at = _point_mass(free_leaf(d))
    return at === nothing ? NaN : _break_value(at)
end

# Whether a delay takes several separate values, so that another such delay can
# tie with it. A fixed time does not count, whatever wraps it.
function _can_tie(d)
    value_support(typeof(d)) === Discrete || return false
    return !_is_fixed_time(free_leaf(d))
end
_is_fixed_time(::Distributions.Dirac) = true
_is_fixed_time(d::Distributions.DiscreteAffineDistribution) =
    _is_fixed_time(d.ρ)
_is_fixed_time(d) = false

# The names live in the `names` type parameter (like `NamedTuple{names}`); this
# instantiates it directly from the runtime tuple `compete`/`compose` pass, with
# no call-site change from the field-based constructor.
Base.@constprop :aggressive function Compete(
        names::C, delays::D
    ) where {C <: Tuple, D <: Tuple}
    return Compete{names}(delays)
end

# The reverse of the table walk: a racing-hazard node takes its names first,
# not the `(children, names)` the default `from_table` calls, and has no
# shares to restore (the winning probability is derived).
function from_table(
        ::Type{<:Compete}, names::Tuple, children::Tuple,
        ::NamedTuple
    )
    return Compete(names, children)
end

@doc """

Build a racing-hazard [`Compete`](@ref) node from `name => delay`
outcomes (bare delays, no shares).

Each outcome is `name => delay`. The winning probability of each cause is derived
from the hazards, so no share is supplied (that is what selects this
type over the fixed-probability mixture [`Resolve`](@ref)). At least two
outcomes are required.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

# See also
- [`compete`](@ref): the racing-hazard constructor.
- [`Resolve`](@ref): the fixed-probability mixture sibling.
"""
Base.@constprop :aggressive function Compete(outcomes::Pair...)
    length(outcomes) >= 2 ||
        throw(ArgumentError("Compete needs at least two outcomes"))
    # `map`, not `Tuple(gen)`: a generator-collect over a heterogeneous outcome
    # tuple lowers to `collect_to!` building a non-concrete `Array` temporary
    # Enzyme's type analysis rejects inside a differentiated build. `map` over a
    # tuple stays type-stable, returning a `Tuple` with no `Array` (see
    # `Resolve`).
    names = map(o -> o.first, outcomes)
    delays = map(o -> o.second, outcomes)
    all(_is_leaf_value, delays) || throw(
        ArgumentError(
            "each outcome of `Compete` is a delay alone; to give the " *
                "chances use `resolve`, with `share`"
        )
    )
    return Compete(names, delays)
end

params(c::Compete) = map(params, c.delays)

# The marginal any-event distribution `T = min_k D_k` is univariate: its
# survival is `∏_k S_k(t)` and its support runs from the union floor (the
# soonest any cause can fire, i.e. the earliest cause lower bound) up to the
# largest cause maximum. With staggered onsets the floor must be the earliest
# cause, not the latest: a min over racing causes can fire as soon as the first
# one's support opens, and integrating the cause-resolved split from the latest
# floor would drop the mass where an early cause wins before a later cause's
# clock starts.
Base.minimum(c::Compete) = minimum(map(minimum, c.delays))
Base.maximum(c::Compete) = maximum(map(maximum, c.delays))
function insupport(c::Compete, x::Real)
    return minimum(c) <= x <= maximum(c)
end

# Survival of the marginal any-event time: `log ∏_k S_k(t) = Σ_k logccdf_k(t)`,
# summed directly so a `Dual`/tracked leaf param propagates (no `float` strip).
# Each term goes through `logccdf_ad_safe` so a `Gamma` survival differentiates
# w.r.t. its shape/scale (the stock `logccdf(::Gamma)` has no `Dual`-shape
# rule).
function _hazard_logsurvival(c::Compete, t::Real)
    return sum(ntuple(k -> _cause_logsurvival(c.delays[k], t), _n_branches(c)))
end

# A defective cause's `cdf`/`pdf` are already scaled by its occurrence
# probability, so its own survival and density are used as they are. The model
# quantities read the density through `branch_logdensity`, so a likelihood
# weight on a cause does not distort the race.
_cause_logsurvival(d, t::Real) = logccdf_ad_safe(d, t)
_cause_logsurvival(::Union{Sequential, Parallel}, t::Real) =
    _nonterminal_marginal_error("cdf")

# Cause-resolved log sub-density `log f_j(t) ∏_{k≠j} S_k(t) = log f_j(t) +
# Σ_{k≠j} logccdf_k(t)`, the likelihood term for an observed `(cause j, time
# t)`. Equivalently `logpdf_j(t) - logccdf_j(t) + Σ_k logccdf_k(t)` (the hazard
# form), but written as the explicit `≠ j` sum to avoid an `Inf - Inf` when a
# cause's survival underflows. AD-safe (`logccdf_ad_safe` per term; the leaf
# params flow through). `density` is `branch_logdensity` for the model
# quantities and the cause's own `_safe_step_logpdf` for the record likelihood
# of an observed `(cause j, time t)`.
function _hazard_cause_logpdf(
        c::Compete, j::Int, t::Real, density::F = branch_logdensity
    ) where {F}
    ds = Tuple(c.delays)
    1 <= j <= length(ds) || throw(BoundsError(ds, j))
    return _add_other_survivals(_cause_density(density, ds, j, t), ds, j, t, 1)
end

# The density of cause `j`, by recursion so that causes of different types
# are not boxed.
_cause_density(density, ds::Tuple{Any}, j, t) = density(first(ds), t)
function _cause_density(density, ds::Tuple, j, t)
    j == 1 && return density(first(ds), t)
    return _cause_density(density, Base.tail(ds), j - 1, t)
end

# `acc` plus the log survival of every cause but `j`, by recursion over the
# causes so the winning cause's survival is never evaluated and the sum infers.
_add_other_survivals(acc, ::Tuple{}, j, t, k) = acc
function _add_other_survivals(acc, ds::Tuple, j, t, k)
    acc = k == j ? acc : acc + _cause_logsurvival(first(ds), t)
    return _add_other_survivals(acc, Base.tail(ds), j, t, k + 1)
end

@doc """

Log density of the racing-hazard marginal any-event time `T = min_k D_k`.

The marginal density is `∑_j f_j(t) ∏_{k≠j} S_k(t)`; this is its log via the
log-sum-exp of the cause-resolved sub-densities, AD-safe (the leaf params
propagate, no `float` stripping).

See also: [`Compete`](@ref), `Distributions.probs`
"""
function logpdf(c::Compete, t::Real)
    _is_nonterminal(c) && _nonterminal_marginal_error("logpdf")
    return _chosen_again(_race_logpdf, c, t)
end
function _race_logpdf(c::Compete, t)
    n = _n_branches(c)
    terms = ntuple(
        j -> _hazard_cause_logpdf(c, j, t, _branch_gap_logpdf), n
    )
    m = maximum(terms)
    isfinite(m) || return m
    s = zero(m)
    @inbounds for term in terms
        s += _weighted_term(true, term, m)
    end
    return m + log(s)
end

pdf(c::Compete, t::Real) = exp(logpdf(c, t))

# Mean / variance of the marginal any-event time `T = min_k D_k`, by AD-safe
# fixed-node Gauss-Legendre quadrature of the survival `∏ S_k` (`E[T] = ∫ S(t)
# dt` for a non-negative `T`, `E[T²] = ∫ 2t S(t) dt`). A racing node's support
# floor may be positive; the integral runs from zero over the survival so the
# `E[T] = ∫ S` identity holds for a non-negative time.
function _hazard_marginal_window(c::Compete)
    return _follow_edge(_hazard_marginal_bound(c), _density_edges(c))
end
# Where the integral of a race's survival starts: zero, or the race's earliest
# time when that is negative. The survival is one before it either way.
_hazard_marginal_floor(c::Compete) = min(0.0, first(_hazard_bounds(c)))
# From the plain copy, as for `_hazard_bounds`.
function _hazard_marginal_bound(c::Compete)
    plain = _plain_law(c)
    hi = _break_value(_hazard_support_ceiling(plain))
    isfinite(hi) && return hi
    return _break_value(_hazard_quad_window(plain))
end

# The shared 64-node Gauss-Legendre solver for the racing-hazard moment /
# winning-probability / cause-cdf quadratures, driven through the public
# `integrate(::GaussLegendre, f, lo, hi)` (no reach into the internal rule). The
# convolution quadrature default (192 nodes) is tuned for the batched-window
# convolution path; these smooth density-weighted integrals over one window
# converge at far fewer nodes, so they use a fixed 64-node solver, which is
# accurate when the window is narrow enough (see `_hazard_panelled_integrate`
# below for the wide-window case).
const _PRIMARY = GaussLegendre(; n = 64)

# A defective race has no finite mean: with probability `∏_k (1 - p_k)` no
# cause ever fires.
function _check_proper_race(c::Compete, what)
    occurrence_probability(c) < 1 && throw(
        ArgumentError(
            "the $(what) of a Compete with defective causes is undefined: " *
                "no cause fires with probability " *
                "$(1 - occurrence_probability(c))"
        )
    )
    return nothing
end

function mean(c::Compete)
    _is_nonterminal(c) && _nonterminal_marginal_error("mean")
    _check_proper_race(c, "mean")
    return _chosen_again(_race_mean, c)
end
function _race_mean(c::Compete)
    hi = _hazard_marginal_window(c)
    lo = _hazard_marginal_floor(c)
    return lo + _hazard_panelled_integrate(
        t -> exp(_hazard_logsurvival(c, t)), lo, hi, c
    )
end

function var(c::Compete)
    _is_nonterminal(c) && _nonterminal_marginal_error("var")
    _check_proper_race(c, "variance")
    return _chosen_again(_race_var, c)
end
function _race_var(c::Compete)
    hi = _hazard_marginal_window(c)
    lo = _hazard_marginal_floor(c)
    m = _race_mean(c) - lo
    e2 = _hazard_panelled_integrate(
        t -> 2 * (t - lo) * exp(_hazard_logsurvival(c, t)), lo, hi, c
    )
    # Two independent quadratures can leave `e2 - m^2` a tiny negative for a
    # near-degenerate node; clamp to keep the variance non-negative.
    diff = e2 - m^2
    return max(zero(diff), diff)
end

@doc """

Survival of the racing-hazard marginal any-event time at `t`: `∏_k S_k(t)`.

See also: [`Compete`](@ref)
"""
ccdf(c::Compete, t::Real) = exp(_hazard_logsurvival(c, t))
logccdf(c::Compete, t::Real) = _hazard_logsurvival(c, t)

# A racing-hazard node is a univariate leaf for the survival surface (the
# forward path): its AD-safe survival is just `_hazard_logsurvival`, so an outer
# `logccdf_ad_safe`/`ccdf_ad_safe` query (e.g. a parent racing node) recurses
# through the already-AD-safe terms rather than the stock `logccdf`.
EpiAwareADTools.logccdf_ad_safe(c::Compete, t::Real) = _hazard_logsurvival(c, t)
EpiAwareADTools.ccdf_ad_safe(c::Compete, t::Real) = exp(
    _hazard_logsurvival(c, t)
)
cdf(c::Compete, t::Real) = -expm1(_hazard_logsurvival(c, t))
function logcdf(c::Compete, t::Real)
    return log1mexp(_hazard_logsurvival(c, t))
end

# A bare `rand(c::Compete)` draws the full named event record of the cause that
# won the race, and `rand(c::Compete; outcome = true)` the compact `(name,
# time)` pair; both go through the shared `Base.rand(::AbstractRNG,
# ::AbstractOneOf; outcome)` method in `Resolve.jl`, so this file only supplies
# the `Compete` record/outcome samplers those route into.

# The scalar marginal draw of a terminal Compete (its racing any-event time
# `min_k D_k`, discarding which cause won). Used by the plain flat value path
# (`child_rand!`), where a Compete child is one value slot, and wherever the
# marginal time alone is wanted.
_one_of_marginal_rand(rng::AbstractRNG, c::Compete) = _rand_outcome(rng, c)[2]

# Every cause still at risk: the product of the causes' survivals.
_one_of_logsurvival(c::Compete, t::Real) = _hazard_logsurvival(c, t)

@doc """

Score a standalone [`Compete`](@ref) cause record (the shape a bare `rand(c)`
returns): the cause-resolved sub-density `f_j(t) ∏_{k≠j} S_k(t)` of the winning
cause `j` at time `t` (the winning probability is derived from the hazards, so
there is no share term), so `logpdf(c, rand(c))` round-trips. A
column table (a `NamedTuple` of vectors) is a multi-record source, summed per
row.

A record with no cause scores `0` unless it carries a follow-up time
`obs_time = D`: it is then right censored at `D` and scores
`Σ_k log S_k(D - o)`, the probability that no cause has fired by `D` (a
defective cause's never-firing mass stays in it). A cause observed after `D` is
an error.

See also: `rand`, [`event_names`](@ref),
[`reserved_record_fields`](@ref)
"""
logpdf(c::Compete, x::NamedTuple) = _one_of_record_logpdf(c, x)

# Score one record of a `Compete` from the outcome `obs_i` it observed (`0` for
# none), its origin `o`, that outcome's time `y` and its follow-up time `D`,
# each `NaN` when not seen.
function _one_of_times_logpdf(c::Compete, obs_i, o, y, D)
    obs_i == 0 && return _one_of_at_risk_logpdf(c, o, D)
    isnan(o) && return 0.0
    return _hazard_cause_logpdf(c, obs_i, y - o, _safe_step_logpdf)
end

# Racing-hazard form of `_rand_outcome`; documented on the internal umbrella
# comment on `function _rand_outcome end` in `Resolve.jl`. Draws a latent time
# per cause and returns the `argmin` cause name with its `min` time.
function _rand_outcome(rng::AbstractRNG, c::Compete)
    if _is_nonterminal(c)
        name, t = _rand_outcome(rng, _first_steps(c))
        won = c.delays[findfirst(==(name), component_names(c))]
        return name, t + _total_time(map(d -> rand(rng, d), _later_steps(won)))
    end
    n = _n_branches(c)
    best_i = 0
    best_t = missing
    @inbounds for k in 1:n
        t = rand(rng, c.delays[k])
        # A defective cause draws `missing` when it does not fire.
        t === missing && continue
        if best_i == 0 || t < best_t
            best_t = t
            best_i = k
        end
    end
    # No cause fired: the race records no event time.
    best_i == 0 && return component_names(c)[1], missing
    return component_names(c)[best_i], best_t
end
_rand_outcome(c::Compete) = _rand_outcome(default_rng(), c)

@doc """

The derived per-cause winning probabilities of a racing-hazard
[`Compete`](@ref) node: `P(cause = j) = ∫ f_j(t) ∏_{k≠j} S_k(t) dt`,
returned as a `NamedTuple` keyed by the outcome names.

This is the [`Compete`](@ref) method of `Distributions.probs`, the standard
mixture-weight reader: it gives the same per-outcome split [`Resolve`](@ref)
returns from its declared shares, but derived here from the
hazards rather than declared.

Computed by AD-safe fixed-node Gauss-Legendre quadrature of the cause-resolved
sub-density over the marginal support, panelled at each cause's own quantile
(or moment) markers so a wide window doesn't starve the region where the mass
actually sits (`_hazard_panelled_integrate`). The probabilities are
sub-stochastic-free (they sum to one for proper, eventually-certain causes); a
node whose causes can leave residual survival at `+∞` (a defective cause) sums
to less than one, the deficit being the never-resolved mass.

# Arguments
- `c`: the [`Compete`](@ref) node whose derived per-cause winning split to read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

See also: [`Compete`](@ref), [`occurrence_probability`](@ref)
"""
function probs(c::Compete)
    _is_nonterminal(c) && return probs(_first_steps(c))
    _check_no_discrete_cause(c, "`probs`")
    winning = _chosen_again_tuple(_race_probs, c, Val(_n_branches(c)))
    return NamedTuple{component_names(c)}(winning)
end
function _race_probs(c::Compete)
    lo, hi = _hazard_window(c)
    n = _n_branches(c)
    # Computed once and shared across every cause's integral below: the
    # breaks depend only on `c`'s causes and the window, not on which cause
    # is winning.
    breaks = _hazard_panel_breaks(c, _break_value(lo), _break_value(hi))
    starts = _hazard_starts(c)
    edges = _density_edges(c)
    winning = ntuple(n) do j
        _cause_winning_mass(c, j, lo, hi, breaks, starts, edges)
    end
    # The winning split is mathematically sub-stochastic: it sums to
    # `1 - ∏ S_k(∞) ≤ 1`, the deficit being a defective cause's never-resolved
    # mass. Gauss-Legendre quadrature can overshoot slightly above one for
    # proper (eventually-certain) causes, so rescale down to a valid probability
    # vector in that case, leaving a genuine sub-one defective deficit intact.
    total = sum(winning)
    return total > one(total) ? winning ./ total : winning
end

# The probability that cause `j` wins. A cause with a density wins with the
# integral of its sub-density over the window. A point-mass cause at `c` (a
# deterministic cut-off such as a fixed isolation time) has no density to
# integrate: it wins when every other cause is still waiting at `c`, with
# probability `∏_{k≠j} S_k(c)`.
function _cause_winning_mass(
        c::Compete, j::Int, lo, hi, breaks, starts, edges
    )
    point = _point_mass(c.delays[j])
    point === nothing || return exp(_others_logsurvival(c, j, point))
    return _hazard_integrate_over_breaks(
        t -> exp(_hazard_cause_logpdf(c, j, t)), lo, hi, breaks, starts, edges,
        starts[j]
    )
end

# The location of a point-mass cause, or `nothing` for a cause with a density.
_point_mass(d::Distributions.Dirac) = d.value
function _point_mass(d::Distributions.DiscreteAffineDistribution)
    at = _point_mass(d.ρ)
    return at === nothing ? nothing : d.μ + d.σ * at
end
_point_mass(d) = nothing

# The winning probabilities integrate each cause's density, which a discrete
# delay does not have. A fixed time is handled without one.
function _has_no_density(d)
    return value_support(typeof(d)) === Discrete && _point_mass(d) === nothing
end
function _check_no_discrete_cause(c::Compete, what)
    any(_has_no_density, c.delays) && throw(
        ArgumentError(
            "$what of a race needs continuous delays, and one here is " *
                "discrete (a count, an interval-censored delay or a " *
                "modified fixed time)"
        )
    )
    return nothing
end

# The log probability that every cause other than `j` is still waiting at `t`.
function _others_logsurvival(c::Compete, j::Int, t::Real)
    n = _n_branches(c)
    return sum(
        ntuple(
            k -> k == j ? zero(_cause_logsurvival(c.delays[k], t)) :
                _cause_logsurvival(c.delays[k], t), n
        )
    )
end

# The race's quadrature domain: its support floor to its ceiling, or, for an
# unbounded cause support, to a finite high-quantile window. Bound
# unconditionally (a ternary, not `isfinite(hi) || (hi = ...)`), so a closure
# capturing `hi` passes JET's `local variable hi is not defined` check.
function _hazard_window(c::Compete)
    edges = _density_edges(c)
    lo, hi = _hazard_bounds(c)
    return _follow_edge(lo, edges), _follow_edge(hi, edges)
end
# The window is chosen from the race's plain copy, so that every backend
# integrates on the same grid: a quantile or moment that a backend's numbers
# cannot reach would otherwise send it to a fallback window. An end on a
# density edge takes the edge's derivative back in `_follow_edge`.
function _hazard_bounds(c::Compete)
    plain = _plain_law(c)
    lo = _break_value(_hazard_support_floor(plain))
    hi_raw = _break_value(_hazard_support_ceiling(plain))
    hi = isfinite(hi_raw) ? hi_raw :
        max(lo, 0.0) + _break_value(_hazard_quad_window(plain))
    return lo, hi
end

# `f()`, or `default` when a delay cannot give what `f` asks of it: it has no
# such method, has no such value at its parameters, or its numerical search gave
# up (an `ErrorException`). One such delay then does not stop a whole node from
# being integrated. Any other error is a bug.
const _Unavailable = Union{
    MethodError, DomainError, ArgumentError, ErrorException,
}
function _try_or(f, default)
    try
        return f()
    catch err
        err isa _Unavailable || rethrow()
        return default
    end
end

# Component-robust support floor/ceiling for the shared quadrature domain: a
# per-cause `minimum`/`maximum` that throws (a composite/convolved cause with
# no such method) contributes `0`/`Inf` respectively instead of stopping the
# whole node's `probs`/`mean`/`var` from computing over the other causes.
function _hazard_support_floor(c::Compete)
    return minimum(map(_support_floor, c.delays))
end
# A cause with no earliest time starts where almost none of its mass is earlier.
function _support_floor(d)
    lo = _try_or(() -> float(minimum(d)), 0.0)
    lo == -Inf || return lo
    return oftype(lo, _plain_quantile(d, _mass_level(d, 1.0e-16)))
end
function _hazard_support_ceiling(c::Compete)
    ends = map(d -> _try_or(() -> float(maximum(d)), Inf), c.delays)
    # A race is over once a cause that is certain to happen reaches its end.
    over = map(c.delays, ends) do d, stop
        occurrence_probability(d) < 1 ? oftype(stop, Inf) : stop
    end
    return min(minimum(over), maximum(ends))
end

# A finite quadrature window for a cause with unbounded support: a high
# quantile of the soonest-firing marginal, so the tail beyond it carries
# negligible mass for the winning-probability integral. Falls back to a
# moment-based window (`mean + 10*std`) when a cause has no `quantile` method
# (e.g. a composite/convolved cause) or the quantile at `1 - 1e-12` of the mass
# it holds is itself non-finite; a cause
# with neither a usable `quantile` nor usable moments is ignored rather than
# letting it poison the shared window. Errors only if no cause has any usable
# bound.
#
# This only chooses the window's SIZE. Making the quadrature accurate over
# that window (however wide) is `_hazard_panelled_integrate`'s job, below.
function _hazard_quad_window(c::Compete)
    windows = filter(
        isfinite, map(_component_quad_window, c.delays)
    )
    isempty(windows) && throw(
        ArgumentError(
            "no cause of this Compete node has a usable quadrature " *
                "window (a finite far `quantile(cause, p)` and a finite " *
                "`mean`/`std` are both unavailable for every cause); provide " *
                "at least one cause with one of these"
        )
    )
    return maximum(windows)
end

# The quadrature window bound for one cause: its own far quantile when
# finite, else a moment-based `mean + 10*std` window, else `Inf` (no
# usable bound; the caller ignores this cause).
function _component_quad_window(d)
    q = _try_or(() -> _plain_quantile(d, _mass_level(d, 1 - 1.0e-12)), Inf)
    isfinite(q) && return q
    return _try_or(() -> float(mean(d) + 10 * std(d)), Inf)
end

# ----------------------------------------------------------------------------
# Quantile-panelled quadrature for a wide shared window
# ----------------------------------------------------------------------------
#
# A fixed 64-node Gauss-Legendre rule over the FULL shared window (`_PRIMARY`)
# is accurate when the window is narrow relative to where the causes' mass
# sits, but for a wide window (a genuinely heavy-tailed cause, e.g.
# `Pareto(0.5, 1.0)`, whose own quantile is finite but huge; or an ordinary
# composite cause whose moment-based fallback window is itself large) the
# nodes spread across the whole domain and starve the region that actually
# carries the mass -- the returned answer can be badly wrong (off by 100%,
# including the wrong cause winning) while still looking like a valid split.
#
# So the window is split at each cause's own quantiles, and node density follows
# the mass rather than the window width. Breaks come from every cause, because
# the mass can sit at any cause's scale, not only the one that set the window.

# Interior panel breaks for one cause: its own quantile ladder when
# available, filtered to those strictly inside `(lo, hi)`, else a
# `mean`/`std`-based ladder mirroring `_component_quad_window`'s own moment
# fallback (a composite/convolved cause with no `quantile` method still gets
# graduated resolution around its own scale). A cause's own finite support
# boundary is a break in its own right (a discontinuity, e.g. `Pareto`'s
# density jumps from zero at its lower bound), not just a quantile.
const _HAZARD_PANEL_PROBS = (
    0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.9999, 1 - 1.0e-8,
)

# A break is where a panel starts, not part of the integrand. The integral does
# not depend on where a break sits inside a smooth stretch, so breaks are taken
# at their primal value and carry no derivative. It does depend on where a
# density jumps, so a break at an edge takes the edge's derivative back
# (`_follow_edge`).
_break_value(x) = Float64(primal(x))
# A law's quantile as a plain number, with no derivative. Enzyme compiles even
# what it is told carries none, and the search for a mixture's quantile is then
# an LLVM error on Julia 1.12, so the barrier keeps it out.
@noinline _plain_quantile(d, p, find = quantile) =
    _break_value(Base.inferencebarrier(find)(d, p))::Float64

# A defective cause's `cdf` tops out at its occurrence probability, so a window
# or break at probability level `q` is taken at `q` of the mass it holds.
_mass_level(d, q) = q * Float64(primal(occurrence_probability(d)))

function _cause_panel_breaks(d, lo::Float64, hi::Float64)
    breaks = Float64[]
    for bound in (
            _try_or(() -> _break_value(minimum(d)), NaN),
            _try_or(() -> _break_value(maximum(d)), NaN),
        )
        isfinite(bound) && lo < bound < hi && push!(breaks, bound)
    end
    for b in density_breaks(d)
        v = _try_or(() -> _break_value(b), NaN)
        isfinite(v) && lo < v < hi && push!(breaks, v)
    end
    got_quantile = false
    for p in _HAZARD_PANEL_PROBS
        q = _try_or(() -> _plain_quantile(d, _mass_level(d, p)), NaN)
        if isfinite(q)
            got_quantile = true
            lo < q < hi && push!(breaks, q)
        end
    end
    got_quantile && return breaks
    m = _try_or(() -> _break_value(mean(d)), NaN)
    s = _try_or(() -> _break_value(std(d)), NaN)
    (isfinite(m) && isfinite(s) && s > 0) || return breaks
    for k in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0)
        b = m + k * s
        lo < b < hi && push!(breaks, b)
    end
    return breaks
end

# The density of a race or a split jumps where that of one of its delays does,
# or where one of them starts or ends inside the support of the whole.
function density_breaks(c::AbstractOneOf)
    lo, hi = _break_value(minimum(c)), _break_value(maximum(c))
    points = map(c.delays) do d
        _is_no_event(d) && return Float64[]
        return collect(promote(minimum(d), maximum(d), density_breaks(d)...))
    end
    days = _count_days(c)
    return filter(
        x -> lo < _break_value(x) < hi, reduce(vcat, (points..., days...))
    )
end

# The days in `[lo, hi]` on which a count in the race can win, as a tuple of one
# vector, or an empty one for a race with no count. The race's survival, and so
# the density of its other causes, steps down on each. The last is when the race
# is all but over, at the far quantile of the count or, if it is sooner, of a
# cause that is certain to happen. They are places to cut an integral, chosen
# from the parameters, and carry no derivative.
_count_days(::AbstractOneOf, lo = 0.0, hi = Inf) = ()
_count_days(c::Compete, lo = 0.0, hi = Inf) =
    _days_of(_counts_in(c.delays), c, lo, hi)
_counts_in(::Tuple{}) = ()
function _counts_in(delays::Tuple)
    later = _counts_in(Base.tail(delays))
    return _has_no_density(first(delays)) ? (first(delays), later...) : later
end
_days_of(::Tuple{}, c, lo, hi) = ()
@noinline function _days_of(counts::Tuple, c, lo, hi)
    over = minimum(_plain_law(c).delays) do d
        certain = _has_no_density(d) || occurrence_probability(d) >= 1
        return certain ? _component_quad_window(d) : Inf
    end
    return _survival_jumps(counts, lo, min(hi, over))
end

# Where a cause's density can jump, with derivatives: the ends of its support,
# `NaN` for one that is infinite or that the cause does not define, and its own
# `density_breaks`. A list of edges is a tuple whose members are numbers or, for
# a law whose number of breaks its type does not say, vectors of them.
function _density_edges(c::AbstractOneOf)
    return _flatten_edges(map(_cause_edges, c.delays)...)
end
_cause_edges(d) = (_cause_ends(d)..., _live_breaks(d)...)
function _cause_ends(d)
    return (
        _has_edge(minimum, d) ? float(minimum(d)) : NaN,
        _has_edge(maximum, d) ? float(maximum(d)) : NaN,
    )
end
# Some laws return a vector or an empty tuple depending on their parameters, so
# which it is comes from the type.
_live_breaks(d) = _break_list(Base.promote_op(density_breaks, typeof(d)), d)
_break_list(::Type{<:Tuple}, d) = density_breaks(d)
function _break_list(::Type, d)
    T = _score_type(typeof(d))
    return (collect(T, density_breaks(d)),)
end
_has_edge(edge::F, d) where {F} = _try_or(() -> isfinite(edge(d)), false)
_flatten_edges() = ()
_flatten_edges(edges::Tuple, rest...) = (edges..., _flatten_edges(rest...)...)

# The number type of a point that may sit on one of the edges.
_edge_type(edges::Tuple) = promote_type(map(eltype, edges)...)

# The point `x`, as the edge it sits on when there is one.
_follow_edge(x, ::Tuple{}) = x
function _follow_edge(x, edges::Tuple)
    T = promote_type(typeof(x), _edge_type(edges))
    # A number is a list of itself.
    for edge in first(edges)
        _break_value(edge) == _break_value(x) && return T(edge)
    end
    return T(_follow_edge(x, Base.tail(edges)))
end
# A loop when the edges are of one type: there can be too many for the types of
# the recursion above to be inferred.
function _follow_edge(x, edges::Tuple{E, Vararg{E}}) where {E <: Real}
    T = promote_type(typeof(x), E)
    for edge in edges
        _break_value(edge) == _break_value(x) && return T(edge)
    end
    return T(x)
end

# Every cause's breaks, pooled, sorted and deduplicated (a shared marker two
# causes agree on is one panel edge, not two).
function _hazard_panel_breaks(c::Compete, lo::Float64, hi::Float64)
    breaks = Float64[]
    # From the plain copy, for the same grid on every backend (see
    # `_hazard_bounds`).
    plain = _plain_law(c)
    for d in plain.delays
        append!(breaks, _cause_panel_breaks(d, lo, hi))
    end
    for days in _count_days(plain, lo, hi)
        append!(breaks, filter(x -> lo < x < hi, days))
    end
    sort!(unique!(breaks))
    return breaks
end

# Per-panel rule: far fewer nodes than the single-window `_PRIMARY`, since
# panelling already concentrates them where the mass is. `n = 16` mirrors
# ConvolvedDistributions' own tuned choice for its analogous quantile-panelled
# quadrature (accurate to ~1e-10 on a smooth per-panel integrand there).
const _HAZARD_PANEL_GL = GaussLegendre(; n = 16)

# Where each cause's support starts. A density can be infinite there (a Gamma
# or Weibull with shape below one).
function _hazard_starts(c::Compete)
    starts = map(d -> _try_or(() -> _break_value(minimum(d)), -Inf), c.delays)
    return collect(Float64, starts)
end

# Integrate `f` over `[lo, hi]`, a panel at a time between the interior
# `breaks` of `_hazard_panel_breaks`. `f` is zero up to the break `from`, and is
# not evaluated there: a density below its support can have a `NaN` derivative.
function _hazard_integrate_over_breaks(
        f::F, lo, hi, breaks, starts, edges, from = -Inf
    ) where {F}
    _break_value(hi) <= from && return zero(
        promote_type(typeof(lo), typeof(hi), _edge_type(edges))
    )
    isempty(breaks) && return integrate(_PRIMARY, f, lo, hi)
    at(i) = _follow_edge(breaks[i], edges)
    n, k = length(breaks), count(<=(from), breaks)
    first_edge = k == 0 ? promote(lo, at(1))[1] : promote(lo, at(k))[2]
    k == n && return _integrate_panel(f, first_edge, hi, starts)
    acc = _integrate_panel(f, first_edge, at(k + 1), starts)
    for i in (k + 1):(n - 1)
        acc += _integrate_panel(f, at(i), at(i + 1), starts)
    end
    return acc + _integrate_panel(f, at(n), hi, starts)
end

# One panel `[a, b]`. Near a start `s` a density behaves like a power of
# `t - s`, possibly a negative one, which a rule on evenly scaled nodes
# integrates badly. A panel that begins at the start uses `t = a + (b - a) v^10`
# and a panel wide relative to its distance from the start uses `log(t - s)`;
# the integrand is smooth in both.
function _integrate_panel(f::F, a, b, starts) where {F}
    left, right = _break_value(a), _break_value(b)
    s = maximum(x -> x <= left ? x : -Inf, starts)
    if left == s
        # A node that rounds onto the start would evaluate an infinite density.
        nudge = nextfloat(left) - left
        g = function (v)
            t = a + (b - a) * v^10
            t = _break_value(t) > left ? t : t + nudge
            return f(t) * (b - a) * 10 * v^9
        end
        return integrate(_HAZARD_PANEL_GL, g, 0.0, 1.0)
    elseif right - s > 8 * (left - s)
        width = log((b - s) / (a - s))
        h = v -> _log_scale_integrand(f, a - s, s, width, v)
        return integrate(_HAZARD_PANEL_GL, h, 0.0, 1.0)
    end
    return integrate(_HAZARD_PANEL_GL, f, a, b)
end
function _log_scale_integrand(f::F, gap, s, width, v) where {F}
    x = gap * exp(width * v)
    return f(s + x) * x * width
end

@doc """

Integrate `f` over `[lo, hi]`, splitting at each of `c`'s causes' own
quantile (or moment) markers so a wide shared window doesn't starve the
region where the mass actually sits. Falls back to the single-window
`_PRIMARY` rule when there are no interior breaks (a window that's already
narrow, or every cause lacking a usable quantile/moment marker).

See also: [`probs`](@ref), [`mean`](@ref), [`var`](@ref)
"""
function _hazard_panelled_integrate(
        f::F, lo, hi, c::Compete, from = -Inf
    ) where {F}
    breaks = _hazard_panel_breaks(c, _break_value(lo), _break_value(hi))
    return _hazard_integrate_over_breaks(
        f, lo, hi, breaks, _hazard_starts(c), _density_edges(c), from
    )
end

@doc """

The probability that any (non-no-event) outcome occurs for a one_of node.

For a racing-hazard [`Compete`](@ref) node it is `1 - ∏_k (1 - p_k)`, where
`p_k` is each cause's own `occurrence_probability`: one when every cause is
proper, below one when every cause can fail to fire. It equals the sum of the
per-cause split `Distributions.probs` returns, computed exactly rather than by
quadrature. For a fixed-probability [`Resolve`](@ref) node it is one minus the
no-event branch mass.

# Arguments
- `c`: the [`Compete`](@ref) node whose any-event probability to read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
occurrence_probability(node)

# output

1.0
```

# See also
- `Distributions.probs`: the per-outcome winning split.
"""
function occurrence_probability(c::Compete)
    if _is_nonterminal(c)
        # The rest of an outcome that is a chain can also stop short.
        later = map(d -> _all_occur(_later_steps(d)), c.delays)
        all(isone, later) && return occurrence_probability(_first_steps(c))
        return sum(map(*, values(probs(c)), later))
    end
    # Each cause eventually fires with its own occurrence probability, so the
    # race fires unless every cause fails to.
    return 1 - prod(d -> 1 - occurrence_probability(d), c.delays)
end

# ----------------------------------------------------------------------------
# Cause-resolved sub-density leaf (per-outcome delay)
# ----------------------------------------------------------------------------
#
# The per-outcome sub-density stream of a racing-hazard node is
# sub-stochastic: each outcome's mass equals its derived winning probability,
# the deficit being the one_of fraction. `_HazardCauseDelay` is the
# cause-resolved sub-density of one
# cause `j` of a [`Compete`](@ref) node as a (defective) univariate
# distribution: its `pdf` is `f_j(t) ∏_{k≠j} S_k(t)` and its `cdf` is that
# sub-density integrated from the support floor to `t` (the cause-`j` winning
# probability accumulated by time `t`). Discretised by interval censoring, its
# masses are exactly the sub-stochastic per-outcome stream (no renormalise);
# the ComposableRecurrences extension is its intended consumer. AD-safe: the
# leaf params flow through the log-sum / quadrature.
struct _HazardCauseDelay{H <: Compete} <: UnivariateDistribution{Continuous}
    node::H
    cause::Int
end

# The cause-resolved delay is defective: its mass is the cause's winning
# probability, so `cdf(d, Inf) == occurrence_probability(d)`.
function occurrence_probability(d::_HazardCauseDelay)
    return probs(d.node)[d.cause]
end

# A window for quadrature over the cause-resolved delay (ConvolvedDistributions
# asks for one at a level `p` of the mass it holds), not a true quantile:
# `cdf(d, quantile(d, p)) != p`. The delay lives on the race's time axis, so use
# the race time's quantile at the same fraction of the race's own mass, which
# stays finite when causes are defective.
function quantile(d::_HazardCauseDelay, p::Real)
    q = min(p / Float64(primal(occurrence_probability(d))), 1.0)
    return quantile(d.node, _mass_level(d.node, q))
end

# The cause is picked by number, so its ends would be a whole number for a
# count and a decimal for a delay; they are always decimals.
Base.minimum(d::_HazardCauseDelay) = float(minimum(d.node.delays[d.cause]))
Base.maximum(d::_HazardCauseDelay) = float(maximum(d.node.delays[d.cause]))
function insupport(d::_HazardCauseDelay, x::Real)
    return insupport(d.node.delays[d.cause], x)
end
function logpdf(d::_HazardCauseDelay, t::Real)
    return _hazard_cause_logpdf(d.node, d.cause, t, _branch_gap_logpdf)
end
pdf(d::_HazardCauseDelay, t::Real) = exp(logpdf(d, t))

# The cause-`j` winning probability accumulated by `t`:
# `∫_lo^t f_j ∏_{k≠j} S_k`. Quantile-panelled Gauss-Legendre over the support
# floor to `t` (AD-safe; the leaf params flow through the integrand), same as
# `probs`: `t` can be arbitrarily far out for a heavy-tailed node, so a single
# fixed-node rule over `[lo, t]` is exactly the wide-window failure mode
# `_hazard_panelled_integrate` guards against. A `t` at or below the floor has
# zero mass. Integrated over the same window as `probs`, so beyond it (and at
# `Inf`) the cdf is the cause's winning probability rather than a wider, less
# accurate integral.
# Where a count's masses stop: its quantile at 1 - 1e-12 of its mass. Chosen
# from its parameters, like a node count, it carries no derivative.
_points_end(count) = _component_quad_window(count)

cdf(d::_HazardCauseDelay, t::Real) = _chosen_again(_cause_cdf, d, t)
function _cause_cdf(d::_HazardCauseDelay, t::Real)
    point = _point_mass(d.node.delays[d.cause])
    if point !== nothing
        mass = exp(_others_logsurvival(d.node, d.cause, point))
        return t < point ? zero(mass) : mass
    end
    lo, hi = _hazard_window(d.node)
    # A cause on whole days has no density to integrate: its masses, which
    # `_mass_in` sums for a window, are summed up to and including `t`. They
    # stop at the count's own far quantile, past which it holds no more than
    # 1e-12 of its mass, as the race's window can reach far beyond it.
    count = d.node.delays[d.cause]
    if _has_no_density(count)
        stop = min(_just_after(t), hi, _just_after(_points_end(count)))
        return _sum_points(one, d, minimum(d), stop)
    end
    t <= lo && return zero(float(t))
    return _hazard_panelled_integrate(
        u -> exp(_hazard_cause_logpdf(d.node, d.cause, u)),
        lo, float(min(t, hi)), d.node, _hazard_starts(d.node)[d.cause]
    )
end

@doc """

Print a [`Compete`](@ref) node as a recursive indented tree.

See also: [`Compete`](@ref)
"""
function Base.show(io::IO, ::MIME"text/plain", c::Compete)
    _show_composer_tree(io, c)
    return nothing
end

function Base.show(io::IO, c::Compete)
    names = component_names(c)
    parts = ["$(names[k])~$(c.delays[k])" for k in 1:_n_branches(c)]
    print(io, "Compete(", join(parts, " | "), ")")
    return nothing
end
