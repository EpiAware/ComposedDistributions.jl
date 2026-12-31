# A race of defective causes. Following the ecosystem convention (owned by
# ConvolvedDistributions), a defective law's `cdf` and `pdf` are already
# scaled by its occurrence probability `p`, so `cdf(d, ∞) = p`. The race uses
# each cause's survival `1 - cdf` and density as they are, and fails to fire
# with probability `∏ (1 - p_k)`.

# A stand-in for a defective law: it fires with probability `p`, after the
# inner delay when it does, and draws `missing` when it does not.
@testsnippet DefectiveCause begin
    using ComposedDistributions
    using Distributions
    using Random
    import Distributions: cdf, logpdf, maximum, minimum, params, pdf, quantile

    struct MaybeFires{D} <: ContinuousUnivariateDistribution
        dist::D
        p::Float64
    end
    cdf(d::MaybeFires, x::Real) = d.p * cdf(d.dist, x)
    pdf(d::MaybeFires, x::Real) = d.p * pdf(d.dist, x)
    logpdf(d::MaybeFires, x::Real) = log(d.p) + logpdf(d.dist, x)
    # Defined only up to the mass the law holds.
    function quantile(d::MaybeFires, q::Real)
        q <= d.p || throw(DomainError(q, "above the occurrence probability"))
        return quantile(d.dist, q / d.p)
    end
    minimum(d::MaybeFires) = minimum(d.dist)
    maximum(d::MaybeFires) = maximum(d.dist)
    params(d::MaybeFires) = params(d.dist)
    ComposedDistributions.occurrence_probability(d::MaybeFires) = d.p
    function Base.rand(rng::AbstractRNG, d::MaybeFires)
        return rand(rng) < d.p ? rand(rng, d.dist) : missing
    end
end

@testitem "Compete: defective causes, analytic density and mass" setup = [
    DefectiveCause,
] begin
    λ1, λ2, p1 = 0.5, 0.2, 0.3
    node = compete(
        :death => MaybeFires(Exponential(1 / λ1), p1),
        :recover => Exponential(1 / λ2)
    )
    # Cause-resolved and marginal densities against the closed form.
    S1(t) = 1 - p1 * (1 - exp(-λ1 * t))
    S2(t) = exp(-λ2 * t)
    for t in (0.1, 1.0, 4.0)
        f1 = p1 * λ1 * exp(-λ1 * t) * S2(t)
        f2 = λ2 * exp(-λ2 * t) * S1(t)
        @test pdf(node, t) ≈ f1 + f2
        @test logpdf(node, (origin = 0.0, death = t, recover = missing)) ≈
            log(f1)
        @test ccdf(node, t) ≈ S1(t) * S2(t)
    end
    # A proper second cause always fires, so the race always does.
    @test occurrence_probability(node) == 1.0
    # `probs` integrates numerically; `occurrence_probability` is exact.
    @test sum(values(probs(node))) ≈ 1.0 atol = 1.0e-3

    # Every cause defective: the race fails with probability ∏ (1 - p_k).
    both = compete(
        :death => MaybeFires(Exponential(2.0), 0.3),
        :recover => MaybeFires(Gamma(2.0, 1.5), 0.6)
    )
    expected = 1 - (1 - 0.3) * (1 - 0.6)
    @test occurrence_probability(both) ≈ expected
    @test cdf(both, 1.0e4) ≈ expected
    @test sum(values(probs(both))) ≈ expected atol = 1.0e-3
    @test_throws ArgumentError mean(both)
    @test_throws ArgumentError var(both)

    # With every cause proper the race is unchanged.
    proper = compete(:death => Exponential(2.0), :recover => Gamma(2.0, 1.5))
    same = compete(
        :death => MaybeFires(Exponential(2.0), 1.0),
        :recover => Gamma(2.0, 1.5)
    )
    @test logpdf(same, 1.3) ≈ logpdf(proper, 1.3)
    @test all(values(probs(same)) .≈ values(probs(proper)))
end

@testitem "Compete: defective causes, sampling frequencies" setup = [
    DefectiveCause,
] begin
    both = compete(
        :death => MaybeFires(Exponential(2.0), 0.3),
        :recover => MaybeFires(Gamma(2.0, 1.5), 0.6)
    )
    rng = MersenneTwister(20261213)
    n = 40_000
    draws = [rand(rng, both) for _ in 1:n]
    none = count(r -> r.death === missing && r.recover === missing, draws)
    deaths = count(r -> r.death !== missing, draws)
    @test none / n ≈ (1 - 0.3) * (1 - 0.6) atol = 0.01
    @test deaths / n ≈ probs(both).death atol = 0.01
    # A draw with no event is a latent non-occurrence: it contributes no
    # likelihood term, as for a no-event Resolve outcome.
    rec = first(
        filter(r -> r.death === missing && r.recover === missing, draws)
    )
    @test logpdf(both, rec) == 0.0
end

@testitem "Compete: defective causes differentiate" setup = [
    DefectiveCause,
] begin
    using ForwardDiff

    # The occurrence probability enters through the scaled cdf and density,
    # so differentiate through the race built from θ.
    struct DualFires{D, P} <: ContinuousUnivariateDistribution
        dist::D
        p::P
    end
    Distributions.logpdf(d::DualFires, x::Real) =
        log(d.p) + Distributions.logpdf(d.dist, x)
    Distributions.pdf(d::DualFires, x::Real) = exp(Distributions.logpdf(d, x))
    Distributions.cdf(d::DualFires, x::Real) =
        d.p * Distributions.cdf(d.dist, x)
    Distributions.quantile(d::DualFires, q::Real) =
        Distributions.quantile(d.dist, q / d.p)
    Distributions.minimum(d::DualFires) = minimum(d.dist)
    Distributions.maximum(d::DualFires) = maximum(d.dist)
    Distributions.params(d::DualFires) = params(d.dist)
    ComposedDistributions.occurrence_probability(d::DualFires) = d.p
    # The AD-safe survival of the scaled law, `log(1 - p F)`, as a defective
    # wrapper provides it.
    function ComposedDistributions.EpiAwareADTools.logccdf_ad_safe(
            d::DualFires, x::Real
        )
        tools = ComposedDistributions.EpiAwareADTools
        return log1p(-d.p * exp(tools.logcdf_ad_safe(d.dist, x)))
    end

    function f(θ)
        node = compete(
            :death => DualFires(Gamma(θ[1], 1.0), θ[2]),
            :recover => Exponential(3.0)
        )
        return logpdf(node, 1.7) +
            logpdf(node, (origin = 0.0, death = 0.9, recover = missing))
    end
    θ = [2.0, 0.4]
    g = ForwardDiff.gradient(f, θ)
    h = 1.0e-6
    fd = map(eachindex(θ)) do i
        e = zeros(length(θ))
        e[i] = h
        (f(θ .+ e) - f(θ .- e)) / (2h)
    end
    @test g ≈ fd rtol = 1.0e-5
end

@testitem "Compete: a ModifiedDistributions defective cause" begin
    using ComposedDistributions
    using Distributions
    using ModifiedDistributions
    using Random

    # `gate` switches the hazard off outside a window, so the event never
    # occurs with probability 1 - occurrence_probability: a defective law
    # whose cdf is scaled by its occurrence probability.
    death = gate(Exponential(2.0), 0.5, 3.0)
    recover = gate(Gamma(2.0, 1.5), 0.0, 4.0)
    p1 = occurrence_probability(death)
    p2 = occurrence_probability(recover)
    @test p1 < 1 && p2 < 1
    @test cdf(death, 1.0e3) ≈ p1
    node = compete(:death => death, :recover => recover)
    @test occurrence_probability(node) ≈ 1 - (1 - p1) * (1 - p2)
    @test cdf(node, 1.0e3) ≈ occurrence_probability(node)
    split = probs(node)
    @test sum(values(split)) ≈ occurrence_probability(node) atol = 1.0e-3

    # Against Monte Carlo draws of the race.
    rng = MersenneTwister(20261213)
    n = 40_000
    draws = [rand(rng, node) for _ in 1:n]
    time(r) = r.death === missing ? r.recover : r.death
    none = count(r -> time(r) === missing, draws)
    @test none / n ≈ (1 - p1) * (1 - p2) atol = 0.01
    @test count(r -> r.death !== missing, draws) / n ≈ split.death atol = 0.01
    survived = count(r -> time(r) === missing || time(r) > 2.0, draws)
    @test survived / n ≈ ccdf(node, 2.0) atol = 0.01
end

@testitem "Compete: probs differentiates with unbounded causes" begin
    using ComposedDistributions
    using Distributions
    using ForwardDiff

    # The quadrature window's upper end carries the parameters' duals; the
    # panel breaks are placed at its primal value.
    f(θ) = probs(
        compete(:death => Exponential(θ[1]), :recover => Gamma(2.0, θ[2]))
    ).death
    θ = [2.0, 1.5]
    g = ForwardDiff.gradient(f, θ)
    h = 1.0e-6
    fd = map(eachindex(θ)) do i
        e = zeros(length(θ))
        e[i] = h
        (f(θ .+ e) - f(θ .- e)) / (2h)
    end
    @test g ≈ fd rtol = 1.0e-4
end

@testitem "Compete: a cause-resolved delay holds its winning probability" setup = [
    DefectiveCause,
] begin
    using ComposedDistributions: _HazardCauseDelay

    # Each cause's delay is defective, with mass its winning probability, for
    # a proper race and for one of defective causes alike.
    for node in (
            compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0)),
            compete(
                :death => MaybeFires(Exponential(2.0), 0.3),
                :recover => MaybeFires(Gamma(2.0, 1.5), 0.6)
            ),
        )
        split = probs(node)
        for (j, name) in enumerate(keys(split))
            d = _HazardCauseDelay(node, j)
            @test occurrence_probability(d) == split[name]
            @test cdf(d, Inf) ≈ occurrence_probability(d)
            @test cdf(d, 1.0e4) ≈ occurrence_probability(d)
            @test isfinite(quantile(d, 0.99 * occurrence_probability(d)))
        end
        @test sum(
            d -> occurrence_probability(_HazardCauseDelay(node, d)), 1:2
        ) ≈
            occurrence_probability(node) atol = 1.0e-3
    end
end

@testitem "Compete: a point-mass cause is a deterministic cut-off" begin
    using ComposedDistributions, Distributions, Random

    transmit = Gamma(2.5, 2.0)
    race = compete(:transmit => transmit, :isolate => Dirac(3.0))
    p = probs(race)
    # The point mass wins when the other cause is still waiting at its point.
    @test p.isolate ≈ ccdf(transmit, 3.0)
    @test p.transmit ≈ cdf(transmit, 3.0) rtol = 1.0e-6
    @test sum(p) ≈ 1 rtol = 1.0e-6
    # Draws agree with the shares.
    rng = Xoshiro(1)
    draws = [rand(rng, race) for _ in 1:20_000]
    seen = count(x -> !ismissing(x.isolate), draws) / length(draws)
    @test seen ≈ p.isolate atol = 0.015
    # A record of the cut-off scores its mass; one before it scores the density.
    rec = (origin = 0.0, transmit = missing, isolate = 3.0)
    @test logpdf(race, rec) ≈ logccdf(transmit, 3.0)
    early = (origin = 0.0, transmit = 1.5, isolate = missing)
    @test logpdf(race, early) ≈ logpdf(transmit, 1.5)
    # The cut-off's cause-resolved delay is a step at the point.
    cut = ComposedDistributions._HazardCauseDelay(race, 2)
    @test cdf(cut, 2.9) == 0
    @test cdf(cut, 3.0) ≈ p.isolate
    # Of two cut-offs, the earlier one always wins.
    leaky = compete(:transmit => Dirac(5.0), :isolate => Dirac(3.0))
    @test probs(leaky).isolate ≈ 1
    @test probs(leaky).transmit ≈ 0
end

@testitem "Compete: a cause on whole days holds its masses to a time" begin
    using ComposedDistributions, Distributions

    # A count wins on a day when the other cause is still waiting then, so
    # its cdf at `t` is the sum of those masses up to and including `t`. Its
    # cdf was zero, as it has no density to integrate.
    count, wait = Poisson(3.0), Gamma(2.0, 1.5)
    race = compete(:tally => count, :wait => wait)
    tally = ComposedDistributions._HazardCauseDelay(race, 1)
    by_hand(t) = sum(c -> pdf(count, c) * ccdf(wait, c), 0:floor(Int, t))
    @test cdf(tally, -1.0) == 0
    for t in (0.0, 2.0, 2.5, 3.0, 6.0)
        @test cdf(tally, t) ≈ by_hand(t)
    end
    @test cdf(tally, Inf) ≈ by_hand(60.0)
    @test exp(logpdf(tally, 2.0)) ≈ pdf(count, 2) * ccdf(wait, 2.0)

    # The sum stops at the count's own far end, not the race's: here a long
    # tail puts the race's end past 1e18 days.
    others = (Gamma(20.0, 15.0), LogNormal(15.0, 4.0), Weibull(20.0, 60.0))
    wide = compete(:tally => Poisson(30.0), map(Pair, (:b, :c, :d), others)...)
    wins(c) = pdf(Poisson(30.0), c) * prod(o -> ccdf(o, c), others)
    @test cdf(ComposedDistributions._HazardCauseDelay(wide, 1), Inf) ≈
        sum(wins, 0:200)
end

@testitem "Compete: a delay that races a count" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, QuadGK

    # The delay wins by `t` when it is over by then and by the count's day.
    by_hand(wait, count, t) =
        sum(c -> pdf(count, c) * cdf(wait, min(t, c)), 0:200)
    for (wait, count) in (
                (Gamma(2.0, 1.5), Poisson(3.0)),
                (LogNormal(0.0, 1.0), Poisson(1.0)),
                (LogNormal(3.0, 1.0), Poisson(2.0)),
                (LogNormal(3.0, 1.0), Poisson(30.0)),
                (Exponential(5.0), Geometric(0.5)),
            ), t in (0.5, 1.0, 2.5, 6.0, 7.0, 20.0, Inf)
        won = ComposedDistributions._HazardCauseDelay(
            compete(:wait => wait, :tally => count), 1
        )
        @test cdf(won, t) ≈ by_hand(wait, count, t)
    end

    # The time of the race, whose survival steps down on each day.
    wait, count = Exponential(5.0), Geometric(0.5)
    race = compete(:wait => wait, :tally => count)
    over_days(f) = sum(
        c -> quadgk(u -> f(u) * ccdf(wait, u) * ccdf(count, c), c, c + 1)[1],
        0:60
    )
    @test mean(race) ≈ over_days(one)
    @test var(race) ≈ over_days(u -> 2u) - over_days(one)^2

    # Two delays, one of which never happens for some, and a count.
    delay, other = Gamma(2.0, 1.5), LogNormal(1.0, 0.5)
    three = compete(
        :wait => thin(delay, 0.6), :other => other, :tally => Poisson(3.0)
    )
    first_of(u) = 0.6 * pdf(delay, u) * ccdf(other, u)
    @test cdf(ComposedDistributions._HazardCauseDelay(three, 1), Inf) ≈ sum(
        c -> ccdf(Poisson(3.0), c) * quadgk(first_of, c, c + 1)[1], 0:60
    )

    # The step after an event that was not seen.
    onset = Gamma(2.0, 1.0)
    tree = sequential(:onset => onset, :out => race)
    for seen in (2.3, 6.7)
        ends = [0.0; filter(<(seen), 1.0:7.0); seen]
        wins(u) = pdf(onset, seen - u) * pdf(wait, u) * ccdf(count, floor(u))
        by_hand = sum(
            quadgk(wins, a, b)[1] for (a, b) in zip(ends, ends[2:end])
        )
        record = (
            origin = 0.0, onset = missing, wait = seen, tally = missing,
        )
        @test logpdf(tree, record) ≈ log(by_hand)
    end
end

@testitem "Compete: density_breaks splits quadrature at cause discontinuities" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions
    using QuadGK, Test

    # A gated exponential hazard active only on [a, b], so its density jumps
    # from zero at `a` and back to zero at `b`.
    struct GatedExp{T <: Real} <: ContinuousUnivariateDistribution
        scale::T
        a::Float64
        b::Float64
    end
    Distributions.params(d::GatedExp) = (d.scale,)
    Base.minimum(::GatedExp) = 0.0
    Base.maximum(::GatedExp) = Inf
    Distributions.insupport(::GatedExp, x::Real) = x >= 0
    function ComposedDistributions.occurrence_probability(d::GatedExp)
        return 1 - exp(-(d.b - d.a) / d.scale)
    end
    function Distributions.pdf(d::GatedExp, x::Real)
        (d.a <= x <= d.b) || return 0.0
        return exp(-(x - d.a) / d.scale) / d.scale
    end
    function Distributions.logpdf(d::GatedExp, x::Real)
        (d.a <= x <= d.b) || return -Inf
        return -(x - d.a) / d.scale - log(d.scale)
    end
    function Distributions.cdf(d::GatedExp, x::Real)
        x <= d.a && return 0.0
        x >= d.b && return ComposedDistributions.occurrence_probability(d)
        return 1 - exp(-(x - d.a) / d.scale)
    end
    function Distributions.ccdf(d::GatedExp, x::Real)
        return 1 - cdf(d, x)
    end
    ConvolvedDistributions.density_breaks(d::GatedExp) = (d.a, d.b)

    g = GatedExp(2.0, 0.5, 3.0)
    other = Gamma(3.0, 2.0)
    node = compete(:gated => g, :other => other)

    # Panel breaks forward through wrappers.
    @test ConvolvedDistributions.density_breaks(Gamma(2.0, 1.0)) == ()
    @test ConvolvedDistributions.density_breaks(shared(:s, g)) == (0.5, 3.0)
    @test ConvolvedDistributions.density_breaks(
        uncertain(g; scale = LogNormal(0.0, 0.2))
    ) == (0.5, 3.0)
    @test ConvolvedDistributions.density_breaks(truncated(g, 0.2, 4.0)) ==
        (0.5, 3.0)

    # With panel breaks at 0.5 and 3.0, race probs match exact split QuadGK
    # over the race's quadrature window to ~1e-10.
    lo, hi = ComposedDistributions._hazard_window(node)
    p_gated_ref, _ = quadgk(
        t -> pdf(g, t) * ccdf(other, t), 0.5, 3.0; rtol = 1.0e-12
    )
    p_other_ref, _ = quadgk(
        t -> pdf(other, t) * ccdf(g, t), lo, 0.5, 3.0, hi; rtol = 1.0e-12
    )
    p = probs(node)
    @test p.gated ≈ p_gated_ref atol = 1.0e-10
    @test p.other ≈ p_other_ref atol = 1.0e-10

    gt = outcome_time(node, :gated)
    sub_2, _ = quadgk(t -> pdf(g, t) * ccdf(other, t), 0.5, 2.0; rtol = 1.0e-12)
    @test cdf(gt, 2.0) ≈ sub_2 / p_gated_ref atol = 1.0e-10
end

@testitem "Compete: discrete causes and fixed cut-offs" begin
    using ComposedDistributions, Distributions, Test
    using ModifiedDistributions: thin

    E = Exponential(2.0)
    @test_throws "at most one discrete delay" compete(
        :a => Poisson(2.0), :b => Geometric(0.3)
    )

    # One discrete delay scores a record exactly: its mass, and the other cause
    # still waiting. It has no density to integrate.
    race = compete(:a => Geometric(0.3), :b => E)
    rec = (origin = 0.0, a = 2.0, b = missing)
    @test logpdf(race, rec) ≈ logpdf(Geometric(0.3), 2) + logccdf(E, 2.0)
    @test_throws "needs continuous delays" probs(race)
    @test_throws "needs continuous delays" outcome_time(race, :b)

    # A fixed cut-off wins when the other cause is still waiting.
    for cut in (Dirac(3.0), shared(:cut, Dirac(3.0)), Dirac(1.0) + 2.0)
        @test probs(compete(:a => E, :b => cut)).b ≈ ccdf(E, 3.0)
    end
    # One that may not happen can race, but its share has no closed form here.
    maybe = compete(:a => E, :b => thin(Dirac(3.0), 0.5), :c => Dirac(4.0))
    @test_throws "needs continuous delays" probs(maybe)
end

# Two causes with one Weibull shape `k` have closed forms: the winning split
# follows the hazards, and the race time is Weibull again.
@testitem "Compete: races of delays with shape below one" begin
    using ComposedDistributions, Distributions, ForwardDiff, Statistics, Test
    using Distributions: gamma

    for k in (0.1, 0.3, 0.5, 0.8, 1.0, 2.0)
        race(b) = compete(:a => Weibull(k, 1.0), :b => Weibull(k, b))
        node = race(3.0)
        h = 3.0^-k
        scale = (1 + h)^(-1 / k)
        @test probs(node).a ≈ 1 / (1 + h) atol = 1.0e-7
        @test probs(node).b ≈ h / (1 + h) atol = 1.0e-7
        @test mean(node) ≈ scale * gamma(1 + 1 / k) rtol = 1.0e-6
        @test median(outcome_time(node, :a)) ≈ scale * log(2)^(1 / k) rtol =
            1.0e-5
        slope = ForwardDiff.derivative(b -> probs(race(b)).a, 3.0)
        @test slope ≈ k * h / 3 / (1 + h)^2 atol = 1.0e-7
        # A day's window for the first cause, from an exact origin.
        rec = (origin = 0.0, a_lower = 0.0, a_upper = 1.0, b = missing)
        @test logpdf(node, rec) ≈
            log((1 - exp(-(1 + h))) / (1 + h)) atol = 1.0e-6
    end

    # The infinite density sits where a delay starts, not only at zero.
    late = 2.0 + Gamma(0.3, 1.0)
    @test sum(probs(compete(:a => late, :b => LogNormal(1.0, 0.5)))) ≈ 1 atol =
        1.0e-4
end

@testitem "outcome_time: very short delays" begin
    using ComposedDistributions, Distributions, Statistics, Test
    using ModifiedDistributions: thin

    at(scale) = outcome_time(
        compete(:a => Gamma(2.0, scale), :b => Gamma(3.0, scale)), :a
    )
    @test median(at(1.0e-12)) ≈ 1.0e-12 * median(at(1.0)) rtol = 1.0e-8
    brief = thin(Gamma(2.0, 1.0e-12), 0.5)
    short = resolve(:a => brief, :b => Gamma(2.0, 1.0); share = (; a = 0.4))
    @test mean(outcome_time(short, :a)) ≈ 2.0e-12 rtol = 1.0e-6
end

@testitem "Compete: a race built and scored inside a sum infers" begin
    using ComposedDistributions, Distributions, Test

    records = (
        (infection = 0.0, onset = 2.0, self = 4.0, traced = missing),
        (infection = 0.0, onset = 2.0, self = missing, traced = 4.0),
        (
            infection = 0.0, onset = 2.0, self = missing, traced = missing,
            obs_time = 5.0,
        ),
    )
    function total(θ, data)
        race = compete(
            :self => from_event(:onset, Exponential(θ[1])),
            :traced => Gamma(θ[2], 2.0)
        )
        tree = compose(
            (infection_onset = LogNormal(1.2, 0.5), isolation = race)
        )
        return sum(r -> logpdf(tree, r), data)
    end
    @test @inferred(total([2.0, 4.0], records)) isa Float64
end

@testitem "Compete: an outcome's term against the sum by hand" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using ComposedDistributions: _hazard_cause_logpdf

    function by_hand(delays, j, t)
        others = sum(
            (logccdf(d, t) for (k, d) in enumerate(delays) if k != j);
            init = 0.0
        )
        return logpdf(delays[j], t) + others
    end
    delays = (Gamma(2.0, 1.5), LogNormal(1.0, 0.5), Exponential(4.0))
    node = compete(:a => delays[1], :b => delays[2], :c => delays[3])
    for j in 1:3
        @test _hazard_cause_logpdf(node, j, 2.3, logpdf) ≈
            by_hand(delays, j, 2.3)
    end
    pair = compete(:a => delays[1], :b => delays[2])
    @test _hazard_cause_logpdf(pair, 2, 2.3, logpdf) ≈
        by_hand(delays[1:2], 2, 2.3)

    # The gradient through a cause's shape, when it wins and when it loses.
    for j in (1, 3)
        f(θ) = _hazard_cause_logpdf(
            compete(
                :a => Gamma(θ[1], 1.5), :b => LogNormal(1.0, 0.5),
                :c => Exponential(4.0)
            ), j, 2.3, logpdf
        )
        h = 1.0e-6
        fd = (f([2.0 + h]) - f([2.0 - h])) / (2h)
        @test ForwardDiff.gradient(f, [2.0])[1] ≈ fd rtol = 1.0e-6
    end
end

@testitem "Compete: scoring a cause of a mixed race does not allocate" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: _hazard_cause_logpdf

    node = compete(
        :a => Gamma(2.0, 1.5), :b => LogNormal(1.0, 0.5),
        :c => Exponential(4.0)
    )
    score(c, j) = @allocated _hazard_cause_logpdf(c, j, 2.3, logpdf)
    for j in 1:3
        score(node, j)
        @test score(node, j) == 0
    end
    @test_throws BoundsError _hazard_cause_logpdf(node, 0, 2.3, logpdf)
    @test_throws BoundsError _hazard_cause_logpdf(node, 4, 2.3, logpdf)
end

@testitem "Compete: every number type integrates a race on one grid" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using ComposedDistributions: _hazard_bounds, _hazard_marginal_bound,
        _hazard_panel_breaks, _HazardCauseDelay

    race(θ) = compete(:a => Gamma(θ[1], 1.1), :b => LogNormal(θ[2], 0.4))
    plain = race([2.0, 0.5])
    dual = race(ForwardDiff.Dual.([2.0, 0.5], 1.0))

    # A Gamma quantile cannot take dual numbers, so the window and breaks are
    # chosen from the race's plain copy.
    @test _hazard_bounds(dual) === _hazard_bounds(plain)
    @test _hazard_marginal_bound(dual) === _hazard_marginal_bound(plain)
    lo, hi = _hazard_bounds(plain)
    breaks(r) = _hazard_panel_breaks(r, lo, hi)
    @test breaks(dual) == breaks(plain)

    # So the ForwardDiff gradient of a cause's cdf matches finite differences.
    f(θ) = cdf(_HazardCauseDelay(race(θ), 2), 10.0)
    θ = [2.0, 0.5]
    fd = map(1:2) do i
        e = zeros(2)
        e[i] = 1.0e-5
        (f(θ .+ e) - f(θ .- e)) / 2.0e-5
    end
    @test ForwardDiff.gradient(f, θ) ≈ fd rtol = 1.0e-7
end
