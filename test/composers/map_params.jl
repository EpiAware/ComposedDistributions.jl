# `EpiAwareADTools.map_params`, and `primal_distribution` which follows from it,
# on composed nodes and leaf wrappers: ConvolvedDistributions and
# CensoredDistributions rebuild a law around plain or recorded parameters.

@testitem "primal_distribution: composed nodes and wrappers round-trip" begin
    using ComposedDistributions, Distributions
    using EpiAwareADTools: primal_distribution

    r = resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    s = sequential(:x => Gamma(2.0, 1.0), :y => LogNormal(0.5, 0.4))
    p = parallel(:x => Gamma(2.0, 1.0), :y => r)
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.2))
    for d in (r, c, s, p, u, no_event())
        @test primal_distribution(d) == d
    end
    seen = truncated(s; on = :y)
    @test primal_distribution(seen) == seen
end

@testitem "primal_distribution: strips dual numbers from a Resolve" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using EpiAwareADTools: primal_distribution

    θ = ForwardDiff.Dual{Nothing}(2.0, 1.0)
    q = ForwardDiff.Dual{Nothing}(0.3, 1.0)
    r = resolve(
        :death => Gamma(θ, 3.0), :recover => no_event(); share = (; death = q)
    )
    pr = primal_distribution(r)
    @test eltype(pr.share) === Float64
    @test params(pr.delays[1]) === (2.0, 3.0)
    @test pr == resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
end

@testitem "primal_distribution: a primary-censored Resolve/Compete marginal" begin
    using ComposedDistributions, Distributions, CensoredDistributions

    # Value against direct quadrature of the primary window.
    r = resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
    pc = primary_censored(r, Uniform(0.0, 1.0))
    x = 4.5
    window_mass = cdf(Gamma(2.0, 3.0), x) - cdf(Gamma(2.0, 3.0), x - 1.0)
    @test exp(logpdf(pc, x)) ≈ 0.3 * window_mass rtol = 1.0e-6
end

@testitem "primal_distribution: a Varying leaf keeps its map" begin
    using ComposedDistributions: Varying
    using ComposedDistributions, Distributions
    using EpiAwareADTools: primal_distribution

    v = varying(t -> Gamma(2.0 + t, 1.0))
    pv = primal_distribution(v)
    @test pv isa Varying
    @test pv.reference == v.reference
    @test pv.covariate === v.covariate
    @test pv.f(1.0) == v.f(1.0)
end

@testitem "cdf_ad_safe of a Resolve is its mixture cdf" begin
    using ComposedDistributions, Distributions
    using EpiAwareADTools: cdf_ad_safe

    r = resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
    @test cdf_ad_safe(r, 4.0) == cdf(r, 4.0)
    @test cdf(r, 4.0) ≈ 0.3 * cdf(Gamma(2.0, 3.0), 4.0)
end

@testitem "primal_distribution: lowered observed times" begin
    using ComposedDistributions, Distributions
    using EpiAwareADTools: primal_distribution
    using ForwardDiff: ForwardDiff, Dual

    g = Gamma(Dual(2.0, 1.0), 1.0)
    race = compete(:death => g, :disch => Gamma(3.0, 1.0))
    t = ComposedDistributions._OneOfTime(race)
    p = primal_distribution(t)
    @test p isa ComposedDistributions._OneOfTime
    @test cdf(p, 2.0) ≈ ForwardDiff.value(cdf(t, 2.0))
    @test cdf(p, 2.0) isa Float64
end

@testitem "map_params: every parameter is mapped, in order" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: _HazardCauseDelay, _OutcomeLaw
    using EpiAwareADTools: map_params

    g = Gamma(2.0, 3.0)
    split = resolve(
        :death => g, :recover => LogNormal(0.5, 0.4); share = (; death = 0.3)
    )
    race = compete(:death => g, :recover => LogNormal(0.5, 0.4))
    for (d, expected) in (
            shared(:stay, g) => [2.0, 3.0],
            from_event(:onset, g) => [2.0, 3.0],
            sequential(:a => shared(:stay, g), :b => g) =>
                [2.0, 3.0, 2.0, 3.0],
            split => [2.0, 3.0, 0.5, 0.4, 0.3, 0.7],
            race => [2.0, 3.0, 0.5, 0.4],
            _HazardCauseDelay(race, 2) => [2.0, 3.0, 0.5, 0.4],
            _OutcomeLaw(g, 0.3) => [2.0, 3.0, 0.3],
            outcome_time(split, :death) => [2.0, 3.0, 0.5, 0.4, 0.3, 0.7],
        )
        seen = Float64[]
        same = map_params(v -> (push!(seen, v); v), d)
        @test seen == expected
        @test typeof(same) == typeof(d)
    end
    @test params(map_params(v -> 2v, shared(:stay, g))) == (4.0, 6.0)
end

@testitem "density_breaks: where one delay of a race or split starts or jumps" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions
    using ModifiedDistributions, QuadGK, Test
    using ConvolvedDistributions: density_breaks

    gated = gate(Exponential(2.0), 0.5, 3.0)
    late = 1.0 + Exponential(2.0)
    @test isempty(density_breaks(compete(:a => Gamma(), :b => Gamma(2.0, 1.0))))
    race = compete(:a => gated, :b => late)
    split = resolve(
        :a => gated, :b => late, :c => no_event(); share = (a = 0.4, b = 0.2)
    )
    for node in (race, split, shared(:tie, gated))
        breaks = node isa ComposedDistributions.Shared ? [0.5, 3.0] :
            [0.5, 1.0, 3.0]
        @test sort(density_breaks(node)) == breaks
        # So a sum with a uniform start is right across the jumps.
        total = convolved(Uniform(0.0, 1.0), node)
        for x in (1.0, 2.0, 3.5)
            points = filter(u -> 0 < u < 1, x .- reverse(breaks))
            direct = quadgk(u -> cdf(node, x - u), 0.0, points..., 1.0)[1]
            @test cdf(total, x) ≈ direct atol = 1.0e-9
        end
    end
end
