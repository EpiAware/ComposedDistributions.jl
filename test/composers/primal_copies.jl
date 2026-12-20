# `EpiAwareADTools.primal_distribution` on composed nodes and leaf wrappers:
# quadrature in ConvolvedDistributions (and so CensoredDistributions' primary
# censoring) evaluates on an AD-stripped copy, which the generic `params`
# rebuild cannot produce for a node or wrapper.

@testitem "primal_distribution: composed nodes and wrappers round-trip" begin
    using ComposedDistributions, Distributions
    using EpiAwareADTools: primal_distribution

    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => no_event())
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    s = sequential(:x => Gamma(2.0, 1.0), :y => LogNormal(0.5, 0.4))
    p = parallel(:x => Gamma(2.0, 1.0), :y => r)
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.2))
    for d in (r, c, s, p, u, no_event())
        @test primal_distribution(d) == d
    end
end

@testitem "primal_distribution: strips dual numbers from a Resolve" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using EpiAwareADTools: primal_distribution

    θ = ForwardDiff.Dual{Nothing}(2.0, 1.0)
    q = ForwardDiff.Dual{Nothing}(0.3, 1.0)
    r = resolve(:death => (Gamma(θ, 3.0), q), :recover => no_event())
    pr = primal_distribution(r)
    @test eltype(pr.branch_probs) === Float64
    @test params(pr.delays[1]) === (2.0, 3.0)
    @test pr == resolve(
        :death => (Gamma(2.0, 3.0), 0.3), :recover => no_event()
    )
end

@testitem "primal_distribution: a primary-censored Resolve/Compete marginal" begin
    using ComposedDistributions, Distributions, CensoredDistributions

    # Value against direct quadrature of the primary window.
    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => no_event())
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

    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => no_event())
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
