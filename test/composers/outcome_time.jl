# The law of a one-of node's outcome time, given the outcome.

@testsnippet OutcomeTimeFixture begin
    using ComposedDistributions, Distributions, QuadGK, Random
    gt = Gamma(2.5, 2.0)
    iso = Gamma(3.0, 1.0)
    race = compete(:transmit => gt, :isolate => iso)
    p = probs(race).transmit
end

@testitem "outcome_time: a race's winning time given the cause" setup = [
    OutcomeTimeFixture,
] begin
    d = outcome_time(race, :transmit)
    # The density is the cause's sub-density over its winning probability.
    for t in (0.5, 2.0, 5.0)
        @test pdf(d, t) ≈ pdf(gt, t) * ccdf(iso, t) / p
        @test logpdf(d, t) ≈ log(pdf(d, t))
        @test cdf(d, t) ≈ quadgk(u -> pdf(d, u), 0.0, t)[1] rtol = 1.0e-6
    end
    @test cdf(d, Inf) ≈ 1
    @test quadgk(u -> pdf(d, u), 0.0, Inf)[1] ≈ 1 rtol = 1.0e-6
    @test cdf(d, quantile(d, 0.3)) ≈ 0.3 atol = 1.0e-6
    # Draws resolve the race until the cause wins.
    rng = Xoshiro(1)
    draws = [rand(rng, d) for _ in 1:20_000]
    m = quadgk(u -> u * pdf(d, u), 0.0, Inf)[1]
    @test mean(draws) ≈ m rtol = 0.03
    @test mean(d) ≈ m rtol = 1.0e-6
    @test occursin("outcome_time", sprint(show, d))
end

@testitem "outcome_time: a Resolve outcome's delay" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, QuadGK

    node = resolve(
        :death => (Gamma(2.0, 1.0), 0.3), :disch => (LogNormal(0.5, 0.4), 0.7)
    )
    d = outcome_time(node, :death)
    @test pdf(d, 1.5) ≈ pdf(Gamma(2.0, 1.0), 1.5)
    @test cdf(d, 1.5) ≈ cdf(Gamma(2.0, 1.0), 1.5)
    @test mean(d) ≈ 2.0
    # A defective delay is conditioned on occurring.
    gated = gate(Gamma(2.0, 1.0), 0.0, 3.0)
    q = occurrence_probability(gated)
    node2 = resolve(
        :death => (gated, 0.3), :disch => (LogNormal(0.5, 0.4), 0.7)
    )
    d2 = outcome_time(node2, :death)
    @test cdf(d2, 1.5) ≈ cdf(gated, 1.5) / q
    @test cdf(d2, Inf) ≈ 1
    @test mean(d2) ≈ quadgk(t -> t * pdf(d2, t), 0.0, 3.0)[1] rtol = 1.0e-6
    @test all(x -> 0 <= x <= 3, [rand(d2) for _ in 1:200])
end

@testitem "outcome_time: invalid outcomes error" setup = [OutcomeTimeFixture] begin
    @test_throws "is not an outcome" outcome_time(race, :recover)
    node = resolve(:death => (Gamma(2.0, 1.0), 0.3), :rec => no_event())
    @test_throws "has no time" outcome_time(node, :rec)
end
