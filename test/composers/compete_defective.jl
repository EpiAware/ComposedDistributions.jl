# A race of defective causes: a cause that fires only with probability `p`
# has survival `1 - p F` and sub-density `p f`, and the race itself fails to
# fire with probability `∏ (1 - p_k)`.

# A stand-in for a thinned delay (such as ModifiedDistributions' `thin`): its
# distribution given that it fires is the inner delay's, it fires with
# probability `p`, and it draws `missing` when it does not.
@testsnippet DefectiveCause begin
    using ComposedDistributions
    using Distributions
    using Random
    import Distributions: cdf, logpdf, maximum, minimum, params, pdf, quantile

    struct MaybeFires{D} <: ContinuousUnivariateDistribution
        dist::D
        p::Float64
    end
    for f in (:cdf, :logpdf, :pdf, :quantile)
        @eval $f(d::MaybeFires, x::Real) = $f(d.dist, x)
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
        @test logpdf(node, (event_1 = 0.0, death = t, recover = missing)) ≈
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

    # The occurrence probability enters through `occurrence_probability`, so
    # differentiate through the survival and density helpers directly by
    # building the node from θ.
    struct DualFires{D, P} <: ContinuousUnivariateDistribution
        dist::D
        p::P
    end
    for f in (:cdf, :logpdf, :pdf, :quantile)
        @eval Distributions.$f(d::DualFires, x::Real) =
            Distributions.$f(d.dist, x)
    end
    Distributions.minimum(d::DualFires) = minimum(d.dist)
    Distributions.maximum(d::DualFires) = maximum(d.dist)
    Distributions.params(d::DualFires) = params(d.dist)
    ComposedDistributions.occurrence_probability(d::DualFires) = d.p
    # A wrapper forwards the AD-safe survival hook to its inner delay, as
    # ModifiedDistributions' wrappers do.
    function ComposedDistributions.EpiAwareADTools.logccdf_ad_safe(
            d::DualFires, x::Real
        )
        return ComposedDistributions.EpiAwareADTools.logccdf_ad_safe(d.dist, x)
    end

    function f(θ)
        node = compete(
            :death => DualFires(Gamma(θ[1], 1.0), θ[2]),
            :recover => Exponential(3.0)
        )
        return logpdf(node, 1.7) +
            logpdf(node, (event_1 = 0.0, death = 0.9, recover = missing))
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
