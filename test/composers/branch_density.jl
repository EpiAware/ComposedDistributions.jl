# A branch whose `logpdf` is not the density of its `cdf` (a likelihood
# weight, such as ModifiedDistributions' `weight`) reaches the one_of model
# quantities through `branch_logdensity`, and its record likelihood through
# its own `logpdf`.

@testsnippet WeightedBranch begin
    using ComposedDistributions
    using Distributions
    using Random
    import Distributions: cdf, logpdf, maximum, minimum, pdf, quantile

    struct Weighted{D} <: ContinuousUnivariateDistribution
        dist::D
        w::Float64
    end
    logpdf(d::Weighted, x::Real) = d.w * logpdf(d.dist, x)
    pdf(d::Weighted, x::Real) = pdf(d.dist, x)
    cdf(d::Weighted, x::Real) = cdf(d.dist, x)
    quantile(d::Weighted, q::Real) = quantile(d.dist, q)
    minimum(d::Weighted) = minimum(d.dist)
    maximum(d::Weighted) = maximum(d.dist)
    Base.rand(rng::AbstractRNG, d::Weighted) = rand(rng, d.dist)
    function ComposedDistributions.branch_logdensity(d::Weighted, t::Real)
        return ComposedDistributions.branch_logdensity(d.dist, t)
    end
end

@testitem "branch_logdensity: a weighted Compete cause" setup = [
    WeightedBranch,
] begin
    weighted = compete(
        :a => Weighted(LogNormal(1.0, 0.5), 2.0), :b => Gamma(3.0, 1.0)
    )
    plain = compete(:a => LogNormal(1.0, 0.5), :b => Gamma(3.0, 1.0))
    # The model quantities ignore the weight.
    @test all(values(probs(weighted)) .≈ values(probs(plain)))
    for t in (0.5, 2.3, 6.0)
        @test pdf(weighted, t) ≈ pdf(plain, t)
        h = 1.0e-5
        @test pdf(weighted, t) ≈
            (cdf(weighted, t + h) - cdf(weighted, t - h)) / (2h) rtol = 1.0e-5
    end
    rng = MersenneTwister(20261213)
    n = 40_000
    wins = count(_ -> rand(rng, weighted).a !== missing, 1:n)
    @test wins / n ≈ probs(weighted).a atol = 0.01
    # The record likelihood keeps it.
    t = 2.3
    rec = (origin = 0.0, a = t, b = missing)
    @test logpdf(weighted, rec) ≈
        2.0 * logpdf(LogNormal(1.0, 0.5), t) + logccdf(Gamma(3.0, 1.0), t)
end

@testitem "branch_logdensity: a weighted Resolve branch" setup = [
    WeightedBranch,
] begin
    weighted = resolve(
        :a => Weighted(LogNormal(1.0, 0.5), 2.0), :b => Gamma(3.0, 1.0);
        share = (a = 0.4, b = 0.6)
    )
    plain = resolve(
        :a => LogNormal(1.0, 0.5), :b => Gamma(3.0, 1.0);
        share = (a = 0.4, b = 0.6)
    )
    for t in (0.5, 2.3, 6.0)
        @test pdf(weighted, t) ≈ pdf(plain, t)
        h = 1.0e-5
        @test pdf(weighted, t) ≈
            (cdf(weighted, t + h) - cdf(weighted, t - h)) / (2h) rtol = 1.0e-5
    end
    t = 2.3
    @test logpdf(weighted, (origin = 0.0, a = t, b = missing)) ≈
        log(0.4) + 2.0 * logpdf(LogNormal(1.0, 0.5), t)
    # A tie is transparent to the branch density.
    tied = resolve(
        :a => shared(:s, Weighted(LogNormal(1.0, 0.5), 2.0)),
        :b => Gamma(3.0, 1.0); share = (a = 0.4, b = 0.6)
    )
    @test pdf(tied, t) ≈ pdf(plain, t)
end
