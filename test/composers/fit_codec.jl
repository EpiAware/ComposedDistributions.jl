# The flat-vector contract for fittable objects that are not composed trees.

@testitem "a plain distribution rebuilds from all its parameters" begin
    using Distributions
    using ComposedDistributions: flat_dimension, reconstruct

    for d in (
            Gamma(2.0, 1.0), LogNormal(0.5, 0.4), Normal(0.0, 1.0),
            Exponential(2.0), Weibull(1.5, 2.0), Beta(2.0, 3.0),
            Poisson(3.0), NegativeBinomial(3.0, 0.4), Uniform(0.0, 2.0),
        )
        x = collect(Float64, params(d))
        @test flat_dimension(d) == length(x)
        @test reconstruct(d, x) == d
        @test @inferred(reconstruct(d, x)) isa typeof(d)
    end
    @test params(reconstruct(Gamma(2.0, 1.0), [3.0, 1.5])) == (3.0, 1.5)
    @test_throws DimensionMismatch reconstruct(Gamma(2.0, 1.0), [3.0])
    # Unchecked, so a boundary proposal scores rather than throws.
    @test logpdf(reconstruct(Gamma(2.0, 1.0), [0.0, 1.0]), 1.0) isa Real
end

@testitem "a truncated distribution keeps its bounds" begin
    using Distributions
    using ComposedDistributions: flat_dimension, reconstruct

    t = truncated(Gamma(2.0, 1.0); lower = 0.5, upper = 10.0)
    r = reconstruct(t, [3.0, 1.5])
    @test flat_dimension(t) == 2
    @test r isa Truncated
    @test (r.lower, r.upper) == (0.5, 10.0)
    ref = truncated(Gamma(3.0, 1.5); lower = 0.5, upper = 10.0)
    @test logpdf(r, 4.0) ≈ logpdf(ref, 4.0)
    @test cdf(r, 4.0) ≈ cdf(ref, 4.0)
    rp = reconstruct(truncated(Poisson(3.0); upper = 8), [2.0])
    refp = truncated(Poisson(2.0); upper = 8)
    @test logpdf(rp, 3) ≈ logpdf(refp, 3)
    @test cdf(rp, 5) ≈ cdf(refp, 5)
    # A bound at the support edge keeps the law, with all its mass.
    edge = reconstruct(truncated(Gamma(2.0, 1.0); lower = 0.0), [3.0, 1.5])
    @test logpdf(edge, 2.0) ≈ logpdf(Gamma(3.0, 1.5), 2.0)
end

@testitem "the package's wrappers rebuild on their own" begin
    using Distributions
    using ComposedDistributions: flat_dimension, reconstruct

    s = shared(:inc, Gamma(2.0, 1.0))
    @test flat_dimension(s) == 2
    @test reconstruct(s, [3.0, 2.0]) == shared(:inc, Gamma(3.0, 2.0))

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.3))
    @test flat_dimension(u) == 1
    @test reconstruct(u, [2.5]) == Gamma(2.5, 1.0)

    tree = sequential(
        :onset_admit => uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.3)),
        :admit_death => Gamma(1.0, 1.0)
    )
    on = last(event_names(tree))
    tt = truncated(tree; on = on)
    @test flat_dimension(tt) == 1
    @test reconstruct(tt, [2.5]) ==
        truncated(ComposedDistributions.reconstruct(tree, [2.5]); on = on)
end

@testitem "a censored delay rebuilds its delay and its censoring" begin
    using Distributions, CensoredDistributions
    using ComposedDistributions: flat_dimension, reconstruct

    pc = primary_censored(Gamma(2.0, 1.0), Uniform(0.0, 1.0))
    @test flat_dimension(pc) == 2
    @test logpdf(reconstruct(pc, [3.0, 1.5]), 2.0) ≈
        logpdf(primary_censored(Gamma(3.0, 1.5), Uniform(0.0, 1.0)), 2.0)

    ic = interval_censored(Gamma(2.0, 1.0), 1.0)
    @test flat_dimension(ic) == 2
    @test logpdf(reconstruct(ic, [3.0, 1.5]), 2.0) ≈
        logpdf(interval_censored(Gamma(3.0, 1.5), 1.0), 2.0)
end
