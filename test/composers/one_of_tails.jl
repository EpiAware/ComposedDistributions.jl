# Tails of `resolve` and `compete` nodes, checked against closed forms where
# `1 - cdf` rounds to zero.

@testitem "one_of tails: survival far out" begin
    using ComposedDistributions, Distributions, Test

    E = Exponential(1.0)
    split = resolve(:death => E, :recover => E; share = (; death = 0.5))
    race = compete(:death => Exponential(2.0), :recover => Exponential(2.0))
    stops = resolve(:death => E, :none => no_event(); share = (; death = 0.6))

    rec = (origin = 0.0, death = missing, recover = missing, obs_time = 40.0)
    for node in (split, race)
        @test logccdf(node, 40.0) ≈ -40
        @test logcdf(node, 40.0) ≈ -exp(-40)
        @test logcdf(node, 1.0e-20) ≈ log(1.0e-20)
        @test logpdf(node, rec) ≈ -40
        @test logccdf(outcome_time(node, :death), 40.0) ≈ -40
    end
    @test logccdf(stops, 1000.0) ≈ log(0.4)
    @test ccdf(stops, 1.0) ≈ 0.4 + 0.6 * exp(-1)

    chain = sequential(:onset_admit => E, :admit_death => E)
    late = (onset = 0.0, admit = 1.0, death = missing, obs_time = 60.0)
    @test logpdf(chain, late) ≈ -60
end

@testitem "one_of tails: truncation at any bound" begin
    using ComposedDistributions, Distributions, Random, Statistics, Test

    E = Exponential(1.0)
    nodes = (
        resolve(:a => E, :b => E; share = (; a = 0.5)),
        compete(:a => Exponential(2.0), :b => Exponential(2.0)),
        # The event happens with probability 0.6; truncation conditions on it.
        resolve(:a => E, :none => no_event(); share = (; a = 0.6)),
    )
    bounds = (
        (lower = 1.0,), (upper = 2.0,), (lower = 1.0, upper = 2.0),
        (lower = 40.0,), (lower = 40.0, upper = 41.0), (upper = 1.0e-10,),
    )
    for node in nodes, kw in bounds
        law = truncated(node; kw...)
        lo, hi = get(kw, :lower, 0.0), get(kw, :upper, Inf)
        width = -expm1(lo - hi)
        # The cdf and quantile of an exponential between the bounds.
        F(x) = -expm1(lo - x) / width
        Q(p) = lo - log1p(-p * width)
        for p in (0.1, 0.5, 0.9)
            @test logpdf(law, Q(p)) ≈ lo - Q(p) - log(width)
            lo < 40 && @test cdf(law, Q(p)) ≈ p rtol = 1.0e-6
        end
        rng = Xoshiro(1)
        draws = [F(rand(rng, law)) for _ in 1:2000]
        @test all(p -> 0 <= p <= 1, draws)
        @test mean(draws) ≈ 0.5 atol = 0.03
    end

    late = resolve(
        :a => Uniform(0.0, 1.0), :none => no_event(); share = (; a = 0.5)
    )
    @test_throws "no probability between" truncated(late; lower = 2.0)
end

@testitem "resolve: gradient at a branch probability of zero" begin
    using ComposedDistributions, Distributions, ForwardDiff, Test

    A, B = Exponential(1.0), Exponential(2.0)
    f(p) = logpdf(resolve(:a => A, :b => B; share = (a = p, b = 1 - p)), 1.0)
    @test ForwardDiff.derivative(f, 0.0) ≈ pdf(A, 1.0) / pdf(B, 1.0) - 1
end
