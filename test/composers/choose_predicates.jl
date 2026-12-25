@testitem "choose: predicate arms pick an alternative" begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: Context

    d = choose(
        :severe => (Gamma(4.0, 1.5), x -> x.age > 65 && x.region === :north),
        :moderate => (Gamma(3.0, 1.0), x -> x.age > 40),
        :mild => Gamma(2.0, 1.0); selector = :severity
    )
    # Arms are tried in order; the bare last arm is the fallback.
    @test instantiate(d; age = 72, region = :north) == Gamma(4.0, 1.5)
    @test instantiate(d; age = 72, region = :south) == Gamma(3.0, 1.0)
    @test instantiate(d; age = 30, region = :north) == Gamma(2.0, 1.0)
    # A selector value, when given, still picks by name.
    @test instantiate(d; severity = :mild, age = 72, region = :north) ==
        Gamma(2.0, 1.0)

    # A draw at a context records the alternative it picked, and scores back.
    r = rand(Xoshiro(1), d, Context(age = 72, region = :north))
    @test r.severity === :severe
    @test logpdf(d, r) ≈ logpdf(Gamma(4.0, 1.5), r.value)

    # Rebuilding the node keeps its rules.
    @test ComposedDistributions.node_rebuild(d, d.alternatives) == d

    # A bare arm before the last, or no fallback, is refused.
    @test_throws ArgumentError choose(
        :a => Gamma(2.0, 1.0), :b => (Gamma(3.0, 1.0), x -> true),
        :c => Gamma(1.0, 1.0)
    )
    @test_throws ArgumentError choose(
        :a => (Gamma(2.0, 1.0), x -> true), :b => (Gamma(3.0, 1.0), x -> true)
    )
    # A plain choose without a selector value in the context cannot pick.
    plain = choose(:a => Gamma(2.0, 1.0), :b => Gamma(3.0, 1.0))
    @test_throws ArgumentError rand(plain, Context(age = 1))
end
