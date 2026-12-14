# A tree draw over a step that may not occur (a no-event outcome or a
# defective law) leaves that event `missing`, and a chain's later events are
# missing with it.

@testitem "rand: a no-event outcome in a chain draws missing" begin
    using ComposedDistributions, Distributions, Random
    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => NoEvent())
    t = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_outcome => r)
    draws = [rand(Xoshiro(i), t) for i in 1:4000]
    frac = count(d -> d.admit_outcome === missing, draws) / length(draws)
    @test frac ≈ 0.7 atol = 0.03
    @test all(d -> d.onset_admit isa Float64, draws)
    # A step draw does not say which outcome happened, so it is scored as an
    # event-time record instead; the step path refuses.
    died = draws[findfirst(d -> d.admit_outcome !== missing, draws)]
    @test_throws ArgumentError logpdf(t, died)
end

@testitem "rand: a defective step leaves the rest of the chain missing" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, Random
    cause = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    p = occurrence_probability(cause)
    t = sequential(:a_b => cause, :b_c => Gamma(2.0, 1.0), :c_d => Gamma(1.0, 1.0))
    draws = [rand(Xoshiro(i), t) for i in 1:4000]
    frac = count(d -> d.a_b === missing, draws) / length(draws)
    @test frac ≈ 1 - p atol = 0.03
    @test all(d -> d.a_b !== missing || (d.b_c === missing && d.c_d === missing), draws)
    @test all(d -> d.a_b === missing || d.b_c isa Float64, draws)
end

@testitem "rand: parallel branches miss independently" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, Random
    cause = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    t = parallel(:x => cause, :y => Gamma(2.0, 1.0))
    draws = [rand(Xoshiro(i), t) for i in 1:500]
    @test any(d -> d.x === missing, draws)
    @test all(d -> d.y isa Float64, draws)
end

@testitem "rand: a tree that always occurs keeps a concrete draw type" begin
    using ComposedDistributions, Distributions, Random
    t = sequential(:a => Gamma(2.0, 1.0), :b => Gamma(1.0, 1.0))
    d = rand(Xoshiro(1), t)
    @test d isa NamedTuple{(:a, :b), Tuple{Float64, Float64}}
end
