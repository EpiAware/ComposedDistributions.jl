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
        :death => Gamma(2.0, 1.0), :disch => LogNormal(0.5, 0.4);
        share = (death = 0.3, disch = 0.7)
    )
    d = outcome_time(node, :death)
    @test pdf(d, 1.5) ≈ pdf(Gamma(2.0, 1.0), 1.5)
    @test cdf(d, 1.5) ≈ cdf(Gamma(2.0, 1.0), 1.5)
    @test mean(d) ≈ 2.0
    # A defective delay is conditioned on occurring.
    gated = gate(Gamma(2.0, 1.0), 0.0, 3.0)
    q = occurrence_probability(gated)
    node2 = resolve(
        :death => gated, :disch => LogNormal(0.5, 0.4);
        share = (death = 0.3, disch = 0.7)
    )
    d2 = outcome_time(node2, :death)
    @test cdf(d2, 1.5) ≈ cdf(gated, 1.5) / q
    @test cdf(d2, Inf) ≈ 1
    @test mean(d2) ≈ quadgk(t -> t * pdf(d2, t), 0.0, 3.0)[1] rtol = 1.0e-6
    @test all(x -> 0 <= x <= 3, [rand(d2) for _ in 1:200])
end

@testitem "outcome_time: a tree adds the steps before the outcome" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, QuadGK
    using Random

    stay, other = Gamma(3.0, 2.0), LogNormal(0.5, 0.4)
    nodes = (
        resolve(:death => stay, :discharge => other; share = (; death = 0.2)),
        resolve(
            :death => thin(stay, 0.5), :discharge => other;
            share = (; death = 0.2)
        ),
        compete(:death => stay, :discharge => other),
    )
    for node in nodes, first_step in (Gamma(2.0, 1.0), LogNormal(0.2, 0.5))
        chain = sequential(:onset_admit => first_step, :admit_end => node)
        d = @inferred (c -> outcome_time(c, :death))(chain)
        after = outcome_time(node, :death)
        for t in (2.0, 6.0)
            sum_to(f) = quadgk(
                u -> pdf(first_step, u) * f(after, t - u), 0.0, t
            )[1]
            @test cdf(d, t) ≈ sum_to(cdf) atol = 1.0e-7
            @test ccdf(d, t) ≈ 1 - sum_to(cdf) atol = 1.0e-7
            @test pdf(d, t) ≈ sum_to(pdf) atol = 1.0e-7
        end
        @test mean(d) ≈ mean(first_step) + mean(after)
        @test cdf(d, quantile(d, 0.3)) ≈ 0.3
        draws = [rand(Xoshiro(i), d) for i in 1:4_000]
        @test mean(draws) ≈ mean(d) rtol = 0.05
    end

    # A step that may not happen is taken to have happened.
    chain = sequential(:a => thin(other, 0.7), :b => nodes[1])
    @test mean(outcome_time(chain, :death)) ≈ mean(other) + mean(stay)

    tree = parallel(
        :path => sequential(:onset_admit => other, :admit_end => nodes[1]),
        :onset_report => stay
    )
    d = outcome_time(tree, :death)
    @test mean(d) ≈ mean(other) + mean(stay)
    @test occursin(":death)", sprint(show, d))
    @test_throws "[:death, :discharge]" outcome_time(tree, :report)
    @test_throws "[:death, :discharge]" outcome_time(tree, :recover)

    unknown = sequential(:a => uncertain(stay; alpha = other), :b => nodes[1])
    @test_throws "uncertain" outcome_time(unknown, :death)
end

@testitem "cdf: a chain's is that of its total" begin
    using ComposedDistributions, Distributions

    chain = sequential(:a => Gamma(2.0, 1.5), :b => Gamma(3.0, 1.5))
    for f in (cdf, ccdf, logcdf, logccdf)
        @test f(chain, 4.0) ≈ f(Gamma(5.0, 1.5), 4.0)
    end
    @test cdf(chain, quantile(chain, 0.4)) ≈ 0.4
    both = parallel(:c => Gamma(), :d => Gamma())
    split = sequential(:a => chain, :b => both)
    @test_throws "Parallel" cdf(split, 4.0)
end

@testitem "outcome_time: invalid outcomes error" setup = [OutcomeTimeFixture] begin
    @test_throws "is not an outcome" outcome_time(race, :recover)
    node = resolve(
        :death => Gamma(2.0, 1.0), :rec => no_event(); share = (; death = 0.3)
    )
    @test_throws "has no time" outcome_time(node, :rec)
end

# Each quantity of a race whose delays can be negative, against direct sums that
# use none of its code.
@testitem "a race with a delay that can be negative" begin
    using ComposedDistributions, Distributions, Test

    function direct(f, a, b; n = 100_000)
        h = (b - a) / n
        return h * sum(f(a + (i - 0.5) * h) for i in 1:n)
    end
    races = (
        (Normal(5.0, 1.0), Exponential(5.0)),
        (Normal(-3.0, 1.0), Normal(-2.0, 2.0)),
        (Normal(0.0, 1.0), Uniform(-2.0, 1.0)),
    )
    lo, hi = -20.0, 100.0
    for (a, b) in races
        race = compete(:death => a, :recover => b)
        first_by(t) = pdf(a, t) * ccdf(b, t)
        still(t) = ccdf(a, t) * ccdf(b, t)
        share = direct(first_by, lo, hi)
        average = lo + direct(still, lo, hi)
        spread = direct(t -> 2 * (t - lo) * still(t), lo, hi) -
            (average - lo)^2
        @test probs(race).death ≈ share atol = 1.0e-6
        @test sum(probs(race)) ≈ 1
        @test mean(race) ≈ average atol = 1.0e-6
        @test var(race) ≈ spread atol = 1.0e-5

        law = outcome_time(race, :death)
        @test mean(law) ≈ direct(t -> t * first_by(t), lo, hi) / share atol =
            1.0e-6
        x = mean(law)
        @test cdf(law, x) ≈ direct(first_by, lo, x) / share atol = 1.0e-6
        @test cdf(law, quantile(law, 0.3)) ≈ 0.3
        @test cdf(race, quantile(race, 0.3)) ≈ 0.3
    end

    race = compete(:death => Normal(5.0, 1.0), :recover => Exponential(5.0))
    stay = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_end => race)
    record = (
        onset = 0.0, admit = 2.0, death = 6.0, recover = missing,
        interval = 1.0,
    )
    @test isfinite(logpdf(stay, record))
end

@testitem "two causes fixed at one time are refused" begin
    using ComposedDistributions, Distributions, Test

    @test_throws "neither wins" compete(
        :trace => Dirac(3.0), :test => Dirac(3.0)
    )
    late = compete(:trace => Dirac(3.0), :test => Dirac(4.0))
    @test values(probs(late)) == (1.0, 0.0)
    # A cause fixed at `Inf` never happens, so two of them do not tie.
    never = compete(
        :trace => Dirac(Inf), :test => Dirac(Inf), :end => Gamma(2.0, 1.0)
    )
    @test last(probs(never)) ≈ 1
end
