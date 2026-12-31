# A `compete` with an outcome that is a chain: the first steps race, and the
# rest of the chain that won follows.

@testsnippet ChainRaces begin
    using ComposedDistributions, Distributions, Random

    admit, home = Gamma(2.0, 1.3), Gamma(2.0, 2.5)
    icu, out = Gamma(2.0, 2.0), Gamma(3.0, 2.0)
    stay = compete(
        :home => home, :worse => sequential(:ward_icu => icu, :icu_out => out)
    )
    tree = sequential(:onset_admit => admit, :stay => stay)
    # The score of what happened after admission, by hand.
    function by_hand(x)
        x.home === missing ||
            return logpdf(home, x.home) + logccdf(icu, x.home)
        return logpdf(icu, x.icu) + logccdf(home, x.icu) +
            logpdf(out, x.out - x.icu)
    end
    function trapezium(f, lo, hi; n = 4000)
        h = (hi - lo) / n
        return h * (sum(f, range(lo, hi; length = n + 1)) - (f(lo) + f(hi)) / 2)
    end
    none = (origin = 0.0, home = missing, icu = missing, out = missing)
end

@testitem "a race for a chain: draws and their scores" setup = [
    ChainRaces,
] begin
    @test event_names(stay) == (:origin, :home, :icu, :out)
    for s in 1:60
        x = rand(Xoshiro(s), stay)
        @test keys(x) == event_names(stay)
        @test (x.home === missing) == (x.icu !== missing) == (x.out !== missing)
        @test logpdf(stay, x) ≈ by_hand(x)

        y = rand(Xoshiro(s), tree)
        score = logpdf(admit, y.onset_admit) + by_hand(y.stay)
        @test logpdf(tree, y) ≈ score
        @test logpdf(tree, event_record(tree, y; origin = 3.0)) ≈ score
    end
    # Who wins is decided by the first steps.
    first_steps = compete(:home => home, :worse => icu)
    @test probs(stay) == probs(first_steps)
    worse = count(s -> rand(Xoshiro(s), stay).home === missing, 1:2000)
    @test worse / 2000 ≈ probs(stay).worse atol = 0.04
    @test occurrence_probability(stay) == 1
    name, time = rand(Xoshiro(1), stay; outcome = true)
    @test (name, time) == (:worse, rand(Xoshiro(1), stay).out)
    @test (@inferred logpdf(stay, merge(none, (icu = 2.0, out = 6.0)))) ≈
        by_hand((home = missing, icu = 2.0, out = 6.0))
end

@testitem "a race for a chain: what is seen of it" setup = [
    ChainRaces,
] begin
    seen(; kwargs...) = logpdf(stay, merge(none, values(kwargs)))
    between = trapezium(0.0, 6.0) do u
        pdf(icu, u) * ccdf(home, u) * pdf(out, 6 - u)
    end
    @test seen(out = 6.0) ≈ log(between) rtol = 1.0e-6
    @test seen(icu = 2.0, obs_time = 5.0) ≈
        logpdf(icu, 2.0) + logccdf(home, 2.0) + logccdf(out, 3.0)
    @test seen(obs_time = 5.0) ≈ logccdf(home, 5.0) + logccdf(icu, 5.0)
    @test seen() == 0
    @test_throws "at most one outcome" seen(home = 1.0, icu = 2.0)

    # Everything that can be seen by day 12, in whole days, adds up to one.
    D = 12.0
    row(; kwargs...) = merge(
        (
            onset = 0.0, admit = missing, home = missing, icu = missing,
            out = missing, interval = 1.0, obs_time = D,
        ), values(kwargs)
    )
    p(; kwargs...) = exp(logpdf(tree, row(; kwargs...)))
    function admitted(a)
        later = a:(D - 1)
        seen = p(admit = a) + sum(h -> p(admit = a, home = h), later)
        for h in later
            seen += p(admit = a, icu = h) +
                sum(o -> p(admit = a, icu = h, out = o), h:(D - 1))
        end
        return seen
    end
    @test p() + sum(admitted, 0.0:(D - 1)) ≈ 1 atol = 1.0e-6
end

@testitem "a race for a chain: a race of whole chains is `convolved`" setup = [
    ChainRaces,
] begin
    using ConvolvedDistributions: convolved
    whole = compete(:home => home, :out => convolved(icu, out))
    @test probs(whole).home > probs(stay).home
    @test event_names(whole) == (:origin, :home, :out)
end

@testitem "the time to an event of an outcome that is a chain" setup = [
    ChainRaces,
] begin
    share = resolve(
        :home => home, :worse => sequential(:ward_icu => icu, :icu_out => out);
        share = (; home = 0.5)
    )
    for node in (stay, share)
        d = sequential(:onset_admit => admit, :stay => node)
        draws = [
            event_record(d, rand(Xoshiro(s), d); origin = 0.0) for s in 1:4000
        ]
        for name in (:home, :icu, :out)
            took = collect(skipmissing(map(x -> x[name], draws)))
            law = outcome_time(d, name)
            @test mean(law) ≈ mean(took) rtol = 0.05
            @test std(law) ≈ std(took) rtol = 0.07
            @test cdf(law, 6.0) ≈ mean(<=(6.0), took) atol = 0.04
        end
        @test mean(outcome_time(node, :worse)) ≈
            mean(outcome_time(node, :icu)) + mean(out)
    end
    @test mean(outcome_time(stay, :icu)) ≈
        mean(outcome_time(compete(:home => home, :worse => icu), :worse))
    @test_throws "not an outcome" outcome_time(stay, :death)
end

@testitem "a race for a chain: steps that may not happen, and ties" setup = [
    ChainRaces,
] begin
    using ModifiedDistributions: thin
    maybe = compete(
        :home => home, :worse => sequential(:icu => icu, :out => thin(out, 0.4))
    )
    split = probs(maybe)
    @test occurrence_probability(maybe) ≈ split.home + 0.4 * split.worse
    draws = [rand(Xoshiro(s), maybe) for s in 1:500]
    stuck = count(x -> x.icu !== missing && x.out === missing, draws)
    @test stuck / 500 ≈ 0.6 * split.worse atol = 0.06
    for f in (mean, var, d -> cdf(d, 1.0), d -> logpdf(d, 1.0))
        @test_throws "no single time" f(stay)
    end
    # Only the first steps can tie.
    @test_throws "at most one discrete delay" compete(
        :a => sequential(:x => Poisson(2.0), :y => icu), :b => Poisson(1.0)
    )
    @test compete(
        :a => sequential(:x => icu, :y => Poisson(2.0)), :b => Poisson(1.0)
    ) isa ComposedDistributions.Compete
end
