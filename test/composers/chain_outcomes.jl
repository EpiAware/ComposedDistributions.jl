# A `resolve` with an outcome that is a chain, as a stay on a ward that may go
# on to intensive care: it is drawn and scored by the events of the outcome that
# happened.

@testsnippet ChainOutcomes begin
    using ComposedDistributions, Distributions, Random

    admit, home = Gamma(2.0, 1.3), Gamma(2.0, 2.5)
    icu, out = Gamma(2.0, 1.0), Gamma(3.0, 2.0)
    stay = resolve(
        :home => home, :worse => sequential(:ward_icu => icu, :icu_out => out);
        share = (home = 0.8, worse = 0.2)
    )
    tree = sequential(:onset_admit => admit, :stay => stay)
    # The score of what happened after admission, by hand.
    function by_hand(x)
        x.home === missing || return log(0.8) + logpdf(home, x.home)
        return log(0.2) + logpdf(icu, x.icu) + logpdf(out, x.out - x.icu)
    end
    function trapezium(f, lo, hi; n = 4000)
        h = (hi - lo) / n
        return h * (sum(f, range(lo, hi; length = n + 1)) - (f(lo) + f(hi)) / 2)
    end
end

@testitem "an outcome that is a chain: draws and their scores" setup = [
    ChainOutcomes,
] begin
    @test event_names(stay) == (:origin, :home, :icu, :out)
    @test event_names(tree) == (:onset, :admit, :home, :icu, :out)
    for s in 1:60
        x = rand(Xoshiro(s), stay)
        @test keys(x) == event_names(stay)
        @test (x.home === missing) == (x.icu !== missing) == (x.out !== missing)
        @test logpdf(stay, x) ≈ by_hand(x)

        y = rand(Xoshiro(s), tree)
        @test keys(y.stay) == (:home, :icu, :out)
        score = logpdf(admit, y.onset_admit) + by_hand(y.stay)
        @test logpdf(tree, y) ≈ score
        dated = event_record(tree, y; origin = 3.0)
        @test keys(dated) == event_names(tree)
        @test logpdf(tree, dated) ≈ score
        @test event_increments(tree, event_times(tree, y)).onset_admit ≈
            y.onset_admit
    end
    worse = count(s -> rand(Xoshiro(s), stay).home === missing, 1:1000)
    @test worse / 1000 ≈ 0.2 atol = 0.05

    draws = rand(Xoshiro(1), tree, 40)
    rows = [map(col -> col[i], draws) for i in 1:40]
    @test logpdf(tree, draws) ≈ sum(r -> logpdf(tree, r), rows)
end

@testitem "an outcome that is a chain: what is seen of it" setup = [
    ChainOutcomes,
] begin
    none = (origin = 0.0, home = missing, icu = missing, out = missing)
    seen(; kwargs...) = logpdf(stay, merge(none, values(kwargs)))
    # The time in between is integrated over.
    between = trapezium(u -> pdf(icu, u) * pdf(out, 6 - u), 0.0, 6.0)
    @test seen(out = 6.0) ≈ log(0.2 * between) rtol = 1.0e-6
    # Still in intensive care at the end of follow-up, and still on the ward.
    @test seen(icu = 2.0, obs_time = 5.0) ≈
        log(0.2) + logpdf(icu, 2.0) + logccdf(out, 3.0)
    waiting(t) = log(0.8 * ccdf(home, t) + 0.2 * ccdf(icu, t))
    @test seen(obs_time = 5.0) ≈ waiting(5.0)
    @test seen() == 0
    # Without its start, how long the rest took is known, as for one delay.
    @test seen(origin = missing, icu = 2.0, out = 6.0) ≈ logpdf(out, 4.0)
    @test seen(origin = missing, home = 2.0) == 0

    # The same in a tree, by date and by step.
    dates = (
        onset = 0.0, admit = 1.0, home = missing, icu = 3.0, out = missing,
        obs_time = 5.0,
    )
    after_icu = logpdf(admit, 1.0) + log(0.2) + logpdf(icu, 2.0) +
        logccdf(out, 2.0)
    @test logpdf(tree, dates) ≈ after_icu
    @test logpdf(tree, merge(dates, (icu = missing,))) ≈
        logpdf(admit, 1.0) + waiting(4.0)
    steps(slot) = (onset_admit = 1.0, stay = slot, obs_time = 5.0)
    @test logpdf(tree, steps((home = missing, icu = 2.0, out = missing))) ≈
        after_icu
    @test logpdf(tree, steps((home = missing, icu = missing, out = missing))) ≈
        logpdf(admit, 1.0) + waiting(4.0)

    @test_throws "at most one outcome" seen(home = 1.0, icu = 2.0)
    @test_throws "obs_time" seen(icu = 2.0, out = 6.0, obs_time = 5.0)
end

@testitem "an outcome that is a chain: all that can be seen adds up to one" setup = [
    ChainOutcomes,
] begin
    # Whole days, followed up to the end of day 12.
    D = 12.0
    row(; kwargs...) = merge(
        (
            onset = 0.0, admit = missing, home = missing, icu = missing,
            out = missing, interval = 1.0, obs_time = D,
        ), values(kwargs)
    )
    p(; kwargs...) = exp(logpdf(tree, row(; kwargs...)))
    # What can be seen of someone admitted on day `a`.
    function admitted(a)
        later = a:(D - 1)
        seen = p(admit = a) + sum(h -> p(admit = a, home = h), later)
        for h in later
            seen += p(admit = a, icu = h) +
                sum(o -> p(admit = a, icu = h, out = o), h:(D - 1))
        end
        return seen
    end
    total = p() + sum(admitted, 0.0:(D - 1))
    @test total ≈ 1 atol = 1.0e-6

    # A table of them is the sum of its rows.
    rows = [
        row(admit = 1.0, icu = 2.0, out = 5.0), row(admit = 2.0, home = 4.0),
        row(admit = 2.0, icu = 4.0), row(admit = 3.0), row(out = 7.0),
    ]
    names = keys(first(rows))
    table = NamedTuple{names}(map(k -> [r[k] for r in rows], names))
    @test logpdf(tree, table) ≈ sum(r -> logpdf(tree, r), rows)
end

@testitem "an outcome that is a chain: in branches, before a step, truncated" setup = [
    ChainOutcomes,
] begin
    branches = parallel(:onset_test => Exponential(2.0), :stay => stay)
    x = (onset = 0.0, test = 1.0, home = missing, icu = 2.0, out = 6.0)
    after = by_hand((home = missing, icu = 2.0, out = 6.0))
    @test logpdf(branches, x) ≈ logpdf(Exponential(2.0), 1.0) + after

    # The step after it starts at the end of the outcome that happened.
    before = sequential(:stay => stay, :after => Exponential(1.5))
    y = (stay = (home = missing, icu = 2.0, out = 6.0), after = 1.0)
    @test logpdf(before, y) ≈ after + logpdf(Exponential(1.5), 1.0)
    @test event_times(before, y).after == 7.0
    unfinished = (
        stay = (home = missing, icu = 2.0, out = missing), after = missing,
        obs_time = 5.0,
    )
    @test logpdf(before, unfinished) ≈
        log(0.2) + logpdf(icu, 2.0) + logccdf(out, 3.0)
    @test_throws "unobserved step" logpdf(
        before, merge(unfinished, (after = 1.0,))
    )

    # Only those who had left intensive care by day 9 are in the data.
    dated = (
        onset = 0.0, admit = 1.0, home = missing, icu = 2.0, out = 6.0,
        obs_time = 9.0,
    )
    to_out = sequential(:admit => admit, :icu => icu, :out => out)
    left = log(0.2) + logcdf(observed_distribution(to_out), 9.0)
    @test logpdf(truncated(tree; on = :out), dated) ≈
        logpdf(tree, dated) - left rtol = 1.0e-5

end

@testitem "an outcome that is a chain: a step that may not happen" setup = [
    ChainOutcomes,
] begin
    using ModifiedDistributions: thin

    maybe = resolve(
        :home => home,
        :worse => sequential(:icu => icu, :out => thin(out, 0.4));
        share = (home = 0.5, worse = 0.5)
    )
    before = sequential(:stay => maybe, :after => Exponential(1.5))
    draws = [rand(Xoshiro(s), before) for s in 1:200]
    stuck = filter(x -> !ismissing(x.stay.icu) && ismissing(x.stay.out), draws)
    @test 30 < length(stuck) < 90
    @test all(x -> ismissing(x.after), stuck)
    @test count(x -> ismissing(x.after), draws) == length(stuck)
end

@testitem "an outcome that is another tree is a clear error" setup = [
    ChainOutcomes,
] begin
    fork = parallel(:a => icu, :b => out)
    race = compete(:home => home, :worse => fork)
    record = (origin = 0.0, home = 1.0, a = missing, b = missing)
    @test_throws ":worse of this `compete`" rand(race)
    @test_throws ":worse of this `compete`" logpdf(race, record)
    forked = resolve(
        :home => home, :worse => fork; share = (home = 0.5, worse = 0.5)
    )
    unset = uncertain(stay; share = no_prior())
    @test_throws "no prior" rand(unset)
    @test_throws ":worse of this `resolve`" rand(forked)
    name, time = rand(Xoshiro(3), stay; outcome = true)
    @test time ≈ maximum(skipmissing(values(rand(Xoshiro(3), stay))))
    for f in (mean, var, d -> cdf(d, 1.0), d -> logpdf(d, 1.0))
        @test_throws "no single time" f(stay)
    end
    @test mean(outcome_time(stay, :worse)) ≈ mean(icu) + mean(out)
    # Two steps with one name cannot be told apart in a record.
    twice = resolve(
        :home => sequential(:ward => home),
        :worse => sequential(:ward => icu, :icu => out);
        share = (home = 0.5, worse = 0.5)
    )
    @test_throws ":ward" event_names(sequential(:admit => admit, :s => twice))
end

@testitem "an outcome that is a chain: not in a course of `branching`" setup = [
    ChainOutcomes,
] begin
    @test_throws "outcome is a chain" branching(
        Poisson(1.5), sequential(:onset => admit, :stay => stay),
        Exponential(3.0)
    )
end
