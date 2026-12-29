@testsnippet CompleteRecords begin
    using ComposedDistributions, Distributions, Random, Statistics

    admit, home = Gamma(2.0, 1.0), Gamma(2.0, 5.0)
    death, icu, out = Gamma(2.0, 2.0), Gamma(2.0, 1.0), Gamma(3.0, 2.0)
    ward = resolve(:death => death, :home => home; share = (; death = 0.2))
    tree = sequential(:onset_admit => admit, :stay => ward)
    open = (
        onset = 0.0, admit = 1.0, death = missing, home = missing,
        obs_time = 6.0,
    )
    completed(tree, record, n = 4000) =
        [rand(Xoshiro(s), tree, record) for s in 1:n]
    ending(x) = coalesce(x.death, x.home)
end

@testitem "completing a record keeps what was seen" setup = [
    CompleteRecords,
] begin
    for x in completed(tree, open, 50)
        @test keys(x) == (:onset, :admit, :death, :home, :obs_time)
        @test (x.onset, x.admit, x.obs_time) == (0.0, 1.0, Inf)
        @test count(!ismissing, (x.death, x.home)) == 1
        @test ending(x) > 6
        @test isfinite(logpdf(tree, x))
    end
    # A record with nothing left to happen is as it was.
    done = merge(open, (death = 4.0,))
    @test isequal(rand(tree, done), merge(done, (obs_time = Inf,)))
    # A `count` of people, in a vector or a table.
    records = [merge(open, (count = 3,)), merge(open, (count = 1,))]
    @test length(rand(Xoshiro(1), tree, records)) == 4
    table = (; (k => [open[k]] for k in keys(open))...)
    @test isequal(
        only(rand(Xoshiro(1), tree, table)), rand(Xoshiro(1), tree, open)
    )
end

@testitem "completing a record: outcomes and times given the wait" setup = [
    CompleteRecords,
] begin
    done = completed(tree, open)
    died = mean(x -> x.death !== missing, done)
    @test died ≈ probs(tree, open).death atol = 0.02
    left = [x.home - 1 for x in done if x.home !== missing]
    after = truncated(home; lower = 5.0)
    for p in (0.25, 0.5, 0.75)
        @test quantile(left, p) ≈ quantile(after, p) rtol = 0.05
    end
    # However long the wait.
    late = rand(Xoshiro(1), tree, merge(open, (obs_time = 900.0,)))
    @test 900 < late.home < 1000
end

@testitem "completing a record known to the day, against draws" setup = [
    CompleteRecords,
] begin
    draws = [
        event_record(tree, rand(Xoshiro(s), tree); origin = rand(Xoshiro(-s)))
            for s in 1:150_000
    ]
    function same(record, matches, summaries)
        like, done = filter(matches, draws), completed(tree, record)
        for f in summaries
            spread = 4 * std(map(f, like)) / sqrt(length(done))
            @test mean(f, done) ≈ mean(f, like) atol = spread
        end
    end
    each = (x -> x.onset, x -> x.admit, x -> x.death !== missing, ending)
    # Admitted on day 1, and still there at the start of day 6.
    same(
        merge(open, (interval = 1.0,)),
        x -> 1 <= x.admit < 2 && ending(x) > 6, each
    )
    # Not admitted by the start of day 3.
    same(
        merge(open, (admit = missing, interval = 1.0, obs_time = 3.0)),
        x -> x.admit > 3, each
    )
    # Died on day 5, with no date of admission.
    same(
        merge(open, (admit = missing, death = 5.0, interval = 1.0)),
        x -> x.death !== missing && 5 <= x.death < 6,
        (x -> x.onset, x -> x.admit, ending)
    )
end

@testitem "completing a record: chains, races and branches" setup = [
    CompleteRecords,
] begin
    chain = sequential(:icu => icu, :out => out)
    paths = resolve(
        :home => home, :worse => chain, :none => no_event();
        share = (home = 0.5, worse = 0.3, none = 0.2)
    )
    seen = (
        origin = 0.0, home = missing, icu = missing, out = missing,
        none = missing, obs_time = 3.0,
    )
    done = completed(paths, seen)
    chances = probs(paths, seen)
    @test mean(x -> x.icu !== missing, done) ≈ chances.worse atol = 0.03
    @test mean(x -> ismissing(x.icu) && ismissing(x.home), done) ≈
        chances.none atol = 0.03
    @test all(x -> ismissing(x.icu) == ismissing(x.out), done)
    # In intensive care since day 1.
    inside = completed(paths, merge(seen, (icu = 1.0,)))
    @test all(x -> x.icu == 1 && x.out > 3, inside)
    @test median(x.out for x in inside) ≈
        1 + median(truncated(out; lower = 2.0)) rtol = 0.05

    race = compete(:home => home, :worse => chain)
    open_race = (
        origin = 0.0, home = missing, icu = missing, out = missing,
        obs_time = 3.0,
    )
    done = completed(race, open_race)
    @test mean(x -> x.home !== missing, done) ≈
        probs(race, open_race).home atol = 0.03

    both = parallel(:onset_test => admit, :stay => ward)
    half = (
        onset = 0.0, test = 1.5, death = missing, home = missing,
        obs_time = 3.0,
    )
    x = rand(Xoshiro(1), both, half)
    @test x.test == 1.5 && ending(x) > 3
end

@testitem "completing a record: a delay that may not happen" setup = [
    CompleteRecords,
] begin
    using ModifiedDistributions: thin
    maybe = sequential(:onset_test => thin(admit, 0.4), :test_result => home)
    seen = (onset = 0.0, test = missing, result = missing, obs_time = 2.0)
    done = completed(maybe, seen)
    never = 0.6 / (1 - 0.4 * cdf(admit, 2.0))
    @test mean(x -> x.test === missing, done) ≈ never atol = 0.03
    @test all(x -> ismissing(x.test) == ismissing(x.result), done)
end

@testitem "completing a record: what is needed" setup = [
    CompleteRecords,
] begin
    @test_throws "needs its `obs_time`" rand(
        tree, merge(open, (obs_time = missing,))
    )
    @test_throws "time of each event" rand(
        tree, (
            onset_admit = 1.0, stay = (death = missing, home = missing),
            obs_time = 6.0,
        )
    )
    @test_throws "first event to be seen" rand(
        tree, merge(open, (onset = missing,))
    )
    @test_throws "no time for `admit`" rand(
        tree, merge(open, (admit = missing, death = 0.0))
    )
end
