@testsnippet OpenRecords begin
    using ComposedDistributions, Distributions, Random

    admit, home = Gamma(2.0, 1.0), Gamma(2.0, 5.0)
    death, icu = Gamma(2.0, 2.0), Gamma(2.0, 1.5)
    ward = resolve(:death => death, :home => home; share = (; death = 0.2))
    tree = sequential(:onset_admit => admit, :stay => ward)
    open = (
        onset = 0.0, admit = 1.0, death = missing, home = missing,
        obs_time = 10.0,
    )
    waiting(t) = (0.2 * ccdf(death, t), 0.8 * ccdf(home, t))
    share(x) = x ./ sum(x)
end

@testitem "the chances of an open record's outcomes" setup = [
    OpenRecords,
] begin
    alone = (origin = 0.0, death = missing, home = missing, obs_time = 9.0)
    @test collect(probs(ward, alone)) ≈ collect(share(waiting(9.0)))
    p = probs(tree, open)
    @test keys(p) == (:death, :home)
    @test collect(p) ≈ collect(share(waiting(9.0)))
    # By step, and as a branch beside another.
    steps = (
        onset_admit = 1.0, stay = (death = missing, home = missing),
        obs_time = 10.0,
    )
    @test collect(probs(tree, steps)) ≈ collect(p)
    beside = parallel(:onset_test => admit, :stay => ward)
    tested = (
        onset = 0.0, test = 2.0, death = missing, home = missing,
        obs_time = 9.0,
    )
    @test collect(probs(beside, tested)) ≈ collect(p)
    # Not admitted yet, seen to its end, and with no end of follow-up.
    @test collect(probs(tree, merge(open, (admit = missing,)))) ≈ [0.2, 0.8]
    @test probs(tree, merge(open, (home = 4.0,))) == (death = 0.0, home = 1.0)
    @test probs(tree, merge(open, (obs_time = missing,))) == probs(ward)
    # However long the wait, they add up to one.
    @test sum(probs(tree, merge(open, (obs_time = 400.0,)))) ≈ 1
end

@testitem "the chances of an open record's outcomes, against draws" setup = [
    OpenRecords,
] begin
    # Whole days: admitted on day 1, and nothing more by the start of day 6.
    daily = merge(open, (interval = 1.0, obs_time = 6.0))
    rng = Xoshiro(1)
    draws = [
        event_record(tree, rand(rng, tree); origin = rand(rng))
            for _ in 1:200_000
    ]
    like = filter(draws) do x
        1 <= x.admit < 2 && coalesce(x.death, x.home) > 6
    end
    died = count(x -> x.death !== missing, like) / length(like)
    @test probs(tree, daily).death ≈ died atol = 0.012
end

@testitem "the chances of an open record's outcomes: races and chains" setup = [
    OpenRecords,
] begin
    function trapezium(f, lo, hi; n = 4000)
        h = (hi - lo) / n
        return h * (sum(f, range(lo, hi; length = n + 1)) - (f(lo) + f(hi)) / 2)
    end
    race = compete(:death => death, :home => home)
    alone = (origin = 0.0, death = missing, home = missing, obs_time = 5.0)
    left = ccdf(death, 5.0) * ccdf(home, 5.0)
    dies = trapezium(t -> pdf(death, t) * ccdf(home, t), 5.0, 100.0) / left
    @test probs(race, alone).death ≈ dies atol = 1.0e-5
    @test sum(probs(race, alone)) ≈ 1 atol = 1.0e-5

    # Whoever is in intensive care is on that path. Before, its first step says
    # how likely it is, and an outcome that is no event never shows.
    paths = resolve(
        :home => home, :none => no_event(),
        :worse => sequential(:icu => icu, :out => home);
        share = (home = 0.5, none = 0.2, worse = 0.3)
    )
    nothing_yet = (
        origin = 0.0, home = missing, none = missing, icu = missing,
        out = missing, obs_time = 5.0,
    )
    @test collect(probs(paths, nothing_yet)) ≈
        collect(share((0.5 * ccdf(home, 5.0), 0.2, 0.3 * ccdf(icu, 5.0))))
    @test probs(paths, merge(nothing_yet, (icu = 2.0,))).worse == 1
end

@testitem "the chances of outcomes for several records" setup = [
    OpenRecords,
] begin
    records = [open, merge(open, (home = 4.0,)), merge(open, (obs_time = 3.0,))]
    each = [probs(tree, x) for x in records]
    @test probs(tree, records) == each
    table = map(keys(open)) do k
        return [x[k] for x in records]
    end
    @test probs(tree, NamedTuple{keys(open)}(table)) == each
    @test probs(tree, merge(open, (count = 3,))) == each[1]

    @test_throws "this has 0" probs(sequential(:a => admit), open)
    @test_throws "this has 2" probs(parallel(:a => ward, :b => ward), open)
end
