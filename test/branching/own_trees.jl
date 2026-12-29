# A law scores the trees it draws. Over trees drawn from one law, the likelihood
# ratio of any other law to it has a mean of one, so a term left out, counted
# twice or matched to the wrong outcome moves the mean.
@testsnippet OwnTrees begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: group_records
    using Statistics: mean, std

    budgets = (
        (;), (max_time = 8.0,), (observed = :births,),
        (max_time = 8.0, observed = :births),
    )
    function check_ratio(law, other, budget; n = 1000)
        rng = Xoshiro(3)
        trees = [rand(rng, law; max_individuals = 2000, budget...) for _ in 1:n]
        scores = [logpdf(law, tree) for tree in trees]
        @test all(isfinite, scores)
        ratios = [exp(logpdf(other, t) - s) for (t, s) in zip(trees, scores)]
        @test std(ratios) > 1.0e-3
        @test abs(mean(ratios) - 1) < 4 * std(ratios) / sqrt(n)
        some = trees[1:50]
        return @test logpdf(law, group_records(law, some)) ≈ sum(scores[1:50])
    end

    onset, iso, birth = LogNormal(1.0, 0.5), Gamma(2.0, 1.0), Gamma(2.0, 1.5)
    # Slightly longer delays for `e = 1`.
    gt(e) = Gamma(2.0, 1.5 + 0.05 * e)
    few, some, many = Poisson(0.6), Poisson(0.8), Poisson(1.2)
    by_event(f, event; more...) = varying(
        f; covariate = Symbol(:parent_, event), more...
    )
    race(e, stop) = compete(:birth => gt(e), :stop => Exponential(stop))
    split(e, chance, other) = resolve(
        :birth => gt(e), :lost => other; share = (; birth = chance)
    )
    blocked = compete(
        :birth => birth,
        :stop => by_event(Dirac, :iso; reference = Dirac(Inf))
    )
    isolated(e) = sequential(
        :onset => LogNormal(1.0, 0.5 + 0.02 * e), :iso => iso
    )
    # Laws that read an event may be scored at `Inf`, where it never happens.
    after(onset, e) = Normal(onset, 1.5 + 0.05 * e)
    K = [0.5 0.2; 0.2 0.4]
end

@testitem "branching: a law scores the trees it draws" setup = [OwnTrees] begin
    negbin(e) = NegativeBinomial(0.7, 0.5 - 0.02 * e)
    laws = (
        plain = e -> branching(some, gt(e)),
        seeds_at_times = e -> branching(
            negbin(e), onset, birth; seeds = [0.0, 1.0, 4.0]
        ),
        seeds_from_a_law = e -> branching(
            few, onset, birth; seeds = Exponential(4.0 + 0.1 * e)
        ),
        race = e -> branching(many, onset, race(e, 5.0)),
        split = e -> branching(many, split(e, 0.6, iso)),
        may_not_happen = e -> branching(many, split(e, 0.6, no_event())),
        chain = e -> branching(some, isolated(e), birth),
        race_course = e -> branching(
            some, compete(:die => gt(e), :recover => iso), birth
        ),
        split_course = e -> branching(
            some, resolve(
                :case => gt(e), :none => no_event(); share = (; case = 0.3)
            ), birth
        ),
        chain_then_race = e -> branching(
            some, sequential(
                :onset => onset, :out => compete(:die => gt(e), :recover => iso)
            ), birth
        ),
        chain_then_split = e -> branching(
            some, sequential(
                :onset => onset,
                :out => resolve(
                    :die => gt(e), :recover => iso; share = (; die = 0.3)
                )
            ), birth
        ),
        parallel_course = e -> branching(
            some, parallel(:a => gt(e), :b => onset), birth
        ),
        stops_at_an_event = e -> branching(many, isolated(e), blocked),
    )
    @testset "$name, $budget" for name in keys(laws), budget in budgets
        check_ratio(laws[name](0), laws[name](1), budget)
    end
end

@testitem "branching: a law with functions scores the trees it draws" setup = [
    OwnTrees,
] begin
    laws = (
        timing = e -> branching(
            some, onset, by_event(t -> after(t, e), :course)
        ),
        timing_in_a_chain = e -> branching(
            some, isolated(e), by_event(t -> after(t, e), :onset)
        ),
        race = e -> branching(
            many, onset, by_event(t -> race(e, 2 + min(t, 20.0)), :course)
        ),
        split = e -> branching(
            many, onset,
            by_event(t -> split(e, t > 3 ? 0.7 : 0.4, iso), :course)
        ),
        may_not_happen = e -> branching(
            many, onset,
            by_event(t -> split(e, t > 3 ? 0.7 : 0.4, no_event()), :course)
        ),
    )
    @testset "$name, $budget" for name in keys(laws), budget in budgets
        check_ratio(laws[name](0), laws[name](1), budget)
    end

    # A course that reads its parent's is not averaged over twice in a row, so
    # only trees that ended are scored.
    inherited(e) = branching(
        some, by_event(
            t -> LogNormal(0.5 + 0.1 * min(t, 10.0), 0.5 + 0.02 * e), :course;
            reference = onset
        ), birth
    )
    @testset "$budget" for budget in budgets[[1, 3]]
        check_ratio(inherited(0), inherited(1), budget)
    end
end

@testitem "branching: a law with groups scores the trees it draws" setup = [
    OwnTrees,
] begin
    in_groups(laws...; K = K) =
        branching(Poisson, laws...; groups = K, start = [0.6, 0.4])
    by_group(f) = [f(1), f(2)]
    laws = (
        alike = e -> in_groups(onset, birth; K = K .* (1 + 0.05 * e)),
        apart = e -> in_groups(
            by_group(g -> Gamma(2.0, g + 0.05 * e)),
            by_group(g -> Gamma(2.0, 1.0 + g))
        ),
        spreads = e -> branching(
            [
                R -> NegativeBinomial(k + 0.05 * e, k / (k + R))
                    for k in (0.5, 2.0)
            ],
            onset, birth; groups = K, start = [0.6, 0.4]
        ),
        families = e -> branching(
            [NegativeBinomial(0.7, 0.5 - 0.02 * e), Poisson(0.6)],
            [onset, LogNormal(1.2, 0.4)], [gt(e), Gamma(3.0, 1.0)];
            groups = [0.7 0.3; 0.3 0.7], start = [0.6, 0.4]
        ),
        race = e -> in_groups(onset, race(e, 5.0); K = 2 .* K),
        stops_at_an_event = e -> in_groups(isolated(e), blocked; K = 2 .* K),
    )
    @testset "$name, $budget" for name in keys(laws), budget in budgets
        check_ratio(laws[name](0), laws[name](1), budget)
    end

    # These read an event that a tree cut short may not have seen, which is not
    # averaged over with groups.
    ended = (
        timing = e -> in_groups(onset, by_event(t -> after(t, e), :course)),
        race_from_a_function = e -> in_groups(
            onset, by_event(t -> race(e, 2 + min(t, 20.0)), :course);
            K = 2 .* K
        ),
    )
    @testset "$name, $budget" for name in keys(ended), budget in budgets[[1, 3]]
        check_ratio(ended[name](0), ended[name](1), budget)
    end
end
