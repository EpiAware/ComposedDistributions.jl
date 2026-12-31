@testsnippet Moves begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: group_records
    using Statistics: std

    onset = Gamma(2.0, 1.5)
    gt = Gamma(2.0, 2.0)
    # The columns add up to 1.5 and 0.5.
    K = [1.0 0.2; 0.5 0.3]
    Q = [-0.3 0.1; 0.3 -0.1]
    few(k) = R -> NegativeBinomial(k, k / (k + R))
end

@testitem "branching with moves: a tree by hand" setup = [
    Moves,
] begin
    # Case 1 is born in group 1 and moves to group 2 after 3 days. It infects
    # case 2 before that and case 3 after.
    row(id, parent, birth_time, n_children, group, moves) =
        (; id, parent, birth_time, n_children, course = 1.0, group, moves)
    individuals = [
        row(1, missing, 0.0, 2, 1, [(3.0, 2)]), row(2, 1, 1.0, 0, 2, []),
        row(3, 1, 4.0, 0, 1, []),
    ]
    children = [
        (parent = 1, child = 2, outcome = :birth, time = 1.0),
        (parent = 1, child = 3, outcome = :birth, time = 4.0),
    ]
    tree = (; individuals, children, obs_time = Inf, moves_until = 20.0)
    b = branching(few(0.5), onset, gt; groups = K, moves = Q)
    # How many each infects on average: by where case 1 is when it would.
    R1 = 1.5 * cdf(gt, 3.0) + 0.5 * ccdf(gt, 3.0)
    paths = -0.3 * 3.0 + log(0.3) - 0.1 * 17.0 - 0.1 * 19.0 - 0.3 * 16.0
    expected = 3 * logpdf(onset, 1.0) + paths +
        logpdf(few(0.5)(R1), 2) + logpdf(few(0.5)(0.5), 0) +
        logpdf(few(0.5)(1.5), 0) +
        logpdf(gt, 1.0) + log(0.5 / R1) + logpdf(gt, 4.0) + log(0.2 / R1)
    @test logpdf(b, tree) ≈ expected
    @test logpdf(b, group_records(b, [tree, tree])) ≈ 2 * expected
    @test (@inferred logpdf(b, tree)) isa Float64

    # Only the births seen by day 6, for a `Poisson` law.
    seen = merge(tree, (observed = :births, obs_time = 6.0))
    seen = Base.structdiff(seen, (moves_until = 0,))
    p = branching(Poisson, onset, gt; groups = K, moves = Q)
    force = 1.5 * cdf(gt, 3.0) + 0.5 * (cdf(gt, 6.0) - cdf(gt, 3.0)) +
        0.5 * cdf(gt, 5.0) + 1.5 * cdf(gt, 2.0)
    paths = -0.3 * 3.0 + log(0.3) - 0.1 * 3.0 - 0.1 * 5.0 - 0.3 * 2.0
    @test logpdf(p, seen) ≈ 3 * logpdf(onset, 1.0) + paths - force +
        logpdf(gt, 1.0) + log(0.5) + logpdf(gt, 4.0) + log(0.2)
end

# The average of `p_b(tree) / p_a(tree)` over trees drawn from `a` is one when
# `rand` draws from what `logpdf` scores.
@testitem "branching with moves: draws have the density scored" setup = [
    Moves,
] begin
    children = (
        m -> Gamma(2.0, m),
        m -> compete(:birth => Gamma(2.0, m), :stop => Gamma(3.0, 2.0)),
        m -> resolve(
            :birth => Gamma(2.0, m), :stop => Gamma(3.0, 2.0);
            share = (birth = 0.7, stop = 0.3)
        ),
    )
    K2, Q2 = [1.05 0.24; 0.45 0.34], [-0.36 0.13; 0.36 -0.13]
    level, level2 = [1.0 0.2; 0.2 1.0], [0.9 0.3; 0.4 1.0]
    function ratio(offs, groups, child; draw...)
        a = branching(
            offs[1], onset, child(2.0);
            groups = groups[1], start = [0.6, 0.4], moves = Q
        )
        b = branching(
            offs[2], onset, child(2.2);
            groups = groups[2], start = [0.55, 0.45], moves = Q2
        )
        ratios = map(1:6000) do s
            tree = rand(Xoshiro(s), a; draw...)
            return exp(logpdf(b, tree) - logpdf(a, tree))
        end
        return abs(mean(ratios) - 1) / (std(ratios) / sqrt(length(ratios)))
    end
    offs = (few(0.7), few(0.8))
    for child in children
        @test ratio(offs, (K, K2), child; max_generations = 1) < 3.5
        @test ratio(offs, (level, level2), child; max_time = 6.0) < 3.5
        @test ratio(
            (Poisson, Poisson), (K, K2), child;
            max_time = 6.0, observed = :births
        ) < 3.5
    end
end

# Case 1 is born in group 1 and moves to group 2 after 3 days, so its first
# step is of group 1 and its second of group 2.
@testitem "branching with moves: a law for each group" setup = [
    Moves,
] begin
    chain(a, r) = sequential(:onset => Gamma(2.0, a), :report => Gamma(r, 1.0))
    courses = [chain(1.5, 1.0), chain(2.5, 3.0)]
    births = [Gamma(2.0, 2.0), Gamma(3.0, 1.0)]
    level = [0.6 0.3; 0.4 0.7]
    offspring = NegativeBinomial(0.5, 0.25)
    b = branching(offspring, courses, births; groups = level, moves = Q)
    @test (
        @inferred branching(
            offspring, courses, births; groups = level, moves = Q
        )
    ) isa ComposedDistributions.MovingBranching
    row(id, parent, birth_time, n_children, group, moves, course) = (;
        id, parent, birth_time, n_children, course, group, moves,
    )
    individuals = [
        row(
            1, missing, 0.0, 1, 1, [(3.0, 2)], (onset = 3.5, report = 1.0)
        ),
        row(2, 1, 4.0, 0, 2, [], (onset = 1.0, report = missing)),
    ]
    children = [(parent = 1, child = 2, outcome = :birth, time = 4.0)]
    tree = (; individuals, children, obs_time = 6.0)
    paths = -0.3 * 3.0 + log(0.3) - 0.1 * 3.0 - 0.1 * 2.0
    expected = paths + logpdf(offspring, 1) + logpdf(offspring, 0) +
        logpdf(Gamma(2.0, 2.0), 4.0) + log(0.7) +
        logpdf(Gamma(2.0, 1.5), 3.5) + logpdf(Gamma(3.0, 1.0), 1.0) +
        logpdf(Gamma(2.0, 2.5), 1.0) + logccdf(Gamma(3.0, 1.0), 1.0)
    @test logpdf(b, tree) ≈ expected
    @test logpdf(b, group_records(b, [tree, tree])) ≈ 2 * expected
    @test (@inferred logpdf(b, tree)) isa Float64

    # The second step can be a race.
    race(a, r) = sequential(
        :onset => Gamma(2.0, a),
        :exit => compete(:report => Gamma(r, 1.0), :recover => Gamma(3.0, 2.0))
    )
    races = [race(1.5, 1.0), race(2.5, 3.0)]
    raced = branching(offspring, races, births; groups = level, moves = Q)
    seen = merge(
        individuals[1], (
            course = (
                onset = 3.5, exit = (report = missing, recover = 1.0),
            ), n_children = 0,
        )
    )
    alone = (; individuals = [seen], children = children[1:0], obs_time = 6.0)
    @test logpdf(raced, alone) ≈ -0.3 * 3.0 + log(0.3) - 0.1 * 3.0 +
        logpdf(offspring, 0) + logpdf(Gamma(2.0, 1.5), 3.5) +
        logpdf(Gamma(3.0, 2.0), 1.0) + logccdf(Gamma(3.0, 1.0), 1.0)

    # Draws have the density scored.
    others = [chain(1.6, 1.1), chain(2.3, 2.8)]
    a = b
    b2 = branching(
        NegativeBinomial(0.6, 0.27), others,
        [Gamma(2.0, 2.2), Gamma(3.0, 1.1)];
        groups = [0.55 0.35; 0.45 0.65], moves = 1.1 .* Q
    )
    ratios = map(1:6000) do s
        tree = rand(Xoshiro(s), a; max_time = 6.0)
        return exp(logpdf(b2, tree) - logpdf(a, tree))
    end
    @test abs(mean(ratios) - 1) < 3.5 * std(ratios) / sqrt(length(ratios))
    late = map(1:3000) do s
        tree = rand(Xoshiro(s), a; max_generations = 0)
        c = only(tree.individuals)
        then = filter(m -> m.time <= c.course.onset, c.moves)
        g = isempty(then) ? c.group : last(then).group
        return (g, c.course.report)
    end
    for (g, r) in ((1, 1.0), (2, 3.0))
        reports = [t for (h, t) in late if h == g]
        @test length(reports) > 300
        @test mean(reports) ≈ r atol = 4 * sqrt(r / length(reports))
    end

    @test_throws "`offspring` is one law, or one function" branching(
        [Poisson(1.0), Poisson(2.0)], courses, births;
        groups = level, moves = Q
    )
    nested = [
        parallel(:a => chain(1.0, k), :b => Gamma(k, 1.0)) for k in (1.0, 2.0)
    ]
    @test_throws "a chain of these" branching(
        offspring, nested, births; groups = level, moves = Q
    )
    @test_throws "needs `groups`" branching(
        offspring, onset, gt; moves = Q
    )
end

# People in the second group infect nobody, and few leave it.
@testitem "branching with moves: a group that infects nobody" setup = [
    Moves,
] begin
    race(m) = compete(:birth => Gamma(2.0, m), :stop => Gamma(3.0, 2.0))
    split(m) = resolve(
        :birth => Gamma(2.0, m), :stop => Gamma(3.0, 2.0);
        share = (birth = 0.7, stop = 0.3)
    )
    leave = [-0.3 0.001; 0.3 -0.001]
    law(offspring, child, R) = branching(
        offspring, onset, child; groups = [R 0.0; 0.8 0.0], moves = leave,
        start = [0.6, 0.4]
    )
    kinds = (
        (few(0.7), (; max_generations = 2)),
        (few(0.7), (; max_generations = 2, observed = :births)),
        (Poisson, (; max_time = 9.0, observed = :births)),
    )
    # Someone in the group who infects, for each kind of record.
    row(id, parent, birth_time, n_children, group, moves) =
        (; id, parent, birth_time, n_children, course = 1.0, group, moves)
    infects(group, moves; record...) = (;
        individuals = [
            row(1, missing, 0.0, 1, group, moves), row(2, 1, 3.0, 0, 1, []),
        ],
        children = [(parent = 1, child = 2, outcome = :birth, time = 3.0)],
        record...,
    )
    records = (
        (; obs_time = Inf, moves_until = 40.0),
        (; obs_time = Inf, moves_until = 40.0, observed = :births),
        (; obs_time = 9.0, observed = :births),
    )
    for child in (m -> Gamma(2.0, m), race, split),
            ((offspring, draw), record) in zip(kinds, records)

        a, b = law(offspring, child(2.0), 1.2), law(offspring, child(2.2), 1.05)
        trees = [rand(Xoshiro(s), a; draw...) for s in 1:4000]
        scores = [logpdf(a, tree) for tree in trees]
        @test all(isfinite, scores)
        @test any(trees) do tree
            any(c -> c.group == 2 && isempty(c.moves), tree.individuals)
        end
        ratios = [exp(logpdf(b, t) - s) for (t, s) in zip(trees, scores)]
        @test abs(mean(ratios) - 1) < 3.5 * std(ratios) / sqrt(length(ratios))
        @test logpdf(a, infects(2, []; record...)) == -Inf
        @test logpdf(a, infects(1, [(1.0, 2)]; record...)) == -Inf
    end
    # A law with its own mean needs children in every group, as without moves.
    @test_throws "group 2 has on average" branching(
        Poisson(1.5), onset, gt; groups = [1.0 0.0; 0.0 0.0], moves = leave
    )
end

@testitem "branching with moves: nobody moves" setup = [
    Moves,
] begin
    still = branching(few(0.7), onset, gt; groups = K, moves = zeros(2, 2))
    plain = branching(few(0.7), onset, gt; groups = K)
    trees = [rand(Xoshiro(s), still; max_generations = 3) for s in 1:20]
    tree = argmax(t -> length(t.individuals), trees)
    @test length(tree.individuals) > 3
    @test all(c -> isempty(c.moves), tree.individuals)
    @test logpdf(still, tree) ≈ logpdf(plain, tree)
end

@testitem "branching with moves: what it does not take" setup = [
    Moves,
] begin
    build(; moves, offspring = Poisson) =
        branching(offspring, onset, gt; groups = K, moves)
    for moves in ([-0.3 0.1; 0.2 -0.1], [0.3 0.1; -0.3 -0.1], zeros(3, 3))
        @test_throws "each column adds up to zero" build(; moves)
    end
    @test_throws "matrix of rates" build(moves = [0.1, 0.2])
    @test_throws "to have the mean" build(
        moves = Q, offspring = R -> Poisson(2 * R)
    )
    b = build(moves = Q)
    tree = rand(Xoshiro(2), b; max_time = 8.0)
    @test_throws "give `moves_until`" logpdf(b, tree)
    change(; kwargs...) = merge(
        tree, (
            individuals = [
                merge(c, values(kwargs)) for c in tree.individuals
            ], observed = :births,
        )
    )
    births = rand(Xoshiro(2), b; max_time = 8.0, observed = :births)
    with(; kwargs...) = merge(
        births, (
            individuals = [
                merge(c, values(kwargs)) for c in births.individuals
            ],
        )
    )
    @test_throws "no known `moves`" logpdf(b, with(moves = missing))
    @test_throws "no known `group`" logpdf(b, with(group = missing))
    @test_throws "has a move to group 5" logpdf(b, with(moves = [(0.1, 5)]))
    @test_throws "after its moves were last seen" logpdf(
        b, with(moves = [(50.0, 3 - births.individuals[1].group)])
    )
    @test_throws "not available with `moves`" rand(
        b; given = tree, max_time = 10.0
    )
    whole = rand(Xoshiro(2), b; max_generations = 1)
    @test_throws "needs `moves_until`" logpdf(
        b, Base.structdiff(whole, (moves_until = 0,))
    )
end

@testitem "branching with moves: the expected births" setup = [
    Moves,
] begin
    using CensoredDistributions, ComposableRecurrences
    using LinearAlgebra: exp
    using LoweredDistributions: Expectation, lower
    using ComposedDistributions: _matrix_exp, _moving_kernels
    @test _matrix_exp(40 .* Q) ≈ exp(40 .* Q)

    law(moves, child = gt, groups = K) = branching(
        few(0.7), onset, child; groups, start = [0.7, 0.3], moves,
        seeds = collect(0.05:0.1:0.95)
    )
    run(b, n) = (
        ops = lower(b, Expectation);
        ops.birth(ones(2, n); history = zeros(2, 1), add = ops.seeds(n))
    )
    # With nobody moving it is the recurrence without moves, for a density that
    # is infinite at its start too.
    for child in (gt, Gamma(0.4, 3.0))
        still, plain = law(zeros(2, 2), child), law(nothing, child)
        @test run(still, 12) ≈ run(plain, 12) rtol = 1.0e-7
    end

    # The mean of drawn trees, whose offspring law is not `Poisson` and whose
    # columns have different totals, one of them zero.
    n, draws = 10, 4000
    for groups in (K, [1.0 0.0; 0.5 0.0])
        b = law(Q, gt, groups)
        births, seen = run(b, n), zeros(2, n)
        for s in 1:draws
            for c in rand(Xoshiro(s), b; max_time = float(n)).individuals
                seen[c.group, floor(Int, c.birth_time) + 1] += 1 / draws
            end
        end
        @test maximum(abs, sum(births - seen; dims = 2)) < 0.5
    end
    b = law(Q)

    # Moving between lags alone, by whole lags, is the same for narrow lags.
    function gap(width)
        lags = round(Int, 20 / width)
        moved = _moving_kernels(b, lags, width)
        still = _moving_kernels(law(zeros(2, 2)), lags, width)
        between = map(1:lags) do l
            K * exp((l - 1) * width .* Q) * (K \ still[l, :, :])
        end
        return maximum(abs, sum(between) - sum(moved; dims = 1)[1, :, :])
    end
    @test gap(0.25) < 2.0e-4
    @test 3 < gap(0.5) / gap(0.25) < 5

    # A law has its own mean, as the function of it does.
    one_law = branching(
        few(0.7)(1.5), onset, gt; groups = [0.6 0.3; 0.4 0.7], moves = Q
    )
    by_mean = branching(
        few(0.7), onset, gt; groups = 1.5 .* [0.6 0.3; 0.4 0.7], moves = Q
    )
    @test run(one_law, 12) ≈ run(by_mean, 12)
    chain(k) = sequential(:a => Gamma(k, 1.0), :b => Gamma(2.0, k))
    @test_throws "a chain as the `course` of each group" lower(
        branching(
            Poisson, [chain(1.0), chain(2.0)], gt; groups = K, moves = Q
        ), Expectation
    )

    blocked = varying(
        Dirac; covariate = :parent_course, reference = Dirac(Inf)
    )
    @test_throws "no expected-value lowering with `moves`" lower(
        law(Q, compete(:birth => gt, :stop => blocked)), Expectation
    )
end
