@testsnippet Sizes begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: group_records
    using Statistics: std

    onset = Gamma(2.0, 1.5)
    gt = Gamma(2.0, 2.0)
    K = [1.2 0.6; 0.5 1.4]

    # A household of four, each a group of one, who infect for 6 days with the
    # hazard of a `Weibull`.
    contact = Weibull(1.5, 12.0)
    H = -logccdf(contact, 6.0)
    household = branching(
        Poisson, 6 * Beta(1.5, 1.0);
        groups = [i == j ? 0.0 : H for i in 1:4, j in 1:4],
        start = 1, sizes = ones(4)
    )
end

@testitem "branching with sizes: a household by hand" setup = [
    Sizes,
] begin
    row(id, parent, birth_time, n_children, group) =
        (; id, parent, birth_time, n_children, course = nothing, group)
    tree = (;
        individuals = [
            row(1, missing, 0.0, 1, 1), row(2, 1, 2.0, 1, 2),
            row(3, 2, 3.5, 0, 3),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
            (parent = 2, child = 3, outcome = :birth, time = 1.5),
        ],
        obs_time = 20.0, observed = :births,
    )
    hazard(t) = logpdf(contact, t) - logccdf(contact, t)
    force(t) = -logccdf(contact, t)
    # Each infected at their hazard from one, having escaped everyone, and the
    # fourth escaped three for 6 days each.
    expected = hazard(2.0) + hazard(1.5) - force(2.0) - force(3.5) -
        force(1.5) - 3 * force(6.0)
    @test logpdf(household, tree) ≈ expected
    @test logpdf(household, group_records(household, [tree, tree])) ≈
        2 * expected
    @test (@inferred logpdf(household, tree)) isa Float64

    # The same place taken twice.
    again = [tree.individuals[1:2]; row(3, 2, 3.5, 0, 2)]
    @test logpdf(household, merge(tree, (individuals = again,))) == -Inf
end

@testitem "branching with sizes: draws have the density scored" setup = [
    Sizes,
] begin
    # The share of households where one, two, three and four are infected, from
    # the hazards alone.
    final = zeros(4)
    for s in 1:20_000
        final[length(rand(Xoshiro(s), household).individuals)] += 1 / 20_000
    end
    @test maximum(abs, final - [0.346, 0.217, 0.221, 0.215]) < 0.015

    kinds = (
        (Poisson, Poisson),
        (
            R -> NegativeBinomial(0.7, 0.7 / (0.7 + R)),
            R -> NegativeBinomial(0.8, 0.8 / (0.8 + R)),
        ),
        (R -> Binomial(4, R / 4), R -> Binomial(4, R / 4)),
    )
    races(m) = compete(:birth => Gamma(2.0, m), :stop => Gamma(3.0, 2.0))
    # The second law has no more places, so that it can have every tree.
    function ratio(offs, child; seeds = nothing)
        a = branching(
            offs[1], onset, child(2.0); groups = K, start = [0.6, 0.4],
            sizes = [7, 12], seeds
        )
        b = branching(
            offs[2], onset, child(2.2); groups = 0.95 .* K,
            start = [0.55, 0.45], sizes = [7, 11], seeds
        )
        ratios = map(1:6000) do s
            tree = rand(Xoshiro(s), a; max_time = 12.0)
            return exp(logpdf(b, tree) - logpdf(a, tree))
        end
        return abs(mean(ratios) - 1) / (std(ratios) / sqrt(length(ratios)))
    end
    for offs in kinds, child in (m -> Gamma(2.0, m), races)
        @test ratio(offs, child) < 3.5
    end
    @test ratio(first(kinds), races; seeds = [0.0, 1.0, 2.5]) < 3.5
end

@testitem "branching with sizes: a group that infects nobody" setup = [
    Sizes,
] begin
    law(R) = branching(
        Poisson, onset, gt; groups = [R 0.0; 0.8 0.0], sizes = [6, 9],
        start = [0.6, 0.4]
    )
    a, b = law(1.2), law(1.05)
    trees = [rand(Xoshiro(s), a; max_time = 12.0) for s in 1:4000]
    scores = [logpdf(a, tree) for tree in trees]
    @test all(isfinite, scores)
    @test any(tree -> tree.individuals[1].group == 2, trees)
    ratios = [exp(logpdf(b, t) - s) for (t, s) in zip(trees, scores)]
    @test abs(mean(ratios) - 1) < 3.5 * std(ratios) / sqrt(length(ratios))
    # Someone in that group who infects.
    row(id, parent, birth_time, n_children, group) =
        (; id, parent, birth_time, n_children, course = 1.0, group)
    infects = (;
        individuals = [row(1, missing, 0.0, 1, 2), row(2, 1, 3.0, 0, 1)],
        children = [(parent = 1, child = 2, outcome = :birth, time = 3.0)],
        obs_time = 9.0, observed = :births,
    )
    @test logpdf(a, infects) == -Inf
    # More ancestors than there are places.
    crowd = (;
        individuals = [row(i, missing, 0.0, 0, 1) for i in 1:7],
        children = infects.children[1:0], obs_time = 9.0, observed = :births,
    )
    many(size) = branching(
        Poisson, onset, gt;
        groups = [1.2 0.0; 0.8 0.0], sizes = [size, 9], seeds = zeros(7)
    )
    @test logpdf(many(6), crowd) == -Inf
    @test isfinite(logpdf(many(7), crowd))
end

@testitem "branching with sizes: a large group is no limit" setup = [
    Sizes,
] begin
    offspring(R) = NegativeBinomial(0.7, 0.7 / (0.7 + R))
    sized = branching(offspring, onset, gt; groups = K, sizes = [1.0e9, 1.0e9])
    plain = branching(offspring, onset, gt; groups = K)
    tree = argmax(
        t -> length(t.individuals),
        [rand(Xoshiro(s), sized; max_time = 12.0) for s in 1:20]
    )
    @test tree.observed === :births
    @test length(tree.individuals) > 5
    @test logpdf(sized, tree) ≈ logpdf(plain, tree)

    small = branching(offspring, onset, gt; groups = 3 .* K, sizes = [5, 8])
    for s in 1:50
        born = [c.group for c in rand(Xoshiro(s), small).individuals]
        @test count(==(1), born) <= 5
        @test count(==(2), born) <= 8
    end
end

@testitem "branching with sizes: what it does not take" setup = [
    Sizes,
] begin
    build(; kwargs...) = branching(Poisson, onset, gt; groups = K, kwargs...)
    for sizes in ([3], [3, 0], [3, Inf], 5)
        @test_throws "how many can be born into each" build(; sizes)
    end
    @test_throws "not both" build(sizes = [3, 3], moves = [-0.1 0.1; 0.1 -0.1])
    @test_throws "needs `groups`" branching(
        Poisson(1.0), onset, gt; sizes = [3]
    )
    b = build(sizes = [3, 20])
    @test_throws "births alone" rand(b; observed = :children)
    @test_throws "no place for another ancestor" rand(
        build(sizes = [3, 20], seeds = zeros(4))
    )
    tree = rand(Xoshiro(5), b; max_time = 10.0)
    @test length(tree.individuals) > 2
    @test_throws "no forecast" rand(b; given = tree, max_time = 20.0)
    @test_throws "a record of births alone" logpdf(
        b, Base.structdiff(tree, (observed = 0,))
    )
    with(; kwargs...) = merge(
        tree, (
            individuals = [
                merge(c, values(kwargs)) for c in tree.individuals
            ],
        )
    )
    @test_throws "needs the group of every individual" logpdf(
        b, with(group = missing)
    )
    row(id, parent, birth_time, n_children) = (;
        id, parent, birth_time, n_children, course = 1.0, group = 2,
    )
    twins = (;
        individuals = [
            row(1, missing, 0.0, 2), row(2, 1, 1.0, 0), row(3, 1, 1.0, 0),
        ],
        children = [
            (; parent = 1, child, outcome = :birth, time = 1.0)
                for child in 2:3
        ],
        obs_time = 5.0, observed = :births,
    )
    @test_throws "give times that differ" logpdf(b, twins)
end

@testitem "branching with sizes: the expected births" setup = [
    Sizes,
] begin
    using CensoredDistributions, ComposableRecurrences
    using LoweredDistributions: Expectation, lower
    law(sizes) = branching(
        Poisson, onset, gt; groups = K, sizes,
        start = [0.5, 0.5], seeds = collect(0.05:0.05:0.95)
    )
    run(b, n) = (
        ops = lower(b, Expectation);
        ops.birth(ones(2, n); history = zeros(2, 1), add = ops.seeds(n))
    )
    @test run(law([1.0e9, 1.0e9]), 20) ≈ run(law(nothing), 20) rtol = 1.0e-5
    b, n, draws = law([150, 250]), 30, 400
    births, seen = run(b, n), zeros(2)
    for s in 1:draws
        for c in rand(Xoshiro(s), b; max_time = float(n)).individuals
            seen[c.group] += 1 / draws
        end
    end
    @test vec(sum(births; dims = 2)) ≈ seen rtol = 0.05
end
