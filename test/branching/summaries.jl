@testsnippet HandTrees begin
    using ComposedDistributions, ConvolvedDistributions, Distributions
    using ComposedDistributions: offspring_counts, chain_summary, cluster_share
    using ConvolvedDistributions: top_share, top_fraction
    using Statistics: mean
    # The offspring law of a tree's individuals that are not open.
    closed_law(tree) =
        fit(DiscreteNonParametric, offspring_counts(tree; open = false))

    # Ancestor 1 has children 2 and 3; 2 has 4 and 5; 3 has 6. The last
    # generation was cut off, so its individuals are open.
    stopped = (;
        individuals = (;
            id = 1:6, parent = [0, 1, 1, 2, 2, 3],
            generation = [0, 1, 1, 2, 2, 2],
            birth_time = [0.0, 4.0, 5.0, 8.0, 9.0, 10.0],
            open = [false, false, false, true, true, true],
        ),
        children = (;),
    )
    # A tree that ended on its own: 1 has children 2 and 3, and neither has
    # any.
    ended = (;
        individuals = (;
            id = 1:3, parent = [0, 1, 1], generation = [0, 1, 1],
            birth_time = [0.0, 4.0, 6.5], open = [false, false, false],
        ),
        children = (;),
    )
end

@testitem "offspring_counts reads the parent column" setup = [HandTrees] begin
    @test offspring_counts(stopped) == [2, 2, 1, 0, 0, 0]
    @test offspring_counts(stopped; open = false) == [2, 2, 1]
    @test offspring_counts(ended) == [2, 0, 0]
    @test offspring_counts(ended; open = false) == [2, 0, 0]
end

@testitem "chain_summary and the share of trees that ended" setup = [
    HandTrees,
] begin
    @test chain_summary(stopped) ==
        (; size = 6, generations = 3, duration = 10.0, extinct = false)
    @test chain_summary(ended) ==
        (; size = 3, generations = 2, duration = 6.5, extinct = true)
    @test mean(t -> chain_summary(t).extinct, [stopped, ended, ended]) ≈
        2 / 3
    # An open last generation decides extinction.
    open_last = [false, true, true]
    opened = (;
        ended..., individuals = (; ended.individuals..., open = open_last),
    )
    @test !chain_summary(opened).extinct
end

@testitem "Top share and top fraction of a tree's offspring law" setup = [
    HandTrees,
] begin
    # Individuals that are not open have 2, 2 and 1 children.
    law = closed_law(stopped)
    @test top_share(law; top = 1 / 3) ≈ 2 / 5
    @test top_fraction(law; share = 2 / 5) ≈ 1 / 3
    # A `top` that splits one of the tied individuals with 2 children.
    @test top_share(law; top = 0.5) ≈ (2 + 0.5 * 2) / 5
    @test top_fraction(law; share = 3 / 5) ≈ 0.5
    # Ties at the cut: 4 individuals with 2 children and 1 with none.
    tied = fit(DiscreteNonParametric, [2, 2, 2, 2, 0])
    @test top_share(tied; top = 0.3) ≈ 1.5 * 2 / 8
    @test top_fraction(tied; share = 0.75) ≈ 3 / 5
    @test top_share(tied; top = 0.9) == 1
    # One individual has all the children.
    one_case = fit(DiscreteNonParametric, [3])
    @test top_share(one_case; top = 0.2) ≈ 0.2
    @test top_fraction(one_case; share = 0.5) ≈ 0.5
    # A tree whose individuals had no children has no total to share.
    individuals = (;
        id = 1:3, parent = [0, 0, 0], generation = [0, 0, 0],
        birth_time = [0.0, 1.0, 2.0], open = falses(3),
    )
    childless = (; individuals, children = (;))
    @test_throws "no total to share" top_share(
        closed_law(childless); top = 0.2
    )
    @test_throws "no total to share" top_fraction(
        closed_law(childless); share = 0.2
    )
end

@testitem "The offspring law gives the share of sorted counts" setup = [
    HandTrees,
] begin
    using Random
    # The share of the children of the `top * n` individuals with the most,
    # the last counting in part.
    function sorted_share(counts, top)
        counts = sort(counts; rev = true)
        n = top * length(counts)
        whole = floor(Int, n)
        part = whole < length(counts) ? (n - whole) * counts[whole + 1] : 0
        return (sum(counts[1:whole]) + part) / sum(counts)
    end
    rng = Xoshiro(1)
    for _ in 1:200
        counts = rand(rng, 0:6, rand(rng, 1:12))
        sum(counts) > 0 || continue
        law = fit(DiscreteNonParametric, counts)
        for top in (0.05, 0.2, 1 / 3, 0.5, 0.7, 1.0)
            s = sorted_share(counts, top)
            @test top_share(law; top) ≈ s atol = 1.0e-12
            @test top_share(law; top = top_fraction(law; share = s)) ≈ s
        end
    end
end

@testitem "Cluster share of a tree" setup = [HandTrees] begin
    # Clusters of sizes 3, 1 and 2, from ancestors 1, 4 and 5.
    individuals = (;
        id = 1:6, parent = [0, 1, 1, 0, 0, 5],
        generation = [0, 1, 1, 0, 0, 1],
        birth_time = [0.0, 3, 4, 1, 2, 6], open = falses(6),
    )
    tree = (; individuals, children = (;))
    shares = ((0, 1, ==), (1, 2 / 3, ≈), (2, 1 / 3, ≈), (3, 0, ==))
    for (n, share, same) in shares
        @test same(cluster_share(tree; size = n), share)
    end
    # A vector of trees pools their clusters: sizes 3, 1, 2 and 3.
    @test cluster_share([tree, ended]; size = 2) ≈ 2 / 4
end

@testitem "Cluster share needs trees with individuals and no loops" setup = [
    HandTrees,
] begin
    @test_throws "at least one tree" cluster_share(
        typeof(ended)[]; size = 1
    )
    empty_tree = (;
        individuals = (;
            id = Int[], parent = Int[], generation = Int[],
            birth_time = Float64[], open = Bool[],
        ),
        children = (;),
    )
    @test_throws "with individuals" cluster_share(empty_tree; size = 1)
    @test_throws "with individuals" cluster_share(
        [ended, empty_tree]; size = 1
    )
    # 2 and 3 are each other's parents, and 4 descends from them.
    individuals = (;
        id = 1:4, parent = [0, 3, 2, 3], generation = [0, 1, 1, 2],
        birth_time = [0.0, 1.0, 2.0, 3.0], open = falses(4),
    )
    looped = (; individuals, children = (;))
    @test_throws "has a loop" cluster_share(looped; size = 1)
    self = (; individuals = (; individuals..., parent = [1, 0, 0, 0]))
    @test_throws "has a loop" cluster_share(self; size = 1)
end

@testitem "Tree summaries read rows with missing ancestor parents" setup = [
    HandTrees,
] begin
    # Rows as from `rand` of a branching law: one named tuple per individual,
    # extra fields included, and `missing` for an ancestor's parent.
    row(id, parent, generation, time, open) = (;
        id, parent, generation, birth_time = time, n_children = 0,
        open, course = nothing,
    )
    rows = [
        row(1, missing, 0, 0.0, false), row(2, 1, 1, 4.0, false),
        row(3, 1, 1, 5.0, false), row(4, 2, 2, 8.0, true),
        row(5, 2, 2, 9.0, true), row(6, 3, 2, 10.0, true),
        row(7, missing, 0, 1.0, false),
    ]
    # The same individuals as columns: the stopped tree and a second
    # ancestor.
    seventh = (;
        id = 7, parent = 0, generation = 0, birth_time = 1.0, open = false,
    )
    cols = map((c, x) -> [c; x], stopped.individuals, seventh)
    t_rows = (; individuals = rows, children = [])
    t_cols = (; individuals = cols, children = (;))
    summaries = (
        offspring_counts, chain_summary,
        t -> offspring_counts(t; open = false),
        t -> top_share(closed_law(t); top = 0.25),
        t -> top_fraction(closed_law(t); share = 0.5),
        t -> cluster_share(t; size = 1),
    )
    for f in summaries
        @test f(t_rows) == f(t_cols)
    end
end

@testitem "Tree summaries of drawn trees" begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: offspring_counts, chain_summary
    using Statistics: mean
    # The counts of a draw's individuals that are not open are their
    # `n_children`, however the tree was stopped.
    function complete(tree)
        closed = [c for c in tree.individuals if !c.open]
        return offspring_counts(tree; open = false) ==
            [c.n_children for c in closed]
    end
    b = branching(Poisson(0.8), Exponential(5.0))
    trees = [rand(Xoshiro(s), b; max_individuals = 50) for s in 1:40]
    @test all(complete, trees)
    @test all(complete, [rand(Xoshiro(s), b; max_time = 8.0) for s in 1:40])
    big = branching(Poisson(3.0), Exponential(5.0))
    for kw in ((; max_individuals = 20), (; max_generations = 2))
        @test all(s -> complete(rand(Xoshiro(s), big; kw...)), 1:20)
    end
    # Children born at the time `max_individuals` stops the tree, after its
    # last individual, leave their parent open.
    at_once = branching(Dirac(3), Dirac(1.0))
    tied = rand(Xoshiro(1), at_once; max_individuals = 3)
    @test all(c -> c.open, tied.individuals)
    @test isempty(offspring_counts(tied; open = false))
    # With mean offspring below one, most trees end on their own.
    @test 0.5 < mean(t -> chain_summary(t).extinct, trees) <= 1
    @test all(t -> chain_summary(t).size == length(t.individuals), trees)
end
