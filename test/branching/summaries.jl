@testsnippet HandTrees begin
    using ComposedDistributions, ConvolvedDistributions
    using ComposedDistributions: offspring_counts, chain_summary,
        extinction_share, cluster_share
    using ConvolvedDistributions: top_share, top_fraction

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
    @test offspring_counts(ended) == [2, 0, 0]
end

@testitem "chain_summary and extinction_share" setup = [HandTrees] begin
    @test chain_summary(stopped) ==
        (; size = 6, generations = 3, duration = 10.0, extinct = false)
    @test chain_summary(ended) ==
        (; size = 3, generations = 2, duration = 6.5, extinct = true)
    @test extinction_share([stopped, ended, ended, stopped]) == 0.5
    # An open last generation decides extinction.
    open_last = [false, true, true]
    opened = (;
        ended..., individuals = (; ended.individuals..., open = open_last),
    )
    @test !chain_summary(opened).extinct
end

@testitem "Top share, top fraction and cluster share of a tree" setup = [
    HandTrees,
] begin
    # Individuals that are not open have 2, 2 and 1 children.
    @test top_share(stopped; top = 1 / 3) ≈ 2 / 5
    @test top_share(stopped; top = 0.5) ≈ (2 + 0.5 * 2) / 5
    @test top_fraction(stopped; share = 2 / 5) ≈ 1 / 3
    @test top_fraction(stopped; share = 3 / 5) ≈ 0.5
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

@testitem "Tree shares check their fraction and need children" setup = [
    HandTrees,
] begin
    for x in (0, -0.1, 1.5)
        @test_throws ArgumentError top_share(ended; top = x)
        @test_throws ArgumentError top_fraction(ended; share = x)
    end
    individuals = (;
        id = 1:3, parent = [0, 0, 0], generation = [0, 0, 0],
        birth_time = [0.0, 1.0, 2.0], open = falses(3),
    )
    childless = (; individuals, children = (;))
    @test_throws "no total to share" top_share(childless; top = 0.2)
    @test_throws "no total to share" top_fraction(childless; share = 0.2)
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
        t -> top_share(t; top = 0.25), t -> top_fraction(t; share = 0.5),
        t -> cluster_share(t; size = 1), t -> extinction_share([t, t]),
    )
    for f in summaries
        @test f(t_rows) == f(t_cols)
    end
end

@testitem "Tree summaries of drawn trees" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions, Random
    using ComposedDistributions: offspring_counts, chain_summary,
        extinction_share
    b = branching(Poisson(0.8), Exponential(5.0))
    trees = [rand(Xoshiro(s), b; max_individuals = 50) for s in 1:40]
    # A draw's children per individual are its `n_children`, where its
    # children were drawn.
    for tree in trees
        counts = offspring_counts(tree)
        for (c, n) in zip(tree.individuals, counts)
            ismissing(c.n_children) || @test n == c.n_children
        end
    end
    # With mean offspring below one, most trees end on their own.
    @test 0.5 < extinction_share(trees) <= 1
    @test all(t -> chain_summary(t).size == length(t.individuals), trees)
end
