@testsnippet Groups begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: group_records

    onset, gt = Gamma(2.0, 1.5), Gamma(2.0, 2.5)
    # Infections in each group (rows) from one case in each (columns).
    K = [1.0 0.3; 0.4 0.7]
    R = [1.4, 1.0]
    outbreak = branching(Poisson, onset, gt; groups = K, start = 1)
    # A drawn tree with `lo` to `hi` individuals.
    function drawn(b, lo, hi; from = 1, kwargs...)
        for s in from:1000
            tree = rand(Xoshiro(s), b; max_time = 12.0, kwargs...)
            lo <= length(tree.individuals) <= hi && return tree
        end
        return error("no such tree")
    end
    regroup(tree, groups) = merge(
        tree, (
            individuals = [
                merge(c, (group = g,))
                    for (c, g) in zip(tree.individuals, groups)
            ],
        )
    )
    group_of(tree) = [c.group for c in tree.individuals]
end

@testitem "branching with groups: a tree against each term by hand" setup = [
    Groups,
] begin
    for from in (1, 40, 80)
        tree = drawn(outbreak, 6, 40; from)
        group, T = group_of(tree), tree.obs_time
        born = [c.birth_time for c in tree.individuals]
        score = 0.0
        for c in tree.individuals
            score += c.course === missing ? logccdf(onset, T - c.birth_time) :
                logpdf(onset, c.course)
            score += logpdf(Poisson(R[group[c.id]]), c.n_children)
            c.parent === missing && continue
            from = group[c.parent]
            score += log(K[group[c.id], from] / R[from])
        end
        for c in tree.children
            score += c.time === missing ? logccdf(gt, T - born[c.parent]) :
                logpdf(gt, c.time)
        end
        @test logpdf(outbreak, tree) ≈ score
        @test logpdf(outbreak, group_records(outbreak, [tree, tree])) ≈
            2 * score
    end
    @test logpdf(outbreak, regroup(drawn(outbreak, 1, 1), [2])) == -Inf
end

@testitem "branching with groups: a group not known is averaged over" setup = [
    Groups,
] begin
    b = branching(
        R -> NegativeBinomial(0.5, 0.5 / (0.5 + R)),
        [Gamma(2.0, 1.0), Gamma(2.0, 2.0)],
        [Gamma(2.0, 3.0), Gamma(2.0, 4.0)];
        groups = [1.0 0.0; 0.4 0.7], start = [0.3, 0.7]
    )
    for observed in (:children, :births)
        tree = drawn(b, 4, 6; observed)
        n = length(tree.individuals)
        ways = vec(collect(Iterators.product(fill(1:2, n)...)))
        total(keep) = log(
            sum(w -> exp(logpdf(b, regroup(tree, w))), filter(keep, ways))
        )
        @test logpdf(b, regroup(tree, fill(missing, n))) ≈ total(w -> true)
        # The second individual is known, the others are not.
        g = group_of(tree)[2]
        some = [i == 2 ? g : missing for i in 1:n]
        @test logpdf(b, regroup(tree, some)) ≈ total(w -> w[2] == g)
        # The rows can be in any order.
        mixed = regroup(tree, some)
        order = randperm(Xoshiro(1), n)
        shuffled = merge(mixed, (individuals = mixed.individuals[order],))
        @test logpdf(b, shuffled) ≈ logpdf(b, mixed)
    end
end

@testitem "branching with groups: a group that infects nobody" setup = [
    Groups,
] begin
    # With only births seen, a case in the second group has none.
    negbin(R) = NegativeBinomial(0.5, 0.5 / (0.5 + R))
    for offspring in (Poisson, negbin)
        barred(low) = branching(
            offspring, onset, gt; groups = [1.5 low; 0.8 low], start = 1
        )
        tree = drawn(barred(0.0), 6, 12; observed = :births)
        @test 2 in group_of(tree)
        score = logpdf(barred(0.0), tree)
        @test isfinite(score)
        @test score ≈ logpdf(barred(1.0e-10), tree) rtol = 1.0e-7
        # Everyone in that group cannot have had the births seen.
        moved = regroup(tree, fill(2, length(tree.individuals)))
        @test logpdf(barred(0.0), moved) == -Inf
    end
end

@testitem "branching with groups: a law for each group" setup = [
    Groups,
] begin
    using ComposedDistributions: event_names

    negbin(k) = R -> NegativeBinomial(k, k / (k + R))
    tree = drawn(outbreak, 5, 12)
    births = drawn(outbreak, 5, 12; observed = :births)
    same(a, b) = all(t -> logpdf(a, t) ≈ logpdf(b, t), (tree, births))
    # One law, the same law twice, and a function of the mean are alike.
    build(offspring, course, child; groups = K) =
        branching(offspring, course, child; groups)
    @test same(outbreak, build(Poisson, [onset, onset], [gt, gt]))
    @test same(outbreak, build([Poisson, Poisson], onset, gt))
    @test same(outbreak, build([Poisson(1.4), Poisson(1.0)], onset, gt))
    # A law's column holds expected numbers or shares.
    shares = K ./ sum(K; dims = 1)
    of_shares = @inferred build(
        [Poisson(1.4), Poisson(1.0)], onset, gt; groups = shares
    )
    @test same(outbreak, of_shares)
    @test same(
        build(negbin(0.5), onset, gt; groups = shares .* 1.2),
        build(negbin(0.5)(1.2), onset, gt; groups = shares)
    )

    # A tree in one group follows that group's laws, whatever the other's.
    alone = drawn(branching(negbin(0.5)(1.1), onset, gt), 4, 12)
    slow = Gamma(3.0, 3.0)
    for (own, other) in ((1, 2), (2, 1)), offspring in (
                negbin(0.5)(1.1), Poisson(1.1),
            )
        laws = Vector{Any}(undef, 2)
        laws[own], laws[other] = offspring, NegativeBinomial(3.0, 0.7)
        pair(mine, theirs) = own == 1 ? [mine, theirs] : [theirs, mine]
        b = branching(
            identity.(laws), pair(onset, slow), pair(gt, slow);
            groups = [1.0 0.0; 0.0 1.0], start = own
        )
        grouped = regroup(
            merge(
                alone, (
                    individuals = [
                        merge(c, (group = own,)) for c in alone.individuals
                    ],
                )
            ), fill(own, length(alone.individuals))
        )
        @test logpdf(b, grouped) ≈
            logpdf(branching(offspring, onset, gt), alone)
        @test (@inferred logpdf(b, grouped)) isa Float64
        # A tuple of laws is the same, with a type that is known.
        from_tuple = @inferred branching(
            Tuple(laws), pair(onset, slow), pair(gt, slow);
            groups = [1.0 0.0; 0.0 1.0], start = own
        )
        @test logpdf(from_tuple, grouped) == logpdf(b, grouped)
    end
end

@testitem "branching with groups: columns are the parents" setup = [
    Groups,
] begin
    # A case in group 1 infects 2 in group 2, and one in group 2 infects none.
    b = branching(Poisson, onset, gt; groups = [0.0 0.0; 2.0 0.0])
    turned = branching(Poisson, onset, gt; groups = [0.0 2.0; 0.0 0.0])
    tree = drawn(b, 3, 10)
    @test group_of(tree) == [1; fill(2, length(tree.individuals) - 1)]
    @test isfinite(logpdf(b, tree))
    @test logpdf(turned, tree) == -Inf
    # With every entry possible, each way round has its own score.
    lopsided = branching(Poisson, onset, gt; groups = [0.2 0.1; 1.2 0.6])
    other = branching(Poisson, onset, gt; groups = [0.2 1.2; 0.1 0.6])
    from_one = regroup(drawn(lopsided, 3, 3; from = 5), [1, 2, 2])
    @test logpdf(lopsided, from_one) > logpdf(other, from_one) + 1
end

@testitem "branching with groups: groups that never mix are separate" setup = [
    Groups,
] begin
    delays = [Gamma(2.0, 1.0), Gamma(3.0, 1.5)]
    b = branching(
        Poisson, delays, gt; groups = [1.2 0.0; 0.0 0.9],
        start = [0.3, 0.7], seeds = [0.0, 1.0]
    )
    single(R, course) = branching(Poisson(R), course, gt)
    alone = [single(1.2, delays[1]), single(0.9, delays[2])]
    trees = [drawn(alone[1], 3, 9), drawn(alone[2], 3, 9)]
    later(c) = merge(
        c, (
            id = c.id + n, parent = c.parent + n,
            birth_time = c.birth_time + 1.0,
        )
    )
    # Both in one record, the second a day later, each followed for 12 days.
    # The first is seen for another day, so its tree is drawn to day 13.
    first_tree = rand(
        Xoshiro(3), alone[1]; given = trees[1], max_time = 13.0
    )
    n = length(first_tree.individuals)
    individuals = [
        [merge(c, (group = 1,)) for c in first_tree.individuals];
        [merge(later(c), (group = 2,)) for c in trees[2].individuals]
    ]
    children = [
        collect(first_tree.children);
        [
            merge(c, (parent = c.parent + n, child = c.child + n))
                for c in trees[2].children
        ]
    ]
    both = (; individuals, children, obs_time = 13.0)
    expected = logpdf(alone[1], first_tree) + logpdf(alone[2], trees[2]) +
        log(0.3) + log(0.7)
    @test logpdf(b, both) ≈ expected
    unknown = regroup(both, fill(missing, length(individuals)))
    @test logpdf(b, unknown) >= logpdf(b, both)
    @test logpdf(b, regroup(both, [c.id == n ? 2 : 1 for c in individuals])) ==
        -Inf
end

@testitem "branching with groups: alike groups give the law without" setup = [
    Groups,
] begin
    # Every column adds up to 1.3 and no delay reads the group.
    b = branching(Poisson, onset, gt; groups = [0.9 0.2; 0.4 1.1])
    plain = branching(Poisson(1.3), onset, gt)
    tree = drawn(b, 5, 30)
    unknown = regroup(tree, fill(missing, length(tree.individuals)))
    @test logpdf(b, unknown) ≈ logpdf(plain, tree)
    @test (@inferred logpdf(b, tree)) isa Float64
    seen = truncated(b; upper = tree.obs_time)
    @test logpdf(seen, tree) == logpdf(b, tree)
    @test all(in(1:2), group_of(rand(Xoshiro(1), seen)))
end

@testitem "branching with groups: a forecast keeps the groups seen" setup = [
    Groups,
] begin
    tree = drawn(outbreak, 5, 20)
    more = rand(Xoshiro(1), outbreak; given = tree, max_time = 16.0)
    n = length(tree.individuals)
    @test length(more.individuals) > n
    @test group_of(more)[1:n] == group_of(tree)
    unknown = regroup(tree, fill(missing, n))
    @test_throws "a forecast needs the group" rand(
        outbreak; given = unknown, max_time = 16.0
    )
end

@testitem "branching with groups: what it does not take is an error" setup = [
    Groups,
] begin
    build(; kwargs...) = branching(Poisson, onset, gt; kwargs...)
    @test_throws "square matrix" build(groups = [1.0 0.2])
    @test_throws "square matrix" build(groups = [1.0 -0.2; 0.1 0.3])
    @test_throws "square matrix" build(groups = [1.0, 0.2])
    @test_throws "a group is a number from 1 to 2" build(groups = K, start = 3)
    @test_throws "add up to one" build(groups = K, start = [0.5, 0.2])
    @test_throws "of one shape" branching(
        Poisson, [Gamma(2.0, 1.0), LogNormal(1.0, 0.5)], gt; groups = K
    )
    @test_throws "2 groups and 3 laws in `child`" branching(
        Poisson, onset, fill(gt, 3); groups = K
    )
    @test_throws "2 groups and 1 laws in `offspring`" branching(
        [Poisson(1.0)], onset, gt; groups = K
    )
    unlike = "group 2 has on average 2.0 children by its law, and 1.5"
    @test_throws unlike branching(
        [Poisson(1.4), Poisson(2.0)], gt; groups = [1.0 1.0; 0.4 0.5]
    )
    @test_throws "needs a discrete distribution" branching(Poisson, gt)
    @test_throws "needs `groups`" branching(Poisson(1.0), gt; start = 1)
    @test_throws "covariate" branching(
        Poisson, varying(g -> Gamma(2.0, 1.0 + g); covariate = :group), gt;
        groups = K
    )
    tree = drawn(outbreak, 3, 5)
    n = length(tree.individuals)
    @test_throws "a group is a number from 1 to 2" logpdf(
        outbreak, regroup(tree, fill(3, n))
    )
    @test_throws "has no `group`" logpdf(
        outbreak, rand(Xoshiro(1), branching(Poisson(0.5), onset, gt))
    )
    after = varying(
        t -> Gamma(2.0, 1.0) + t; covariate = :parent_course,
        reference = Gamma(2.0, 1.0)
    )
    reads = branching(Poisson, onset, after; groups = K)
    open = merge(
        tree, (
            individuals = [
                merge(c, (course = missing,)) for c in tree.individuals
            ],
        )
    )
    @test_throws "does not average" logpdf(reads, open)
end

@testitem "branching with groups: the expected births are a renewal" setup = [
    Groups,
] begin
    using CensoredDistributions, ComposableRecurrences
    using LoweredDistributions: Expectation, lower
    b = branching(
        Poisson, [Gamma(2.0, 1.0), Gamma(2.0, 2.0)],
        [Gamma(2.0, 3.0), Gamma(2.0, 4.0)];
        groups = K, start = [0.7, 0.3], seeds = collect(0.05:0.1:0.95)
    )
    ops = lower(b, Expectation)
    n, draws = 12, 4000
    births = ops.birth(ones(2, n); history = zeros(2, 1), add = ops.seeds(n))
    onsets = ops.course(births)
    seen, ill = zeros(2, n), zeros(2, n)
    for s in 1:draws
        tree = rand(Xoshiro(s), b; max_time = float(n))
        for c in tree.individuals
            seen[c.group, floor(Int, c.birth_time) + 1] += 1 / draws
            c.course === missing && continue
            day = floor(Int, c.birth_time + c.course) + 1
            ill[c.group, day] += 1 / draws
        end
    end
    @test maximum(abs, cumsum(births; dims = 2) - cumsum(seen; dims = 2)) < 0.3
    @test maximum(abs, cumsum(onsets; dims = 2) - cumsum(ill; dims = 2)) < 0.3

    # Laws of two families have the means of their functions.
    fixed = branching(
        [Poisson(1.4), NegativeBinomial(0.5, 1 / 3)],
        [Gamma(2.0, 1.0), Gamma(2.0, 2.0)],
        [Gamma(2.0, 3.0), Gamma(2.0, 4.0)];
        groups = K, start = [0.7, 0.3], seeds = collect(0.05:0.1:0.95)
    )
    same = lower(fixed, Expectation)
    @test same.birth(ones(2, n); history = zeros(2, 1), add = same.seeds(n)) ≈
        births

    # With no difference between groups, the total is that of the law without.
    alike = branching(Poisson, onset, gt; groups = [0.9 0.2; 0.4 1.1])
    one = lower(branching(Poisson(1.3), onset, gt), Expectation)
    two = lower(alike, Expectation)
    total = one.birth(ones(n); history = [0.0], add = one.seeds(n))
    parts = two.birth(ones(2, n); history = zeros(2, 1), add = two.seeds(n))
    @test vec(sum(parts; dims = 1)) ≈ total
end

@testitem "branching with groups: a gradient where nobody infects" begin
    using ComposedDistributions, Distributions, ForwardDiff

    law(x) = branching(
        Poisson, Gamma(x[1], 1.5), Gamma(2.0, x[2]);
        groups = [x[3] 0.0; 0.8 0.0], start = [0.6, 0.4]
    )
    row(id, parent, birth_time, n_children, group) =
        (; id, parent, birth_time, n_children, course = 1.0, group)
    tree = (;
        individuals = [
            row(1, missing, 0.0, 1, 1), row(2, 1, 3.0, 0, 2),
        ],
        children = [(parent = 1, child = 2, outcome = :birth, time = 3.0)],
        obs_time = Inf,
    )
    score(x) = logpdf(law(x), tree)
    x, h = [2.0, 1.8, 1.2], 1.0e-6
    shifted(i, by) = [x[j] + by * (i == j) for j in 1:3]
    slopes = [(score(shifted(i, h)) - score(shifted(i, -h))) / 2h for i in 1:3]
    @test ForwardDiff.gradient(score, x) ≈ slopes rtol = 1.0e-6
end
