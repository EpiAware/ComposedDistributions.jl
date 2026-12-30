@testsnippet NamedGroups begin
    using ComposedDistributions, Distributions, Random

    ward, icu = Gamma(2.0, 3.0), Gamma(3.0, 2.0)
    given = (
        ward = (icu = 0.2, home = 0.7, died = 0.1),
        icu = (ward = 0.9, died = 0.1),
    )
    stays = branching(Bernoulli, (; ward, icu); groups = given, start = :ward)
    # The same law by number.
    order = [:ward, :icu, :home, :died]
    numbered = branching(
        Bernoulli, [ward, icu, ward, ward];
        groups = [0 0.9 0 0; 0.2 0 0 0; 0.7 0 0 0; 0.1 0.1 0 0], start = 1
    )
    number(group) = findfirst(==(group), order)
    by_number(tree) = merge(
        tree, (
            individuals = [
                merge(c, (group = number(c.group),)) for c in tree.individuals
            ],
        )
    )
end

@testitem "branching by name is the law of the matrix" setup = [
    NamedGroups,
] begin
    for seed in 1:50
        tree = rand(Xoshiro(seed), stays)
        same = rand(Xoshiro(seed), numbered)
        @test number.([c.group for c in tree.individuals]) ==
            [c.group for c in same.individuals]
        @test logpdf(stays, tree) == logpdf(numbered, by_number(tree))
        @test last(tree.individuals).group in (:home, :died)
    end
    @inferred branching(Bernoulli, (; ward, icu); groups = given, start = :ward)
end

@testitem "branching: chances that add up to one by rounding" setup = [
    NamedGroups,
] begin
    using ForwardDiff
    law(θ; icu_groups = given.icu, kw...) = branching(
        Bernoulli, (; ward, icu); start = :ward, groups = (
            ward = (icu = θ, home = 0.9 - θ, died = 0.1), icu = icu_groups,
        ), kw...
    )
    over = 0.399998
    @test over + (0.9 - over) + 0.1 > 1
    tree = rand(Xoshiro(1), law(over))
    @test logpdf(law(over), tree) ≈ logpdf(law(0.4), tree) atol = 1.0e-4
    @test all(θ -> isfinite(logpdf(law(θ), tree)), 0.399:1.0e-5:0.401)
    kids = [
        (tree.individuals[c.parent].group, c.group)
            for c in tree.individuals[2:end]
    ]
    n(group) = count(==((:ward, group)), kids)
    @test ForwardDiff.derivative(θ -> logpdf(law(θ), tree), over) ≈
        n(:icu) / over - n(:home) / (0.9 - over)
    # Up to 1e-8 over one is rounding, and more than that is refused.
    just_over(x) = law(0.4; icu_groups = (ward = 0.9 + x, died = 0.1))
    @test logpdf(just_over(1.0e-9), tree) ≈ logpdf(law(0.4), tree)
    @test_throws "add up to one or less" just_over(1.0e-7)
    @test_throws "add up to one or less" just_over(0.05)
    @test_throws "add up to one or less; got 1.2" law(
        0.4; icu_groups = (ward = 0.9, died = 0.3)
    )
end

@testitem "branching by name averages over a missing group" setup = [
    NamedGroups,
] begin
    tree = first(
        t for t in (rand(Xoshiro(s), stays) for s in 1:100)
            if length(t.individuals) == 4
    )
    with(group) = merge(
        tree, (
            individuals = [
                merge(c, (group = c.id == 3 ? group : c.group,))
                    for c in tree.individuals
            ],
        )
    )
    @test logpdf(stays, with(missing)) ≈
        log(sum(exp(logpdf(stays, with(g))) for g in order))
end

@testitem "branching by name: ancestors, sizes and a forecast" setup = [
    NamedGroups,
] begin
    mixing = (a = (a = 0.5, b = 0.2), b = (a = 0.5,))
    always_b = branching(
        Poisson, Exponential(1.0); groups = mixing, start = (; b = 1.0)
    )
    @test rand(Xoshiro(1), always_b).individuals[1].group == :b
    few = branching(
        Poisson, Exponential(1.0); groups = (a = (b = 5.0,), b = (a = 5.0,)),
        sizes = (a = 3, b = 4)
    )
    for seed in 1:20
        groups = [c.group for c in rand(Xoshiro(seed), few).individuals]
        @test count(==(:a), groups) <= 3 && count(==(:b), groups) <= 4
    end
    seen = rand(Xoshiro(3), stays; max_time = 6.0)
    later = rand(Xoshiro(4), stays; given = seen)
    @test [c.group for c in later.individuals][eachindex(seen.individuals)] ==
        [c.group for c in seen.individuals]
end

@testitem "branching by name: moves" begin
    using ComposedDistributions, Distributions, Random
    named = branching(
        Poisson, Gamma(4.0, 1.0), Gamma(2.0, 2.5);
        groups = (a = (a = 1.0, b = 0.3), b = (a = 0.3, b = 1.0)),
        moves = (a = (b = 0.1,), b = (a = 0.05,))
    )
    numbered = branching(
        Poisson, Gamma(4.0, 1.0), Gamma(2.0, 2.5);
        groups = [1.0 0.3; 0.3 1.0], moves = [-0.1 0.05; 0.1 -0.05]
    )
    tree = rand(Xoshiro(5), named; max_time = 20.0)
    same = rand(Xoshiro(5), numbered; max_time = 20.0)
    @test any(c -> !isempty(c.moves), tree.individuals)
    @test all(m -> m.group in (:a, :b), tree.individuals[1].moves)
    @test logpdf(named, tree) == logpdf(numbered, same)
end

@testitem "branching by name: errors name the groups" setup = [
    NamedGroups,
] begin
    one = Gamma(1.0, 1.0)
    @test_throws "has nothing for :icu" branching(
        Bernoulli, (; ward); groups = given
    )
    @test_throws "names :x" branching(
        Bernoulli, (; ward, icu, x = one); groups = given
    )
    @test_throws "names :x" branching(
        Bernoulli, one; groups = given, start = :x
    )
    @test_throws "`groups` needs names" branching(
        Bernoulli, (; ward, icu); groups = [1.0 0.0; 0.0 1.0]
    )
    @test_throws "gives the groups of the children" branching(
        Bernoulli, one; groups = (a = 0.5, b = 0.5)
    )
    @test_throws "names :c" branching(
        Poisson, one; groups = (a = (a = 0.5,), b = (a = 0.5,)),
        moves = (; a = (; c = 0.1))
    )
    @test_throws "has nothing for :b" branching(
        Poisson, one; groups = (a = (b = 2.0,), b = (a = 2.0,)),
        sizes = (; a = 3)
    )
    tree = rand(Xoshiro(3), stays)
    wrong = merge(
        tree, (
            individuals = [
                merge(c, (group = :garden,)) for c in tree.individuals
            ],
        )
    )
    @test_throws "one of :ward, :icu, :home, :died" logpdf(stays, wrong)
end
