# A draw of a tree whose parameters have priors draws the parameters first, by
# name, and then the events from them.

@testsnippet PriorDraws begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: pool
    using Statistics: cor, cov, mean, std, var

    many = 40_000
    # A delay whose mean is not known, but for how much it varies.
    delay(prior) = uncertain(Normal(0.0, 0.5); mu = prior)
end

@testitem "prior draws: one delay in two places has one mean" setup = [
    PriorDraws,
] begin
    tied = shared(:m, delay(Normal(20.0, 2.0)))
    trees = (
        compose((a = tied, b = tied)),
        sequential(:a => tied, :b => tied),
        compose((a = tied, path = sequential(:b => tied))),
    )
    for tree in trees
        x = rand(Xoshiro(1), tree, many)
        a, b = values(x)
        # The mean they share varies by 2, and each time by 0.5 around it.
        @test std(a) ≈ sqrt(2.0^2 + 0.5^2) rtol = 0.03
        @test std(b) ≈ sqrt(2.0^2 + 0.5^2) rtol = 0.03
        @test cov(a, b) ≈ 2.0^2 rtol = 0.05
        @test std(a .- b) ≈ sqrt(2) * 0.5 rtol = 0.03
    end
    # A tie inside an outcome, a sum and the node by itself.
    split = resolve(:x => tied, :y => tied; share = (; x = 0.4))
    tree = compose((a = tied, out = split))
    x = rand(Xoshiro(1), tree, many)
    out = [coalesce(o.x, o.y) for o in x.out]
    @test std(x.a .- out) ≈ sqrt(2) * 0.5 rtol = 0.03
    summed = ComposedDistributions.convolved(tied, tied)
    x = rand(Xoshiro(1), compose((a = tied, b = summed)), many)
    @test std(2 .* x.a .- x.b) ≈ sqrt(6) * 0.5 rtol = 0.03

    # Two delays that are only alike have a mean each.
    apart = compose(
        (a = delay(Normal(20.0, 2.0)), b = delay(Normal(20.0, 2.0)))
    )
    x = rand(Xoshiro(1), apart, many)
    @test abs(cor(x.a, x.b)) < 0.03
end

@testitem "prior draws: members of a pool share its population" setup = [
    PriorDraws,
] begin
    population = uncertain(Normal(0.0, 1.0); mu = Normal(20.0, 2.0))
    member() = delay(pool(:g, population))
    x = rand(Xoshiro(1), compose((a = member(), b = member())), many)
    # The population's mean varies by 2, each member's by 1 around it, and each
    # time by 0.5 around that.
    @test std(x.a) ≈ sqrt(2.0^2 + 1.0^2 + 0.5^2) rtol = 0.03
    @test cov(x.a, x.b) ≈ 2.0^2 rtol = 0.05
    @test std(x.a .- x.b) ≈ sqrt(2 * (1.0^2 + 0.5^2)) rtol = 0.03
end

@testitem "prior draws: one set of numbers for a branching tree" setup = [
    PriorDraws,
] begin
    exact(prior) = uncertain(Normal(0.0, 1.0e-9); mu = prior)
    alike(xs) = maximum(xs) - minimum(xs) < 1.0e-6
    wide = Uniform(1.0, 100.0)
    times(t) = [c.course for c in t.individuals]
    seen(b, s; kwargs...) = rand(Xoshiro(s), b; kwargs...)

    course = branching(Dirac(2), exact(wide), Exponential(5.0))
    trees = [seen(course, s; max_generations = 2) for s in 1:5]
    @test all(t -> length(t.individuals) == 7 && alike(times(t)), trees)
    @test !alike([first(times(t)) for t in trees])

    child = branching(Dirac(3), exact(wide))
    @test alike([c.time for c in seen(child, 1; max_generations = 2).children])
    seeds = branching(Dirac(0), Exponential(1.0); seeds = exact(wide))
    born = [c.birth_time for c in seen(seeds, 1; max_time = 900.0).individuals]
    @test length(born) > 5 && alike(diff(born))
    # The number of children, and the share of them that are born.
    offspring = branching(
        uncertain(Poisson(1.0); lambda = Uniform(1.0, 200.0)), Exponential(1.0)
    )
    means = map(1:300) do s
        t = seen(offspring, s; max_generations = 2, max_individuals = 10^5)
        n = [c.n_children for c in t.individuals if !ismissing(c.n_children)]
        return length(n) > 20 ? var(n) / mean(n) : 1.0
    end
    @test mean(means) ≈ 1 atol = 0.1
    share = resolve(
        :birth => Exponential(1.0), :no => no_event();
        share = (; birth = Beta(1, 1))
    )
    lasts = branching(Dirac(400), share)
    born = [
        count(
            c -> c.outcome === :birth,
            seen(lasts, s; max_generations = 1).children
        ) for s in 1:300
    ]
    # Uniform over 0 to 400, and not close to 200 as with a share for each.
    @test std(born) ≈ 400 / sqrt(12) rtol = 0.1

    # A stay whose length is not known, with births at a rate that is.
    person = sequential(
        :infectious => Dirac(1.0), :recovered => exact(Uniform(1.0, 9.0))
    )
    lasting = branching(
        uncertain(Poisson(1.0); lambda = Uniform(200.0, 201.0)), person,
        during(:infectious)
    )
    t = seen(lasting, 1; max_generations = 1)
    stay = first(t.individuals).course.recovered
    @test maximum(c.time for c in t.children) - 1 ≈ stay rtol = 0.05
    @test length(t.children) ≈ 200 rtol = 0.25
    @test_throws "unresolved uncertain leaf" logpdf(lasting, t)

    # A tie across the course and the child.
    tied = shared(:m, exact(wide))
    both = branching(Dirac(2), tied, tied)
    t = seen(both, 1; max_generations = 1)
    @test alike([times(t); [c.time for c in t.children]])
end

@testitem "prior draws: groups of a branching tree" setup = [PriorDraws] begin
    exact(prior) = uncertain(Normal(0.0, 1.0e-9); mu = prior)
    wide = Uniform(1.0, 100.0)
    function by_group(course; kwargs...)
        b = branching(
            Poisson, course, Exponential(1.0); groups = [6.0 5.0; 5.0 6.0],
            kwargs...
        )
        t = rand(Xoshiro(2), b; max_generations = 1)
        times(g) = [c.course for c in t.individuals if c.group == g]
        return times(1), times(2)
    end
    still(x) = maximum(x) - minimum(x) < 1.0e-6
    # One law given once is one for every group, also with moves.
    for kwargs in ((;), (; moves = [-0.1 0.1; 0.1 -0.1]))
        a, b = by_group(exact(wide); kwargs...)
        @test still([a; b])
    end
    # A vector is one for each, even when they are written alike.
    a, b = by_group([exact(wide), exact(wide)])
    @test still(a) && still(b) && !still([a; b])
end

@testitem "prior draws: what cannot be drawn" setup = [PriorDraws] begin
    open = uncertain(Gamma(2.0, 1.0); alpha = no_prior())
    for d in (
            compose((a = open, b = Gamma(1.0))),
            resolve(:a => open, :b => open; share = (; a = 0.5)),
            branching(Dirac(2), open),
        )
        @test_throws "no prior chosen yet" rand(d)
    end
    share = ComposedDistributions.update(
        resolve(:a => Gamma(1.0), :b => Gamma(1.0); share = (; a = 0.5)),
        (; share = no_prior())
    )
    @test_throws "share is marked no_prior()" rand(share)
end

@testitem "a split with a prior for its shares shows it" begin
    using ComposedDistributions, Distributions
    text(d) = sprint(show, MIME("text/plain"), d)
    two = resolve(
        :death => Gamma(1.0), :home => Gamma(2.0);
        share = (; death = Beta(3, 7))
    )
    @test occursin("p ~ Beta(3.0, 7.0)", text(two))
    @test occursin("death (p)", text(two))
    @test occursin("home (1 - p)", text(two))
    @test !occursin("0.3", text(two))
    @test sprint(show, two) == "Resolve(death | home; p ~ Beta(3.0, 7.0))"
    three = resolve(
        :a => Gamma(1.0), :b => Gamma(1.0), :c => Gamma(1.0);
        share = Dirichlet([2, 6, 2])
    )
    @test occursin("p ~ Dirichlet([2", text(three))
    @test occursin("b (p[2])", text(three))
    free = ComposedDistributions.update(
        resolve(:a => Gamma(1.0), :b => Gamma(1.0); share = (; a = 0.5)),
        (; share = no_prior())
    )
    @test occursin("p ~ no_prior()", text(free))
    fixed = resolve(:a => Gamma(1.0), :b => Gamma(1.0); share = (; a = 0.25))
    @test occursin("a (p = 0.25)", text(fixed))
end

@testitem "draw_priors: one set of parameters for many people" setup = [
    PriorDraws,
] begin
    using ComposedDistributions: draw_priors
    tied = shared(:m, delay(Normal(20.0, 2.0)))
    tree = compose((a = tied, b = tied))
    study = draw_priors(Xoshiro(1), tree)
    @test !has_uncertain(study)
    x = rand(Xoshiro(2), study, many)
    @test std(x.a) ≈ 0.5 rtol = 0.02
    @test mean(x.a) ≈ mean(x.b) atol = 0.02
    # The studies differ as the prior says, with the draw that `rand` makes.
    unknown = delay(Normal(20.0, 2.0))
    centres = [mean(draw_priors(Xoshiro(i), unknown)) for i in 1:4000]
    @test mean(centres) ≈ 20 atol = 0.15
    @test std(centres) ≈ 2 rtol = 0.05
    @test rand(Xoshiro(3), tree) ==
        (rng = Xoshiro(3); rand(rng, draw_priors(rng, tree)))
    # Nothing to draw, and what cannot be.
    known = sequential(:a => Gamma(2.0, 1.0))
    @test draw_priors(known) === known
    chances = resolve(
        :x => Gamma(), :y => Gamma(); share = (; x = Beta(3, 7))
    )
    @test draw_priors(chances).branch_prob_prior === nothing
    @test_throws "no prior chosen yet" draw_priors(
        uncertain(Gamma(2.0, 1.0); alpha = no_prior())
    )
    # An outbreak law, for several outbreaks with the same parameters.
    law = branching(Poisson(1.5), delay(Normal(20.0, 2.0)), Exponential(2.0))
    fixed = draw_priors(Xoshiro(1), law)
    courses = map(1:20) do i
        tree = rand(Xoshiro(i), fixed; max_individuals = 20)
        return [c.course for c in tree.individuals if c.course !== missing]
    end
    @test std(reduce(vcat, courses)) < 1
end
