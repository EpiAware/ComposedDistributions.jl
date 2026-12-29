# Children born at a constant rate while their parent is in one step of its
# course.

@testsnippet DuringTrees begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: group_records

    person = sequential(
        :infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6)
    )
    stay = 4.8
    outbreak = branching(Poisson(2.0), person, during(:infectious))
    # The same law from potential children spread over `long` days, which has to
    # be longer than any stay, each blocked when its parent's stay ends.
    long = 80.0
    stops(name) = varying(Dirac; covariate = name, reference = Dirac(Inf))
    spread = compete(
        :birth => varying(
            t -> Uniform(t, t + long); covariate = :parent_infectious,
            reference = Uniform(0, long)
        ), :blocked => stops(:parent_recovered)
    )
    longer = branching(Poisson(2.0 * long / stay), person, spread)
    draws(b, seeds; kwargs...) = [rand(Xoshiro(s), b; kwargs...) for s in seeds]
end

@testitem "during: the score of a tree by hand" setup = [DuringTrees] begin
    # One person, infectious from day 2 to day 7, with births on days 3 and 6,
    # both still waiting to be infectious on day 9.
    row(id, parent, born, n, course) = (;
        id, parent, generation = id == 1 ? 0 : 1, birth_time = born,
        n_children = n, open = false, course,
    )
    waiting = (infectious = missing, recovered = missing)
    tree(first, obs_time) = (
        individuals = [
            row(1, missing, 0.0, 2, first), row(2, 1, 3.0, 0, waiting),
            row(3, 1, 6.0, 0, waiting),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 3.0),
            (parent = 1, child = 3, outcome = :birth, time = 6.0),
        ],
        obs_time, observed = :births,
    )
    a, r = person.components
    rate = 2.0 / stay
    births = 2 * log(rate) - rate * 5.0
    seen = tree((infectious = 2.0, recovered = 5.0), 9.0)
    @test logpdf(outbreak, seen) ≈
        births + logpdf(a, 2.0) + logpdf(r, 5.0) + logccdf(a, 6.0) +
        logccdf(a, 3.0)
    # Still infectious at the end of follow-up, which needs no average.
    going = tree((infectious = 2.0, recovered = missing), 7.0)
    @test logpdf(outbreak, going) ≈
        births + logpdf(a, 2.0) + logccdf(r, 5.0) + logccdf(a, 4.0) +
        logccdf(a, 1.0)
    # Nobody is born before the stay starts or after it ends.
    for course in (
            (infectious = 4.0, recovered = 5.0),
            (infectious = 2.0, recovered = 1.5),
            (infectious = missing, recovered = missing),
        )
        @test logpdf(outbreak, tree(course, 9.5)) == -Inf
    end
    # With no end of follow-up the stay has to have ended.
    @test_throws "no `obs_time`" logpdf(
        outbreak, tree((infectious = 2.0, recovered = missing), Inf)
    )
end

@testitem "during: the longer form with a long enough stay" setup = [
    DuringTrees,
] begin
    trees = [
        rand(Xoshiro(s), outbreak; max_time = 2.0 + 18 * (s % 10) / 10)
            for s in 1:200
    ]
    @test all(t -> t.observed === :births, trees)
    @test sum(t -> length(t.individuals), trees) > 700
    # Some stays are not over, or have not begun.
    course(t) = [c.course for c in t.individuals]
    @test any(c -> c.recovered === missing, course(last(trees)))
    @test all(
        t -> isapprox(logpdf(outbreak, t), logpdf(longer, t); rtol = 1.0e-7),
        trees
    )
    groups = group_records(outbreak, trees)
    @test logpdf(outbreak, groups) ≈ sum(t -> logpdf(outbreak, t), trees)

    # Draws of the two laws alike.
    size(t) = length(t.individuals)
    mine = size.(draws(outbreak, 1:3000; max_time = 10.0))
    theirs = size.(draws(longer, 1:3000; max_time = 10.0, observed = :births))
    @test mean(mine) ≈ mean(theirs) rtol = 0.08
    @test mean(==(1), mine) ≈ mean(==(1), theirs) atol = 0.04
end

@testitem "during: children per day of the stay" setup = [DuringTrees] begin
    first_of(t) = first(t.individuals)
    trees = draws(outbreak, 1:20_000; max_generations = 1)
    days = [first_of(t).course.recovered for t in trees]
    counts = [first_of(t).n_children for t in trees]
    @test mean(counts) ≈ 2.0 rtol = 0.03
    @test sum(counts) / sum(days) ≈ 2.0 / stay rtol = 0.03
    long_stay = days .> 6
    @test sum(counts[long_stay]) / sum(days[long_stay]) ≈ 2.0 / stay rtol = 0.05
    # Births are spread evenly over the stay.
    places = [
        (c.time - first_of(t).course.infectious) / first_of(t).course.recovered
            for t in trees for c in t.children
    ]
    @test all(x -> 0 <= x <= 1, places)
    for q in (0.1, 0.5, 0.9)
        @test mean(<(q), places) ≈ q atol = 0.01
    end
end

@testitem "during: which steps the stay is" setup = [DuringTrees] begin
    mean_stay(course, child) =
        branching(Poisson(2.0), course, child).child.mean_stay
    # From birth, by that name or by the one that the first step gives it.
    @test mean_stay(sequential(:recovered => Gamma(3.0)), during(:birth)) == 3
    path = sequential(
        :onset_admit => Gamma(3.0), :admit_ward => Gamma(2.0),
        :ward_out => Gamma(4.0)
    )
    @test mean_stay(path, during(:onset)) == 3
    @test mean_stay(path, during(:birth)) == 3
    @test mean_stay(path, during(:admit)) == 2
    @test mean_stay(path, during(:onset; until = :ward)) == 5
    @test mean_stay(path, during(:admit; until = :out)) == 6
    @test sprint(show, during(:admit; until = :out)) ==
        "during(:admit; until = :out)"

    # A stay over two steps, one of them not seen to end.
    steps = sequential(
        :admit => Gamma(3.0), :ward => Gamma(2.0), :out => Gamma(4.0)
    )
    b = branching(Poisson(2.0), steps, during(:birth; until = :ward))
    same = branching(
        Poisson(2.0 * long / 5), steps,
        compete(:birth => Uniform(0, long), :blocked => stops(:parent_ward))
    )
    for t in draws(b, 1:60; max_time = 9.0)
        @test logpdf(b, t) ≈ logpdf(same, t)
    end

    # Branches from one event need to say which one ends the stay.
    both = parallel(:onset_report => Gamma(1.0), :onset_out => Gamma(4.0))
    @test_throws "more than one step starts at :onset" mean_stay(
        both, during(:onset)
    )
    @test mean_stay(both, during(:onset; until = :out)) == 4
    beside = branching(Poisson(1.5), both, during(:onset; until = :out))
    @test all(
        t -> isfinite(logpdf(beside, t)), draws(beside, 1:20; max_time = 8.0)
    )
end

@testitem "during: a race out of the step" setup = [DuringTrees] begin
    race = compete(:hospital => Gamma(2.0, 3.0), :recovered => Gamma(3.0, 2.0))
    course = sequential(:infectious => Gamma(2.0, 1.5), :out => race)
    b = branching(Poisson(2.0), course, during(:infectious))
    @test b.child.mean_stay ≈ mean(race)
    @test branching(
        Poisson(2.0), course, during(:infectious; until = :out)
    ).child.mean_stay ≈ mean(race)
    same = branching(
        Poisson(2.0 * long / mean(race)), course,
        compete(
            :birth => varying(
                t -> Uniform(t, t + long); covariate = :parent_infectious,
                reference = Uniform(0, long)
            ), :blocked => stops(:parent_out)
        )
    )
    trees = draws(b, 1:60; max_time = 10.0)
    @test any(t -> length(t.individuals) > 5, trees)
    for t in trees
        @test logpdf(b, t) ≈ logpdf(same, t) rtol = 1.0e-7
    end
    @test_throws ":recovered is one outcome of a step" branching(
        Poisson(2.0), course, during(:infectious; until = :recovered)
    )
end

@testitem "during: with groups and sizes" setup = [DuringTrees] begin
    slower = sequential(:recovered => Gamma(3.0, 2.0))
    quicker = sequential(:recovered => Gamma(2.0, 1.0))
    contacts = [1.0 0.3; 0.4 0.7]
    spread_out = compete(
        :birth => Uniform(0, long), :blocked => stops(:parent_recovered)
    )
    for sizes in (nothing, [6, 9])
        b = branching(
            Poisson, [slower, quicker], during(:birth); groups = contacts,
            sizes
        )
        # The stay is 6 days on average in one group and 2 in the other.
        same = branching(
            Poisson, [slower, quicker], spread_out;
            groups = contacts .* [long / 6 long / 2], sizes
        )
        trees = draws(b, 1:80; max_time = 9.0)
        @test any(t -> length(t.individuals) > 4, trees)
        for t in trees
            @test logpdf(b, t) ≈ logpdf(same, t)
        end
        @test logpdf(b, group_records(b, trees)) ≈
            sum(t -> logpdf(b, t), trees)
    end
    # Each group can have its own step.
    b = branching(
        Poisson, [person, person],
        [during(:infectious), during(:infectious)]; groups = contacts
    )
    tree = first(
        t for t in draws(b, 1:50; max_time = 9.0) if length(t.individuals) > 4
    )
    hidden = merge(
        tree, (
            individuals = [
                merge(c, (group = missing,)) for c in tree.individuals
            ],
        )
    )
    @test logpdf(b, tree) < logpdf(b, hidden) < 0
end

@testitem "during: a child's course that reads its parent's" setup = [
    DuringTrees,
] begin
    # A child is infectious sooner when its parent was late to be.
    course = sequential(
        :infectious => varying(
            t -> Gamma(2.0, 1.0 + clamp(t, 0.0, 5.0) / 5);
            covariate = :parent_infectious, reference = Gamma(2.0, 1.0)
        ), :recovered => Gamma(3.0, 1.6)
    )
    b = branching(Poisson(2.0), course, during(:infectious))
    same = branching(Poisson(2.0 * long / stay), course, spread)
    trees = draws(b, 1:40; max_time = 8.0)
    # The longer form takes one average at a time, so only finished trees.
    done = filter(trees) do t
        return all(c -> c.course.infectious !== missing, t.individuals)
    end
    @test length(done) > 3
    for t in done
        @test logpdf(b, t) ≈ logpdf(same, t) rtol = 1.0e-7
    end
    @test all(t -> isfinite(logpdf(b, t)), trees)
    # Reading an event after the stay takes an average over when it comes.
    later = sequential(
        :infectious => varying(
            t -> Gamma(2.0, 1.0 + clamp(t, 0.0, 9.0) / 9);
            covariate = :parent_recovered, reference = Gamma(2.0, 1.0)
        ), :recovered => Gamma(3.0, 1.6)
    )
    b = branching(Poisson(2.0), later, during(:infectious))
    trees = draws(b, 1:20; max_time = 6.0, max_generations = 1)
    @test all(t -> isfinite(logpdf(b, t)), trees)
end

@testitem "during: what it does not take" setup = [DuringTrees] begin
    step = during(:infectious)
    law(course, child = step) = branching(Poisson(2.0), course, child)
    @test_throws "`Poisson` offspring law" branching(
        NegativeBinomial(2, 0.5), person, step
    )
    @test_throws "no course" branching(Poisson(2.0), step)
    @test_throws "got Gamma" law(Gamma(1.0))
    @test_throws ":x is not one event" law(person, during(:x))
    @test_throws "in order are :birth, :infectious" law(person, during(:origin))
    @test_throws "no step follows :recovered" law(person, during(:recovered))
    @test_throws "does not come after" law(
        person, during(:recovered; until = :infectious)
    )
    @test_throws ":x is not one event or step" law(
        person, during(:infectious; until = :x)
    )
    maybe = resolve(
        :recovered => Gamma(1.0), :never => no_event();
        share = (; recovered = 0.5)
    )
    @test_throws "may never end" law(
        sequential(:infectious => Gamma(1.0), :out => maybe)
    )
    varies = sequential(
        :infectious => Gamma(1.0), :recovered => varying(
            t -> Gamma(1.0, 1 + t); covariate = :parent_infectious,
            reference = Gamma(1.0)
        )
    )
    @test_throws "depends on parent_infectious" law(varies)

    @test_throws "births alone" rand(outbreak; observed = :children)
    tree = rand(Xoshiro(1), outbreak; max_time = 5.0)
    @test_throws "births alone" rand(outbreak; given = tree)
    @test_throws "births alone" logpdf(
        outbreak, merge(tree, (observed = :children,))
    )
    moves = [-0.1 0.1; 0.1 -0.1]
    @test_throws "`during` child" branching(
        Poisson, person, step; groups = [1.0 0.0; 0.0 1.0], moves
    )
end

@testitem "during: no expected-value lowering" setup = [DuringTrees] begin
    using LoweredDistributions: lower, Expectation
    using ComposableRecurrences
    @test_throws "no expected-value lowering" lower(outbreak, Expectation)
end

@testitem "during: a stay with no average length" setup = [DuringTrees] begin
    endless = sequential(:infectious => Gamma(1.0), :recovered => Pareto(0.8))
    @test_throws "positive and finite" branching(
        Poisson(2.0), endless, during(:infectious)
    )
end
