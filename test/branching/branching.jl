@testsnippet BranchingTrees begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: open_individuals

    gt = Exponential(5.0)
    # Isolation of the parent blocks its children from then on.
    blocker = varying(
        Dirac; covariate = :parent_isolation, reference = Dirac(Inf)
    )
    contact = compete(:birth => gt, :isolate => blocker)
    case = sequential(
        :onset => LogNormal(1.5, 0.5), :isolation => Exponential(2.0)
    )
end

@testitem "branching: a hand-built tree of three individuals" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(3.0), case, contact)
    tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 3, open = false,
                course = (onset = 1.0, isolation = 2.0),
            ),
            (
                id = 2, parent = 1, generation = 1, birth_time = 2.0,
                n_children = 1, open = true,
                course = (onset = 1.5, isolation = missing),
            ),
            (
                id = 3, parent = 1, generation = 1, birth_time = 2.5,
                n_children = 0, open = false,
                course = (onset = missing, isolation = missing),
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
            (parent = 1, child = 3, outcome = :birth, time = 2.5),
            (parent = 1, child = missing, outcome = :isolate, time = 3.0),
            (
                parent = 2, child = missing, outcome = missing,
                time = missing,
            ),
        ],
        obs_time = 4.0,
    )
    onset = LogNormal(1.5, 0.5)
    iso = Exponential(2.0)
    # Case 1 isolates at 3.0, which blocks its third contact; case 2's
    # isolation is not seen by day 4, so it does not block its contact.
    expected = logpdf(onset, 1.0) + logpdf(iso, 2.0) +
        logpdf(Poisson(3.0), 3) +
        logpdf(gt, 2.0) + logpdf(gt, 2.5) + logccdf(gt, 3.0) +
        logpdf(onset, 1.5) + logccdf(iso, 0.5) +
        logpdf(Poisson(3.0), 1) + logccdf(gt, 2.0) +
        logccdf(onset, 1.5) + logpdf(Poisson(3.0), 0)
    @test logpdf(b, tree) ≈ expected
    @test open_individuals(tree) == [2]
    # The law's type, and so the type of a score built from a parameter, is
    # known when the law is built.
    @inferred branching(Poisson(3.0), case, contact)
    score(r, case, contact, tree) =
        logpdf(branching(Poisson(r), case, contact), tree)
    @test @inferred(score(3.0, case, contact, tree)) ≈ expected
end

@testitem "branching: a plain child and no course" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(0.8), gt)
    tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 1, open = false, course = nothing,
            ),
            (
                id = 2, parent = 1, generation = 1, birth_time = 3.0,
                n_children = 0, open = false, course = nothing,
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 3.0),
        ],
        obs_time = Inf,
    )
    @test logpdf(b, tree) ≈ logpdf(Poisson(0.8), 1) + logpdf(gt, 3.0) +
        logpdf(Poisson(0.8), 0)
end

@testitem "branching: draws stop at their sampling budget" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(3.0), case, contact)
    tree = rand(MersenneTwister(2), b; max_individuals = 30)
    @test length(tree.individuals) == 30
    @test tree.obs_time == last(tree.individuals).birth_time
    @test all(c -> c.birth_time <= tree.obs_time, tree.individuals)
    # Contacts not resolved by the cut are censored, and their infectors open.
    unresolved = [c for c in tree.children if c.time isa Missing]
    @test !isempty(unresolved)
    @test all(c -> c.parent in open_individuals(tree), unresolved)
    @test isfinite(logpdf(b, tree))

    gens = rand(MersenneTwister(4), b; max_generations = 2)
    last_gen = [c for c in gens.individuals if c.generation == 2]
    @test all(c -> c.n_children isa Missing && c.open, last_gen)
    @test maximum(c -> c.generation, gens.individuals) <= 2
    @test isfinite(logpdf(b, gens))
end

@testitem "branching: truncated to a horizon" setup = [BranchingTrees] begin
    b = branching(Poisson(1.5), case, contact)
    seen = truncated(b; on = :birth, upper = 10.0)
    tree = rand(MersenneTwister(3), seen)
    @test tree.obs_time == 10.0
    @test all(c -> c.birth_time <= 10.0, tree.individuals)
    @test logpdf(seen, tree) == logpdf(b, tree)
    @test_throws ArgumentError truncated(b; on = :onset, upper = 10.0)
    @test_throws ArgumentError logpdf(
        truncated(b; on = :birth, upper = 5.0), tree
    )
end

@testitem "branching: extinction share matches the offspring law" setup = [
    BranchingTrees,
] begin
    # Poisson(1.5) offspring with no blockers: the extinction probability q
    # solves q = exp(1.5 (q - 1)). An outbreak reaching 200 individuals is taken
    # as not going extinct.
    b = branching(Poisson(1.5), gt)
    q = foldl((x, _) -> exp(1.5 * (x - 1)), 1:200; init = 0.5)
    rng = MersenneTwister(5)
    n = 2000
    extinct = count(1:n) do _
        tree = rand(rng, b; max_individuals = 200)
        isempty(open_individuals(tree)) && length(tree.individuals) < 200
    end
    @test isapprox(extinct / n, q; atol = 0.03)
end

@testitem "branching: a forecast continues an observed tree" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(1.5), case, contact)
    seen = rand(MersenneTwister(6), b; max_time = 8.0)
    future = rand(MersenneTwister(7), b; given = seen, max_time = 20.0)
    @test future.obs_time == 20.0
    n = length(seen.individuals)
    @test length(future.individuals) >= n
    # The observed individuals keep their infection times, links and seen steps.
    for i in 1:n
        s, f = seen.individuals[i], future.individuals[i]
        @test isequal(
            (f.id, f.parent, f.birth_time),
            (s.id, s.parent, s.birth_time)
        )
        for k in keys(s.course)
            v = getproperty(s.course, k)
            v isa Missing || @test getproperty(f.course, k) == v
        end
    end
    # Contacts seen by day 8 are kept, and those unresolved then resolve
    # after it.
    for (s, f) in zip(seen.children, future.children)
        if s.time isa Missing
            f.time isa Missing ||
                @test seen.individuals[f.parent].birth_time + f.time > 8.0
        else
            @test (f.outcome, f.time) == (s.outcome, s.time)
        end
    end
    @test all(c -> c.birth_time > 8.0, future.individuals[(n + 1):end])
    @test isfinite(logpdf(b, future))
    @test_throws ArgumentError rand(b; given = seen, max_time = 5.0)

    # A case whose children were not observed has them drawn afresh.
    gens = rand(MersenneTwister(8), b; max_generations = 1)
    more = rand(MersenneTwister(9), b; given = gens, max_generations = 2)
    first_cases = more.individuals[1:length(gens.individuals)]
    @test all(c -> !(c.n_children isa Missing), first_cases)
end

@testitem "branching: a tree where only births are seen" setup = [
    BranchingTrees,
] begin
    # Two individuals seen to day 6; 1 gave birth to 2 on day 2. With Poisson
    # offspring the count term is `m log λ - λ p`, `p` the chance a contact
    # infects by day 6.
    b = branching(Poisson(1.2), gt)
    tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 1, open = true, course = nothing,
            ),
            (
                id = 2, parent = 1, generation = 1, birth_time = 2.0,
                n_children = 0, open = true, course = nothing,
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
        ],
        obs_time = 6.0, observed = :births,
    )
    expected = log(1.2) - 1.2 * cdf(gt, 6.0) + logpdf(gt, 2.0) -
        1.2 * cdf(gt, 4.0)
    @test logpdf(b, tree) ≈ expected

    # The same tree when a birth races a cause and takes whole days: `p` is
    # the chance of a birth on a day before the other cause, which was zero.
    count, wait = Poisson(3.0), Gamma(2.0, 1.5)
    on_days = branching(
        Poisson(1.2), compete(:birth => count, :clear => wait)
    )
    born_by(t) = sum(c -> pdf(count, c) * ccdf(wait, c), 0:floor(Int, t))
    @test logpdf(on_days, tree) ≈ log(1.2) - 1.2 * born_by(6.0) +
        log(pdf(count, 2) * ccdf(wait, 2.0)) - 1.2 * born_by(4.0)
    # With no end of follow-up the chance of a birth ever is that of the
    # race's shares, which a count has no density for: that is refused, and
    # must stay an error rather than become a number.
    @test_throws ArgumentError logpdf(on_days, merge(tree, (obs_time = Inf,)))

    # The general count term against closed forms: the Poisson one above and
    # the negative binomial `m`-th factorial moment generating function.
    w = ComposedDistributions._thinned_count_logweight
    general(d, m, p) = invoke(w, Tuple{Any, Int, Any}, d, m, p)
    @test general(Poisson(2.0), 3, 0.4) ≈ w(Poisson(2.0), 3, 0.4)
    r, q, m, p = 0.7, 0.3, 2, 0.6
    nb = log(prod(r + k for k in 0:(m - 1))) + m * log(1 - q) + r * log(q) -
        (r + m) * log(1 - (1 - q) * (1 - p))
    @test general(NegativeBinomial(r, q), m, p) ≈ nb

    # A blocker thins the infections through the contact's `:birth` sub-law.
    blocked = branching(Poisson(3.0), case, contact)
    seen = rand(
        MersenneTwister(10), blocked; max_time = 12.0, observed = :births
    )
    @test seen.observed === :births
    @test all(c -> c.outcome === :birth, seen.children)
    @test isfinite(logpdf(blocked, seen))
    @test_throws ArgumentError rand(blocked; given = seen, max_time = 20.0)
    @test_throws ArgumentError rand(blocked; observed = :cases)
end

@testitem "branching: ancestors arriving by a seeds law" setup = [
    BranchingTrees,
] begin
    # Two ancestors arrive at days 1 and 3.5 from exponential gaps, and
    # none more by day 6; neither has children.
    gap = Exponential(2.0)
    b = branching(Poisson(0.5), gt; seeds = gap)
    tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 1.0,
                n_children = 0, open = false, course = nothing,
            ),
            (
                id = 2, parent = missing, generation = 0, birth_time = 3.5,
                n_children = 0, open = false, course = nothing,
            ),
        ],
        children = NamedTuple[],
        obs_time = 6.0,
    )
    expected = logpdf(gap, 1.0) + logpdf(gap, 2.5) + logccdf(gap, 2.5) +
        2 * logpdf(Poisson(0.5), 0)
    @test logpdf(b, tree) ≈ expected

    # Without onward spread the arrivals by day 20 are Poisson with mean 10.
    quiet = branching(Poisson(0.0), gt; seeds = gap)
    rng = MersenneTwister(11)
    counts = [
        length(rand(rng, quiet; max_time = 20.0).individuals) for _ in 1:2000
    ]
    @test isapprox(sum(counts) / 2000, 10.0; atol = 0.3)

    # A gap law with a `time` covariate is resolved at the previous arrival.
    rising = branching(
        Poisson(0.0), gt; seeds = varying(t -> Exponential(1 / (1 + t / 5)))
    )
    rose = rand(MersenneTwister(12), rising; max_time = 10.0)
    @test length(rose.individuals) >= 1

    # Arrivals do not stop on their own, so a draw needs a budget.
    @test_throws ArgumentError rand(b)

    # A forecast continues the arrivals after the observed obs_time.
    seen = rand(MersenneTwister(13), quiet; max_time = 10.0)
    later = rand(MersenneTwister(14), quiet; given = seen, max_time = 30.0)
    @test length(later.individuals) >= length(seen.individuals)
    @test all(
        c -> c.birth_time > 10.0,
        later.individuals[(length(seen.individuals) + 1):end]
    )

    # Fixed ancestor times, and the default single ancestor at 0.
    fixed = branching(Poisson(0.0), gt; seeds = [5.0, 0.0])
    @test [c.birth_time for c in rand(fixed; max_time = 3.0).individuals] ==
        [0.0]
    @test [c.birth_time for c in rand(fixed).individuals] == [0.0, 5.0]
    lone = rand(branching(Poisson(0.0), gt))
    @test [c.birth_time for c in lone.individuals] ==
        [0.0]
    @test_throws ArgumentError branching(Poisson(0.5), gt; seeds = Float64[])
    @test_throws ArgumentError branching(Poisson(0.5), gt; seeds = :daily)
end

@testitem "branching: every drawn tree can be scored" setup = [
    BranchingTrees,
] begin
    # Times are sums, so the last infection can round to just past `obs_time`.
    b = branching(Poisson(1.5), case, contact)
    budgets = (
        (max_individuals = 30,), (max_time = 15.0,), (max_generations = 3,),
        (max_individuals = 30, observed = :births),
        (max_generations = 3, observed = :births),
    )
    for seed in 1:200, budget in budgets
        tree = rand(MersenneTwister(seed), b; max_individuals = 200, budget...)
        @test isfinite(logpdf(b, tree))
    end
    # A contact that may never happen is one that had not by `obs_time`.
    chance = branching(
        Poisson(2.0), resolve(
            :birth => gt, :none => no_event(); share = (; birth = 0.4)
        )
    )
    for seed in 1:20
        tree = rand(MersenneTwister(seed), chance; max_time = 10.0)
        @test isfinite(logpdf(chance, tree))
    end
end

@testitem "branching: children not followed" setup = [
    BranchingTrees,
] begin
    # Two generations, the second not followed: with no course, only the first
    # case says anything about the number of children.
    b(m) = branching(Poisson(m), gt)
    for observed in (:children, :births), seed in 1:20
        tree = rand(
            MersenneTwister(seed), b(1.5); max_generations = 1, observed
        )
        n = first(tree.individuals).n_children
        @test logpdf(b(3.0), tree) - logpdf(b(1.5), tree) ≈
            logpdf(Poisson(3.0), n) - logpdf(Poisson(1.5), n)
    end
end

@testitem "branching: the order and ids of the rows do not matter" setup = [
    BranchingTrees,
] begin
    # A child's course depends on when its parent had symptoms.
    after_infector = varying(
        t -> Exponential(1 + min(t, 50.0) / 5); covariate = :parent_onset,
        reference = Exponential(1.0)
    )
    b = branching(Poisson(2.0), sequential(:onset => after_infector), gt)
    tree = rand(MersenneTwister(4), b; max_time = 9.0)
    @test length(tree.individuals) >= 5
    score = logpdf(b, tree)
    reversed = merge(tree, (individuals = reverse(tree.individuals),))
    @test logpdf(b, reversed) ≈ score
    @test logpdf(b, merge(tree, (children = reverse(tree.children),))) ≈ score
    name(id) = id === missing ? missing : "case $id"
    renamed = merge(
        tree, (
            individuals = [
                merge(c, (id = name(c.id), parent = name(c.parent)))
                    for c in tree.individuals
            ],
            children = [
                merge(
                    c, (
                        parent = name(c.parent),
                        child = name(c.child),
                    )
                ) for c in tree.children
            ],
        )
    )
    @test logpdf(b, renamed) ≈ score
    @test_throws "numbered 1, 2" rand(b; given = renamed, max_time = 12.0)
end

@testitem "branching: the count of births" setup = [BranchingTrees] begin
    # `log Σ_n P(n) n! / (n - m)! (1 - p)^(n - m)`, summed in big floats.
    count_weight = ComposedDistributions._thinned_count_logweight
    law = NegativeBinomial(0.5, 0.5 / 3.5)
    function direct(m, p)
        r, s = big(0.5), big(0.5 / 3.5)
        total, prob = big(0.0), s^r
        for n in 0:4000
            falling = prod(big(n - k) for k in 0:(m - 1); init = big(1.0))
            total += prob * falling * (1 - big(p))^max(n - m, 0)
            prob *= (r + n) / (n + 1) * (1 - s)
        end
        return Float64(log(total))
    end
    for (m, p) in ((0, 0.3), (3, 0.4), (20, 0.1), (60, 0.1))
        @test count_weight(law, m, p) ≈ direct(m, p)
        @test invoke(count_weight, Tuple{Any, Int, Any}, law, m, p) ≈
            direct(m, p)
    end
    # Followed for ever: every contact has infected someone.
    done(m) = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 1, open = false, course = nothing,
            ),
            (
                id = 2, parent = 1, generation = 1, birth_time = 2.0,
                n_children = 0, open = false, course = nothing,
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
        ],
        obs_time = Inf, observed = :births,
    )
    for offspring in (Poisson(0.8), law, Binomial(4, 0.2))
        @test logpdf(branching(offspring, gt), done(1)) ≈
            logpdf(offspring, 1) + logpdf(offspring, 0) + logpdf(gt, 2.0)
    end
end

@testitem "branching: a tree that contradicts itself is an error" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(1.0), gt)
    row(id, parent, time, n) = (;
        id, parent, generation = 0, birth_time = time, n_children = n,
        open = false, course = nothing,
    )
    link = (parent = 1, child = 2, outcome = :birth, time = 2.0)
    first_case, second = row(1, missing, 0.0, 1), row(2, 1, 2.0, 0)
    tree(individuals, children) = (; individuals, children, obs_time = 10.0)
    @test isfinite(logpdf(b, tree([first_case, second], [link])))
    wrong = (
        "its child row says" => tree([first_case, row(2, 1, 9.0, 0)], [link]),
        "child rows" => tree([row(1, missing, 0.0, 3)], [link][1:0]),
        "child rows" => tree([row(1, missing, 0.0, missing), second], [link]),
        "has outcome" => tree(
            [first_case, second], [merge(link, (outcome = :birthh,))]
        ),
        "after obs_time" => tree(
            [row(1, missing, 0.0, 1)],
            [merge(link, (child = missing, time = 12.0))]
        ),
        "not among the individuals" => tree([first_case], [link]),
        "two individuals have the id" => tree([first_case, first_case], [link]),
        "ancestors" => tree(
            [first_case, second, row(3, missing, 1.0, 0)], [link]
        ),
    )
    for (message, bad) in wrong
        @test_throws message logpdf(b, bad)
    end
    seeded = branching(Poisson(1.0), gt; seeds = [0.0, 1.0])
    @test_throws "`seeds`" logpdf(seeded, tree([first_case, second], [link]))
end

@testitem "branching: a course that is, or ends in, a race or a split" begin
    using ComposedDistributions, Distributions, Random

    onset, die, recover = LogNormal(1.5, 0.5), Gamma(3.0, 3.0), Gamma(3.0, 2.0)
    race = compete(:death => die, :recover => recover)
    split = resolve(
        :death => die, :recover => recover; share = (death = 0.2, recover = 0.8)
    )
    rare = resolve(:death => die, :never => no_event(); share = (; death = 0.2))
    courses = (
        race, split, sequential(:onset => onset, :out => race),
        sequential(:onset => onset, :out => split),
        sequential(:onset => onset, :out => rare),
        parallel(:onset => onset, :out => race),
    )
    for course in courses
        b = branching(Poisson(1.5), course, Exponential(5.0))
        for seed in 1:20
            tree = rand(
                Xoshiro(seed), b; max_time = 10.0, max_individuals = 100
            )
            @test isfinite(logpdf(b, tree))
            later = rand(
                Xoshiro(seed), b; given = tree, max_time = 15.0,
                max_individuals = 200
            )
            @test isfinite(logpdf(b, later))
            # A forecast keeps what was seen.
            n = length(tree.individuals)
            @test all(1:n) do i
                before = tree.individuals[i].course
                after = later.individuals[i].course
                kept(x, y) = x isa NamedTuple ? all(map(kept, x, y)) :
                    x === missing || x === y
                kept(before, after)
            end
        end
    end

    # One case still ill at day 6: its outcome by a much later day, given that.
    b = branching(Dirac(0), sequential(:onset => onset, :out => race), race)
    case = (
        id = 1, parent = missing, generation = 0, birth_time = 0.0,
        n_children = 0, open = false,
        course = (onset = 2.0, out = (death = missing, recover = missing)),
    )
    ill = (individuals = [case], children = NamedTuple[], obs_time = 6.0)
    @test logpdf(b, ill) ≈ logpdf(onset, 2.0) + logccdf(race, 4.0)
    rng = Xoshiro(1)
    drawn = [
        only(rand(rng, b; given = ill, max_time = 1.0e6).individuals).course.out
            for _ in 1:4000
    ]
    @test all(out -> coalesce(out.death, out.recover) > 4.0, drawn)
    dies = sum(range(4.0005, 60.0; step = 0.001)) do t
        0.001 * pdf(die, t) * ccdf(recover, t)
    end / ccdf(race, 4.0)
    @test count(out -> out.death !== missing, drawn) / 4000 ≈ dies atol = 0.03
end

@testitem "branching: drawn trees against each term by hand" begin
    using ComposedDistributions, Distributions, Random

    offspring = NegativeBinomial(1.5, 0.5)
    gap, other = LogNormal(1.6, 0.5), Exponential(6.0)
    short = truncated(Gamma(3.0, 1.0); lower = 1.0, upper = 8.0)
    onset, rest = LogNormal(1.0, 0.5), Exponential(2.0)
    seen(x) = x !== missing
    at_risk(d, h) = h < minimum(d) ? 0.0 : logccdf(d, h)

    # A course is a chain, a race, a split, or an onset set by the parent's.
    chain = sequential(:onset => onset, :isolation => rest)
    function by_chain(course, h, parent, shift)
        seen(course.onset) || return logccdf(onset, h)
        term = logpdf(onset, course.onset)
        seen(course.isolation) || return term + logccdf(rest, h - course.onset)
        return term + logpdf(rest, course.isolation)
    end
    race = compete(:death => gap, :recovery => other)
    function by_race(course, h, parent, shift)
        seen(course.death) &&
            return logpdf(gap, course.death) + logccdf(other, course.death)
        seen(course.recovery) && return logpdf(other, course.recovery) +
            logccdf(gap, course.recovery)
        return logccdf(gap, h) + logccdf(other, h)
    end
    split = resolve(
        :death => gap, :recovery => other; share = (death = 0.3, recovery = 0.7)
    )
    function by_split(course, h, parent, shift)
        seen(course.death) && return log(0.3) + logpdf(gap, course.death)
        seen(course.recovery) &&
            return log(0.7) + logpdf(other, course.recovery)
        return log(0.3 * ccdf(gap, h) + 0.7 * ccdf(other, h))
    end
    later(t) = Exponential(isfinite(t) ? 1.0 + abs(t) / 5 : 3.0)
    linked = sequential(
        :onset => varying(
            later; covariate = :parent_onset, reference = later(Inf)
        ), :isolation => rest
    )
    function by_linked(course, h, parent, shift)
        from = parent === nothing || !seen(parent.onset) ? Inf :
            parent.onset - shift
        seen(course.onset) || return logccdf(later(from), h)
        term = logpdf(later(from), course.onset)
        seen(course.isolation) || return term + logccdf(rest, h - course.onset)
        return term + logpdf(rest, course.isolation)
    end

    # A contact is blocked when its parent isolates, is a split, or can only
    # infect within a window.
    blocked = compete(
        :birth => gap, :isolate => varying(
            Dirac; covariate = :parent_isolation,
            reference = Dirac(Inf)
        )
    )
    function by_blocked(c, h)
        seen(c.outcome) || return logccdf(gap, h)
        return c.outcome === :birth ? logpdf(gap, c.time) :
            logccdf(gap, c.time)
    end
    parted = resolve(
        :birth => gap, :escape => other; share = (birth = 0.6, escape = 0.4)
    )
    function by_parted(c, h)
        seen(c.outcome) || return log(0.6 * ccdf(gap, h) + 0.4 * ccdf(other, h))
        return c.outcome === :birth ? log(0.6) + logpdf(gap, c.time) :
            log(0.4) + logpdf(other, c.time)
    end
    by_short(c, h) = seen(c.time) ? logpdf(short, c.time) : at_risk(short, h)

    function by_hand(tree, by_course, by_contact)
        total = 0.0
        for c in tree.individuals
            h = tree.obs_time - c.birth_time
            parent = c.parent === missing ? nothing : tree.individuals[c.parent]
            total += parent === nothing ?
                by_course(c.course, h, nothing, 0.0) : by_course(
                    c.course, h, parent.course,
                    c.birth_time - parent.birth_time
                )
            seen(c.n_children) && (total += logpdf(offspring, c.n_children))
        end
        for c in tree.children
            h = tree.obs_time - tree.individuals[c.parent].birth_time
            total += by_contact(c, h)
        end
        return total
    end

    # A linked onset reads its parent's onset. Where that was not seen, the
    # parent's score is averaged over when it comes, with its children's
    # courses at each time: here a sum on a fine grid past the follow-up.
    function by_hand_averaged(tree, by_contact)
        cases = tree.individuals
        parent_of(c) = c.parent === missing ? nothing : cases[c.parent]
        kids(k) = [c for c in cases if c.parent === k.id]
        open = [k for k in cases if !seen(k.course.onset) && !isempty(kids(k))]
        open_ids = Set(k.id for k in open)
        any(k -> k.parent in open_ids, open) && return nothing
        folded = Set(c.id for k in open for c in kids(k))
        total = 0.0
        for c in cases
            seen(c.n_children) && (total += logpdf(offspring, c.n_children))
            (c.id in open_ids || c.id in folded) && continue
            h = tree.obs_time - c.birth_time
            p = parent_of(c)
            total += p === nothing ? by_linked(c.course, h, nothing, 0.0) :
                by_linked(c.course, h, p.course, c.birth_time - p.birth_time)
        end
        for c in tree.children
            h = tree.obs_time - cases[c.parent].birth_time
            total += by_contact(c, h)
        end
        for k in open
            h = tree.obs_time - k.birth_time
            p = parent_of(k)
            from = p === nothing ? Inf : p.course.onset -
                (k.birth_time - p.birth_time)
            law = later(from)
            function reads(o)
                return exp(
                    sum(kids(k)) do i
                        by_linked(
                            i.course, tree.obs_time - i.birth_time,
                            (onset = o,), i.birth_time - k.birth_time
                        )
                    end
                )
            end
            width = 1.0e-3
            ts = (h + width / 2):width:quantile(law, 1 - 1.0e-12)
            total += log(width * sum(t -> pdf(law, t) * reads(t), ts))
        end
        return total
    end
    nested(tree) = any(tree.individuals) do k
        k.parent === missing && return false
        p = tree.individuals[k.parent]
        !seen(k.course.onset) && !seen(p.course.onset) &&
            any(c -> c.parent === k.id, tree.individuals)
    end
    reads_unseen(tree) = any(tree.individuals) do c
        c.parent !== missing && !seen(tree.individuals[c.parent].course.onset)
    end

    laws = (
        (chain, by_chain, blocked, by_blocked),
        (linked, by_linked, blocked, by_blocked),
        (race, by_race, parted, by_parted),
        (split, by_split, short, by_short),
        (linked, by_linked, parted, by_parted),
    )
    stops = ((max_time = 9.0,), (max_individuals = 30,), (max_generations = 2,))
    for (case, by_course, contact, by_contact) in laws, seed in 1:25,
            stop in stops

        law = branching(offspring, case, contact)
        tree = rand(Xoshiro(seed), law; max_individuals = 60, stop...)
        if case === linked && reads_unseen(tree)
            if nested(tree)
                @test_throws "does not average over both" logpdf(law, tree)
            else
                hand = by_hand_averaged(tree, by_contact)
                @test logpdf(law, tree) ≈ hand rtol = 1.0e-6
            end
            continue
        end
        @test logpdf(law, tree) ≈ by_hand(tree, by_course, by_contact)
        rows = shuffle(Xoshiro(seed), tree.individuals)
        shuffled = merge(tree, (individuals = rows,))
        @test logpdf(law, shuffled) ≈ logpdf(law, tree)
    end
end

@testitem "branching: trees read once with group_records" setup = [
    BranchingTrees,
] begin
    using ComposedDistributions: group_records
    b = branching(NegativeBinomial(2.0, 0.5), case, contact)
    for observed in (:children, :births)
        trees = [
            rand(MersenneTwister(s), b; max_individuals = 25, observed)
                for s in 1:40
        ]
        groups = group_records(b, trees)
        @test length(groups.groups) == 1
        @test logpdf(b, groups) ≈ sum(t -> logpdf(b, t), trees)
        # The law's parameters may change; the trees are read once.
        other = branching(NegativeBinomial(3.0, 0.4), case, contact)
        @test logpdf(other, groups) ≈ sum(t -> logpdf(other, t), trees)
    end
    # Trees traced by hand, of different types, are kept in groups by type.
    hand = (
        individuals = [
            (;
                id = :a, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 1, open = false,
                course = (onset = 2.0, isolation = 1.0),
            ),
            (;
                id = :b, parent = :a, generation = 1, birth_time = 2.5,
                n_children = 0, open = false,
                course = (onset = 1.0, isolation = missing),
            ),
        ],
        children = [(parent = :a, child = :b, outcome = :birth, time = 2.5)],
        obs_time = 5.0,
    )
    trees = [hand, rand(MersenneTwister(1), b; max_individuals = 10)]
    groups = group_records(b, trees)
    @test length(groups.groups) == 2
    @test logpdf(b, groups) ≈ sum(t -> logpdf(b, t), trees)
end

@testitem "branching: a course record read once keeps its checks" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(1.0), case, contact)
    tree(course) = (
        individuals = [
            (;
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 0, open = false, course,
            ),
        ],
        children = ComposedDistributions._ChildRow[],
        obs_time = 5.0,
    )
    O = Union{Missing, Float64}
    course(onset, isolation) =
        NamedTuple{(:onset, :isolation), Tuple{O, O}}((onset, isolation))
    @test isfinite(logpdf(b, tree(course(1.0, missing))))
    @test_throws "seen in order" logpdf(b, tree(course(missing, 1.0)))
    @test_throws "after its follow-up" logpdf(b, tree(course(3.0, 4.0)))
    @test_throws "step time NaN" logpdf(b, tree(course(NaN, 1.0)))
end

@testitem "branching: drawn trees of one law have one type" setup = [
    BranchingTrees,
] begin
    b = branching(Poisson(0.8), case, contact)
    for observed in (:children, :births)
        trees = [
            rand(MersenneTwister(s), b; max_individuals = 20, observed)
                for s in 1:60
        ]
        # Some trees are one case alone, and some have more.
        @test any(t -> length(t.individuals) == 1, trees)
        @test any(t -> length(t.individuals) > 3, trees)
        @test isconcretetype(eltype(trees))
    end
    plain = branching(Poisson(0.8), Exponential(5.0))
    trees = [rand(MersenneTwister(s), plain; max_time = 10.0) for s in 1:60]
    @test isconcretetype(eltype(trees))
end

@testitem "branching reads only its parent's events" begin
    using ComposedDistributions, Distributions

    G = Gamma(2.0, 1.0)
    reads(name) = varying(
        Dirac; covariate = name, reference = Dirac(Inf)
    )
    child(name) = compete(:birth => G, :blocked => reads(name))
    course = sequential(
        :onset => G, :end => resolve(
            :death => G, :recovery => G; share = (; death = 0.2)
        )
    )
    # A course's events, by the kind of course.
    for (law, name) in (
            course => :parent_end, parallel(:a => G, :b => course) => :parent_a,
            parallel(:a => G, :b => course) => :parent_b_onset,
            compete(:x => G, :y => G) => :parent_y, G => :parent_course,
            reads(:parent_course) => :parent_course,
        )
        @test branching(Poisson(2.0), law, child(name)) isa Branching
    end
    # A misspelt event, a calendar time, and an event with no course.
    @test_throws r":parent_onst.*:parent_onset, :parent_end" branching(
        Poisson(2.0), course, child(:parent_onst)
    )
    @test_throws "cannot read the covariate :time" branching(
        Poisson(2.0), varying(t -> Exponential(1 + t))
    )
    @test_throws "there is no course" branching(
        Poisson(2.0), child(:parent_onset)
    )

    # A tree of individuals is not a step.
    @test_throws "distribution-like leaf" sequential(
        :a_b => G, :b_c => branching(Poisson(2.0), G)
    )
end

@testitem "branching: a drawn tree's rows read and convert as a vector" setup = [
    BranchingTrees,
] begin
    using DataFrames, Tables
    b = branching(Poisson(1.5), case, contact)
    draws = (rand(MersenneTwister(s), b; max_individuals = 8) for s in 1:50)
    tree = first(t for t in draws if length(t.individuals) > 2)
    rows = tree.individuals
    plain = collect(rows)
    @test plain isa Vector
    @test isequal(rows, plain)
    @test sprint(show, MIME("text/plain"), rows) ==
        sprint(show, MIME("text/plain"), plain)
    @test sprint(show, rows) == sprint(show, plain)
    @test_throws "`collect` them first" rows[1] = rows[1]
    @test_throws "`collect` them first" push!(rows, rows[1])
    # Through a data frame and back, the tree scores the same.
    frame = DataFrame(rows)
    @test nrow(frame) == length(rows)
    back = (;
        tree..., individuals = Tables.rowtable(frame),
        children = Tables.rowtable(DataFrame(tree.children)),
    )
    @test logpdf(b, back) ≈ logpdf(b, tree)
end

@testitem "a parent's event is timed from its birth in any course" begin
    using ComposedDistributions, Distributions, Random

    C = ComposedDistributions
    D = Dirac
    race = compete(:x => D(2.0), :y => D(9.0))
    chain = sequential(:c => D(1.0), :r => race, :d => D(4.0))
    fork = parallel(:c => D(1.0), :r => race, :d => D(4.0))
    # Each course with the time since birth of every event, added up by hand.
    cases = (
        parallel(:a => D(3.0), :b => chain) =>
            (a = 3.0, b_c = 1.0, b_r = 3.0, b_d = 7.0),
        sequential(:a => D(3.0), :b => fork, :e => D(0.5)) =>
            (a = 3.0, b_c = 4.0, b_r = 5.0, b_d = 7.0, e = 3.5),
        sequential(:a => D(3.0), :b => chain, :e => D(0.5)) =>
            (a = 3.0, b_c = 4.0, b_r = 6.0, b_d = 10.0, e = 10.5),
        parallel(:a => race, :b => parallel(:c => D(1.0), :d => chain)) =>
            (a = 2.0, b_c = 1.0, b_d_c = 1.0, b_d_r = 3.0, b_d_d = 7.0),
        sequential(:a => race, :b => sequential(:c => fork, :d => D(1.0))) =>
            (a = 2.0, b_c_c = 3.0, b_c_r = 4.0, b_c_d = 6.0, b_d = 3.0),
    )
    for (law, times) in cases, name in keys(times)
        # A child born exactly at the event is born at the event's time.
        child = varying(
            D; covariate = Symbol(:parent_, name), reference = D(Inf)
        )
        b = branching(D(1), law, child)
        tree = rand(Xoshiro(1), b; max_generations = 1, max_time = 50.0)
        @test tree.children[1].time == times[name]
        # Follow-up hides what comes after it, branch by branch.
        early = rand(Xoshiro(1), b; max_generations = 1, max_time = 3.2)
        seen = map(!=(Inf), C._course_times(law, early.individuals[1].course))
        @test seen == map(<=(3.2), times)
        # A forecast draws the rest from there.
        full = rand(
            Xoshiro(2), b; given = early, max_generations = 1, max_time = 50.0
        )
        @test C._course_times(law, full.individuals[1].course) == times
    end
end

@testitem "a parent's event not seen is averaged over" begin
    using ComposedDistributions, Distributions

    G = LogNormal(1.6, 0.5)
    INC = LogNormal(1.5, 0.5)
    # One case born at 0 and its one child, born at 2, seen to day 3.
    tree(course, child_course = course) = (;
        individuals = [
            (
                id = 1, parent = missing, birth_time = 0.0, course,
                n_children = 1,
            ),
            (
                id = 2, parent = 1, birth_time = 2.0,
                course = child_course, n_children = missing,
            ),
        ],
        children = [(parent = 1, child = 2, outcome = :birth, time = 2.0)],
        obs_time = 3.0,
    )
    cut(name) = varying(Dirac; covariate = name, reference = Dirac(Inf))
    # An average by hand: a sum on a fine grid past `h`, with the chance of
    # never at `f(Inf)`.
    function by_grid(f, law, h; never = 0.0, width = 2.0e-4)
        top = quantile(law, 1 - 1.0e-12)
        ts = (h + width / 2):width:top
        return never * f(Inf) + width * sum(t -> pdf(law, t) * f(t), ts)
    end

    # Infection timed from the infector's onset, which can come first. With
    # the onset not seen it is averaged over when it comes: -4.56977 by hand.
    from_onset = varying(
        o -> isinf(o) ? Dirac(Inf) :
            truncated(Gamma(4.0, 1.0) + (o - 3.0); lower = 0.0);
        covariate = :parent_course, reference = Dirac(Inf)
    )
    b = branching(Poisson(1.0), INC, from_onset)
    @test logpdf(b, tree(missing)) ≈ -4.569773903987274 rtol = 1.0e-9
    grouped = ComposedDistributions.group_records(b, [tree(missing)])
    @test logpdf(b, grouped) ≈ logpdf(b, tree(missing))
    @test isfinite(logpdf(b, tree(2.5, missing)))

    # An infection within an hour of 1.5 days after the onset, less 3, puts the
    # onset close to day 3.5, whose density is then a factor of the score.
    function close_births(s)
        late = Gamma((1.5 / s)^2, s^2 / 1.5)
        child = varying(
            o -> isinf(o) ? Dirac(Inf) :
                truncated(late + (o - 3.0); lower = 0.0);
            covariate = :parent_course, reference = Dirac(Inf)
        )
        return logpdf(branching(Poisson(1.0), INC, child), tree(missing))
    end
    onset_factor = logpdf(Poisson(1.0), 1) + logpdf(INC, 3.5) +
        logccdf(INC, 1.0)
    for s in (0.03, 0.01, 0.001)
        @test close_births(s) ≈ onset_factor atol = 2.0e-4 + s^2
    end

    # Infections whose density is infinite at their start, 3 days before the
    # onset, against a substitution that takes the infinity out.
    for (shape, score) in (
            0.05 => -2.8540367468532133, 0.1 => -2.8492064257293896,
            0.5 => -2.865904013156357,
        )
        child = varying(
            o -> isinf(o) ? Dirac(Inf) :
                truncated(Gamma(shape, 1.5) + (o - 3.0); lower = 0.0);
            covariate = :parent_course, reference = Dirac(Inf)
        )
        b = branching(Poisson(1.0), INC, child)
        @test logpdf(b, tree(missing)) ≈ score atol = 1.0e-5
    end

    # An onset that 30% never have, who infect half as many: -3.91809.
    onset = sequential(:onset => ComposedDistributions._OutcomeLaw(INC, 0.7))
    half = varying(
        o -> ComposedDistributions._OutcomeLaw(G, isinf(o) ? 0.5 : 1.0);
        covariate = :parent_onset, reference = G
    )
    b = branching(Poisson(1.0), onset, half)
    @test logpdf(b, tree((onset = missing,))) ≈ -3.918094701829163 rtol =
        1.0e-8

    # A cut-off needs no average, and one written as a function gets the same
    # number from the average.
    stopped = branching(
        Poisson(1.0), INC, compete(:birth => G, :stop => cut(:parent_course))
    )
    never = branching(
        Poisson(1.0), INC, compete(:birth => G, :stop => Dirac(Inf))
    )
    @test logpdf(stopped, tree(missing)) ≈ logpdf(never, tree(missing))
    as_function = varying(
        t -> Dirac(t); covariate = :parent_course, reference = Dirac(Inf)
    )
    b = branching(
        Poisson(1.0), INC, compete(:birth => G, :stop => as_function)
    )
    @test logpdf(b, tree(missing)) ≈ logpdf(never, tree(missing)) rtol =
        1.0e-8

    # A chain: the step that ends in the event read is averaged over, after
    # the steps seen before it.
    chain = sequential(:onset => Exponential(2.0), :iso => Exponential(1.0))
    shorter(t) = isinf(t) ? G : truncated(G; upper = t + 1.0)
    reads(name) = varying(shorter; covariate = name, reference = G)
    b = branching(Poisson(1.0), chain, reads(:parent_iso))
    seen_onset = tree(
        (onset = 1.0, iso = missing), (onset = missing, iso = missing)
    )
    rest = logpdf(Poisson(1.0), 1) + logpdf(Exponential(2.0), 1.0) +
        logccdf(Exponential(2.0), 1.0)
    born(s) = pdf(shorter(1.0 + s), 2.0)
    @test logpdf(b, seen_onset) ≈
        rest + log(by_grid(born, Exponential(1.0), 2.0)) rtol = 1.0e-6
    # The onset when it is the event read and not seen.
    b = branching(Poisson(1.0), chain, reads(:parent_onset))
    both = (onset = missing, iso = missing)
    rest = logpdf(Poisson(1.0), 1) + logccdf(Exponential(2.0), 1.0)
    hand = by_grid(o -> pdf(shorter(o), 2.0), Exponential(2.0), 3.0)
    @test logpdf(b, tree(both)) ≈ rest + log(hand) rtol = 1.0e-6
    # An event after a step not seen is not averaged over yet.
    b = branching(Poisson(1.0), chain, reads(:parent_iso))
    @test_throws "earlier steps were all seen" logpdf(b, tree(both))
    # Nor are two events of one course.
    two = varying(
        t -> shorter(t); covariate = :parent_iso, reference = G
    )
    b = branching(
        Poisson(1.0), chain,
        compete(:birth => reads(:parent_onset), :stop => two)
    )
    @test_throws "averages over one" logpdf(b, tree(both))
    # Nor a race course.
    race = compete(:recover => Exponential(2.0), :isolate => Exponential(3.0))
    b = branching(Poisson(1.0), race, reads(:parent_isolate))
    open = (origin = 0.0, recover = missing, isolate = missing)
    @test_throws "single delay or a chain" logpdf(b, tree(open))
    @test isfinite(
        logpdf(b, tree((origin = 0.0, recover = 1.0, isolate = missing)))
    )

    # A child's course that reads its parent's course.
    later(t) = isinf(t) ? INC : truncated(INC; upper = t + 5.0)
    reads_course = varying(later; covariate = :parent_course, reference = INC)
    b = branching(Poisson(1.0), reads_course, G)
    rest = logpdf(Poisson(1.0), 1) + logpdf(G, 2.0)
    own(o) = ccdf(later(o - 2.0), 1.0)
    @test logpdf(b, tree(missing)) ≈ rest + log(by_grid(own, INC, 3.0)) rtol =
        1.0e-6
    @test isfinite(logpdf(b, tree(2.5, missing)))
end
