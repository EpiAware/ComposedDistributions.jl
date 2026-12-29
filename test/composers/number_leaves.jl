@testitem "a plain number is a fixed leaf" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: event, fill_events, splice, update

    g = Gamma(2.0, 1.0)
    # Each builds the same tree from a number as from the `Dirac` at it.
    builders = (
        x -> compose((level = x, delay = g)),
        x -> compose((chain = [x, g], nested = (inner = x,))),
        x -> compose([x g; g x]),
        x -> compose((name = [:a, :b], dist = Any[x, g])),
        x -> sequential(x, g), x -> sequential(:a => g, :b => x),
        x -> parallel((a = x, b = g)),
        x -> choose(:a => x, :b => g),
        x -> choose(:a => (x, c -> c.age > 1), :b => g),
        x -> compete(:a => x, :b => g), x -> compete((a = g, b = x)),
        x -> resolve(:a => (x, 0.3), :b => g),
        x -> resolve(:a => (g, 0.3), :b => (x, 0.7)),
        x -> resolve(:a => x, :b => g; branch_probs = Dirichlet([1.0, 2.0])),
        x -> resolve(:a => (x, t -> 0.3), :b => g),
        x -> shared(:tag, x), x -> from_event(:onset, x),
        x -> splice(compose((a = g, b = g)), :a; after = :c => x),
        x -> update(compose((a = g, b = g)), :b => x),
        x -> branching(Poisson(1.0), x, x),
        x -> uncertain(x; value = Normal(1.0, 0.5)),
        x -> instantiate(varying(t -> x); time = 2.0),
    )
    # The predicate and the probability are functions, equal only to themselves.
    same(a, b) = a == b || repr(a) == repr(b)
    for build in builders, x in (1.5, 2, 1.5f0)
        @test same(build(x), build(Dirac(x)))
        @test typeof(build(x)) == typeof(build(Dirac(x))) ||
            build in builders[[9, 15]]
    end
    skeleton = @events begin
        onset → (death | discharge)
    end
    fills = (onset = 2.0, death = (3, 0.2), discharge = g)
    @test fill_events(skeleton; fills...) == sequential(
        :onset => Dirac(2.0),
        :death_or_discharge => resolve(
            :death => (Dirac(3), 0.2), :discharge => g
        )
    )

    tree = compose((level = 1.5, delay = g))
    @test event(tree, :level).value === 1.5
    @test compose(composed_to_table(tree)) == tree
    @test (@inferred compose((level = 1.5, delay = g))) == tree
end

@testitem "a number that could mean something else is an error" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: update

    g = Gamma(2.0, 1.0)
    @test_throws "could be a fixed time or a probability" resolve(
        :a => (g, 0.3), :b => 0.7
    )
    @test_throws "could be a fixed time or a probability" resolve(
        :a => 0.3, :b => 0.7
    )
    @test_throws "every outcome of `compete` is a number" compete(
        :a => 0.3, :b => 0.7
    )
    @test_throws "every outcome of `compete` is a number" compete(
        (a = 0.3, b = 0.7)
    )
    @test_throws "look like data" compose((x = [1.0, 2.0], y = [3.0, 4.0]))
    @test_throws "look like data" compose([1.0 2.0; 3.0 4.0])
    # It is not the number of a leaf's parameter either.
    tree = compose((level = 1.5, delay = g))
    @test_throws "parameters of a leaf by name" update(tree, (level = 2.0,))
    @test update(
        tree, (level = (value = 2.0,), delay = (alpha = 2.0, theta = 1.0))
    ) == compose((level = 2.0, delay = g))
    for x in (NaN, Inf, -Inf, missing, true)
        @test_throws "has to be finite; got $x" sequential(g, x)
        @test_throws "has to be finite; got $x" compose((a = x, b = g))
    end
    @test_throws "has to be finite" uncertain(NaN; value = Normal())
end

@testitem "a leaf read by a name that is written out has a known type" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: event

    tree(x) = compose(
        (
            level = x, gap = Gamma(2.0, x),
            path = (stay = LogNormal(1.0, x), end_of = x),
        )
    )
    level(x) = event(tree(x), :level).value
    one_step(x) = event(tree(x), :gap)
    dotted(x) = event(tree(x), Symbol("path.stay"))
    by_steps(x) = event(tree(x), :path, :stay)
    outcome(x) = event(compete(:stop => x, :go => Gamma(2.0, x)), :go)
    @test (@inferred level(1.5)) === 1.5
    @test (@inferred one_step(1.5)) === Gamma(2.0, 1.5)
    @test dotted(1.5) === LogNormal(1.0, 1.5)
    @test (@inferred by_steps(1.5)) === LogNormal(1.0, 1.5)
    @test (@inferred outcome(1.5)) === Gamma(2.0, 1.5)
end

@testitem "uncertain takes a prior and nothing else" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: pool, uncertain_specs, update

    g = Gamma(2.0, 1.0)
    struct Formula
        terms::Vector{Symbol}
    end
    # A leaf that is not a `Distribution`, but scores a number as one does.
    struct OwnPrior end
    Distributions.logpdf(::OwnPrior, x::Real) = -abs2(x)

    for prior in (
            Normal(), truncated(Normal(); lower = 0), Poisson(2.0), no_prior(),
            pool(:group, Normal()), uncertain(Normal(); mu = Normal()),
            MixtureModel([Normal(), Normal(2.0, 1.0)]), OwnPrior(),
        )
        @test uncertain_specs(uncertain(g; alpha = prior)).alpha === prior
    end
    for other in (
            Formula([:age]), MvNormal([1.0 0.0; 0.0 1.0]), sequential(g, g),
            Dirichlet([1.0, 1.0]), Normal, x -> x, "Normal", missing, Ref(1.0),
        )
        got = "a $(typeof(other))"
        @test_throws got uncertain(g; alpha = other)
        @test_throws got update(
            compose((a = g, b = g)), (a = (alpha = other, theta = Normal()),)
        )
    end
end
