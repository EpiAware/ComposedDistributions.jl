# Node-level uncertainty tests: a `Resolve`'s shares made
# uncertain with a simplex-valued (`Dirichlet`) prior, flattened through the
# stick-breaking codec, and the deliberate absence of a node-level free
# parameter on `Compete` / `Choose`.

@testitem "share: update attaches a Dirichlet spec" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    @test !has_uncertain(r)

    ur = update(r, (share = Dirichlet([1.0, 1.0]),))
    @test has_uncertain(ur)
    # The current probabilities stay as the point; the delays are untouched.
    @test ur.share == r.share
    @test event(ur, :death) == Gamma(1.5, 1.0)
    @test event(ur, :disch) == Gamma(2.0, 1.5)

    # A Dirichlet whose length does not match the outcome count is rejected.
    @test_throws "must have one weight per outcome" update(
        r, (share = Dirichlet([1.0, 1.0, 1.0]),)
    )

    # Attaching also works on a named node inside a tree.
    tree = compose((resolution = r, tail = LogNormal(0.5, 0.4)))
    utree = update(
        tree, (resolution = (share = Dirichlet([1.0, 1.0]),),)
    )
    @test has_uncertain(utree)
    @test has_uncertain(event(utree, :resolution))
    @test !has_uncertain(event(utree, :tail))
end

@testitem "share: a prior given to resolve" begin
    using ComposedDistributions: event, update
    using Distributions
    using Random: Xoshiro

    death, disch, stay = Gamma(1.5, 1.0), Gamma(2.0, 1.5), Gamma(1.0, 1.0)
    fixed = resolve(:death => death, :disch => disch; share = (; death = 0.3))
    build(d) = resolve(
        :death => d, :disch => Gamma(); share = (; death = Beta(3, 7))
    )
    node = @inferred build(death)
    @test node.share == (0.3, 0.7)

    # One prior, written as a `Beta`, as a `Dirichlet`, or attached later.
    node = resolve(
        :death => death, :disch => disch; share = (; death = Beta(3, 7))
    )
    prior = Dirichlet([3.0, 7.0])
    @test node.share_prior == prior
    whole = resolve(:death => death, :disch => disch; share = prior)
    attached = update(fixed, (share = prior,))
    for other in (whole, attached)
        @test other.share_prior == prior
        @test collect(other.share) ≈ collect(node.share)
    end
    @test has_uncertain(node)

    named = resolve(
        (death = death, disch = disch, stay = stay);
        share = Dirichlet([1.0, 2.0, 1.0])
    )
    @test named.share == (0.25, 0.5, 0.25)

    @test_throws "a `Beta` for one of two outcomes" resolve(
        :death => death, :disch => disch; share = (; death = Uniform())
    )
    @test_throws "a `Beta` for one of two outcomes" resolve(
        :death => death, :disch => disch, :stay => stay;
        share = (; death = Beta(1, 1))
    )
    @test_throws "no shares to start from" resolve(
        :death => death, :disch => disch; share = no_prior()
    )
    # No array is held, so a model need not copy the tree.
    @test isbits(node)
    @test isbits(attached)
    held = node.share_prior
    @test mean(held) == mean(prior)
    @test logpdf(held, [0.2, 0.8]) == logpdf(prior, [0.2, 0.8])
    @test rand(Xoshiro(1), held) == rand(Xoshiro(1), prior)
    @test_throws "must have one weight per outcome" resolve(
        :death => death, :disch => disch; share = Dirichlet(ones(3))
    )
end

@testitem "share: parameter walk emits stick rows with Beta priors" begin
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    # probs = (0.2, 0.3, 0.5); K = 3 => two stick coordinates.
    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5),
        :recover => Gamma(1.0, 1.0); share = (death = 0.2, disch = 0.3)
    )
    ur = update(r, (share = Dirichlet([1.0, 1.0, 1.0]),))

    tbl = _param_rows(ur)
    stick = findall(==(:share), tbl.edge)
    @test length(stick) == 2
    @test tbl.param[stick] == [:stick_1, :stick_2]

    # The stick priors are the exact Dirichlet factorisation
    # Beta(alpha_k, sum(alpha_{k+1:K})).
    @test tbl.prior[stick[1]] == Beta(1.0, 2.0)
    @test tbl.prior[stick[2]] == Beta(1.0, 1.0)

    # The stick VALUES are the inverse stick-breaking of the current probs.
    @test tbl.value[stick[1]] ≈ 0.2
    @test tbl.value[stick[2]] ≈ 0.3 / 0.8

    # Only the two stick coordinates are estimated (the delays are fixed).
    @test flat_dimension(ur) == 2

    # A fixed Resolve contributes no estimated stick rows.
    @test flat_dimension(r) == 0
    ptbl = _param_rows(r)
    @test !any(==(:stick_1), ptbl.param)
end

@testitem "share: codec round-trip and collapse to a simplex" begin
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions: flatten, unflatten, flat_dimension

    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5),
        :recover => Gamma(1.0, 1.0); share = (death = 0.2, disch = 0.3)
    )
    ur = update(r, (share = Dirichlet([1.0, 1.0, 1.0]),))

    # Round-trip over the estimated (stick) subset.
    x = [0.3, 0.6]
    nt = unflatten(ur, x)
    @test flatten(ur, nt) == x

    # Collapsing at the draw rebuilds a concrete Resolve whose probabilities are
    # the stick-breaking of x and sum to one.
    collapsed = update(ur, nt)
    @test !has_uncertain(collapsed)
    p = collect(values(probs(collapsed)))
    @test sum(p) ≈ 1.0
    @test p[1] ≈ 0.3                 # stick_1
    @test p[2] ≈ 0.6 * (1 - 0.3)     # stick_2 * remaining
    @test p[3] ≈ (1 - 0.3) * (1 - 0.6)
    # The collapsed Resolve's logpdf is the p-weighted mixture of the three
    # delays' own densities, not just some finite number.
    @test logpdf(collapsed, 1.5) ≈ log(
        p[1] * pdf(Gamma(1.5, 1.0), 1.5) +
            p[2] * pdf(Gamma(2.0, 1.5), 1.5) +
            p[3] * pdf(Gamma(1.0, 1.0), 1.5)
    )
end

@testitem "share: stick Betas reproduce the Dirichlet" begin
    using ComposedDistributions: update, _param_rows
    using Distributions, Random, Statistics
    using ComposedDistributions: unflatten

    alpha = [2.0, 3.0, 1.5, 4.0]
    r = resolve(
        :a => Gamma(1.0, 1.0), :b => Gamma(1.0, 1.0), :c => Gamma(1.0, 1.0),
        :d => Gamma(1.0, 1.0); share = (a = 0.25, b = 0.25, c = 0.25)
    )
    ur = update(r, (share = Dirichlet(alpha),))

    tbl = _param_rows(ur)
    stick = findall(==(:share), tbl.edge)
    betas = tbl.prior[stick]

    # Draw sticks from the Beta priors, collapse, and compare the mean simplex
    # to the Dirichlet mean: the factorisation is exact.
    rng = Xoshiro(1)
    K = 4
    acc = zeros(K)
    N = 40_000
    for _ in 1:N
        xs = [rand(rng, b) for b in betas]
        p = collect(values(probs(update(ur, unflatten(ur, xs)))))
        acc .+= p
    end
    @test acc ./ N ≈ alpha ./ sum(alpha) atol = 0.02
end

@testitem "share: bare uncertain(tree) marks simplex no_prior()" begin
    using ComposedDistributions: event
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    tree = compose(
        (
            resolution = resolve(
                :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
                share = (death = 0.3, disch = 0.7)
            ),
        )
    )
    promoted = uncertain(tree)

    @test has_uncertain(promoted)
    res = event(promoted, :resolution)
    @test has_uncertain(res)
    # The two delays' params (2 each) plus one stick coordinate (K - 1 = 1).
    @test flat_dimension(promoted) == 5

    # No prior is guessed: the share stick row carries the no_prior()
    # marker, not a real distribution.
    tbl = _param_rows(promoted)
    stick = findall(
        i -> tbl.edge[i] == Symbol("resolution.share"),
        eachindex(tbl.edge)
    )
    @test length(stick) == 1
    @test tbl.prior[stick[1]] == no_prior()
end

@testitem "share: rand refuses when the prior is unresolved" begin
    using ComposedDistributions: update
    using Distributions, Random

    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    ur = update(r, (share = no_prior(),))
    @test has_uncertain(ur)

    # Both standalone draw shapes (the named event record and the compact
    # (name, time) pair) refuse, naming the node, rather than silently
    # drawing from the fixed share the no_prior() marker was meant to
    # override — the same class of silence Uncertain's leaf-level guard
    # refuses.
    @test_throws ArgumentError rand(Xoshiro(1), ur)
    @test_throws "share" rand(Xoshiro(1), ur)
    @test_throws "no_prior()" rand(Xoshiro(1), ur)
    @test_throws "update(tree, params)" rand(Xoshiro(1), ur)
    @test_throws ArgumentError rand(Xoshiro(1), ur; outcome = true)

    # Nested inside a tree, the in-context draw (the flat-value path's
    # `_one_of_marginal_rand`, a separate call site from the standalone draw
    # above) refuses too.
    tree = compose((resolution = ur, tail = LogNormal(0.5, 0.4)))
    @test_throws ArgumentError rand(Xoshiro(1), tree)

    # A fixed node (no attached prior at all) is unaffected.
    @test rand(Xoshiro(1), r) isa NamedTuple
end

@testitem "Compete has no node-level free parameter" begin
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    # A racing-hazard node's winning probability is derived from the hazards,
    # not a free parameter, so it has no share row and promote adds
    # only the causes' own delay parameters.
    c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    tbl = _param_rows(c)
    @test !any(==(:share), tbl.edge)
    @test !any(==(:stick_1), tbl.param)

    promoted = uncertain(c)
    # Only the two Gamma delays' alpha/theta: four parameters, no node dim.
    @test flat_dimension(promoted) == 4
end

@testitem "Choose selector is data, not a parameter" begin
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    # The active alternative is chosen by the data selector, so a Choose has no
    # node-level free weight parameter; only the alternatives' own params are
    # estimated.
    ch = choose(:index => Gamma(2.0, 1.0), :sourced => Gamma(3.0, 1.5))
    tbl = _param_rows(ch)
    @test !any(==(:share), tbl.edge)
    @test !any(==(:weights), tbl.param)

    promoted = uncertain(ch)
    @test flat_dimension(promoted) == 4
end

@testitem "share: promote across a mixed tree with a composite leaf" begin
    using ComposedDistributions: event
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: flat_dimension

    # A mixed tree: a Resolve (uncertain share via promote), a Convolved
    # composite leaf (see-through component fitting), and a plain leaf.
    # Promote must make all three estimable together, descending past the
    # composite without disturbing the share marker.
    total = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    tree = compose(
        (
            resolution = resolve(
                :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
                share = (death = 0.3, disch = 0.7)
            ),
            total = total,
            report = LogNormal(0.5, 0.4),
        )
    )
    promoted = uncertain(tree)

    @test has_uncertain(promoted)
    @test has_uncertain(event(promoted, :resolution))
    tbl = _param_rows(promoted)
    # The Resolve contributes exactly one stick coordinate (K = 2).
    @test count(==(Symbol("resolution.share")), tbl.edge) == 1
    # The composite's components are inventoried and estimated.
    @test Symbol("total.component_1") in tbl.edge
    # Promote estimates every row (leaves, composite components, and the stick),
    # so the flat dimension equals the promoted table's row count.
    @test flat_dimension(promoted) == length(tbl.edge)
end

@testitem "share: what resolve does not take" begin
    using ComposedDistributions, Distributions

    a, b, c = Gamma(2.0, 1.0), Gamma(3.0, 1.0), Gamma(1.5, 1.0)
    # Shares for the outcomes `a` and `b`, and `c` when there are three.
    two(share) = resolve((; a, b); share)
    three(share) = resolve((; a, b, c); share)
    by_age(age) = 0.01 * age

    @test_throws "cannot be named `share`" resolve(
        :share => a, :b => b; share = (; b = 0.3)
    )
    @test_throws "`share` names :d; the outcomes are :a, :b" two((; d = 0.3))
    @test_throws "by name" two([0.3, 0.7])
    @test_throws "or a function of a covariate; got high" two((; a = "high"))
    @test_throws "leaves nothing" three((; a = 0.7, b = 0.6))
    @test_throws "but one needs its share" three((; a = 0.7))
    @test_throws "share = (; a = 0.3)" resolve(
        :a => (a, 0.3), :b => b; share = (; a = 0.3)
    )

    # A prior beside a function of a covariate, whichever comes first.
    @test_throws "beside a function of a covariate" two(
        (a = by_age, b = Beta(1, 1))
    )
    @test_throws "beside a function of a covariate" three(
        (a = Beta(1, 1), b = by_age)
    )
    @test_throws "got high" two((a = by_age, b = "high"))
    @test two((; a = by_age)) isa ComposedDistributions._CovariateResolve

    @test_throws "needs a `compete` column" compose(
        (name = [:a, :b], dist = [a, b], share = [0.3, 0.7])
    )
    # The shares given keep the type of the node known.
    built(x, y) = resolve(
        (a = Gamma(2.0), b = Gamma(3.0), c = Gamma(1.5));
        share = (c = x, a = y)
    )
    @test (@inferred built(0.2, 0.3)).share == (0.3, 0.5, 0.2)
end

@testitem "share: update rejects ill-typed share values" begin
    using ComposedDistributions: Resolve
    using ComposedDistributions: update, _param_rows
    using Distributions

    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    # Merge mode (partial): a non-Dirichlet distribution at the share
    # slot errors.
    @test_throws "merge mode must be a `Dirichlet`" update(
        r, (share = Beta(1.0, 1.0),)
    )
    # A strict update covers every leaf; a non-NamedTuple share errors.
    full = (
        death = (alpha = 1.5, theta = 1.0),
        disch = (alpha = 2.0, theta = 1.5),
    )
    @test_throws "must be the probability of each outcome" update(
        r, merge(full, (share = 0.5,))
    )
    # A fixed node accepts a concrete per-outcome replacement (strict).
    r2 = update(r, merge(full, (share = (death = 0.4, disch = 0.6),)))
    @test !has_uncertain(r2)
    @test collect(values(probs(r2))) ≈ [0.4, 0.6]
    # Direct construction with a non-Dirichlet, non-marker prior is rejected.
    @test_throws "share prior must be a `Dirichlet`" Resolve(
        (:a, :b), (Gamma(1.0, 1.0), Gamma(1.0, 1.0)), (0.3, 0.7),
        Normal(0.0, 1.0)
    )
    # The no_prior() marker attaches in merge mode exactly like a Dirichlet.
    ur = update(r, (share = no_prior(),))
    @test has_uncertain(ur)
    tbl = _param_rows(ur)
    stick = findall(==(:stick_1), tbl.param)
    @test tbl.prior[only(stick)] == no_prior()
end
