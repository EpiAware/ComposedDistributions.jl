# Interop matrix: ConvolvedDistributions verbs driven by composed trees, and
# `Convolved` / `Difference` nodes used as leaves inside composed trees. Each
# testitem is one matrix cell (works / errors informatively / see-through
# component fitting). Censoring-free: this package composes any
# `UnivariateDistribution`.

@testitem "observed_distribution: Parallel / Choose error informatively" begin
    using Distributions

    p = parallel(:admit => Gamma(2.0, 1.0), :notif => LogNormal(1.0, 0.5))
    @test_throws ArgumentError observed_distribution(p)

    ch = choose(:a => Gamma(2.0, 1.0), :b => Gamma(1.0, 2.0))
    @test_throws ArgumentError observed_distribution(ch)
end

@testitem "observed_distribution: a chain with defective steps" begin
    using ComposedDistributions: no_event
    using ConvolvedDistributions: convolved
    using Distributions, Random

    fire = resolve(
        :fire => Gamma(2.0, 1.0), :none => no_event();
        share = (fire = 0.7, none = 0.3)
    )
    stop = resolve(
        :go => Gamma(1.0, 1.0), :none => no_event();
        share = (go = 0.5, none = 0.5)
    )
    chain = sequential(:a => LogNormal(0.5, 0.4), :b => fire, :c => stop)
    # Whether the collapse is defective is known before collapsing.
    p = occurrence_probability(chain)
    @test p ≈ 0.35

    total = observed_distribution(chain)
    proper = convolved(LogNormal(0.5, 0.4), Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    @test occurrence_probability(total) ≈ p
    @test cdf(total, Inf) ≈ p
    @test ccdf(total, Inf) ≈ 1 - p
    for x in (1.0, 4.0, 10.0)
        @test cdf(total, x) ≈ p * cdf(proper, x) rtol = 1.0e-6
        @test pdf(total, x) ≈ p * pdf(proper, x) rtol = 1.0e-6
    end

    # The collapsed survival matches the chain's simulated terminal time, with
    # a step that never fires leaving the terminal event unreached.
    rng = MersenneTwister(1)
    n = 20_000
    terminal = map(1:n) do _
        t = rand(rng, LogNormal(0.5, 0.4))
        rand(rng) < 0.7 || return Inf
        t += rand(rng, Gamma(2.0, 1.0))
        rand(rng) < 0.5 || return Inf
        return t + rand(rng, Gamma(1.0, 1.0))
    end
    for x in (2.0, 5.0)
        @test isapprox(ccdf(total, x), count(>(x), terminal) / n; atol = 0.015)
    end
end

@testitem "difference(chain, chain): difference of observed totals" begin
    using ComposedDistributions: Sequential
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    onset = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    report = Sequential(Gamma(1.5, 1.0), Gamma(1.0, 2.0))

    d = difference(onset, report)
    @test d isa Difference
    @test mean(d) ≈ mean(observed_distribution(onset)) -
        mean(observed_distribution(report))
    # Mixed operands: a chain against a bare distribution, either order.
    g = Gamma(3.0, 1.0)
    @test mean(difference(onset, g)) ≈
        mean(observed_distribution(onset)) - mean(g)
    @test mean(difference(g, onset)) ≈
        mean(g) - mean(observed_distribution(onset))
end

@testitem "product / Product: not re-exported via ComposedDistributions" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    # A downstream uses ConvolvedDistributions directly for its own verbs —
    # this package extends `difference` for composed tree types, but does not
    # re-export the base names. `product`/`Product` are reachable only off
    # `ConvolvedDistributions`, not off `ComposedDistributions`.
    @test !isdefined(ComposedDistributions, :product)
    @test !isdefined(ComposedDistributions, :Product)
    d = product(Gamma(3.0, 1.0), LogNormal(0.0, 0.3))
    @test d isa ConvolvedDistributions.Product
    @test mean(d) ≈ 3.0 * exp(0.3^2 / 2)
end

@testitem "Convolved leaf in a tree: rand / logpdf / moments" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using Random

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))

    # logpdf flows through the flat-vector machinery: a Convolved is a plain
    # univariate leaf (one flat slot).
    x = [2.3, 0.9]
    @test logpdf(seq, x) ≈ logpdf(conv, 2.3) + logpdf(LogNormal(0.5, 0.4), 0.9)
    @test pdf(seq, x) ≈ exp(logpdf(seq, x))

    # rand yields one value per flat leaf.
    r = rand(Random.MersenneTwister(1), seq)
    @test length(r) == 2
    @test all(isfinite, r)

    # Overall moments see the Convolved leaf's additive mean/var.
    @test mean(seq) ≈ mean(conv) + mean(LogNormal(0.5, 0.4))
    @test var(seq) ≈ var(conv) + var(LogNormal(0.5, 0.4))
end

@testitem "Difference leaf in a tree: logpdf flows through" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    diff = difference(Gamma(2.0, 1.0), Gamma(1.5, 2.0))
    par = parallel(:gap => diff, :other => LogNormal(0.5, 0.4))
    x = [0.5, 1.2]
    @test logpdf(par, x) ≈ logpdf(diff, 0.5) + logpdf(LogNormal(0.5, 0.4), 1.2)
end

@testitem "free_leaf / rewrap_leaf: a composite leaf is its own free leaf" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: free_leaf, rewrap_leaf

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    # A Convolved has no outer wrapper to peel: it free-leafs to itself, and
    # rewrapping replaces it wholesale.
    @test free_leaf(conv) === conv
    @test rewrap_leaf(conv, Gamma(3.0, 1.5)) == Gamma(3.0, 1.5)
end

@testitem "Convolved leaf: composed_to_table sees through to component params" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: Tables, _param_rows

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))

    tbl = _param_rows(seq)
    rows = collect(Tables.rows(tbl))
    # One row per scalar component parameter (two Gammas) plus the LogNormal's.
    @test length(rows) == 6
    @test all(r -> r.value isa Real, rows)
    # The composite's components are namespaced `total.component_i`, each with
    # the leaf's own scalar params and value.
    comp_rows = filter(r -> r.edge != :report, rows)
    @test Set(r.edge for r in comp_rows) ==
        Set((Symbol("total.component_1"), Symbol("total.component_2")))
    c1 = filter(r -> r.edge == Symbol("total.component_1"), comp_rows)
    @test [(r.param, r.value) for r in c1] == [(:alpha, 2.0), (:theta, 1.0)]
    c2 = filter(r -> r.edge == Symbol("total.component_2"), comp_rows)
    @test [(r.param, r.value) for r in c2] == [(:alpha, 1.0), (:theta, 1.5)]

    # Bare uncertain(tree) marks every component's parameters, down through
    # the composite leaf.
    promoted = uncertain(seq)
    ptbl = composed_to_table(promoted)
    prow = Dict(
        (r.edge, r.param) => r.prior
            for r in Tables.rows(ptbl) if r.role == :param
    )
    @test prow[(:report, :mu)] == no_prior()
    @test prow[(Symbol("total.component_1"), :alpha)] == no_prior()
    @test prow[(Symbol("total.component_2"), :theta)] == no_prior()
end

@testitem "Difference leaf: composed_to_table sees through to (x, y) params" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: Tables, _param_rows

    diff = difference(Gamma(2.0, 1.0), Normal(1.0, 0.5))
    par = parallel(:gap => diff, :other => LogNormal(0.5, 0.4))

    tbl = _param_rows(par)
    rows = collect(Tables.rows(tbl))
    comp_rows = filter(r -> r.edge != :other, rows)
    @test Set(r.edge for r in comp_rows) ==
        Set((Symbol("gap.component_1"), Symbol("gap.component_2")))
    # component_1 is the minuend (Gamma), component_2 the subtrahend (Normal).
    @test Set((r.edge, r.param) for r in comp_rows) == Set(
        [
            (Symbol("gap.component_1"), :alpha), (
                Symbol("gap.component_1"), :theta,
            ),
            (Symbol("gap.component_2"), :mu), (
                Symbol("gap.component_2"), :sigma,
            ),
        ]
    )
end

@testitem "update round-trips a Convolved leaf's component params" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))

    # A concrete update replaces every component parameter, rebuilding the
    # composite from the pinned components (the solver method is preserved).
    seq2 = update(
        seq,
        (
            total = (
                component_1 = (alpha = 3.0, theta = 2.0),
                component_2 = (alpha = 1.2, theta = 0.8),
            ),
            report = (mu = 0.8, sigma = 0.6),
        )
    )
    total2 = event(seq2, :total)
    @test total2 isa Convolved
    @test total2.components[1] == Gamma(3.0, 2.0)
    @test total2.components[2] == Gamma(1.2, 0.8)
    @test event(seq2, :report) == LogNormal(0.8, 0.6)
    # The composite is still one flat scored slot.
    @test length(seq2) == 2
end

@testitem "update makes a Convolved component uncertain (partial merge)" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))

    # A distribution in one component slot makes just that parameter uncertain;
    # untouched components and siblings keep their values.
    est = update(
        seq,
        (total = (component_1 = (alpha = LogNormal(log(2.0), 0.2),),),)
    )
    @test has_uncertain(est)
    @test has_uncertain(event(est, :total))
    total_est = event(est, :total)
    @test total_est.components[2] == Gamma(1.0, 1.5)
    @test event(est, :report) == LogNormal(0.5, 0.4)
end

@testitem "update round-trips a Difference leaf's (x, y) params" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    diff = difference(Gamma(2.0, 1.0), Normal(1.0, 0.5))
    par = parallel(:gap => diff, :other => LogNormal(0.5, 0.4))

    par2 = update(
        par,
        (
            gap = (
                component_1 = (alpha = 3.0, theta = 2.0),
                component_2 = (mu = 0.5, sigma = 1.0),
            ),
            other = (mu = 0.8, sigma = 0.6),
        )
    )
    g2 = event(par2, :gap)
    @test g2 isa Difference
    @test g2.x == Gamma(3.0, 2.0)
    @test g2.y == Normal(0.5, 1.0)
    @test g2.method === diff.method
end

@testitem "deferred-leaf see-through: a Convolved with a varying component" begin
    using ComposedDistributions: event
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    # A composite rides the shared deferred-leaf walk, so a Varying COMPONENT is
    # visible to has_varying and resolved in place by instantiate (mirroring the
    # has_uncertain see-through), while a plain composite stays inert.
    vc = convolved(
        varying(
            t -> Gamma(2.0, 1.0 + 0.1t);
            covariate = :time, reference = Gamma(2.0, 1.0)
        ),
        Gamma(1.0, 1.5)
    )
    seq = sequential(:total => vc, :report => LogNormal(0.5, 0.4))

    @test has_varying(vc)
    @test has_varying(seq)
    resolved = instantiate(seq; time = 10.0)
    @test !has_varying(resolved)
    total = event(resolved, :total)
    @test total isa Convolved
    @test total.components[1] == Gamma(2.0, 1.0 + 0.1 * 10)
    @test total.components[2] == Gamma(1.0, 1.5)

    # A plain composite has nothing to resolve: no varying, instantiate is the
    # identity up to reconstruction (== the same component-identical composite).
    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    @test !has_varying(conv)
    @test instantiate(conv; time = 3.0) == conv
end

@testitem "codec: a spec'd Convolved component counts one estimated dim" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: flat_dimension, unflatten, flatten

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.5))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))
    est = update(
        seq,
        (total = (component_1 = (alpha = LogNormal(log(2.0), 0.2),),),)
    )

    # Exactly one estimated parameter: total.component_1.alpha.
    @test flat_dimension(est) == 1
    # unflatten places the draw at the spec'd component parameter and holds the
    # rest at the template; update then collapses the composite to concrete.
    nt = unflatten(est, [3.0])
    @test nt.total.component_1.alpha == 3.0
    @test nt.total.component_2.alpha == 1.0
    collapsed = update(est, nt)
    @test !has_uncertain(collapsed)
    @test event(collapsed, :total).components[1] == Gamma(3.0, 1.0)
    # flatten is the inverse on the spec'd rows.
    @test flatten(est, nt) == [3.0]
end

@testitem "structural edits around a Convolved leaf: prune / splice" begin
    using ComposedDistributions: event, prune, splice
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    seq = sequential(
        :total => conv, :report => LogNormal(0.5, 0.4),
        :tail => Gamma(1.2, 1.0)
    )

    # Prune the Convolved leaf itself: the rest of the tree survives.
    pruned = prune(seq, :total)
    @test ComposedDistributions.component_names(pruned) == (:report, :tail)

    # Prune a sibling: the Convolved leaf survives intact.
    pruned2 = prune(seq, :tail)
    @test ComposedDistributions.component_names(pruned2) == (:total, :report)
    @test mean(event(pruned2, :total)) ≈ mean(conv)

    # Splice a follow-up step after the Convolved leaf: the edited tree still
    # scores (the Convolved leaf sits happily inside the new shape).
    spliced = splice(seq, :total; after = :extra => Gamma(1.0, 1.0))
    @test logpdf(spliced, rand(spliced)) isa Real
end

@testitem "Convolved leaf under the codec: fixed components add no estimated dim" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod
    using ComposedDistributions: flat_dimension, flatten, unflatten

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    u = uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2))
    seq = sequential(:total => conv, :report => u)

    # The Convolved leaf's components ARE inventoried (see-through), but none is
    # spec'd, so they add no ESTIMATED dimension: the estimation boundary is
    # exactly the uncertain leaf's one spec'd parameter (`report.mu`).
    @test flat_dimension(seq) == 1

    nt = unflatten(seq, [0.9])
    @test nt.report.mu == 0.9 && nt.report.sigma == 0.4
    # The fixed component parameters ride the full NamedTuple at their template
    # values (see-through), so the composite has its own key. (Read by field,
    # not by NamedTuple equality: `unflatten`'s generated, compile-time walk
    # fixes its NamedTuple's key order from the tree's TYPE, not necessarily
    # the parameter walk's row order, so a field-by-field read is the
    # order-agnostic check.)
    @test nt.total.component_1.alpha == 2.0 && nt.total.component_1.theta == 1.0
    @test nt.total.component_2.alpha == 1.0 && nt.total.component_2.theta == 1.0
    @test flatten(seq, nt) == [0.9]
    @test flatten(seq, unflatten(seq, [1.3])) == [1.3]

    # `update` rebuilds the component-identical composite (a fresh object, so
    # `==` not `===`) and collapses the uncertain leaf at the draw.
    collapsed = update(seq, nt)
    @test event(collapsed, :total) == conv
    @test !has_uncertain(collapsed)
end

@testitem "uncertain(...) wrapping a Convolved/Difference template errors informatively" begin
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    # A Convolved's `params` are its components' own parameter tuples (a
    # nested, non-scalar structure), not the flat scalar list `uncertain`
    # attaches priors to. Wrapping one is refused eagerly at construction
    # (not deep inside a later `rand`, where it would otherwise surface as a
    # confusing low-level `MethodError` from rebuilding the leaf).
    @test_throws ArgumentError uncertain(conv; param_1 = Normal(0.0, 1.0))

    diff = difference(Gamma(2.0, 1.0), Gamma(1.5, 2.0))
    @test_throws ArgumentError uncertain(diff; param_1 = Normal(0.0, 1.0))
end

@testitem "Varying leaf mapping to Convolved distributions: instantiate then fixed" begin
    using ComposedDistributions: event
    using ComposedDistributions: _param_rows
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv_early = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    conv_late = convolved(Gamma(3.0, 1.0), Gamma(2.0, 1.0))
    v = varying(
        t -> t < 5 ? conv_early : conv_late;
        covariate = :time, reference = conv_early
    )
    seq = sequential(:total => v, :report => LogNormal(0.5, 0.4))

    @test has_varying(seq)
    resolved = instantiate(seq; time = 10.0)
    @test !has_varying(resolved)
    @test event(resolved, :total) == conv_late

    # Resolved, the Convolved leaf is seen through like a plain Convolved leaf:
    # its two components' four scalar params are inventoried (four rows) plus
    # the LogNormal's two, and none is spec'd, so the estimated dimension is
    # zero.
    tbl = _param_rows(resolved)
    @test length(collect(ComposedDistributions.Tables.rows(tbl))) == 6
    @test ComposedDistributions.flat_dimension(resolved) == 0
    x = [2.3, 0.9]
    @test logpdf(resolved, x) ≈
        logpdf(conv_late, 2.3) + logpdf(LogNormal(0.5, 0.4), 0.9)
end

@testitem "update at a composite leaf's own level errors informatively" begin
    using ComposedDistributions: update
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    seq = sequential(:total => conv, :report => LogNormal(0.5, 0.4))

    # Under see-through, a value aimed at the composite's OWN level (no
    # `component_i` segment) does not silently vanish: it hits the shared
    # unexpected-key check and errors, listing the component keys. This holds
    # for a distribution (a mis-aimed bid to make it uncertain) ...
    @test_throws r"(?=.*component_1)(?=.*component_2)" update(
        seq, (
            total = (alpha = Normal(1.0, 2.0),),
            report = (mu = 0.1, sigma = 0.2),
        )
    )

    # ... and for a `Real` re-pin (no no-op survives: a Real at a valid
    # component path pins that component, see the round-trip testitem, but a
    # Real at the composite level with no component segment errors just the
    # same).
    @test_throws r"(?=.*component_1)(?=.*component_2)" update(
        seq, (total = (alpha = 9.0,), report = (mu = 0.1, sigma = 0.2))
    )

    # Same contract for a Difference composite.
    diff = difference(Gamma(2.0, 1.0), Gamma(1.5, 2.0))
    par = parallel(:gap => diff, :other => LogNormal(0.5, 0.4))
    @test_throws ArgumentError update(
        par,
        (gap = (alpha = Normal(1.0, 2.0),), other = (mu = 0.1, sigma = 0.2))
    )
end

@testitem "observed_distribution infers a concrete law" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions, Test
    chain = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    @test @inferred(observed_distribution(chain)) isa
        ConvolvedDistributions.Convolved
    nested = sequential(
        :a => Gamma(2.0, 1.0),
        :b => sequential(:c => LogNormal(0.5, 0.4), :d => Gamma(1.0, 1.0))
    )
    @test length(@inferred(observed_distribution(nested)).components) == 3
    one = sequential(:a => Gamma(2.0, 1.0))
    @test @inferred(observed_distribution(one)) == Gamma(2.0, 1.0)
end

@testitem "a convolved sum with a shared component has moments" begin
    using ComposedDistributions, Distributions
    using ConvolvedDistributions: convolved

    inc = Gamma(2.0, 1.0)
    s = shared(:inc, inc)
    @test mean(s) == mean(inc)
    @test var(s) == var(inc)
    @test std(s) == std(inc)

    tied = convolved(s, LogNormal(0.5, 0.4))
    plain = convolved(inc, LogNormal(0.5, 0.4))
    @test mean(tied) ≈ mean(plain)
    @test var(tied) ≈ var(plain)
    @test cdf(tied, 4.0) ≈ cdf(plain, 4.0) rtol = 1.0e-6
end

@testitem "product and ratio leaves: parameters are seen through" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions, Test
    using ComposedDistributions: flat_dimension, unflatten, update
    using ConvolvedDistributions: product, ratio

    known = LogNormal(0.2, 0.3)
    free = uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0))
    for combine in (product, ratio)
        tree = sequential(:scaled => combine(free, known), :next => Gamma())
        @test flat_dimension(tree) == 1
        fitted = unflatten(tree, [0.7])
        fixed = update(tree, fitted)
        same = combine(LogNormal(0.7, 1.0), known)
        @test cdf(fixed.components[1], 1.3) ≈ cdf(same, 1.3)
        @test compose(composed_to_table(fixed)) == fixed
    end
end
