# Uncertain-distribution tests: construction, template delegation, marginal
# sampling, collapse via `update`, truncation push-inside, composition, and the
# prior/params integration.

@testitem "uncertain: three constructor forms and validation" begin
    using ComposedDistributions: Uncertain
    using Distributions

    # Keyword form on a concrete template (partial: one param uncertain).
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    @test u isa Uncertain
    @test u.template == Gamma(2.0, 1.0)
    @test u.specs == (; alpha = LogNormal(log(2.0), 0.2))

    # A Real keyword re-pins the template's fixed value.
    u2 = uncertain(
        Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2),
        theta = 2.5
    )
    @test u2.template == Gamma(2.0, 2.5)

    # Positional family form: both parameters uncertain (the family's default
    # instance is a valid placeholder; the specs drive the draws).
    pf = uncertain(Gamma, LogNormal(log(2.0), 0.2), Exponential(1.0))
    @test pf isa Uncertain
    @test keys(pf.specs) == (:alpha, :theta)
    @test pf.template == Gamma()

    # Positional family form: alpha uncertain, theta fixed at 1.0.
    pf2 = uncertain(Gamma, LogNormal(log(2.0), 0.2), 1.0)
    @test keys(pf2.specs) == (:alpha,)
    @test params(pf2.template)[2] == 1.0

    # Type keyword form: every parameter given explicitly.
    tf = uncertain(Gamma; alpha = LogNormal(log(2.0), 0.2), theta = 1.0)
    @test tf isa Uncertain
    @test tf.specs == u.specs
    @test params(tf.template)[2] == 1.0

    # Validation — each guard's message is pinned, not just its type, so a
    # swapped guard order or a reworded message is caught.
    delay = Gamma(2.0, 1.0)
    @test_throws "unknown parameter :rate" uncertain(
        delay; rate = LogNormal(0.0, 1.0)
    )
    @test_throws "the value for :alpha must be a number" uncertain(
        delay; alpha = "no"
    )
    @test_throws "needs at least one distribution-valued parameter" uncertain(
        delay
    )
    @test_throws "not given by name are theta" uncertain(
        Gamma;
        alpha = LogNormal(log(2.0), 0.2)
    )
    # Positional form needs one argument per parameter.
    @test_throws "1 values without a name are given" uncertain(
        Gamma, LogNormal(log(2.0), 0.2)
    )
    # Nesting goes in the specs, not the template.
    @test_throws "template of an Uncertain must be a concrete" Uncertain(
        u, (; alpha = LogNormal(0.0, 1.0))
    )
end

@testitem "uncertain: equality, hash, show" begin
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    v = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    w = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.5))
    @test u == v
    @test hash(u) == hash(v)
    @test u != w

    @test string(u) == "Gamma(alpha ~ $(LogNormal(log(2.0), 0.2)), theta = 1.0)"
end

@testitem "uncertain: standard interface delegates to the template" begin
    using Distributions

    tmpl = Gamma(2.0, 1.0)
    u = uncertain(tmpl; alpha = LogNormal(log(2.0), 0.2))

    @test params(u) == params(tmpl)
    @test minimum(u) == minimum(tmpl)
    @test maximum(u) == maximum(tmpl)
    @test insupport(u, 1.0)
    @test !insupport(u, -1.0)
    @test eltype(typeof(u)) == eltype(typeof(tmpl))

    # Scoring an unresolved uncertain leaf would use the template's values, not
    # the marginal, so the density, distribution functions and moments refuse.
    for f in (logpdf, pdf, cdf, logcdf, ccdf, logccdf, quantile)
        @test_throws ArgumentError f(u, 0.5)
    end
    for f in (mean, var, std)
        @test_throws ArgumentError f(u)
        @test_throws ArgumentError f(ComposedDistributions.shared(:tie, u))
    end

    # A race asks for the survival before the template's support begins.
    late = uncertain(Uniform(5.0, 9.0); a = Uniform(0.0, 5.0))
    @test_throws ArgumentError cdf(compete(:x => late, :y => tmpl), 1.0)

    @test has_uncertain(u)
    @test !has_uncertain(tmpl)
end

@testitem "rand: marginal draw matches a hand-written two-stage draw" begin
    using Distributions, Random

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))

    # The marginal draw is: draw the spec, then draw the value from the concrete
    # leaf, on the SAME rng stream.
    rng = Xoshiro(42)
    alpha = rand(rng, LogNormal(log(2.0), 0.2))
    expected = rand(rng, Gamma(alpha, 1.0))
    @test rand(Xoshiro(42), u) == expected

    # A fresh parameter set each call (marginal iid) with the right mean.
    stream = Xoshiro(3)
    draws = [rand(stream, u) for _ in 1:20000]
    @test all(>=(0), draws)
    @test mean(draws) ≈ mean(LogNormal(log(2.0), 0.2)) * 1.0 atol = 0.05
    @test length(unique(draws)) == length(draws)
end

@testitem "rand: a wrapped template re-applies its fixed structure" begin
    using Distributions, Random

    tu = uncertain(
        truncated(Gamma(2.0, 1.0); upper = 10.0);
        alpha = LogNormal(log(2.0), 0.2)
    )
    draws = [rand(Xoshiro(i), tu) for i in 1:200]
    @test all(x -> 0.0 <= x <= 10.0, draws)
end

@testitem "rand: nested uncertainty draws the whole stack" begin
    using Distributions, Random

    nested = uncertain(
        Gamma(2.0, 1.0);
        alpha = uncertain(
            LogNormal(log(2.0), 0.2);
            mu = Normal(log(2.0), 0.1)
        )
    )
    @test rand(Xoshiro(2), nested) isa Real
    @test rand(Xoshiro(2), nested) == rand(Xoshiro(2), nested)
    @test all(>=(0), [rand(Xoshiro(i), nested) for i in 1:50])
end

@testitem "rand: refuses to draw an unresolved no_prior() parameter" begin
    using Distributions, Random

    # `Uncertain`'s `rand` checks every spec eagerly, before drawing anything,
    # and names the unresolved parameter. Pinned here because the check would
    # otherwise survive its own deletion undetected: `NoPrior` also has its own
    # `Base.rand` fallback (tested below), which throws too if the eager check
    # is removed and a `no_prior()` spec is drawn like any other — but with a
    # generic message that does not name the parameter, which the assertions
    # below distinguish.
    u = uncertain(Gamma(2.0, 1.0); alpha = no_prior())
    @test_throws ArgumentError rand(u)
    @test_throws "alpha" rand(u)
    @test_throws "no_prior()" rand(u)
    @test_throws "update(tree, params)" rand(u)

    # A resolved sibling parameter alongside the unresolved one still names
    # only the unresolved one: the eager check runs before any spec is drawn,
    # so `alpha`'s real prior is never reached.
    mixed = uncertain(
        Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2),
        theta = no_prior()
    )
    @test_throws "theta" rand(Xoshiro(1), mixed)

    # A fully resolved leaf still draws normally (the guard is not a blanket
    # refusal).
    resolved = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    @test rand(Xoshiro(1), resolved) isa Real
end

@testitem "rand: NoPrior's own guard refuses a direct draw" begin
    using Random

    # `Base.rand(::AbstractRNG, ::NoPrior)` is a defensive fallback for a
    # marker reaching `rand` some other way than through `Uncertain`'s eager
    # check (e.g. nested inside a `pool(...)` population); pinned directly so
    # it cannot be deleted unnoticed even though `Uncertain`'s own guard
    # already covers the ordinary leaf path.
    @test_throws ArgumentError rand(Xoshiro(1), no_prior())
    @test_throws "cannot draw from no_prior()" rand(Xoshiro(1), no_prior())
end

@testitem "truncated pushes inside an uncertain leaf" begin
    using ComposedDistributions: Uncertain
    using Distributions, Random

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    t = truncated(u; upper = 5.0)
    @test t isa Uncertain
    @test t.template isa Truncated
    @test t.specs == u.specs

    t2 = truncated(u, 1.0, 5.0)
    @test t2 isa Uncertain
    @test t2.template.lower == 1.0
    @test t2.template.upper == 5.0

    @test truncated(u) === u

    rng = Xoshiro(4)
    @test all(x -> 1.0 <= x <= 5.0, [rand(rng, t2) for _ in 1:200])
end

@testitem "censored pushes inside an uncertain leaf" begin
    using ComposedDistributions: Uncertain
    using Distributions, Random

    # Mirrors "truncated pushes inside an uncertain leaf": without this,
    # `censored(u; ...)` would nest as `Censored{Uncertain}` and the generated
    # codec (which only recognises `Uncertain` as the OUTERMOST wrapper) would
    # silently treat the whole leaf as fixed, dropping the estimated parameter.
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    c = censored(u; upper = 5.0)
    @test c isa Uncertain
    @test c.template isa Distributions.Censored
    @test c.specs == u.specs

    c2 = censored(u, 1.0, 5.0)
    @test c2 isa Uncertain
    @test c2.template.lower == 1.0
    @test c2.template.upper == 5.0

    @test censored(u, nothing, nothing) === u

    rng = Xoshiro(4)
    @test all(x -> 1.0 <= x <= 5.0, [rand(rng, c2) for _ in 1:200])
end

@testitem "update collapses an uncertain leaf to its concrete template" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    tree = compose((onset_admit = u, admit_death = LogNormal(0.5, 0.4)))

    tree2 = update(
        tree, (
            onset_admit = (alpha = 3.0, theta = 1.5),
            admit_death = (mu = 0.7, sigma = 0.5),
        )
    )
    @test event(tree2, :onset_admit) == Gamma(3.0, 1.5)
    @test !has_uncertain(tree2)
    # The collapsed tree scores with the ordinary surface: a sum of the two
    # steps' own logpdfs at the collapsed (concrete) parameters.
    @test logpdf(tree2, [1.5, 0.8]) ≈
        logpdf(Gamma(3.0, 1.5), 1.5) + logpdf(LogNormal(0.7, 0.5), 0.8)

    # A wrapped uncertain leaf keeps its fixed structure through the update.
    tu = uncertain(
        truncated(Gamma(2.0, 1.0); upper = 10.0);
        alpha = LogNormal(log(2.0), 0.2)
    )
    ttree = compose((onset_admit = tu,))
    ttree2 = update(ttree, (onset_admit = (alpha = 3.0, theta = 1.5),))
    leaf = event(ttree2, :onset_admit)
    @test leaf isa Truncated
    @test leaf.upper == 10.0
    @test ComposedDistributions.free_leaf(leaf) == Gamma(3.0, 1.5)

    # A censored uncertain leaf keeps its fixed structure through the update,
    # exactly like the truncated case above.
    cu = uncertain(
        censored(Gamma(2.0, 1.0); upper = 10.0);
        alpha = LogNormal(log(2.0), 0.2)
    )
    ctree = compose((onset_admit = cu,))
    ctree2 = update(ctree, (onset_admit = (alpha = 3.0, theta = 1.5),))
    cleaf = event(ctree2, :onset_admit)
    @test cleaf isa Distributions.Censored
    @test cleaf.upper == 10.0
    @test ComposedDistributions.free_leaf(cleaf) == Gamma(3.0, 1.5)
end

@testitem "update node-replace makes a leaf uncertain" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions, Random

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))

    utree = update(tree, :onset_admit => u)
    @test event(utree, :onset_admit) === u
    @test has_uncertain(utree)
    # The tree still samples (the uncertain leaf draws its marginal).
    draw = rand(Xoshiro(1), utree)
    @test draw isa NamedTuple
    @test all(isfinite, values(draw))
end

@testitem "a shared-tied uncertain leaf samples through the tag" begin
    using Distributions, Random

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    su = shared(:inc, u)

    # The tag is transparent to sampling: the marginal draws through it once.
    @test rand(Xoshiro(1), su) == rand(Xoshiro(1), u)

    # The specs stay visible through the tag (routing + the prior column).
    @test ComposedDistributions.uncertain_specs(su) == u.specs
    @test has_uncertain(su)

    # It composes and samples as a leaf, and is inventoried once under its tag.
    p = parallel(:a => su, :b => LogNormal(0.5, 0.4))
    @test rand(Xoshiro(2), p) isa NamedTuple
    tbl = composed_to_table(p)
    idx = findfirst(==(:alpha), tbl.param)
    @test tbl.edge[idx] == :inc
    @test tbl.prior[idx] == LogNormal(log(2.0), 0.2)
end

@testitem "composed_to_table prior column carries attached specs" begin
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    tree = compose((onset_admit = u, admit_death = LogNormal(0.5, 0.4)))
    tbl = composed_to_table(tree)
    @test :prior in propertynames(tbl)

    # The uncertain alpha row carries its spec; fixed rows carry nothing.
    idx = findfirst(
        i -> tbl.edge[i] == :onset_admit &&
            tbl.param[i] == :alpha,
        eachindex(tbl.edge)
    )
    @test tbl.prior[idx] == LogNormal(log(2.0), 0.2)
    fixed = findfirst(
        i -> tbl.edge[i] == :onset_admit &&
            tbl.param[i] == :theta,
        eachindex(tbl.edge)
    )
    @test tbl.prior[fixed] === nothing

    # Bare uncertain(tree) keeps the attached spec and marks the rest
    # no_prior() (ComposedDistributions does not guess a default).
    promoted = uncertain(tree)
    ptbl = composed_to_table(promoted)
    @test ptbl.prior[idx] == LogNormal(log(2.0), 0.2)
    @test ptbl.prior[fixed] == no_prior()

    # The table prints, with blank prior cells for fixed rows.
    @test occursin("prior", sprint(show, MIME("text/plain"), tbl))
end

@testitem "observed_distribution rejects an uncertain chain" begin
    using ComposedDistributions: update
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    seq = sequential(:onset_admit => u, :admit_death => LogNormal(0.5, 0.4))
    # The reworded guidance points at `update(tree, params)`, not `realise`.
    @test_throws "update(tree, params)" observed_distribution(seq)

    # After collapsing with `update`, the chain lowers to its convolved total.
    collapsed = update(
        seq, (
            onset_admit = (alpha = 2.0, theta = 1.0),
            admit_death = (mu = 0.5, sigma = 0.4),
        )
    )
    @test observed_distribution(collapsed) isa UnivariateDistribution
end

@testitem "uncertain composes across the verb surface" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions, Random

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))

    # Sequential: samples, and its moments refuse.
    s = sequential(:onset_admit => u, :admit_death => LogNormal(0.5, 0.4))
    @test isfinite(sum(values(rand(Xoshiro(1), s))))
    @test_throws ArgumentError mean(s)
    @test_throws ArgumentError quantile(s, 0.5)

    # Parallel and Compete sample the uncertain leaf directly; a one_of node's
    # `rand` is its named event record. Scoring it needs the leaf resolved.
    p = parallel(:admit => u, :notif => LogNormal(1.0, 0.5))
    @test rand(Xoshiro(1), p) isa NamedTuple

    c = compete(:death => u, :recover => Gamma(3.0, 2.0))
    @test_throws ArgumentError logpdf(c, rand(Xoshiro(1), c))

    # Resolve: it composes and collapses via `update` to a concrete node. The
    # uncollapsed node draws the resolved outcome's uncertain delay directly and
    # its marginal (`as_mixture`) needs `Uncertain` to report a concrete
    # `ValueSupport` (not the abstract type) to dispatch correctly when a branch
    # sits alongside a differently-typed sibling.
    r = resolve(:death => u, :disch => Gamma(2.0, 1.5); share = (; death = 0.3))
    @test_throws ArgumentError logpdf(r, (death = 2.0, disch = missing))
    @test isfinite(rand(Xoshiro(1), as_mixture(r)))
    rc = update(
        r, (
            death = (alpha = 2.0, theta = 1.0),
            disch = (alpha = 2.0, theta = 1.5),
        )
    )
    @test !has_uncertain(rc)
    @test isfinite(logpdf(rc, rand(Xoshiro(1), rc)))

    # Choose: it composes, and its prior column carries the spec.
    ch = choose(:index => u, :sourced => Gamma(2.0, 1.0))
    tbl = composed_to_table(ch)
    idx = findfirst(
        i -> tbl.edge[i] == :index && tbl.param[i] == :alpha,
        eachindex(tbl.edge)
    )
    @test tbl.prior[idx] == LogNormal(log(2.0), 0.2)

    # event / show / event_names see the uncertain leaf like any leaf.
    @test event(s, :onset_admit) === u
    @test event_names(s) == (:onset, :admit, :death)
    @test occursin("Gamma(alpha ~ ", sprint(show, MIME("text/plain"), s))
end

@testitem "has_uncertain: flags a tree across composer shapes" begin
    using ComposedDistributions: update
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))

    @test has_uncertain(u)
    @test !has_uncertain(Gamma(2.0, 1.0))

    s = sequential(:onset_admit => u, :admit_death => LogNormal(0.5, 0.4))
    @test has_uncertain(s)
    @test !has_uncertain(
        sequential(
            :onset_admit => Gamma(2.0, 1.0),
            :admit_death => LogNormal(0.5, 0.4)
        )
    )

    p = parallel(:admit => u, :notif => LogNormal(1.0, 0.5))
    @test has_uncertain(p)

    r = resolve(:death => u, :disch => Gamma(2.0, 1.5); share = (; death = 0.3))
    @test has_uncertain(r)

    c = compete(:death => u, :recover => Gamma(3.0, 2.0))
    @test has_uncertain(c)

    ch = choose(:index => u, :sourced => Gamma(2.0, 1.0))
    @test has_uncertain(ch)

    # A shared-tagged uncertain leaf is still visible through the tag.
    @test has_uncertain(shared(:inc, u))

    # Collapsing with `update` removes the uncertainty from the tree.
    rc = update(
        r, (
            death = (alpha = 2.0, theta = 1.0),
            disch = (alpha = 2.0, theta = 1.5),
        )
    )
    @test !has_uncertain(rc)
end

@testitem "update introduces uncertainty on a plain leaf (targeted)" begin
    using ComposedDistributions: Uncertain
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions: flat_dimension

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # A distribution in a parameter slot makes just that parameter uncertain;
    # a partial NamedTuple leaves the rest of the tree fixed.
    est = update(tree, (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),))
    @test has_uncertain(est)
    leaf = event(est, :onset_admit)
    @test leaf isa Uncertain
    @test leaf.specs == (; alpha = LogNormal(log(2.0), 0.2))
    @test leaf.template == Gamma(2.0, 1.0)   # theta stays fixed at 1.0
    # admit_death is untouched and stays a fixed leaf.
    @test event(est, :admit_death) == LogNormal(0.5, 0.4)
    @test !has_uncertain(event(est, :admit_death))
    # The estimation boundary follows: exactly one estimated parameter.
    @test flat_dimension(est) == 1
end

@testitem "update merges, extends and collapses uncertain specs" begin
    using ComposedDistributions: Uncertain
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    tree = compose((onset_admit = u,))

    # Extending: add a spec on theta while keeping the alpha spec (merge).
    ext = update(tree, (onset_admit = (theta = Exponential(1.0),),))
    leaf = event(ext, :onset_admit)
    @test leaf isa Uncertain
    @test keys(leaf.specs) == (:alpha, :theta)
    @test leaf.specs.alpha == LogNormal(log(2.0), 0.2)
    @test leaf.specs.theta == Exponential(1.0)

    # A Real on a spec'd parameter drops that spec and pins the value, while a
    # distribution on another parameter (re)specs it in the same call.
    col = update(tree, (onset_admit = (alpha = 3.0, theta = Exponential(1.0)),))
    cleaf = event(col, :onset_admit)
    @test keys(cleaf.specs) == (:theta,)
    @test cleaf.template == Gamma(3.0, 1.0)
end

@testitem "promote: bare uncertain(tree) specs every parameter no_prior()" begin
    using ComposedDistributions: Uncertain
    using ComposedDistributions: event
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    promoted = uncertain(tree)

    @test has_uncertain(promoted)
    # Every free parameter is estimated (the escape hatch to estimate-all).
    @test flat_dimension(promoted) == length(_param_rows(tree).edge)
    oa = event(promoted, :onset_admit)
    @test oa isa Uncertain
    @test keys(oa.specs) == (:alpha, :theta)
    # No prior is guessed: the specs are the no_prior() marker.
    @test oa.specs.theta == no_prior()
end

@testitem "promote keeps an existing spec and marks the rest no_prior()" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
        )
    )
    promoted = uncertain(tree)
    oa = event(promoted, :onset_admit)
    @test keys(oa.specs) == (:alpha, :theta)
    # The user's alpha spec is kept; theta gets no_prior() (no default guessed).
    @test oa.specs.alpha == LogNormal(log(2.0), 0.2)
    @test oa.specs.theta == no_prior()
end

@testitem "promote through a shared tag ties the estimated parameter" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions: flat_dimension, shared_tag

    d = compose(
        (
            a = shared(:g, Gamma(2.0, 1.0)),
            b = shared(:g, Gamma(2.0, 1.0)),
        )
    )
    promoted = uncertain(d)

    @test has_uncertain(promoted)
    # The tied leaf is inventoried once, so alpha + theta = two estimated rows.
    @test flat_dimension(promoted) == 2
    la = event(promoted, :a)
    @test shared_tag(la) == :g
    @test has_uncertain(la)
    # Collapsing the promoted tree from a flat draw keeps the tie: both
    # occurrences are the same shared leaf at the drawn values.
    collapsed = update(
        promoted, ComposedDistributions.unflatten(
            promoted,
            [2.5, 1.2]
        )
    )
    @test !has_uncertain(collapsed)
    @test event(collapsed, :a) == event(collapsed, :b)
    @test ComposedDistributions.free_leaf(event(collapsed, :a)) ==
        Gamma(2.5, 1.2)
end

@testitem "update merge rejects an unknown or ill-typed parameter" begin
    using ComposedDistributions: update
    using Distributions

    tree = compose((onset_admit = Gamma(2.0, 1.0),))
    # An unknown parameter name in a merge update errors.
    @test_throws ArgumentError update(
        tree,
        (onset_admit = (rate = LogNormal(0.0, 1.0),),)
    )
    # A non-Real, non-distribution value errors.
    @test_throws ArgumentError update(
        tree,
        (onset_admit = (alpha = LogNormal(0.0, 1.0), theta = "no"),)
    )
end

@testitem "rand/logpdf round trip through a nested uncertain leaf" begin
    using ComposedDistributions: update
    using Distributions, Random

    # A Sequential containing a Parallel branch, one of whose endpoints is an
    # uncertain leaf: exercises the composed `rand`/`logpdf` surfaces (the
    # package's stack of per-leaf draws / densities) on a genuinely nested
    # tree shape, not just a flat sibling list.
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    inner = parallel(:admit => u, :notif => LogNormal(1.0, 0.5))
    tree = sequential(:onset => Gamma(1.5, 1.0), :branch => inner)

    draw = rand(Xoshiro(7), tree)
    @test draw isa NamedTuple
    @test all(isfinite, values(draw))

    # Scoring the draw needs the uncertain leaf resolved; once resolved to the
    # template's values it matches a hand-built tree with those values.
    flat = collect(values(draw))
    @test_throws ArgumentError logpdf(tree, flat)
    resolved = update(
        tree, (
            onset = (alpha = 1.5, theta = 1.0),
            branch = (
                admit = (alpha = 2.0, theta = 1.0),
                notif = (mu = 1.0, sigma = 0.5),
            ),
        )
    )

    tmpl_tree = sequential(
        :onset => Gamma(1.5, 1.0),
        :branch => parallel(
            :admit => Gamma(2.0, 1.0),
            :notif => LogNormal(1.0, 0.5)
        )
    )
    @test logpdf(resolved, flat) == logpdf(tmpl_tree, flat)
end

@testitem "uncertain(tree, ...): the promotion verb" begin
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # Keyword form: a targeted promotion, matching update's merge mode.
    u1 = uncertain(tree; onset_admit = (alpha = LogNormal(log(2.0), 0.2),))
    @test has_uncertain(u1)
    @test u1 == update(
        tree,
        (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),)
    )

    # Positional NamedTuple form is equivalent.
    u2 = uncertain(tree, (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),))
    @test u1 == u2

    # A Real sibling in the same call re-pins without becoming uncertain.
    u3 = uncertain(
        tree; onset_admit = (
            alpha = LogNormal(log(2.0), 0.2), theta = 2.5,
        )
    )
    @test u3.components[1].template.θ == 2.5

    # Bare `uncertain(tree)` promotes every free parameter to `no_prior()`
    # (free, no prior guessed).
    everything = uncertain(tree)
    @test has_uncertain(everything)
    etbl = composed_to_table(everything)
    @test all(==(no_prior()), etbl.prior[etbl.role .== :param])

    # No distribution anywhere: refused, pointed at `update`.
    @test_throws ArgumentError uncertain(tree; onset_admit = (theta = 2.5,))

    # A `Resolve` node (AbstractOneOf, itself a UnivariateDistribution) also
    # dispatches to the tree-level promotion, not the leaf-construction
    # method — the two never collide because AbstractComposedDistribution is
    # a strict subtype of UnivariateDistribution for this arm.
    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (; death = 0.3)
    )
    ru = uncertain(r; death = (alpha = LogNormal(log(1.5), 0.2),))
    @test has_uncertain(ru)
end

@testitem "uncertain(tree, ...) replaces an already-uncertain parameter" begin
    using Distributions

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
        )
    )

    replaced = uncertain(tree; onset_admit = (alpha = Normal(2.0, 0.5),))
    spec = ComposedDistributions.uncertain_specs(replaced.components[1])
    # Replace semantics, not hyperprior nesting: the new spec is the plain
    # Normal, not a distribution wrapping the old LogNormal.
    @test spec.alpha == Normal(2.0, 0.5)
end
