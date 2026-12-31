# Generic composer tests: construction, scoring, sampling, nesting, and the
# structural / introspection surface. Censoring-free (this package composes any
# `UnivariateDistribution`).

@testitem "Sequential: construction, logpdf, params" begin
    using ComposedDistributions: Sequential
    using Distributions

    s = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    @test length(s) == 2
    @test ComposedDistributions.component_names(s) ==
        (:onset_admit, :admit_death)
    x = [1.5, 0.8]
    @test logpdf(s, x) ≈ logpdf(Gamma(2.0, 1.0), 1.5) +
        logpdf(LogNormal(0.5, 0.4), 0.8)
    @test pdf(s, x) ≈ exp(logpdf(s, x))
    @test params(s) == (
        onset_admit = params(Gamma(2.0, 1.0)),
        admit_death = params(LogNormal(0.5, 0.4)),
    )
    # Positional construction assigns default step names.
    @test ComposedDistributions.component_names(
        Sequential(Gamma(2.0, 1.0), Normal(0.0, 1.0))
    ) == (:step_1, :step_2)
    @test_throws DimensionMismatch logpdf(s, [1.0])
end

@testitem "Parallel: construction, logpdf, per-endpoint moments" begin
    using Distributions

    p = parallel(:admit => Gamma(2.0, 1.0), :notif => LogNormal(1.0, 0.5))
    @test length(p) == 2
    @test event_names(p) == (:origin, :admit, :notif)
    x = [1.2, 2.3]
    @test logpdf(p, x) ≈ logpdf(Gamma(2.0, 1.0), 1.2) +
        logpdf(LogNormal(1.0, 0.5), 2.3)
    m = mean(p)
    @test m isa NamedTuple
    @test m.admit ≈ mean(Gamma(2.0, 1.0))
    @test m.notif ≈ mean(LogNormal(1.0, 0.5))
    v = var(p)
    @test v.admit ≈ var(Gamma(2.0, 1.0))
end

@testitem "Parallel minimum/maximum are per-endpoint NamedTuples" begin
    using Distributions

    p = parallel(:admit => Gamma(2.0, 1.0), :notif => LogNormal(1.0, 0.5))
    lo = minimum(p)
    hi = maximum(p)
    @test lo isa NamedTuple
    @test hi isa NamedTuple
    @test lo == (admit = 0.0, notif = 0.0)
    @test hi == (admit = Inf, notif = Inf)
end

@testitem "minimum/maximum on a collapsible composer error clearly" begin
    using Distributions

    # A `Sequential` (and a `Choose`) have no whole-node support bound; the
    # generic must raise an ArgumentError, not the opaque MethodError about
    # `iterate` from the `Distributions` fallback.
    s = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    @test_throws ArgumentError minimum(s)
    @test_throws ArgumentError maximum(s)
    d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
    @test_throws ArgumentError minimum(d)
    @test_throws ArgumentError maximum(d)
end

@testitem "Sequential overall moments are additive" begin
    using ComposedDistributions: Sequential
    using Distributions

    s = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    @test mean(s) ≈ mean(Gamma(2.0, 1.0)) + mean(LogNormal(0.5, 0.4))
    @test var(s) ≈ var(Gamma(2.0, 1.0)) + var(LogNormal(0.5, 0.4))
    @test std(s) ≈ sqrt(var(s))
end

@testitem "Resolve: mixture marginal, moments, residual prob" begin
    using Distributions

    cfr = 0.3
    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = cfr, disch = 1 - cfr)
    )
    mix = MixtureModel([Gamma(1.5, 1.0), Gamma(2.0, 1.5)], [cfr, 1 - cfr])
    @test mean(r) ≈ mean(mix)
    @test @inferred(minimum(r)) == 0.0
    @test @inferred(maximum(r)) == Inf
    @test logpdf(r, 2.0) ≈ logpdf(mix, 2.0)
    @test cdf(r, 2.0) ≈ cdf(mix, 2.0)
    @test probs(r) == (death = 0.3, disch = 0.7)
    @test occurrence_probability(r) ≈ 1.0
    # Residual: the last probability may be omitted (a bare delay).
    r2 = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (; death = cfr)
    )
    @test r == r2
    @test_throws ArgumentError resolve(
        :a => Gamma(1.0, 1.0), :b => Gamma(1.0, 1.0); share = (a = 0.9, b = 0.9)
    )
end

@testitem "Resolve: NoEvent branch is a defective marginal" begin
    using Distributions

    r = resolve(
        :event => Gamma(1.5, 1.0), :none => no_event();
        share = (event = 0.4, none = 0.6)
    )
    @test occurrence_probability(r) ≈ 0.4
    # The scalar density is the sub-density of the occurring branch, and the
    # support is that branch's.
    @test logpdf(r, 2.0) ≈ log(0.4) + logpdf(Gamma(1.5, 1.0), 2.0)
    @test minimum(r) == 0.0
    @test maximum(r) == Inf
    @test insupport(r, 2.0)
    @test !insupport(r, -1.0)
    # A `MixtureModel` has mass one, so a defective node has no mixture form.
    @test_throws ArgumentError as_mixture(r)
end

@testitem "Resolve: a split with three outcomes compiles at the top level" begin
    using ComposedDistributions, Distributions

    # The top level compiles this line in its own way, which can fail to finish
    # when the same line inside a function is instant.
    node = include_string(
        Module(), """
        using ComposedDistributions, Distributions
        resolve(
            :die => Gamma(2.0, 3.0), :recover => Exponential(4.0),
            :none => no_event(); share = (die = 0.3, recover = 0.45, none = 0.25)
        )
        """
    )
    @test occurrence_probability(node) ≈ 0.75
end

@testitem "Resolve: defective marginal survival" begin
    using Distributions

    r = resolve(
        :event => Gamma(2.0, 1.0), :none => no_event();
        share = (event = 0.6, none = 0.4)
    )

    # `cdf` sums only the occurring branches, so it rises to
    # `occurrence_probability` rather than one.
    @test cdf(r, 3.0) ≈ 0.6 * cdf(Gamma(2.0, 1.0), 3.0)
    @test cdf(r, Inf) ≈ occurrence_probability(r)

    # `ccdf` (the generic `1 - cdf` fallback) flattens at the no-event mass
    # instead of decaying to zero.
    @test ccdf(r, 3.0) ≈ 0.4 + 0.6 * ccdf(Gamma(2.0, 1.0), 3.0)
    @test ccdf(r, Inf) ≈ 0.4

    # `mean` is the conditional-on-occurrence mean of the observed branches,
    # renormalised by `occurrence_probability` (a single occurring branch
    # here, so it equals that branch's own mean).
    @test mean(r) ≈ mean(Gamma(2.0, 1.0))

    # Two occurring branches: the conditional mean is their probability-
    # weighted average, renormalised by the occurrence probability.
    r2 = resolve(
        :a => Gamma(2.0, 1.0), :b => Gamma(5.0, 1.0), :none => no_event();
        share = (a = 0.3, b = 0.3, none = 0.4)
    )
    @test mean(r2) ≈
        (0.3 * mean(Gamma(2.0, 1.0)) + 0.3 * mean(Gamma(5.0, 1.0))) / 0.6

    # A proper node (no no-event branch) is unaffected: `mean`/`cdf` still
    # match the ordinary mixture lowering.
    proper = resolve(
        :a => Gamma(2.0, 1.0), :b => Gamma(1.5, 1.0); share = (a = 0.4, b = 0.6)
    )
    @test mean(proper) ≈ mean(as_mixture(proper))
    @test cdf(proper, 1.0) ≈ cdf(as_mixture(proper), 1.0)

    # A non-terminal node (a composer-valued outcome) stays multivariate:
    # `mean`/`cdf` still reject it, no-event branch or not.
    inner = resolve(
        :a => Gamma(2.0, 1.0), :b => Gamma(1.5, 1.0); share = (a = 0.5, b = 0.5)
    )
    nonterminal = resolve(
        :sub => inner, :c => Gamma(1.0, 1.0); share = (sub = 0.5, c = 0.5)
    )
    @test_throws ArgumentError mean(nonterminal)
    @test_throws ArgumentError cdf(nonterminal, 1.0)

    # No occurring branch at all: the conditional-on-occurrence mean would be
    # a `0/0` division, so it throws rather than silently returning `NaN`.
    never = resolve(
        :a => no_event(), :b => no_event(); share = (a = 0.5, b = 0.5)
    )
    @test occurrence_probability(never) == 0.0
    @test_throws ArgumentError mean(never)
end

@testitem "Choose: whole-tree mean/var/std are ill-defined" begin
    using ComposedDistributions: event
    using Distributions

    ch = choose(:a => Gamma(1.5, 1.0), :b => Gamma(2.0, 1.0))
    # A Choose has no single layout (data-selects the active alternative), so
    # a whole-tree moment is ill-defined; only the chosen alternative's own
    # moment is available.
    @test_throws "mean(::Choose) needs a selection" mean(ch)
    @test_throws "var(::Choose) needs a selection" var(ch)
    @test_throws "std(::Choose) needs a selection" std(ch)
    @test mean(event(ch, :a)) ≈ mean(Gamma(1.5, 1.0))
end

@testitem "Compete: racing hazard marginal, derived win probs, rand" begin
    using Distributions, Random

    c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    # Marginal survival is the product of the survivals.
    t = 5.0
    @test logccdf(c, t) ≈ logccdf(Gamma(2.0, 3.0), t) +
        logccdf(Gamma(3.0, 2.0), t)
    @test ccdf(c, t) ≈ exp(logccdf(c, t))
    @test cdf(c, t) ≈ 1 - ccdf(c, t)
    # Derived winning probabilities sum to one for proper causes.
    wp = probs(c)
    @test sum(values(wp)) ≈ 1.0 atol = 1.0e-3
    # Monte-Carlo winning frequencies match the derived split.
    rng = MersenneTwister(42)
    wins = zeros(Int, 2)
    for _ in 1:20000
        name, _ = rand(rng, c; outcome = true)
        wins[name == :death ? 1 : 2] += 1
    end
    @test wins[1] / 20000 ≈ wp.death atol = 0.02
    @test mean(c) > 0
    @test var(c) >= 0
end

@testitem "Compete: winning probabilities sum to exactly one" begin
    using Distributions

    # Two proper competing risks: exactly one must win, so the derived winning
    # probabilities sum to one. The per-cause Gauss-Legendre quadrature can
    # overshoot (sum ≈ 1.0000322 unnormalised); `probs` rescales the
    # split so the vector is a valid probability vector.
    c = compete(:death => Gamma(1.5, 1.0), :recover => Gamma(2.0, 1.5))
    p = probs(c)
    @test sum(values(p)) ≈ 1.0
    @test sum(values(p)) <= 1.0
    @test occurrence_probability(c) ≈ 1.0
    @test occurrence_probability(c) <= 1.0
end

@testitem "Compete: quadrature window survives a composite/heavy cause" begin
    using Distributions
    using ConvolvedDistributions: GaussLegendre, integrate

    # A high-node single-window reference split for `c` over `[0, hi]`,
    # independent of the production PANELLED path: used to tell a
    # genuinely accurate split from a wrong-but-plausible-shaped one, which
    # `isfinite`/bounds/sum checks alone cannot. Reliable when `hi` itself
    # isn't extreme (below); see `reference_probs_truncated` for when it is.
    function reference_probs(c, hi; n = 65536)
        rule = GaussLegendre(; n = n)
        names = ComposedDistributions.component_names(c)
        vals = ntuple(length(names)) do j
            integrate(
                rule,
                t -> exp(ComposedDistributions._hazard_cause_logpdf(c, j, t)),
                0.0, hi
            )
        end
        return NamedTuple{names}(vals)
    end

    # A single Gauss-Legendre window over the FULL shared window is itself
    # ill-conditioned once that window is extreme (e.g. `Pareto(0.5, 1.0)`'s
    # own `0.9999` quantile is ~1e8): the affine map onto such a wide interval
    # loses enough precision that the "reference" doesn't even converge as `n`
    # grows (checked up to n = 1_048_576, still drifting). Truncating to a
    # much smaller but still-sufficient domain sidesteps that: the race's
    # winning-probability integrand is bounded by whichever cause's own
    # survival is smallest, so once the FASTER cause has essentially resolved
    # the joint survival is already negligible, well before the heavy-tailed
    # cause's own extreme quantiles (this agrees with QuadGK's adaptive
    # quadrature).
    function reference_probs_truncated(c, hi_trunc; n = 65536)
        return reference_probs(c, hi_trunc; n = n)
    end

    # A composite (convolved) cause has no `quantile` method: the shared
    # window falls back to a moment-based (`mean + 10*std`) window instead of
    # raising a `MethodError`. Here that fallback window is modest (~28
    # units), so the panelled quadrature is genuinely accurate, not just
    # crash-free: it matches a 65536-node reference to ~9 decimal places.
    composite = observed_distribution(
        sequential(
            Gamma(2.0, 1.0),
            LogNormal(0.5, 0.4)
        )
    )
    bad = compete(:composite => composite, :b => Gamma(3.0, 2.0))
    p_bad = probs(bad)
    @test all(isfinite, values(p_bad))
    @test all(>=(0.0), values(p_bad))
    @test sum(values(p_bad)) ≈ 1.0 atol = 1.0e-3
    @test occurrence_probability(bad) ≈ 1.0 atol = 1.0e-3
    @test mean(bad) > 0
    @test var(bad) >= 0
    ref_bad = reference_probs(
        bad, ComposedDistributions._hazard_quad_window(bad)
    )
    @test p_bad.composite ≈ ref_bad.composite atol = 1.0e-6
    @test p_bad.b ≈ ref_bad.b atol = 1.0e-6

    # A heavy-tailed cause with an extreme but finite `quantile`:
    # `quantile(Pareto(0.5, 1.0), 0.9999) ≈ 1e8`, and a fixed-64-node
    # single-window rule over a window that wide is badly wrong ((0.0, 0.0)
    # against a converged (≈0.51, ≈0.47)). The quantile-panelled quadrature
    # resolves this: the split is accurate to well inside 1e-2 against an
    # independent truncated-domain reference.
    heavy = Pareto(0.5, 1.0)
    hnode = compete(:heavy => heavy, :b => Gamma(3.0, 2.0))
    p_heavy = probs(hnode)
    @test all(isfinite, values(p_heavy))
    @test all(p -> 0.0 <= p <= 1.0, values(p_heavy))
    @test sum(values(p_heavy)) <= 1.0
    ref_heavy = reference_probs_truncated(hnode, 1.0e4)
    @test p_heavy.heavy ≈ ref_heavy.heavy atol = 1.0e-2
    @test p_heavy.b ≈ ref_heavy.b atol = 1.0e-2

    # An ordinary (non-heavy-tailed) composite cause whose own moment-based
    # fallback window is large: the panelled quadrature resolves this too,
    # including the winner-flip a single-window rule gets wrong (`skewed`
    # loses the race at 64 nodes; it wins once accurate, matching the
    # converged split).
    skewed = observed_distribution(
        sequential(
            LogNormal(0.0, 2.5), LogNormal(0.0, 2.5)
        )
    )
    race = compete(:skewed => skewed, :b => Gamma(3.0, 2.0))
    p_race = probs(race)
    @test all(isfinite, values(p_race))
    @test all(p -> 0.0 <= p <= 1.0, values(p_race))
    @test sum(values(p_race)) <= 1.0
    ref_race = reference_probs(
        race, ComposedDistributions._hazard_quad_window(race)
    )
    @test p_race.skewed ≈ ref_race.skewed atol = 1.0e-2
    @test p_race.skewed > p_race.b  # matches the converged split

    # A mixture of both stays finite and never throws.
    mix = compete(
        :composite => composite, :heavy => heavy, :b => Gamma(3.0, 2.0)
    )
    p_mix = probs(mix)
    @test all(isfinite, values(p_mix))
    @test all(p -> 0.0 <= p <= 1.0, values(p_mix))
    @test sum(values(p_mix)) <= 1.0
end

@testitem "Compete: support floor is the earliest cause (staggered floors)" begin
    using Distributions, Random

    # `:early` can win from t=0; `:late` only starts racing from t=1. The
    # marginal floor (soonest ANY cause can fire) is the EARLIEST cause floor
    # (0.0), not the latest (1.0).
    c = compete(
        :early => Gamma(2.0, 1.0),
        :late => truncated(Gamma(2.0, 1.0); lower = 1.0)
    )
    @test minimum(c) == 0.0
    t = 0.5
    @test insupport(c, t)
    @test pdf(c, t) > 0
    # The derived winning split must match the Monte-Carlo winning
    # frequencies from `rand(c; outcome = true)` (an inverted floor biases
    # the quadrature lower bound used by `probs`, dropping the mass where
    # `:early` wins before `:late`'s clock even starts).
    rng = MersenneTwister(1)
    wins = zeros(Int, 2)
    n = 20000
    for _ in 1:n
        name, _ = rand(rng, c; outcome = true)
        wins[name == :early ? 1 : 2] += 1
    end
    wp = probs(c)
    @test wins[1] / n ≈ wp.early atol = 0.02
    @test wins[2] / n ≈ wp.late atol = 0.02
end

@testitem "Compete rejects a NoEvent branch" begin
    using Distributions

    @test_throws ArgumentError compete(
        :a => Gamma(2.0, 3.0),
        :none => no_event()
    )
end

@testitem "NamedTuple constructor spelling matches the Pairs spelling" begin
    using Distributions

    # A positional NamedTuple `(a = v, …)` lowers to `:a => v, …` Pairs, so the
    # two spellings build identical nodes (field order preserved).
    cfr = 0.3
    @test resolve(
        (death = Gamma(1.5, 1.0), disch = Gamma(2.0, 1.5));
        share = (death = cfr, disch = 1 - cfr)
    ) ==
        resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = cfr, disch = 1 - cfr)
    )
    # The residual (last probability omitted) spelling round-trips too.
    @test resolve(
        (death = Gamma(1.5, 1.0), disch = Gamma(2.0, 1.5));
        share = (; death = cfr)
    ) ==
        resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (; death = cfr)
    )
    @test compete((death = Gamma(2.0, 3.0), recover = Gamma(3.0, 2.0))) ==
        compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    # `choose`'s NamedTuple form keeps `selector` a keyword (not an
    # alternative).
    @test choose(
        (index = Gamma(2.0, 1.0), sourced = Gamma(4.0, 1.5));
        selector = :kind
    ) ==
        choose(
        :index => Gamma(2.0, 1.0), :sourced => Gamma(4.0, 1.5);
        selector = :kind
    )
    # The multi-child composers accept the same spelling.
    @test sequential(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    ) ==
        sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    @test parallel((admit = Gamma(2.0, 1.0), notif = LogNormal(1.0, 0.5))) ==
        parallel(:admit => Gamma(2.0, 1.0), :notif => LogNormal(1.0, 0.5))
end

@testitem "Composers reject duplicate child/branch names" begin
    using ComposedDistributions: Sequential, Parallel, Resolve, Compete
    using Distributions

    # Mirrors Choose's existing "alternative names must be unique" guard:
    # every composer must reject a repeated name, since the whole
    # name-keyed API (event, update, prune, splice, composed_to_table, shared)
    # can only ever reach the first branch with a duplicate name.
    # Each composer's own message is pinned, not just the exception type, so
    # a swapped guard or a reworded message is caught.
    @test_throws "Sequential step names must be unique" sequential(
        :a => Gamma(1.0, 1.0), :a => LogNormal(0.0, 1.0)
    )
    @test_throws "Sequential step names must be unique" Sequential(
        (Gamma(1.0, 1.0), LogNormal(0.0, 1.0)), (:a, :a)
    )
    @test_throws "Parallel branch names must be unique" parallel(
        :a => Gamma(1.0, 1.0), :a => LogNormal(0.0, 1.0)
    )
    @test_throws "Parallel branch names must be unique" Parallel(
        (Gamma(1.0, 1.0), LogNormal(0.0, 1.0)), (:a, :a)
    )
    @test_throws "Resolve outcome names must be unique" resolve(
        :a => Gamma(1.0, 1.0), :a => Gamma(2.0, 1.0); share = (; a = 0.5)
    )
    @test_throws "Resolve outcome names must be unique" Resolve(
        (:a, :a), (Gamma(1.0, 1.0), Gamma(2.0, 1.0)), (0.5, 0.5)
    )
    @test_throws "Compete outcome names must be unique" compete(
        :a => Gamma(1.0, 1.0), :a => LogNormal(0.0, 1.0)
    )
    @test_throws "Compete outcome names must be unique" Compete(
        (:a, :a), (Gamma(1.0, 1.0), LogNormal(0.0, 1.0))
    )
end

@testitem "Zero-arg Sequential()/Parallel() give a friendly ArgumentError" begin
    using ComposedDistributions: Sequential, Parallel
    using Distributions

    # sequential()/parallel() already guard the zero-child case; the bare
    # struct constructors should too, rather than a bare MethodError.
    @test_throws ArgumentError Sequential()
    @test_throws ArgumentError Parallel()
end

@testitem "compose: NamedTuple, table and matrix build equal stacks" begin
    using ComposedDistributions: Parallel
    using Distributions, Random

    nt = (
        r1 = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],
        r2 = [Gamma(1.0, 1.0), Gamma(3.0, 1.0)],
    )
    table = (
        name = [:a, :b, :c, :d],
        dist = [
            Gamma(2.0, 1.0), LogNormal(0.5, 0.4),
            Gamma(1.0, 1.0), Gamma(3.0, 1.0),
        ],
        chain = [1, 1, 2, 2],
    )
    mat = [Gamma(2.0, 1.0) LogNormal(0.5, 0.4); Gamma(1.0, 1.0) Gamma(3.0, 1.0)]
    @test compose(nt) == compose(table) == compose(mat)
    # compose always returns a composer, never a bare leaf; a single-branch
    # Parallel scores, moments and draws like the wrapped leaf alone.
    single = compose((a = Gamma(2.0, 1.0),))
    @test single isa Parallel
    @test logpdf(single, [1.5]) ≈ logpdf(Gamma(2.0, 1.0), 1.5)
    @test mean(single).a ≈ mean(Gamma(2.0, 1.0))
    @test minimum(single).a == minimum(Gamma(2.0, 1.0))
    @test maximum(single).a == maximum(Gamma(2.0, 1.0))
    @test rand(Xoshiro(3), single).a == rand(Xoshiro(3), Gamma(2.0, 1.0))
end

@testitem "compose takes one input: no pairs or shared-origin spelling" begin
    using Distributions

    @test_throws ArgumentError compose(:a => Gamma(2.0, 1.0))
    @test_throws MethodError compose(
        :a => Gamma(2.0, 1.0), :b => Gamma(1.0, 1.0)
    )
    @test_throws MethodError compose(Gamma(2.0, 1.0); a = Gamma(1.0, 1.0))
    @test_throws ArgumentError compose(Gamma(2.0, 1.0))
    @test_throws MethodError compose()
end

@testitem "compose: table compete/share column builds a Resolve" begin
    using ComposedDistributions: Resolve
    using ComposedDistributions: event
    using Distributions

    table = (
        name = [:death, :disch, :onset],
        dist = [Gamma(1.5, 1.0), Gamma(2.0, 1.5), Gamma(1.0, 1.0)],
        compete = [1, 1, 0], share = [0.3, 0.7, missing],
    )
    d = compose(table)
    node = event(d, :death)
    @test node isa Resolve
    @test probs(node) == (death = 0.3, disch = 0.7)
end

@testitem "Choose: data-selected disjunction" begin
    using ComposedDistributions: event
    using Distributions

    d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
    @test logpdf(d, 3.0; kind = :short) ≈ logpdf(Gamma(2.0, 1.0), 3.0)
    @test logpdf(d, 3.0; kind = :long) ≈ logpdf(Gamma(5.0, 1.0), 3.0)
    @test_throws ArgumentError logpdf(d, 3.0)
    @test_throws ArgumentError logpdf(d, 3.0; kind = :nope)
    @test event_names(d) == (:short, :long)
    @test event(d, :short) == Gamma(2.0, 1.0)
end

@testitem "Choose: rand/logpdf round-trip contract" begin
    using Distributions, Random
    using ComposedDistributions: Tables

    d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
    rng = MersenneTwister(1)
    draw = rand(rng, d)
    @test draw isa NamedTuple
    @test draw.kind in (:short, :long)
    @test isfinite(logpdf(d, draw))
    @test logpdf(d, draw) ≈ logpdf(d, draw.value; kind = draw.kind)

    # An explicit `kind` still returns the alternative's raw, untagged draw
    # (the in-tree / committed-selection path).
    x = rand(rng, d; kind = :short)
    @test x isa Real

    # A nested composer alternative's draw merges its own labelled fields in
    # directly, rather than wrapping under `:value`.
    nested = choose(
        :index => sequential(
            :a => Gamma(2.0, 1.0),
            :b => LogNormal(0.5, 0.4)
        ),
        :sourced => sequential(
            :a => Gamma(4.0, 1.5),
            :b => LogNormal(0.2, 0.3)
        )
    )
    ndraw = rand(rng, nested)
    @test ndraw isa NamedTuple
    @test !haskey(ndraw, :value)
    @test isfinite(logpdf(nested, ndraw))

    # A vector of tagged records scores per-record via broadcasting.
    draws = [rand(rng, d) for _ in 1:5]
    @test sum(logpdf.(Ref(d), draws)) ≈ sum(logpdf(d, r) for r in draws)

    # A column table of tagged records sums over rows.
    tbl = (kind = [r.kind for r in draws], value = [r.value for r in draws])
    @test Tables.istable(tbl)
    @test logpdf(d, tbl) ≈ sum(logpdf(d, r) for r in draws)

    # Missing/incorrect selector field errors clearly.
    @test_throws ArgumentError logpdf(d, (value = 3.0,))
    @test_throws ArgumentError logpdf(d, (kind = "short", value = 3.0))
end

@testitem "Nesting: child contract and flat rand round-trips logpdf" begin
    using Distributions, Random

    tree = compose(
        (
            path = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],
            other = Gamma(3.0, 1.0),
        )
    )
    @test ComposedDistributions.child_nleaves(tree) == 3
    rng = MersenneTwister(7)
    draw = rand(rng, tree)
    @test draw isa NamedTuple
    # A labelled draw round-trips straight back through logpdf.
    @test logpdf(tree, draw) ≈ logpdf(tree, collect(values(draw)))
end

@testitem "Missing-admitting scoring on Sequential/Parallel" begin
    using Distributions

    # A `missing` value scores the observed prefix and integrates out the
    # unobserved remainder (each unobserved step's own marginal contributes
    # zero log density).
    s = sequential(:first => Gamma(2.0, 1.0), :second => LogNormal(0.5, 0.4))
    @test logpdf(s, (first = 3.2, second = missing)) ≈
        logpdf(Gamma(2.0, 1.0), 3.2)
    @test logpdf(s, (first = missing, second = missing)) == 0.0
    # A fully-observed record still round-trips.
    @test logpdf(s, (first = 3.2, second = 0.6)) ≈
        logpdf(Gamma(2.0, 1.0), 3.2) + logpdf(LogNormal(0.5, 0.4), 0.6)

    p = parallel(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    @test logpdf(p, (a = 3.2, b = missing)) ≈ logpdf(Gamma(2.0, 1.0), 3.2)

    # A `missing` value inside a nested composer step is integrated out at its
    # own leaf, the surrounding steps still scored.
    nested = sequential(
        :inner => sequential(
            :x => Gamma(2.0, 1.0),
            :y => Gamma(1.0, 1.0)
        ),
        :outer => LogNormal(0.5, 0.4)
    )
    draw = rand(nested)
    partial = merge(draw, (inner_y = missing,))
    @test logpdf(nested, partial) ≈
        logpdf(Gamma(2.0, 1.0), draw.inner_x) +
        logpdf(LogNormal(0.5, 0.4), draw.outer)

    # A `missing` value at a `Resolve` child (a collapsed value slot within a
    # `Sequential`) is integrated out like any other leaf.
    node = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    chain = sequential(:onset => Gamma(2.0, 1.0), :resolve_step => node)
    chain_draw = rand(chain)
    chain_partial = merge(chain_draw, (resolve_step = missing,))
    @test logpdf(chain, chain_partial) ≈
        logpdf(Gamma(2.0, 1.0), chain_draw.onset)

    # The flat-vector entry point also admits `missing` directly, and the
    # dimension-mismatch guard still applies.
    @test logpdf(s, [3.2, missing]) ≈ logpdf(Gamma(2.0, 1.0), 3.2)
    @test_throws DimensionMismatch logpdf(s, [1.0, missing, 2.0])
end

@testitem "Introspection: composed_to_table, event_names, event_tree, event" begin
    using ComposedDistributions: event
    using ComposedDistributions: _param_rows
    using Distributions

    tree = compose(
        (
            onset_admit = LogNormal(1.5, 0.4),
            admit_death = Gamma(2.0, 1.0),
        )
    )
    tbl = _param_rows(tree)
    @test tbl.edge == [:onset_admit, :onset_admit, :admit_death, :admit_death]
    @test tbl.param == [:mu, :sigma, :alpha, :theta]
    @test event_names(tree) == (:onset, :admit, :death)
    nested = compose(
        (
            admit_path = compose(
                (
                    onset_admit = Gamma(2.0, 1.0),
                    admit_death = LogNormal(0.5, 0.4),
                )
            ),
            onset_recover = Gamma(3.0, 1.0),
        )
    )
    @test event_tree(nested).admit_path isa NamedTuple
    @test event(nested, :admit_path, :admit_death) == LogNormal(0.5, 0.4)
    @test event(nested, Symbol("admit_path.admit_death")) == LogNormal(0.5, 0.4)
end

@testitem "event: descriptive ArgumentError for an unknown child name" begin
    using ComposedDistributions: event
    using Distributions

    nested = compose(
        (
            admit_path = compose(
                (
                    onset_admit = Gamma(2.0, 1.0),
                    admit_death = LogNormal(0.5, 0.4),
                )
            ),
            onset_recover = Gamma(3.0, 1.0),
        )
    )
    # Mirrors update/prune/splice's "no child named ...; have [...]" style
    # rather than a bare KeyError.
    unknown_child = r"(?=.*:nonexistent)(?=.*:onset_admit)(?=.*:admit_death)"
    @test_throws unknown_child event(nested, :admit_path, :nonexistent)
    @test_throws ArgumentError event(nested, :nope)
    d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
    @test_throws ArgumentError event(d, :nope)
end

@testitem "bare uncertain(tree) marks every free parameter no_prior()" begin
    using Distributions

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    everything = uncertain(tree)
    @test has_uncertain(everything)
    tbl = composed_to_table(everything)
    param_idx = tbl.role .== :param
    # ComposedDistributions guesses no prior: every row fixed in `tree` is
    # the no_prior() marker, not a real distribution.
    @test all(==(no_prior()), tbl.prior[param_idx])
    @test ComposedDistributions.flat_dimension(everything) ==
        count(param_idx)

    # A parameter already carrying a real prior is left untouched; only the
    # rest is marked.
    partial = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    promoted = uncertain(partial)
    ptbl = composed_to_table(promoted)
    pparam_idx = ptbl.role .== :param
    alpha_idx = findfirst(==(:alpha), ptbl.param[pparam_idx])
    @test ptbl.prior[pparam_idx][alpha_idx] == LogNormal(log(2.0), 0.2)
    @test count(==(no_prior()), ptbl.prior[pparam_idx]) == 3

    # A fully already-uncertain tree: bare uncertain(tree) is a no-op.
    @test uncertain(promoted) == promoted
end

@testitem "Composer show is compact; inspect gives detail" begin
    using ComposedDistributions: Parallel
    using ComposedDistributions: inspect
    using Distributions

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.500001, 0.4),
        )
    )

    out = sprint(show, MIME"text/plain"(), tree)
    det = sprint(inspect, tree)

    @test occursin("Parallel (2 branches)", out)
    @test occursin("Gamma", out)

    # `inspect` walks the SAME tree as `show`, but prints each leaf's full
    # `text/plain` detail on its own line(s) rather than inline, so it is
    # strictly longer.
    @test occursin("Parallel (2 branches)", det)
    @test occursin("onset_admit", det)
    @test occursin("admit_death", det)
    @test occursin("0.500001", det)
    @test count(==('\n'), det) > count(==('\n'), out)

    # `inspect(d)` (no `io`) writes to stdout and returns nothing.
    @test inspect(tree) === nothing
end

@testitem "Composer show: a censored leaf labels on one line" begin
    using Distributions

    tree = compose(
        (
            onset_report = truncated(Gamma(1.5, 1.0); upper = 21.0),
            onset_referral = censored(Gamma(1.0, 2.0); upper = 14.0),
            onset_both = censored(Gamma(1.0, 2.0); lower = 1.0, upper = 14.0),
        )
    )
    lines = split(rstrip(sprint(show, MIME"text/plain"(), tree), '\n'), '\n')

    # Upstream gives `Censored` only a multi-line struct dump, which would
    # break out of the tree; it labels like its `Truncated` sibling instead.
    @test length(lines) == 4
    @test !any(isempty, lines)
    referral = only(filter(l -> occursin("onset_referral", l), lines))
    @test occursin("Censored(", referral)
    @test occursin("upper=14.0)", referral)
    both = only(filter(l -> occursin("onset_both", l), lines))
    @test occursin("lower=1.0, upper=14.0)", both)
end

@testitem "Composer show: a multi-line leaf keeps the tree prefix" begin
    using Distributions

    # A foreign leaf whose `show(io, leaf)` spans multiple lines keeps the
    # tree prefix on every continuation line rather than breaking out of the
    # tree. Use a local multi-line stub rather than relying on a specific
    # Distributions.jl type staying multi-line across releases.
    struct _MultiLineLeaf <: Distributions.ContinuousUnivariateDistribution end
    Base.show(io::IO, ::_MultiLineLeaf) = print(
        io, "MultiLineLeaf(\n  a = 1,\n  b = 2\n)"
    )

    tree = compose((mixed = _MultiLineLeaf(), plain = Gamma(2.0, 1.0)))
    lines = split(rstrip(sprint(show, MIME"text/plain"(), tree), '\n'), '\n')

    @test length(lines) > 3
    @test !any(isempty, lines)
    @test all(
        l -> startswith(l, "├─ ") || startswith(l, "└─ ") ||
            startswith(l, "│  ") || startswith(l, "   "),
        lines[2:end]
    )
end

@testitem "update: replace parameters from a nested NamedTuple" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    tree2 = update(
        tree, (
            onset_admit = (alpha = 3.0, theta = 1.5),
            admit_death = (mu = 0.7, sigma = 0.5),
        )
    )
    @test event(tree2, :onset_admit) == Gamma(3.0, 1.5)
    @test event(tree2, :admit_death) == LogNormal(0.7, 0.5)
end

@testitem "moments of a chain ending in a split with no event" begin
    using Distributions, ForwardDiff

    split = resolve(:x => Gamma(2.0), :none => no_event(); share = (; x = 0.3))
    chain = sequential(:a => Gamma(3.0), :b => split)
    # Given that the outcome occurs, as for the split alone.
    @test mean(chain) ≈ 3.0 + mean(split) ≈ 5.0
    @test var(chain) ≈ 3.0 + var(split) ≈ 5.0

    two(θ) = parallel(:a => Gamma(θ, 1.5), :b => LogNormal(1.0, 0.5))
    @test ForwardDiff.derivative(θ -> mean(two(θ)).a, 2.0) ≈ 1.5
    @test ForwardDiff.derivative(θ -> var(two(θ)).a, 2.0) ≈ 2.25
    mix(θ) = var(
        resolve(
            :a => Gamma(θ), :b => Gamma(2.0); share = (a = 0.5, b = 0.5)
        )
    )
    # `θ/2 + 1 + (θ - 2)^2 / 4`
    @test ForwardDiff.derivative(mix, 3.0) ≈ 1.0
end

@testitem "structural edits: update node, prune, splice" begin
    using ComposedDistributions: Sequential
    using ComposedDistributions: event, prune, splice
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    # Node replace keeps shape.
    t2 = update(tree, :admit_death => Gamma(3.0, 1.5))
    @test event(t2, :admit_death) == Gamma(3.0, 1.5)
    # Prune drops a Resolve arm and renormalises.
    node = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5),
        :transfer => Gamma(1.0, 1.0);
        share = (death = 0.3, disch = 0.5, transfer = 0.2)
    )
    pruned = event(prune(compose((res = node,)), :res, :transfer), :res)
    @test sum(pruned.share) ≈ 1.0
    @test length(ComposedDistributions.component_names(pruned)) == 2
    # Splice inserts an after step.
    sp = splice(tree, :admit_death; after = :report => Gamma(1.0, 2.0))
    @test event(sp, :admit_death) isa Sequential
end

@testitem "structural edits: prune keeps priors and rules" begin
    using ComposedDistributions: component_names, prune
    using Distributions

    node = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5),
        :transfer => Gamma(1.0, 1.0);
        share = (death = 0.3, disch = 0.5, transfer = 0.2)
    )
    node = uncertain(node; share = Dirichlet([2.0, 3.0, 4.0]))
    pruned = prune(node, :disch)
    @test pruned.share_prior == Dirichlet([2.0, 4.0])

    byage = choose(
        :old => (Gamma(4.0, 1.0), x -> x.age > 65),
        :child => (Gamma(3.0, 1.0), x -> x.age < 18),
        :other => Gamma(2.0, 1.0)
    )
    pruned = prune(byage, :old)
    @test component_names(pruned) == (:child, :other)
    @test instantiate(pruned; age = 10) == Gamma(3.0, 1.0)
    @test instantiate(pruned; age = 70) == Gamma(2.0, 1.0)
    @test_throws "cannot be dropped" prune(byage, :other)
end

@testitem "structural edits: prune/splice boundary guards" begin
    using ComposedDistributions: Parallel, Resolve, Choose
    using ComposedDistributions: prune, splice
    using Distributions

    # A Sequential/Parallel can't be pruned down to zero children.
    single = compose((only = Gamma(2.0, 1.0),))
    @test_throws "Parallel needs at least one remaining child" prune(
        single, :only
    )

    # A Resolve/Choose can't be pruned below two remaining outcomes.
    two_arm = resolve(
        :a => Gamma(1.5, 1.0), :b => Gamma(2.0, 1.0); share = (a = 0.4, b = 0.6)
    )
    @test_throws "Resolve needs at least two remaining outcomes" prune(
        compose((res = two_arm,)), :res, :a
    )
    two_alt = choose(:a => Gamma(1.5, 1.0), :b => Gamma(2.0, 1.0))
    @test_throws "Choose needs at least two remaining alternatives" prune(
        compose((ch = two_alt,)), :ch, :a
    )

    # Pruning a path that bottoms out at a leaf (not a composer) has no child
    # to drop.
    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    @test_throws "has no child to drop" prune(tree, :onset_admit, :bogus)

    # prune/splice both reject an empty path.
    @test_throws "prune needs a non-empty path" prune(tree, ())
    @test_throws "splice needs a non-empty path" splice(
        tree, (); after = :x => Gamma(1.0, 1.0)
    )

    # splice needs at least one of before/after.
    @test_throws "splice needs a `before` and/or `after` step" splice(
        tree, :admit_death
    )
end

@testitem "structural edits through a nested Compete: update, prune, tie" begin
    using ComposedDistributions: event, prune, tie
    using ComposedDistributions: update
    using Distributions

    node = compete(
        :immediate => Gamma(2.0, 1.0),
        :delayed => resolve(
            :a => Gamma(1.5, 1.0), :b => Gamma(2.0, 1.5),
            :c => Gamma(1.0, 1.0); share = (a = 0.3, b = 0.5, c = 0.2)
        )
    )
    tree = compose((path = node, other = Gamma(3.0, 1.0)))

    # update descends through the Compete to replace a cause's leaf.
    t2 = update(tree, (:path, :immediate) => Gamma(4.0, 2.0))
    @test event(t2, :path, :immediate) == Gamma(4.0, 2.0)

    # prune descends through the Compete into a nested Resolve cause.
    pruned = event(prune(tree, :path, :delayed, :c), :path, :delayed)
    @test length(ComposedDistributions.component_names(pruned)) == 2
    @test sum(pruned.share) ≈ 1.0

    # tie descends through the Compete to tag a leaf as shared.
    tied = tie(tree, (:path, :immediate), :other; name = :g)
    @test :g in composed_to_table(tied).edge
    @test logpdf(event(tied, :path, :immediate), 1.5) ≈
        logpdf(Gamma(2.0, 1.0), 1.5)
end

@testitem "rand(::Resolve; outcome): resolved name and delay, or missing" begin
    using Distributions, Random

    r = resolve(
        :event => Gamma(1.5, 1.0), :none => no_event();
        share = (event = 0.4, none = 0.6)
    )
    rng = MersenneTwister(3)
    seen = Set{Symbol}()
    for _ in 1:200
        name, time = rand(rng, r; outcome = true)
        push!(seen, name)
        name == :none ? (@test time === missing) : (@test time isa Real)
    end
    @test seen == Set([:event, :none])
    # The keyword-free draw still returns the full named event record, not the
    # compact pair.
    rec = rand(rng, r)
    @test rec isa NamedTuple
    @test keys(rec) == (:origin, :event, :none)
    # The default-RNG keyword form returns the same `(name, time)` pair shape.
    pair = rand(r; outcome = true)
    @test pair isa Tuple && pair[1] isa Symbol
    @test pair[2] isa Real || pair[2] === missing
end

@testitem "one_of rand returns a named event record" begin
    using Distributions, Random
    import ComposedDistributions: _one_of_marginal_rand, event_names, as_mixture

    # Resolve: a bare rand draws the fired outcome's event record, keyed by the
    # flat event names, origin at slot 1, the fired outcome present, the rest
    # missing; it round-trips as `log p_i + logpdf(delay_i, t)`.
    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    rng = MersenneTwister(1)
    rec = rand(rng, r)
    @test rec isa NamedTuple
    @test keys(rec) == event_names(r) == (:origin, :death, :disch)
    @test rec.origin == 0.0
    present = filter(n -> rec[n] !== missing, (:death, :disch))
    @test length(present) == 1
    i = present[1] == :death ? 1 : 2
    gap = rec[present[1]]
    @test logpdf(r, rec) ≈ log(probs(r)[present[1]]) +
        logpdf(r.delays[i], gap)
    # The scalar marginal accessor and `as_mixture` still give a bare time.
    @test _one_of_marginal_rand(MersenneTwister(2), r) isa Real
    @test rand(MersenneTwister(2), as_mixture(r)) isa Real
    # The count form draws a vector of records that scores as the row sum.
    recs = rand(MersenneTwister(4), r, 6)
    @test recs isa Vector && length(recs) == 6
    @test logpdf(r, recs) ≈ sum(logpdf(r, x) for x in recs)

    # Compete: the record names the winning cause; it round-trips as the
    # cause-resolved sub-density (no share term).
    c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    crec = rand(MersenneTwister(5), c)
    @test keys(crec) == (:origin, :death, :recover)
    @test crec.origin == 0.0
    win = filter(n -> crec[n] !== missing, (:death, :recover))[1]
    j = win == :death ? 1 : 2
    t = crec[win]
    @test logpdf(c, crec) ≈
        logpdf(c.delays[j], t) +
        sum(logccdf(c.delays[k], t) for k in 1:2 if k != j)
    @test _one_of_marginal_rand(MersenneTwister(6), c) isa Real
end

@testitem "one_of nested in a chain records its outcome" begin
    using Distributions, Random

    # A nested one_of child's draw records which outcome occurred, keyed by the
    # outcomes without the node's origin.
    seq = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_out => resolve(
            :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
            share = (; death = 0.4)
        )
    )
    draw = rand(MersenneTwister(1), seq)
    @test draw isa NamedTuple
    @test keys(draw.admit_out) == (:death, :disch)
    @test count(!ismissing, values(draw.admit_out)) == 1
    @test isfinite(logpdf(seq, draw))
end

@testitem "a race of a fork: clear rand error, structural edits still work" begin
    using ComposedDistributions: event
    using Distributions, Random
    using ComposedDistributions: update
    import ComposedDistributions: _is_nonterminal

    # A non-terminal one_of: an outcome payload is itself a subtree, so the node
    # spans several event slots rather than collapsing to one scalar marginal.
    onward = parallel(:icu => Gamma(1.2, 1.0), :death => Gamma(1.5, 1.0))
    nonterminal = compete(:delayed => onward, :immediate => Gamma(2.0, 1.5))
    @test _is_nonterminal(nonterminal)

    # Composition stays permissive: the tree builds, and the structural verbs
    # (which walk by name, never touching the flat value vector) work on it.
    tree = compose((path = nonterminal, other = Gamma(3.0, 1.0)))
    @test event(
        update(tree, (:path, :immediate) => Gamma(4.0, 2.0)),
        :path, :immediate
    ) == Gamma(4.0, 2.0)

    # But a draw is refused, naming the outcome.
    @test_throws ":delayed of this `compete`" rand(Xoshiro(1), tree)

    # A terminal (leaf-outcome) one_of nested in a chain still samples fine.
    terminal = sequential(
        :onset => Gamma(2.0, 1.0),
        :out => resolve(
            :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
            share = (; death = 0.4)
        )
    )
    @test rand(Xoshiro(1), terminal) isa NamedTuple
end

@testitem "the parameter-only walk is a 5-column table with a thin hook" begin
    using ComposedDistributions: _param_rows
    using Distributions
    import ComposedDistributions: extra_leaf_params, leaf_param_names

    d = compose((onset = Gamma(2.0, 1.0), report = LogNormal(0.5, 0.4)))
    tbl = _param_rows(d)
    @test Tuple(propertynames(tbl)) == (:edge, :param, :value, :support, :prior)
    # No modifier owns an extra parameter here, so the extra-parameter hook is
    # empty and no `:thin` row appears (the table matches the plain per-param
    # inventory).
    leaf = Gamma(2.0, 1.0)
    @test extra_leaf_params(leaf) == (;)
    @test :thin ∉ leaf_param_names(leaf)
    @test :thin ∉ tbl.param
end

@testitem "composed_to_table guards a leaf with vector parameters" begin
    using Distributions

    # A Categorical leaf's own parameter is a probability Vector, not a
    # scalar; composing and scoring it stays fine, only the table walk (which
    # emits one scalar row per parameter) is undefined for it.
    tree = compose(
        (
            onset_admit = Categorical([0.3, 0.3, 0.4]),
            admit_death = Gamma(2.0, 1.0),
        )
    )
    @test logpdf(tree, [1, 1.5]) isa Real
    msg = r"(?=.*Categorical)(?=.*scalar)"
    @test_throws msg composed_to_table(tree)
end

@testitem "equality: structural for chains, name-sensitive for Resolve" begin
    using ComposedDistributions: Sequential
    using Distributions

    a = Sequential((Gamma(2.0, 1.0), Normal(0.0, 1.0)), (:x, :y))
    b = Sequential((Gamma(2.0, 1.0), Normal(0.0, 1.0)), (:p, :q))
    @test a == b               # names are metadata, ignored
    @test hash(a) == hash(b)
    r1 = resolve(
        :death => Gamma(1.0, 1.0), :disch => Gamma(1.0, 1.0);
        share = (; death = 0.5)
    )
    r2 = resolve(
        :die => Gamma(1.0, 1.0), :out => Gamma(1.0, 1.0); share = (; die = 0.5)
    )
    @test r1 != r2             # outcome names are intrinsic
    c = compete(:death => Gamma(1.0, 1.0), :disch => Gamma(1.0, 1.0))
    @test r1 != c
end

@testitem "type-parameterised names: accessors and runtime-Vector names" begin
    using ComposedDistributions: Sequential, Parallel, Resolve, Compete, Choose
    using ComposedDistributions: pool
    using Distributions
    import ComposedDistributions: component_names, shared_tag, pool_group,
        pool_noncentred, rewrap_leaf

    # Names built from a runtime `Vector{Symbol}` (not a tuple literal, e.g. a
    # data-driven column list) instantiate the same type-parameterised struct
    # as the literal-tuple form, so the two are `==` and share the accessor.
    names_vec = [:onset, :admit]
    s_vec = Sequential(
        (Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), Tuple(names_vec)
    )
    s_lit = Sequential(
        (Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (:onset, :admit)
    )
    @test component_names(s_vec) == (:onset, :admit)
    @test s_vec == s_lit
    @test typeof(s_vec) == typeof(s_lit)

    p_vec = Parallel((Gamma(2.0, 1.0), Gamma(1.0, 1.0)), Tuple([:a, :b]))
    @test component_names(p_vec) == (:a, :b)

    ch_vec = Choose(
        Tuple([:i, :s]), (Gamma(2.0, 1.0), Gamma(1.0, 1.0)),
        :kind
    )
    @test component_names(ch_vec) == (:i, :s)

    r_vec = Resolve(
        Tuple([:death, :disch]),
        (Gamma(1.5, 1.0), Gamma(2.0, 1.5)), (0.3, 0.7)
    )
    @test component_names(r_vec) == (:death, :disch)

    c_vec = Compete(
        Tuple([:death, :recover]),
        (Gamma(2.0, 3.0), Gamma(3.0, 2.0))
    )
    @test component_names(c_vec) == (:death, :recover)

    # The Shared tag and Pool group/noncentred accessors round-trip through
    # the type parameter the same way, including a runtime (non-literal)
    # Symbol value.
    tag = Symbol("inc_", 1)
    tagged = shared(tag, Gamma(2.0, 1.0))
    @test shared_tag(tagged) == tag
    @test shared_tag(rewrap_leaf(tagged, Gamma(3.0, 1.0))) == tag

    group = Symbol("district_", 1)
    spec = pool(group)
    @test pool_group(spec) == group
    @test pool_noncentred(spec)
end

@testitem "Shared / tie: one free parameter across branches" begin
    using ComposedDistributions: tie
    using ComposedDistributions: _param_rows
    using Distributions

    inc = shared(:inc, Gamma(2.0, 1.0))
    @test ComposedDistributions.shared_tag(inc) == :inc
    @test logpdf(inc, 1.5) ≈ logpdf(Gamma(2.0, 1.0), 1.5)  # transparent
    d = compose((a = Gamma(2.0, 1.0), b = Gamma(2.0, 1.0)))
    tied = tie(d, :a, :b; name = :g)
    # The tied leaves are inventoried once under the tag.
    @test unique(_param_rows(tied).edge) == [:g]
end

@testitem "observed_distribution / convolve interop" begin
    using ComposedDistributions: Sequential, Parallel
    using Distributions
    using ConvolvedDistributions: ConvolvedDistributions, convolved,
        Difference, difference, product, Product,
        Convolved, AnalyticalSolver, NumericSolver,
        GaussLegendre, integrate, gl_integrate,
        AbstractSolverMethod

    s = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    od = observed_distribution(s)
    @test od isa Convolved
    # The chain collapses to the convolution of its steps.
    cv = convolved(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    @test cdf(od, 5.0) ≈ cdf(cv, 5.0)
    # convolved accepts the chain directly (issue #7).
    @test cdf(convolved(s), 5.0) ≈ cdf(cv, 5.0)
    # A chain with a Parallel step cannot collapse.
    @test_throws ArgumentError observed_distribution(
        Sequential(Gamma(1.0, 1.0), Parallel(Gamma(1.0, 1.0), Gamma(1.0, 1.0)))
    )
end

@testitem "ConvolvedDistributions surface is not re-exported" begin
    using ConvolvedDistributions: ConvolvedDistributions

    # ConvolvedDistributions is its own package boundary with its own `using`.
    # `convolve_series` is not forwarded either (timeseries convolution
    # belongs in ComposableRecurrences.jl).
    @test !Base.isexported(ComposedDistributions, :convolved)
    @test !Base.isexported(ComposedDistributions, :integrate)
    @test !Base.isexported(ComposedDistributions, :gl_integrate)
    @test !Base.isexported(ComposedDistributions, :GaussLegendre)
    @test !Base.isexported(ComposedDistributions, :AbstractSolverMethod)
    @test !Base.isexported(ComposedDistributions, :AnalyticalSolver)
    @test !Base.isexported(ComposedDistributions, :NumericSolver)
    @test !Base.isexported(ComposedDistributions, :Difference)
    # Genuinely gone (not merely unexported): dropped from the internal
    # import entirely since CD never constructs/extends them itself.
    @test !isdefined(ComposedDistributions, :convolve_series)
    @test !isdefined(ComposedDistributions, :gl_integrate)
    @test !isdefined(ComposedDistributions, :AbstractSolverMethod)
    @test !isdefined(ComposedDistributions, :AnalyticalSolver)
    @test !isdefined(ComposedDistributions, :NumericSolver)
    @test !isdefined(ConvolvedDistributions, :convolve_series)
end

@testitem "Compete _HazardCauseDelay direct pdf/cdf and support" begin
    using Distributions

    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    d1 = ComposedDistributions._HazardCauseDelay(c, 1)
    d2 = ComposedDistributions._HazardCauseDelay(c, 2)
    @test minimum(d1) == minimum(c)
    @test maximum(d1) == maximum(c)
    @test insupport(d1, 1.0)
    @test !insupport(d1, -0.5)
    @test isfinite(logpdf(d1, 1.0))
    @test pdf(d1, 1.0) ≈ exp(logpdf(d1, 1.0))
    @test cdf(d1, 0.0) == 0.0
    @test 0.0 < cdf(d1, 2.0) < 1.0
    @test cdf(d1, 50.0) + cdf(d2, 50.0) ≈ 1.0 atol = 1.0e-6
end

@testitem "Monte-Carlo: chain rand mean matches analytic mean" begin
    using ComposedDistributions: Sequential
    using Distributions, Random

    s = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    rng = MersenneTwister(11)
    n = 40000
    totals = [
        (d = rand(rng, s); d.step_1 + d.step_2)
            for _ in 1:n
    ]
    @test mean(totals) ≈ mean(s) atol = 0.05
end

@testitem "leaf_ctor: a leaf whose params are not its native ctor args" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions

    # A moment-parameterised leaf: it reports a mean and a standard deviation as
    # its parameters and evaluates through the LogNormal those moments imply.
    # Its family is a type parameter, so the bare `MomentLeaf` UnionAll cannot
    # be called positionally — this is exactly the leaf shape that the
    # hard-coded `Base.typename(typeof(inner)).wrapper` reconstruction could not
    # rebuild.
    struct MomentLeaf{D} <: ContinuousUnivariateDistribution
        vals::Tuple{Float64, Float64}
    end

    function native(d::MomentLeaf{LogNormal})
        mean, sd = d.vals
        s2 = log1p((sd / mean)^2)
        return LogNormal(log(mean) - s2 / 2, sqrt(s2))
    end

    Distributions.params(d::MomentLeaf) = d.vals
    Distributions.logpdf(d::MomentLeaf, x::Real) = logpdf(native(d), x)
    Distributions.cdf(d::MomentLeaf, x::Real) = cdf(native(d), x)
    Distributions.quantile(d::MomentLeaf, q::Real) = quantile(native(d), q)
    Base.minimum(::MomentLeaf) = 0.0
    Base.maximum(::MomentLeaf) = Inf

    # The two coordinate hooks: the moments are the free parameters, and the
    # rebuild closes over the family the value tuple does not carry.
    ComposedDistributions.param_names(::MomentLeaf) = (:mean, :sd)
    function ComposedDistributions.leaf_ctor(::MomentLeaf{D}) where {D}
        return (vals...) -> MomentLeaf{D}((vals[1], vals[2]))
    end

    # The default hook is unchanged for a native family.
    @test ComposedDistributions.leaf_ctor(Gamma(2.0, 1.0)) === Gamma

    # Why the hook is needed: the UnionAll is not positionally callable.
    @test_throws MethodError MomentLeaf(8.0, 2.0)

    leaf = MomentLeaf{LogNormal}((8.0, 2.0))
    tree = sequential(:onset_admit => leaf, :admit_death => Gamma(2.0, 1.0))

    # composed_to_table reports the moments, not the LogNormal's native (mu,
    # sigma).
    tbl = composed_to_table(tree)
    @test :mean in tbl.param
    @test :sd in tbl.param
    @test :mu ∉ tbl.param
    @test :sigma ∉ tbl.param

    # Reconstruction round-trips through the hook (this MethodError'd before):
    # the moment leaf is rebuilt from moment coordinates, the native leaf from
    # its own.
    bumped = update(
        tree, (
            onset_admit = (mean = 10.0, sd = 3.0),
            admit_death = (alpha = 2.0, theta = 1.0),
        )
    )
    @test params(bumped).onset_admit == (10.0, 3.0)
    @test logpdf(bumped, [2.0, 1.5]) ≈
        logpdf(MomentLeaf{LogNormal}((10.0, 3.0)), 2.0) +
        logpdf(Gamma(2.0, 1.0), 1.5)

    # A prior can be placed on a moment, which is the whole point.
    u = uncertain(leaf; mean = LogNormal(2.0, 0.2))
    @test keys(u.specs) == (:mean,)
    # And a native parameter of the implied LogNormal is not a parameter here.
    @test_throws ArgumentError uncertain(leaf; sigma = LogNormal(2.0, 0.2))

    # The hook must be transparent through a wrapper, or the override is
    # bypassed for exactly the leaves that matter: an `uncertain` leaf carrying
    # the prior, and a truncated one. `free_leaf` peels to the moment leaf, so
    # `leaf_ctor` must recurse rather than read the peeled type directly.
    for wrapped in (truncated(leaf; upper = 30.0), u, shared(:m, leaf))
        @test ComposedDistributions.leaf_ctor(wrapped) ===
            ComposedDistributions.leaf_ctor(leaf)
    end

    # And reconstruction really works through those wrappers.
    trunc_tree = sequential(
        :onset_admit => truncated(leaf; upper = 30.0),
        :admit_death => Gamma(2.0, 1.0)
    )
    bumped_trunc = update(
        trunc_tree,
        (
            onset_admit = (mean = 10.0, sd = 3.0),
            admit_death = (alpha = 2.0, theta = 1.0),
        )
    )
    # A truncated leaf reports its inner params followed by its bounds: the
    # moments were rebuilt, and the truncation was re-applied around them.
    @test params(bumped_trunc).onset_admit == (10.0, 3.0, nothing, 30.0)
    @test params(
        ComposedDistributions.free_leaf(
            event(bumped_trunc, :onset_admit)
        )
    ) == (10.0, 3.0)

    # Collapsing the uncertain leaf to a concrete one goes through the same
    # rebuild, in moment coordinates.
    u_tree = sequential(:onset_admit => u, :admit_death => Gamma(2.0, 1.0))
    collapsed = update(
        u_tree, (
            onset_admit = (mean = 9.0, sd = 2.5),
            admit_death = (alpha = 2.0, theta = 1.0),
        )
    )
    @test params(collapsed).onset_admit == (9.0, 2.5)
end

@testitem "get_dist: single-layer peel drives the read-through hooks" begin
    using Distributions, ComposedDistributions

    # A plain leaf's inner is itself, so peeling is the identity.
    gamma = Gamma(2.0, 1.0)
    @test ComposedDistributions._peel(gamma) === gamma
    @test ComposedDistributions.free_leaf(gamma) === gamma
    @test ComposedDistributions.shared_tag(gamma) === nothing
    @test ComposedDistributions.uncertain_specs(gamma) === nothing
    @test ComposedDistributions.extra_leaf_params(gamma) == NamedTuple()

    # A Truncated wrapper peels through the new hook to the (un)truncated inner.
    trunc = truncated(Gamma(2.0, 1.0); upper = 10.0)
    @test ComposedDistributions.free_leaf(trunc) ===
        ComposedDistributions.free_leaf(Gamma(2.0, 1.0))
    @test ComposedDistributions.shared_tag(trunc) === nothing

    # A Shared tag survives the peel via the same generic forward.
    sh = ComposedDistributions.shared(:inc, Gamma(2.0, 1.0))
    @test ComposedDistributions._peel(sh) === Gamma(2.0, 1.0)
    @test ComposedDistributions.shared_tag(sh) === :inc
    @test ComposedDistributions.free_leaf(sh) === Gamma(2.0, 1.0)

    # Nested wrappers peel through every stored layer.
    nested = truncated(
        ComposedDistributions.shared(:x, Gamma(2.0, 1.0));
        upper = 10.0
    )
    @test ComposedDistributions.free_leaf(nested) === Gamma(2.0, 1.0)
    @test ComposedDistributions.shared_tag(nested) === :x
end

@testitem "rebuild_leaf: reconstruction split from tie identity" begin
    using ComposedDistributions: event, tie
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions

    # A family-in-a-type-parameter leaf, `leaf_ctor`'s motivating shape: the
    # bare UnionAll cannot rebuild positionally, since `D` is not implied by
    # the field values. `rebuild_leaf` is an ordinary method with no
    # egal-stability contract, so overriding only it (not `leaf_ctor`) is
    # enough to make the leaf reconstructible.
    struct FamLeaf{D} <: ContinuousUnivariateDistribution
        a::Float64
        b::Float64
    end

    native(d::FamLeaf{Gamma}) = Gamma(d.a, d.b)

    Distributions.params(d::FamLeaf) = (d.a, d.b)
    Distributions.logpdf(d::FamLeaf, x::Real) = logpdf(native(d), x)
    Distributions.cdf(d::FamLeaf, x::Real) = cdf(native(d), x)
    Distributions.quantile(d::FamLeaf, q::Real) = quantile(native(d), q)
    Base.minimum(::FamLeaf) = 0.0
    Base.maximum(::FamLeaf) = Inf

    function ComposedDistributions.rebuild_leaf(
            ::FamLeaf{D},
            vals::Tuple
        ) where {D}
        return FamLeaf{D}(vals[1], vals[2])
    end

    # Why the hook is needed: `D` isn't implied by the field values, so the
    # bare UnionAll cannot be called positionally.
    @test_throws MethodError FamLeaf(2.0, 1.0)

    leaf = FamLeaf{Gamma}(2.0, 1.0)
    tree = sequential(:onset_admit => leaf, :admit_death => Gamma(2.0, 1.0))

    # `update` rebuilds through `rebuild_leaf`, not the default `leaf_ctor`
    # (which would MethodError on the bare UnionAll).
    bumped = update(
        tree,
        (
            onset_admit = (a = 3.0, b = 1.5),
            admit_death = (alpha = 2.0, theta = 1.0),
        )
    )
    @test params(event(bumped, :onset_admit)) == (3.0, 1.5)

    # `reconstruct` composes `unflatten` then `update` (this change touches
    # nothing in codec_gen.jl), so it inherits the same split: an unrelated
    # leaf carries the one estimated parameter, and the fixed `FamLeaf` still
    # has to round-trip through `rebuild_leaf` on every collapse.
    tree2 = sequential(
        :onset_admit => leaf,
        :admit_death => uncertain(
            Gamma(2.0, 1.0);
            alpha = LogNormal(log(2.0), 0.2)
        )
    )
    rebuilt = ComposedDistributions.reconstruct(tree2, [3.0])
    @test params(event(rebuilt, :onset_admit)) == params(leaf)
    @test params(event(rebuilt, :admit_death)) == (3.0, 1.0)

    # `leaf_signature` -- not `leaf_ctor` -- is what `tie` groups by; its
    # default is `(leaf_ctor(leaf), leaf_param_names(leaf))`, so two
    # structurally identical leaves still tie into one group.
    twin = sequential(
        :a => FamLeaf{Gamma}(2.0, 1.0),
        :b => FamLeaf{Gamma}(2.0, 1.0)
    )
    tied = tie(twin, :a, :b; name = :g)
    tied_table = composed_to_table(tied)
    tied_param_edges = tied_table.edge[findall(==(:param), tied_table.role)]
    @test unique(tied_param_edges) == [:g]
end

@testitem "rebuild_leaf and leaf_signature peel wrapper layers" begin
    using ComposedDistributions: event, tie
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions

    # Same family-in-a-type-parameter shape as the sibling testitem, but
    # exercised through `truncated`/`uncertain` wrappers. `_update_leaf` is
    # always called with the OUTER leaf, so `rebuild_leaf`'s default must peel
    # to the leaf that carries the override, rather than re-entering
    # `leaf_ctor`'s (unrelated) default peeling.
    struct WrapFamLeaf{D} <: ContinuousUnivariateDistribution
        a::Float64
        b::Float64
    end

    native(d::WrapFamLeaf{Gamma}) = Gamma(d.a, d.b)

    Distributions.params(d::WrapFamLeaf) = (d.a, d.b)
    Distributions.logpdf(d::WrapFamLeaf, x::Real) = logpdf(native(d), x)
    Distributions.cdf(d::WrapFamLeaf, x::Real) = cdf(native(d), x)
    Distributions.quantile(d::WrapFamLeaf, q::Real) = quantile(native(d), q)
    Base.minimum(::WrapFamLeaf) = 0.0
    Base.maximum(::WrapFamLeaf) = Inf

    function ComposedDistributions.rebuild_leaf(
            ::WrapFamLeaf{D},
            vals::Tuple
        ) where {D}
        return WrapFamLeaf{D}(vals[1], vals[2])
    end

    leaf = WrapFamLeaf{Gamma}(2.0, 1.0)

    # `update` through `truncated`: without peeling, `rebuild_leaf` falls
    # back to `leaf_ctor(leaf)(vals...)`, which re-enters the default
    # `leaf_ctor` recursion and tries to call the bare `WrapFamLeaf`
    # positionally -- a `MethodError`, since `D` is not implied by the values.
    trunc_tree = sequential(
        :onset_admit => truncated(leaf; upper = 10.0),
        :admit_death => Gamma(2.0, 1.0)
    )
    trunc_bumped = update(
        trunc_tree,
        (
            onset_admit = (a = 3.0, b = 1.5),
            admit_death = (alpha = 2.0, theta = 1.0),
        )
    )
    @test params(
        ComposedDistributions.free_leaf(
            event(trunc_bumped, :onset_admit)
        )
    ) == (3.0, 1.5)

    # `reconstruct` on an `uncertain`-wrapped leaf: the fitting path this
    # split exists to unblock.
    unc_tree = sequential(
        :onset_admit => uncertain(
            leaf;
            a = LogNormal(log(2.0), 0.2)
        ),
        :admit_death => Gamma(2.0, 1.0)
    )
    unc_rebuilt = ComposedDistributions.reconstruct(unc_tree, [3.0])
    @test params(event(unc_rebuilt, :onset_admit)) == (3.0, 1.0)

    # `leaf_signature`'s default has the same peel-through requirement: an
    # override on the inner leaf must still be consulted through a wrapper, so
    # a `tie` that is rejected unwrapped is rejected the same way wrapped.
    # The family half is routed through the inner leaf's own signature; the
    # parameter-name half stays the OUTER leaf's `leaf_param_names`, so a
    # modifier wrapper's `extra_leaf_params` names are not silently dropped.
    struct SigLeaf <: ContinuousUnivariateDistribution
        a::Float64
        variant::Symbol
    end
    Distributions.params(d::SigLeaf) = (d.a,)
    Distributions.logpdf(d::SigLeaf, x::Real) = logpdf(Normal(d.a, 1.0), x)
    Distributions.cdf(d::SigLeaf, x::Real) = cdf(Normal(d.a, 1.0), x)
    Distributions.quantile(d::SigLeaf, q::Real) = quantile(Normal(d.a, 1.0), q)
    Base.minimum(::SigLeaf) = -Inf
    Base.maximum(::SigLeaf) = Inf

    # The identity half depends on `variant`, not `a`: two `SigLeaf`s of the
    # same Julia type, with different field values, can still be
    # parameter-incompatible, and the default `(leaf_ctor(leaf),
    # leaf_param_names(leaf))` signature (same type, same names) could not
    # tell them apart. This is the genuine delegation test: if `tie` stopped
    # calling `leaf_signature` (e.g. `_tie_signature` reverted to computing
    # `leaf_ctor`/`leaf_param_names` directly), this override would never be
    # consulted and both calls below would wrongly succeed.
    ComposedDistributions.leaf_signature(d::SigLeaf) = (
        d.variant, ComposedDistributions.leaf_param_names(d),
    )

    bare_tree = sequential(
        :a => SigLeaf(1.0, :left),
        :b => SigLeaf(1.0, :right)
    )
    @test_throws ArgumentError tie(bare_tree, :a, :b; name = :g)

    wrapped_tree = sequential(
        :a => truncated(SigLeaf(1.0, :left); upper = 5.0),
        :b => truncated(SigLeaf(1.0, :right); upper = 5.0)
    )
    @test_throws ArgumentError tie(wrapped_tree, :a, :b; name = :g)
end

@testitem "occurrence_probability: the shared generic on trees" begin
    using Distributions
    import ModifiedDistributions
    using ConvolvedDistributions: ConvolvedDistributions

    # Composed extends ConvolvedDistributions' generic, still exported here.
    @test occurrence_probability ===
        ConvolvedDistributions.occurrence_probability
    @test ConvolvedDistributions.get_dist(shared(:s, Gamma(2.0, 1.0))) ==
        Gamma(2.0, 1.0)
    @test ConvolvedDistributions.get_dist_recursive(
        shared(:s, truncated(Gamma(2.0, 1.0); upper = 10.0))
    ) == Gamma(2.0, 1.0)

    node = resolve(
        :a => Gamma(1.0, 1.0), :none => no_event();
        share = (a = 0.4, none = 0.6)
    )
    @test occurrence_probability(node) ≈ 0.4
    @test occurrence_probability(no_event()) == 0.0
    @test occurrence_probability(shared(:s, node)) ≈ 0.4
    # A branch whose delay is itself defective occurs with its probability
    # times the delay's own occurrence probability.
    gated = ModifiedDistributions.gate(Gamma(2.0, 1.0), 0.0, 3.0)
    q = occurrence_probability(gated)
    @test q < 1
    mixed = resolve(
        :a => gated, :b => Gamma(1.0, 1.0); share = (a = 0.3, b = 0.7)
    )
    @test occurrence_probability(mixed) ≈ 0.3 * q + 0.7
    # Thinned causes are defective, so a race of them may not fire.
    thinned = compete(
        :a => ModifiedDistributions.thin(Gamma(2.0, 1.0), 0.6),
        :b => ModifiedDistributions.thin(Gamma(1.0, 1.0), 0.5)
    )
    @test occurrence_probability(thinned) ≈ 1 - 0.4 * 0.5
    # A chain's terminal event occurs only if every step's does.
    chain = sequential(:a_b => Gamma(2.0, 1.0), :outcome => node)
    @test occurrence_probability(chain) ≈ 0.4
    @test occurrence_probability(Gamma(2.0, 1.0)) == 1.0
    @test_throws ArgumentError occurrence_probability(
        parallel(:a => Gamma(1.0, 1.0), :b => node)
    )
    @test_throws ArgumentError occurrence_probability(
        choose(:a => Gamma(1.0, 1.0), :b => Gamma(2.0, 1.0))
    )
    # An uncertain leaf unwraps to its template, whose occurrence it reports.
    unsure = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
    @test ConvolvedDistributions.get_dist(unsure) == Gamma(2.0, 1.0)
    @test occurrence_probability(unsure) == 1.0
    unsure_node = uncertain(node; share = Dirichlet([1.0, 1.0]))
    @test occurrence_probability(unsure_node) ≈ 0.4
end

@testitem "a tree built from delays of one type infers" begin
    using Distributions

    builders = (
        θ -> sequential(:o_a => Exponential(θ[1]), :a_d => Exponential(θ[2])),
        θ -> sequential((o_a = Exponential(θ[1]), a_d = Exponential(θ[2]))),
        θ -> parallel(:o_a => Exponential(θ[1]), :o_d => Exponential(θ[2])),
        θ -> compose((o_a = Exponential(θ[1]), o_d = Exponential(θ[2]))),
        θ -> choose(:a => Exponential(θ[1]), :d => Exponential(θ[2])),
        θ -> compete(:a => Exponential(θ[1]), :d => Exponential(θ[2])),
    )
    for build in builders
        @test @inferred(build([1.0, 2.0])) == build([1.0, 2.0])
    end
    # So the score of a record in a function of the parameters does too.
    record = (o = 0.0, a = 2.0, d = 5.0, interval = 1.0)
    score(build, θ, record) = logpdf(build(θ), record)
    for build in builders[1:4]
        @test @inferred(score(build, [1.0, 2.0], record)) isa Float64
    end
end

@testitem "sequential/parallel infer a concrete delay tuple" begin
    using ComposedDistributions: Sequential, Parallel
    using Distributions

    # The steps are mapped, not collected through an untyped array, so the
    # delay tuple's type is known to the compiler (Enzyme traces it).
    args = typeof((:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)))
    delays = Tuple{Gamma{Float64}, LogNormal{Float64}}
    @test Base.infer_return_type(sequential, args) <: Sequential{<:Any, delays}
    @test Base.infer_return_type(parallel, args) <: Parallel{<:Any, delays}
end

@testitem "a bug in a delay is not hidden" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: _try_or

    # What a delay cannot give has a stand-in; a mistake in its code does not.
    @test _try_or(() -> std(:not_a_delay), 1.0) == 1.0
    @test _try_or(() -> error("gave up"), 1.0) == 1.0
    @test _try_or(() -> throw(DomainError(1)), 1.0) == 1.0
    @test_throws UndefVarError _try_or(() -> not_defined_anywhere, 1.0)
    @test_throws BoundsError _try_or(() -> [1.0][2], 1.0)
end

@testitem "a vector with missing values scores what was seen" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: _present_type

    tree = parallel(
        :path => sequential(:a => Gamma(2.0, 1.0), :b => Gamma(3.0, 1.0)),
        :c => LogNormal(0.4, 0.5)
    )
    M = Union{Missing, Float64}
    @test (@inferred logpdf(tree, M[1.0, missing, 2.5])) ≈
        logpdf(Gamma(2.0, 1.0), 1.0) + logpdf(LogNormal(0.4, 0.5), 2.5)
    @test logpdf(tree, M[missing, missing, missing]) === 0.0
    @test logpdf(tree, M[1.0, 2.0, 2.5]) ≈ logpdf(tree, [1.0, 2.0, 2.5])

    for T in (Missing, Float64, M, Union{Missing, Int, Float64}, Real, Any)
        @test (@inferred _present_type(T)) == nonmissingtype(T)
    end
end
