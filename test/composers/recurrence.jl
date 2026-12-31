# Acceptance tests for the ComposableRecurrences extension: per-step tree
# kernels driving recurrences, and renewal convolution through a delay chain.

@testitem "recur seam: per-step tree kernels drive a CR convolution" begin
    using ComposableRecurrences: ComposableRecurrences, Convolution, TimeVarying
    using CensoredDistributions
    using Distributions

    # A chain whose onset->admit delay lengthens with calendar time, so the
    # kernel drifts step to step.
    chain = sequential(
        :onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :admit_death => LogNormal(0.5, 0.4)
    )
    series = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0]
    lags = length(series)
    times = (0.0, 5.0, 10.0)

    # A varying tree has no kernel until it is instantiated.
    @test_throws ArgumentError ComposableRecurrences.delay_masses(chain, lags)

    trees = map(t -> instantiate(chain; time = t), times)
    kernels = map(d -> ComposableRecurrences.delay_masses(d, lags), trees)
    @test all(k -> length(k) == lags, kernels)
    @test kernels[1] != kernels[2]
    @test kernels[2] != kernels[3]
    # The resolved delay lengthens, so mass moves to longer lags.
    @test sum(kernels[1][1:3]) > sum(kernels[3][1:3])

    # A tree is a CR delay: each kernel equals the chain of its links.
    for (t, d, k) in zip(times, trees, kernels)
        links = ComposableRecurrences.delay_masses(
            (Gamma(2.0, 1.0 + 0.1 * t), LogNormal(0.5, 0.4)), lags
        )
        @test k ≈ links
        @test Convolution(d; lags)(series) ≈ Convolution(k)(series)
    end

    # The last output of the CR convolution off the last kernel matches the
    # explicit lag sum (lag 0 first).
    g = kernels[end]
    incidence = [1.0, 2.0, 4.0, 7.0, 9.0]
    n = length(incidence)
    manual = sum(g[l + 1] * incidence[end - l] for l in 0:(n - 1))
    @test Convolution(g)(incidence)[end] ≈ manual
    @test manual > 0
end

@testitem "Scenario: renewal convolution through a delay chain" tags = [
    :scenarios,
] begin
    using ComposableRecurrences: ComposableRecurrences, Convolution
    using LoweredDistributions: lower, Expectation
    using CensoredDistributions
    using Distributions

    # Story: an infection series pushed through the onset->admission->death
    # chain to expected downstream counts at each event.
    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
    lags = length(infections)

    # Each delay's kernel reaches its 0.999 quantile by default, so the series
    # matches a fixed-length chain to within that cutoff.
    ops = lower(chain, Expectation)
    @test keys(ops) == (:admit, :death)
    by_event = map(op -> op(infections), ops)
    @test all(s -> length(s) == length(infections), by_event)

    # Each event's series is the chain prefix up to it, one CR link per step.
    admit = Convolution((Gamma(2.0, 1.0),); lags)(infections)
    death = Convolution((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)); lags)(
        infections
    )
    @test by_event.admit ≈ admit
    @test isapprox(by_event.death, death; rtol = 1.0e-3)

    # The tree as a kernel is the single-output case: the terminal event.
    @test isapprox(
        Convolution(chain; lags)(infections), by_event.death; rtol = 1.0e-3
    )

    # Later events receive less mass within the window.
    @test sum(by_event.death) < sum(by_event.admit)
end

@testsnippet RecurrenceTrees begin
    using ComposableRecurrences: ComposableRecurrences, Convolution
    using LoweredDistributions: lower, Expectation
    using CensoredDistributions
    using Distributions

    masses(d, lags) = ComposableRecurrences.delay_masses(d, lags)
    lags = 12
    # A tight cutoff keeps all but a negligible share of each delay's mass,
    # so the first `lags` masses match a fixed-length chain; a delay whose
    # mass ends sooner has zeros after its own kernel.
    expectation(tree; kw...) = lower(tree, Expectation; cutoff = 1.0e-9, kw...)
    kernel(op) = [get(op.kernel, i, 0.0) for i in 1:lags]
end

@testitem "Expectation lowering: keys follow event_names" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    @test keys(expectation(tree)) ==
        Base.tail(event_names(tree))

    # A NamedTuple composes to a Parallel; the inner vector to a chain.
    branched = compose(
        (
            admit_path = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],
            onset_recover = Gamma(3.0, 1.0),
        )
    )
    ops = expectation(branched)
    names = Base.tail(event_names(branched))
    @test keys(ops) == names
    # Each branch starts from the shared origin; the chain accumulates.
    k = map(kernel, values(ops))
    @test k[1] ≈ masses(Gamma(2.0, 1.0), lags)
    @test k[2] ≈ masses((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), lags)
    @test k[3] ≈ masses(Gamma(3.0, 1.0), lags)
end

@testitem "Expectation lowering: Parallel branches after a chain step" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :fork => parallel(
            :admit_death => LogNormal(0.5, 0.4),
            :admit_discharge => Gamma(1.5, 2.0)
        )
    )
    ops = expectation(tree)
    @test keys(ops) == Base.tail(event_names(tree))
    @test kernel(ops.death) ≈
        masses((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), lags)
    @test kernel(ops.discharge) ≈
        masses((Gamma(2.0, 1.0), Gamma(1.5, 2.0)), lags)
    # No single terminal event, so the tree is not one kernel.
    @test_throws ArgumentError masses(tree, lags)
    # And nothing can follow the fork.
    @test_throws ArgumentError expectation(
        sequential(
            :a => parallel(:b => Gamma(1.0, 1.0), :c => Gamma(2.0, 1.0)),
            :d => Gamma(1.0, 1.0)
        )
    )
end

@testitem "Expectation lowering: Resolve weights and NoEvent deficit" setup = [
    RecurrenceTrees,
] begin
    node = resolve(
        :death => Gamma(2.0, 1.0), :discharge => LogNormal(1.0, 0.5),
        :none => no_event(); share = (death = 0.2, discharge = 0.5, none = 0.3)
    )
    tree = sequential(:onset_admit => Gamma(1.5, 1.0), :outcome => node)
    ops = expectation(tree)
    # The no-event outcome has no event and no series.
    @test keys(ops) == (:admit, :death, :discharge)
    @test kernel(ops.death) ≈
        0.2 .* masses((Gamma(1.5, 1.0), Gamma(2.0, 1.0)), lags)
    @test kernel(ops.discharge) ≈
        0.5 .* masses((Gamma(1.5, 1.0), LogNormal(1.0, 0.5)), lags)

    # As a kernel, the outcomes sum, and the deficit is not renormalised.
    total = masses(tree, lags)
    @test total ≈ kernel(ops.death) .+ kernel(ops.discharge)
    @test sum(total) < 0.7

    # For leaf outcomes, the outcome sum equals censoring the marginal.
    leafnode = resolve(
        :death => Gamma(2.0, 1.0), :discharge => LogNormal(1.0, 0.5);
        share = (death = 0.4, discharge = 0.6)
    )
    marginal = masses(as_mixture(leafnode), lags)
    @test masses(leafnode, lags) ≈ marginal
end

@testitem "Expectation lowering: Compete splits by cause" setup = [
    RecurrenceTrees,
] begin
    node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    ops = expectation(node)
    @test keys(ops) == (:death, :recover)
    # The defective per-cause kernels add up to the marginal's kernel.
    @test kernel(ops.death) .+ kernel(ops.recover) ≈ masses(node, lags)
    # Each is its cause-resolved delay, defective (not renormalised).
    cause = ComposedDistributions._HazardCauseDelay(node, 1)
    @test kernel(ops.death) ≈ masses(cause, lags)
    @test sum(kernel(ops.death)) < sum(masses(node, lags))

end

@testitem "Expectation lowering: a race with chains" setup = [
    RecurrenceTrees,
] begin
    # The first steps race, and the winner goes on to its next step.
    first_step, last_step = Gamma(1.0, 1.0), Gamma(2.0, 1.5)
    chain = sequential(:icu => first_step, :death => last_step)
    recover = Gamma(3.0, 2.0)
    race = compete(:icu => first_step, :recover => recover)
    wins = expectation(race)
    after = masses((kernel(wins.icu), last_step), lags)

    # At the root each outcome is keyed by its end.
    root = compete(:worse => chain, :recover => recover)
    ops = expectation(root)
    @test keys(ops) == (:worse, :recover)
    @test kernel(ops.worse) ≈ after
    @test kernel(ops.recover) ≈ kernel(wins.recover)
    @test masses(root, lags) ≈ after .+ kernel(wins.recover)

    # Inside a tree every event has its own, by name.
    onset = Gamma(2.0, 1.0)
    tree = sequential(:onset => onset, :out => root, :after => Exponential(1.0))
    ops = expectation(tree)
    @test keys(ops) == Base.tail(event_names(tree))
    @test kernel(ops.icu) ≈ masses((onset, kernel(wins.icu)), lags)
    @test kernel(ops.death) ≈ masses((onset, after), lags)
    @test kernel(ops.recover) ≈ masses((onset, kernel(wins.recover)), lags)
    @test kernel(ops[end]) ≈
        masses((onset, masses(root, lags), Exponential(1.0)), lags)
    @test masses(tree, lags) ≈ kernel(ops[end])
    lowered(d) = lower(d, Expectation; max_delay = 20, cutoff = nothing)
    @inferred lowered(root)
    @inferred lowered(tree)
    split = resolve(
        :worse => chain, :recover => recover; share = (; worse = 0.3)
    )
    @inferred lowered(
        sequential(:onset => onset, :out => split, :after => Exponential(1.0))
    )

    # Its mass is the chance that the first step wins.
    @test sum(ops.icu.kernel) ≈ probs(race)[1] rtol = 2.0e-3
    @test sum(ops.death.kernel) ≈ probs(race)[1] rtol = 5.0e-3

    # A cause that ends in several places at once gives its own events.
    several = compete(
        :worse => sequential(
            :icu => first_step,
            :both => parallel(:x => last_step, :y => Exponential(1.0))
        ), :recover => recover
    )
    ops = expectation(several)
    @test keys(ops) == (:icu, :x, :y, :recover)
    @test kernel(ops.x) ≈ after

    # A first step that may not happen races as one delay.
    maybe = resolve(
        :yes => first_step, :no => no_event(); share = (; yes = 0.6)
    )
    unsure = compete(:worse => maybe, :recover => recover)
    @test keys(expectation(unsure)) == (:worse, :recover)
    @test_throws "is a split" expectation(
        sequential(:onset => onset, :out => unsure)
    )
    nested = compete(
        :worse => resolve(:a => chain, :b => onset; share = (; a = 0.5)),
        :recover => recover
    )
    @test_throws "a chain that starts with one" expectation(nested)
    @test_throws "a chain that starts with one" masses(nested, lags)
    @test_throws "leaves out" lower(root, Expectation; max_delay = 2)
end

@testitem "Expectation lowering: rejected trees" setup = [RecurrenceTrees] begin
    pick = choose(:a => Gamma(1.0, 1.0), :b => Gamma(2.0, 1.0))
    @test_throws ArgumentError expectation(pick)
    @test_throws ArgumentError masses(pick, lags)

    unsure = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    @test_throws ArgumentError expectation(unsure)
    @test_throws ArgumentError masses(unsure, lags)
    # A bare uncertain leaf is not silently censored as its template.
    @test_throws ArgumentError masses(
        uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)), lags
    )
    @test_throws ArgumentError masses(varying(t -> Gamma(2.0, 1.0 + t)), lags)
    @test_throws ArgumentError masses(no_event(), lags)
end

@testitem "Expectation lowering: shared and discrete leaves" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => shared(:inc, Poisson(2.0)),
        :admit_death => NegativeBinomial(3, 0.5)
    )
    ops = expectation(tree)
    @test kernel(ops.admit) ≈ pdf.(Poisson(2.0), 0:(lags - 1))
    @test kernel(ops.death) ≈
        masses((Poisson(2.0), NegativeBinomial(3, 0.5)), lags)
    @test masses(tree, lags) ≈ kernel(ops.death)
end

@testitem "Expectation lowering: gradients reach leaf and outcome" setup = [
    RecurrenceTrees,
] begin
    using ForwardDiff

    x = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
    function total(θ)
        node = resolve(
            :death => Gamma(θ[1], 1.0), :discharge => LogNormal(θ[2], 0.5);
            share = (death = θ[3], discharge = 1 - θ[3])
        )
        tree = sequential(:onset_admit => Gamma(1.5, 1.0), :outcome => node)
        ops = expectation(tree)
        return sum(ops.death(x)) + 2 * sum(ops.discharge(x))
    end
    θ = [2.0, 1.0, 0.3]
    g = ForwardDiff.gradient(total, θ)
    @test all(isfinite, g)
    @test all(!iszero, g)
    h = 1.0e-6
    fd = map(eachindex(θ)) do i
        e = zeros(length(θ))
        e[i] = h
        (total(θ .+ e) - total(θ .- e)) / (2h)
    end
    @test g ≈ fd rtol = 1.0e-4
end

@testitem "Expectation lowering: event order on a mixed tree" setup = [
    RecurrenceTrees,
] begin
    # A Resolve with a chain outcome and a nested Resolve outcome: the
    # kernels must line up with event_names, not just match in number.
    inner = resolve(
        :z => Gamma(1.0, 1.0), :x => Gamma(2.0, 1.0); share = (z = 0.4, x = 0.6)
    )
    node = resolve(
        :ad => Gamma(1.5, 1.0),
        :chain => sequential(
            :ad_burial => LogNormal(0.5, 0.4),
            :burial_w => Gamma(3.0, 1.0)
        ),
        :later => inner; share = (ad = 0.5, chain = 0.3, later = 0.2)
    )
    tree = sequential(:onset_admit => Gamma(2.0, 1.0), :outcome => node)
    ops = expectation(tree)
    @test keys(ops) == Base.tail(event_names(tree))
    k = Dict(pairs(map(kernel, ops)))
    first_link = Gamma(2.0, 1.0)
    @test k[:admit] ≈ masses(first_link, lags)
    @test k[:ad] ≈ 0.5 .* masses((first_link, Gamma(1.5, 1.0)), lags)
    @test k[:burial] ≈ 0.3 .* masses((first_link, LogNormal(0.5, 0.4)), lags)
    @test k[:z] ≈ 0.2 .* 0.4 .* masses((first_link, Gamma(1.0, 1.0)), lags)
end

@testitem "Expectation lowering: more rejections and edge cases" setup = [
    RecurrenceTrees,
] begin
    using Distributions: Dirichlet

    # A Resolve whose shares carry a prior is uncertain.
    using ComposedDistributions: update
    priored = update(
        resolve(
            :a => Gamma(1.0, 1.0), :b => Gamma(2.0, 1.0);
            share = (a = 0.5, b = 0.5)
        ),
        (share = Dirichlet(2, 1.0),)
    )
    @test_throws ArgumentError expectation(priored)
    @test_throws ArgumentError masses(priored, lags)

    # A nested Choose has no fixed events.
    nested_choose = sequential(
        :a_b => Gamma(1.0, 1.0),
        :pick => choose(:x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0))
    )
    @test_throws ArgumentError expectation(nested_choose)

    # A single delay is not a tree.
    @test_throws ArgumentError expectation(Gamma(2.0, 1.0))

    # A composite Resolve outcome keeps the per-link chain in the kernel.
    node = resolve(
        :a => sequential(:x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0)),
        :b => Gamma(3.0, 1.0); share = (a = 0.4, b = 0.6)
    )
    @test masses(node, lags) ≈
        0.4 .* masses((Gamma(1.0, 1.0), Gamma(2.0, 1.0)), lags) .+
        0.6 .* masses(Gamma(3.0, 1.0), lags)

    # `width` reaches every link.
    chain = sequential(:a_b => Gamma(2.0, 1.0), :b_c => LogNormal(0.5, 0.4))
    ops = expectation(chain; width = 0.5)
    @test kernel(ops.c) ≈ ComposableRecurrences.delay_masses(
        (Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), lags; width = 0.5
    )
end

@testitem "delay_masses on a tree is inferred" setup = [RecurrenceTrees] begin
    chain = sequential(
        :a_b => Gamma(2.0, 1.0),
        :b_c => sequential(:c_d => LogNormal(0.5, 0.4), :d_e => Gamma(1.0, 1.0))
    )
    @inferred masses(chain, lags)
    node = resolve(
        :a => Gamma(1.0, 1.0), :b => Gamma(3.0, 1.0); share = (a = 0.4, b = 0.6)
    )
    @inferred masses(node, lags)
end

@testitem "Expectation lowering: gradients reach Compete cause params" setup = [
    RecurrenceTrees,
] begin
    using ForwardDiff

    function f(θ)
        node = compete(:d => Gamma(θ[1], 3.0), :r => Gamma(3.0, θ[2]))
        return sum(kernel(expectation(node).d))
    end
    θ = [2.0, 2.0]
    g = ForwardDiff.gradient(f, θ)
    h = 1.0e-5
    fd = map(eachindex(θ)) do i
        e = zeros(length(θ))
        e[i] = h
        (f(θ .+ e) - f(θ .- e)) / (2h)
    end
    @test g ≈ fd rtol = 1.0e-4
end

# A stand-in for a leaf with masses of its own (a series scaling whose cdf
# still reaches one): its cdf is the inner delay's, its masses are scaled.
@testsnippet ScaledLeaf begin
    using ComposedDistributions
    using ComposableRecurrences: ComposableRecurrences
    using Distributions
    import Distributions: cdf, logpdf, minimum, maximum, pdf, quantile

    struct ScaledLeaf{D} <: ContinuousUnivariateDistribution
        dist::D
        factor::Float64
    end
    for f in (:cdf, :logpdf, :pdf, :quantile)
        @eval $f(d::ScaledLeaf, x::Real) = $f(d.dist, x)
    end
    minimum(d::ScaledLeaf) = minimum(d.dist)
    maximum(d::ScaledLeaf) = maximum(d.dist)
    function ComposableRecurrences.delay_masses(d::ScaledLeaf, lags; width = 1)
        return d.factor .* ComposableRecurrences.delay_masses(
            d.dist, lags; width
        )
    end
    # Censoring rebuilds the delay from plain parameters.
    function ComposedDistributions.EpiAwareADTools.map_params(
            g::G, d::ScaledLeaf
        ) where {G}
        inner = ComposedDistributions.EpiAwareADTools.map_params(g, d.dist)
        return ScaledLeaf(inner, d.factor)
    end
end

@testitem "Expectation lowering: a leaf's own delay_masses" setup = [
    RecurrenceTrees, ScaledLeaf,
] begin
    leaf = ScaledLeaf(Gamma(2.0, 1.0), 0.3)
    # In a chain or a Resolve outcome, the leaf's own masses are used.
    chain = sequential(:a_b => Gamma(1.0, 1.0), :b_c => leaf)
    ops = expectation(chain)
    @test kernel(ops.c) ≈
        0.3 .* masses((Gamma(1.0, 1.0), Gamma(2.0, 1.0)), lags)
    @test masses(chain, lags) ≈ kernel(ops.c)

    # A race reads only its causes' cdfs, so a cause with masses of its own
    # (shared or not) is rejected rather than silently losing them.
    node = compete(:d => leaf, :r => Gamma(3.0, 2.0))
    @test_throws ArgumentError expectation(node)
    @test_throws ArgumentError masses(node, lags)
    tied = compete(:d => shared(:s, leaf), :r => Gamma(3.0, 2.0))
    @test_throws ArgumentError masses(tied, lags)
end

@testitem "Expectation lowering: a plain Compete, any censoring" setup = [
    RecurrenceTrees,
] begin
    using ComposedDistributions: EpiAwareADTools, _HazardCauseDelay

    # Reported from ModifiedDistributions' tests: with primary censoring built
    # on ConvolvedDistributions, the quadrature window rebuilds each delay
    # from AD-stripped parameters, which needs a method for the race and its
    # cause-resolved delays.
    node = compete(:death => Gamma(2, 1), :recover => Gamma(3, 1))
    ops = expectation(node)
    @test keys(ops) == (:death, :recover)
    @test all(isfinite, kernel(ops.death))
    @test EpiAwareADTools.primal_distribution(node) == node
    shared_cause = compete(:a => shared(:s, Gamma(2, 1)), :b => Gamma(3, 1))
    @test EpiAwareADTools.primal_distribution(shared_cause) == shared_cause
    cause = _HazardCauseDelay(node, 1)
    rebuilt = EpiAwareADTools.primal_distribution(cause)
    @test rebuilt.node == node
    @test rebuilt.cause == 1
    # A finite quadrature window on the race's time axis, at the same
    # fraction of the cause's mass as of the race's.
    p = occurrence_probability(cause)
    @test quantile(cause, 0.5 * p) ≈ quantile(node, 0.5)
    @test isfinite(quantile(cause, 0.99 * p))
end

@testitem "Expectation lowering: a thinned cause" setup = [
    RecurrenceTrees,
] begin
    using ModifiedDistributions

    # A thinned delay is defective: its cdf tops out at the thinning factor, so
    # it races like any other defective cause.
    node = compete(:d => thin(Gamma(2.0, 1.0), 0.6), :r => Gamma(3.0, 2.0))
    ops = expectation(node)
    @test keys(ops) == (:d, :r)
    @test kernel(ops.d) .+ kernel(ops.r) ≈ masses(node, lags)
    @test sum(kernel(ops.d)) < 0.6
end

@testitem "Expectation lowering: a Modified defective cause" setup = [
    RecurrenceTrees,
] begin
    using ModifiedDistributions

    # ModifiedDistributions defines `delay_masses` for its wrappers, but for a
    # defective `gate` they are its censored cdf, so the race accepts it.
    node = compete(
        :d => gate(Exponential(2.0), 0.5, 3.0), :r => Gamma(3.0, 2.0)
    )
    ops = expectation(node)
    @test keys(ops) == (:d, :r)
    # The gate's density jumps at its window edges.
    @test isapprox(
        kernel(ops.d) .+ kernel(ops.r), masses(node, lags); atol = 1.0e-7
    )
    @test sum(kernel(ops.d)) < occurrence_probability(node.delays[1])
end

@testitem "Expectation lowering: each delay sets its own length" setup = [
    RecurrenceTrees,
] begin
    # The default length reaches each delay's 0.999 quantile, and a chain's
    # kernel is as long as its links' full convolution.
    a, b = Gamma(2.0, 1.0), LogNormal(1.0, 0.5)
    chain = sequential(:a_b => a, :b_c => b)
    ops = lower(chain, Expectation)
    na = ceil(Int, quantile(a, 0.999)) + 1
    nb = ceil(Int, quantile(b, 0.999)) + 1
    @test length(ops.b.kernel) == na
    @test length(ops.c.kernel) == na + nb - 1
    @test ops.b.kernel ≈ masses(a, na)
    @test ops.c.kernel ≈ masses((masses(a, na), masses(b, nb)), na + nb - 1)

    # A looser cutoff gives shorter kernels.
    loose = lower(chain, Expectation; cutoff = 0.05)
    @test length(loose.b.kernel) == ceil(Int, quantile(a, 0.95)) + 1

    # A delay with a finite upper bound uses that bound.
    capped = sequential(:a_b => truncated(a; upper = 5.0))
    @test length(lower(capped, Expectation).b.kernel) == 6

    # `width` sets the lag the lengths are counted in.
    @test length(lower(chain, Expectation; width = 0.5).b.kernel) ==
        ceil(Int, quantile(a, 0.999) / 0.5) + 1

    # A count that races a cause is as long as its masses that win, which
    # sum to its share. Its length was read as zero, as the count has no
    # density, which cut its kernel to one lag and its share with it.
    for (count, wait) in (
            (Poisson(3.0), Gamma(2.0, 1.5)), (Poisson(30.0), Gamma(2.0, 40.0)),
        )
        tree = sequential(:a => a, :o => compete(:x => count, :y => wait))
        share = sum(c -> pdf(count, c) * ccdf(wait, c), 0:500)
        # Within the cutoff of each of the two steps.
        @test sum(lower(tree, Expectation).x.kernel) ≈ share atol = 2.0e-3
    end
end

@testitem "Expectation lowering: max_delay fixes the kernel length" setup = [
    RecurrenceTrees,
] begin
    a, b = Gamma(2.0, 1.0), LogNormal(1.5, 1.0)
    chain(a, b) = sequential(:onset_admit => a, :admit_death => b)
    fixed(tree; kw...) = lower(tree, Expectation; cutoff = nothing, kw...)

    # Every event's kernel has `max_delay + 1` lags from lag 0, an event two
    # steps on too, whatever the parameters. With `cutoff = nothing` what lies
    # past them is left out.
    for (a, b) in ((a, b), (Gamma(4.0, 3.0), LogNormal(0.2, 0.3)))
        ops = fixed(chain(a, b); max_delay = 20)
        @test length(ops.admit.kernel) == 21
        @test length(ops.death.kernel) == 21
        @test ops.admit.kernel ≈ masses(a, 21)
        @test ops.death.kernel ≈ masses((a, b), 21)
    end

    # Otherwise an event whose delays put more than `cutoff` past `max_delay`
    # is an error that names both ways out, judged on the whole chain.
    @test_throws r"leaves out 0.079.*larger max_delay.*cutoff = nothing" lower(
        chain(a, b), Expectation; max_delay = 20
    )
    @test lower(chain(a, b), Expectation; max_delay = 20, cutoff = 0.1) isa
        NamedTuple

    # A wide delay is judged by its whole mass, not by a mass on each lag of
    # its own: it has hundreds of millions of them, and the check ran out of
    # memory before it threw.
    wide = LogNormal(5.0, 4.0)
    @test_throws r"through Gamma.* then LogNormal.*leaves out" lower(
        chain(a, wide), Expectation; max_delay = 20
    )
    # Within `cutoff`, with a tail as long.
    long_tail = LogNormal(-130.0, 40.0)
    @test lower(chain(a, long_tail), Expectation; max_delay = 20) isa
        NamedTuple

    short_steps = chain(Gamma(2.0, 4.0), Gamma(2.0, 4.0))
    @test_throws ArgumentError lower(short_steps, Expectation; max_delay = 30)
    @test length(
        lower(chain(a, a), Expectation; max_delay = 30).death.kernel
    ) == 31

    # A delay that ends sooner is padded with zeros.
    short = chain(truncated(a; upper = 5.0), b)
    ops = fixed(short; max_delay = 30)
    @test length(ops.admit.kernel) == 31
    @test all(iszero, ops.admit.kernel[(end - 20):end])

    # The lengths are counted in lags of `width`, up to the first lag at or
    # past `max_delay`, and a ratio that is whole but for rounding is whole.
    n_lags(max_delay, width) =
        length(fixed(chain(a, b); max_delay, width).death.kernel)
    @test n_lags(10, 0.5) == 21
    @test n_lags(10, 3) == 5
    @test n_lags(1.1, 0.1) == 12

    # An outcome of a root one_of, and its race, have the same length.
    split = resolve(
        :death => b, :discharge => a; share = (death = 0.2, discharge = 0.8)
    )
    @test all(op -> length(op.kernel) == 15, fixed(split; max_delay = 14))
    race = compete(:death => b, :discharge => a)
    @test all(op -> length(op.kernel) == 15, fixed(race; max_delay = 14))

    # The result's type is known when it compiles, so a model that lowers a
    # tree at every evaluation infers, as Enzyme needs.
    lowered(tree) = lower(tree, Expectation; max_delay = 20, cutoff = nothing)
    @inferred lowered(chain(a, b))
    @inferred lowered(
        resolve(
            :death => b, :recover => no_event(); share = (; death = 0.2)
        )
    )
    @inferred lowered(race)
    @inferred lowered(
        sequential(:onset_admit => race, :admit_x => Exponential(2.0))
    )
    by(θ) = lowered(chain(Gamma(θ[1], 1.0), LogNormal(θ[2], 0.5)))
    @inferred by([2.0, 1.0])

    # Without `max_delay`, or with an infinite one, each delay takes its own
    # length.
    own = lower(chain(a, b), Expectation).death.kernel
    @test lower(chain(a, b), Expectation; max_delay = Inf).death.kernel ≈ own

    # Bad settings are refused.
    @test_throws ArgumentError lower(chain(a, b), Expectation; cutoff = 0)
    @test_throws ArgumentError lower(chain(a, b), Expectation; cutoff = 1)
    @test_throws ArgumentError lower(chain(a, b), Expectation; width = 0)
    @test_throws ArgumentError lower(
        chain(a, b), Expectation; max_delay = -1
    )
    @test_throws ArgumentError lower(
        chain(a, b), Expectation; max_delay = 10, width = 0
    )
    @test_throws r"cutoff = nothing.*finite max_delay" lower(
        chain(a, b), Expectation; cutoff = nothing
    )
end

@testitem "Expectation lowering: a branching process" setup = [
    RecurrenceTrees,
] begin
    race = compete(:birth => Exponential(4.0), :blocked => Exponential(8.0))
    b = branching(Poisson(2.0), Gamma(2.0, 2.0), race)
    ops = expectation(b)
    @test keys(ops) == (:birth, :seeds, :course)

    # The kernel's sum is R: the mean potential children times the chance
    # each is born before it is blocked.
    k = 2.0 .* expectation(race).birth.kernel
    @test sum(k) ≈ 2.0 * (1 / 4) / (1 / 4 + 1 / 8) rtol = 1.0e-6

    # Growth satisfies Euler-Lotka with the kernel, the relation
    # ReproductionNumber uses between R, the GT and the growth rate.
    y = ops.birth(ones(120); history = [0.0], add = ops.seeds(120))
    ρ = log(y[end] / y[end - 1])
    @test sum(k .* exp.(-ρ .* (0:(length(k) - 1)))) ≈ 1 rtol = 1.0e-6

    # The course is applied to the arrivals.
    n = length(ops.course.kernel)
    @test ops.course.kernel ≈ masses(Gamma(2.0, 2.0), n)

    # A plain child is always born.
    plain = expectation(branching(Poisson(1.3), Gamma(2.0, 1.5)))
    @test keys(plain) == (:birth, :seeds)

    # With `max_delay` the birth kernel and the course have its length.
    fixed = lower(b, Expectation; max_delay = 20)
    # The recurrence holds lags 1 to 20, and lag 0 as its same-day weight,
    # given even when it is zero, so the result's type is known.
    @test length(fixed.birth.kernel.kernel) == 20
    @inferred lower(b, Expectation; max_delay = 20)
    @inferred lower(
        branching(Poisson(1.3), Exponential(2.0)), Expectation;
        max_delay = 20, cutoff = nothing
    )
    @test length(fixed.course.kernel) == 21
end

@testitem "Expectation lowering: branching matches simulated trees" setup = [
    RecurrenceTrees,
] begin
    using Random, Statistics

    b = branching(
        Poisson(2.0),
        compete(:birth => Exponential(4.0), :blocked => Exponential(8.0))
    )
    # The default ancestor is at exactly time 0, which a grid of width w
    # spreads over its first lag; a quarter-day grid keeps that error small.
    w = 0.25
    T = 12
    ops = lower(b, Expectation; width = w)
    steps = round(Int, T / w)
    y = ops.birth(ones(steps); history = [0.0], add = ops.seeds(steps))
    rng = MersenneTwister(11)
    n = 4000
    totals = map(1:n) do _
        tree = rand(rng, b; max_time = T)
        count(c -> c.birth_time < T, tree.individuals)
    end
    se = std(totals) / sqrt(n)
    @test abs(sum(y) - mean(totals)) < 4 * se
end

@testitem "Expectation lowering: ancestors of a branching process" setup = [
    RecurrenceTrees,
] begin
    using Random, Statistics

    seeds(s; kwargs...) = lower(
        branching(Poisson(0.5), Exponential(4.0); seeds = s), Expectation;
        kwargs...
    ).seeds
    @test seeds(nothing)(3) == [1, 0, 0]
    @test seeds([0.0, 2.0, 2.9, 5.0])(4) == [1, 0, 2, 0]
    @test seeds([0.0, 2.0, 2.9]; width = 2)(3) == [1, 2, 0]
    @test_throws "before 0" seeds([-1.0, 2.0])(4)
    # Exponential gaps arrive at a constant rate.
    @test seeds(Exponential(4.0))(20) ≈ fill(1 / 4, 20)
    @test seeds(Exponential(4.0))(1) ≈ [1 / 4]
    @test seeds(Dirac(3.0))(8) ≈ [0, 0, 0, 1, 0, 0, 1, 0]

    gap = Gamma(3.0, 1.0)
    rng = MersenneTwister(4)
    n, days = 20_000, 12
    arrivals = zeros(days, n)
    for i in 1:n
        t = rand(rng, gap)
        while t < days
            arrivals[floor(Int, t) + 1, i] += 1
            t += rand(rng, gap)
        end
    end
    seen = vec(mean(arrivals; dims = 2))
    se = vec(std(arrivals; dims = 2)) ./ sqrt(n)
    fine = reshape(seeds(gap; width = 1 / 8)(8 * days), 8, days)
    @test all(abs.(vec(sum(fine; dims = 1)) .- seen) .< 4 .* se)
end

@testitem "Expectation lowering: branching processes it refuses" setup = [
    RecurrenceTrees,
] begin
    race = compete(:birth => Exponential(4.0), :blocked => Exponential(8.0))
    rate = varying(t -> Exponential(t + 1.0); covariate = :time)
    @test_throws "recurrence's `add`" lower(
        branching(Poisson(2.0), race; seeds = rate), Expectation
    )
    @test_throws "can have either name" lower(
        branching(Poisson(2.0), sequential(:birth => Gamma(2.0, 1.0)), race),
        Expectation
    )

    # A child can read one of its parent's events, and a course none.
    blocker(name) = varying(t -> Exponential(t + 1.0); covariate = name)
    course = sequential(:onset => Gamma(2.0, 1.0), :stay => Exponential(2.0))
    both = compete(
        :birth => Exponential(4.0), :early => blocker(:parent_onset),
        :late => blocker(:parent_stay)
    )
    @test_throws "more than one of its parent's events" lower(
        branching(Poisson(2.0), course, both), Expectation
    )
    @test_throws "draw trees with `rand`" lower(
        branching(
            Poisson(2.0), sequential(:onset => blocker(:parent_onset)), race
        ), Expectation
    )
    early = varying(t -> Normal(t, 1.0); covariate = :parent_onset)
    @test_throws "before its parent's" lower(
        branching(Poisson(2.0), course, early), Expectation
    )

    nameless = branching(
        Poisson(2.0),
        compete(:infect => Exponential(4.0), :blocked => Exponential(8.0))
    )
    @test_throws "`:birth` outcome" lower(nameless, Expectation)
end

@testitem "Expectation lowering: a step after a race or split" setup = [
    RecurrenceTrees,
] begin
    # The step starts from whichever outcome happened, so its kernel is the
    # node's own kernel, the sum over outcomes, convolved with the step.
    split = resolve(
        :c => Gamma(1.0, 1.0), :d => Gamma(2.0, 1.0); share = (c = 0.3, d = 0.7)
    )
    race = compete(:c => Gamma(1.0, 2.0), :d => Gamma(2.0, 1.0))
    for node in (split, race)
        tree = sequential(
            :a_b => Gamma(1.0, 1.0), :o => node, :z => Gamma(1.5, 1.0)
        )
        ops = expectation(tree)
        @test keys(ops) == Base.tail(event_names(tree))
        @test kernel(ops[end]) ≈
            masses((Gamma(1.0, 1.0), masses(node, lags), Gamma(1.5, 1.0)), lags)
        @test masses(tree, lags) ≈ kernel(ops[end])
    end

    # A no-event outcome sends nothing on.
    lost = resolve(
        :c => Gamma(1.0, 1.0), :none => no_event();
        share = (c = 0.4, none = 0.6)
    )
    tree = sequential(:o => lost, :z => Gamma(1.5, 1.0))
    @test sum(expectation(tree)[end].kernel) ≈ 0.4 rtol = 1.0e-6
end

@testitem "Expectation lowering: a root split of trees" setup = [
    RecurrenceTrees,
] begin
    chain = sequential(:x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0))
    root = resolve(
        :death => chain, :recover => Gamma(3.0, 1.0);
        share = (death = 0.2, recover = 0.8)
    )
    ops = expectation(root)
    @test keys(ops) == (:death, :recover)
    two = masses((Gamma(1.0, 1.0), Gamma(2.0, 1.0)), lags)
    @test kernel(ops.death) ≈ 0.2 .* two
    @test kernel(ops.recover) ≈ 0.8 .* masses(Gamma(3.0, 1.0), lags)
    @test kernel(ops.death) .+ kernel(ops.recover) ≈ masses(root, lags)

    # A parallel outcome has no single event, so it gives its own.
    A, B, C = Gamma(1.0, 1.0), Gamma(2.0, 1.0), Gamma(3.0, 1.0)
    branches = parallel(:a => A, :b => B)
    fork = resolve(
        :hosp => sequential(:x => C, :y => branches), :home => C;
        share = (; hosp = 0.3)
    )
    ops = lower(fork, Expectation; max_delay = lags - 1, cutoff = nothing)
    @test keys(ops) == (:x, :a, :b, :home)
    @test kernel(ops.a) ≈ 0.3 .* masses((C, A), lags)
    @test kernel(ops.b) ≈ 0.3 .* masses((C, B), lags)
    @test kernel(ops.home) ≈ 0.7 .* masses(C, lags)
    @inferred lower(fork, Expectation; max_delay = 9, cutoff = nothing)
    @test_throws "more than one event named :a" expectation(
        resolve(:hosp => branches, :a => C; share = (; hosp = 0.3))
    )
end

@testitem "Expectation lowering: a race cause that is a point mass" setup = [
    RecurrenceTrees,
] begin
    using ForwardDiff

    # A point-mass cause at `a`, between days 3 and 4, wins when the Gamma
    # cause has not happened by then. Its start is uniform on day 0, so it
    # lands on day 3 with chance 4 - a and on day 4 with chance a - 3.
    function weighted(a)
        node = compete(:g => Gamma(2.0, 1.1), :p => Dirac(a))
        k = lower(node, Expectation; max_delay = 20).p.kernel
        return sum(k .* (1:length(k)))
    end
    a = 3.2
    g = Gamma(2.0, 1.1)
    days = 4 * (4 - a) + 5 * (a - 3)
    @test weighted(a) ≈ ccdf(g, a) * days
    # So the derivative in `a` is S(a) - f(a) times the weighted days.
    @test ForwardDiff.derivative(weighted, a) ≈ ccdf(g, a) - pdf(g, a) * days
end

@testitem "Expectation lowering: a fixed step off the whole lags" setup = [
    RecurrenceTrees,
] begin
    using ComposedDistributions, ComposableRecurrences, CensoredDistributions
    using Distributions, ForwardDiff
    using LoweredDistributions: lower, Expectation

    tree(at) = sequential(:a_b => Dirac(at), :b_c => LogNormal(0.8, 0.5))
    # A start spread over its day ends on two days.
    split = [0.0, 0.5, 0.5]
    @test lower(tree(1.5), Expectation).b.kernel ≈ split
    @test masses(tree(1.5), 9) ≈ masses((split, LogNormal(0.8, 0.5)), 9)
    whole = lower(tree(2.0), Expectation; max_delay = 4, cutoff = nothing)
    @test whole.b.kernel ≈ [0, 0, 1, 0, 0]
    half = lower(
        tree(1.25), Expectation; max_delay = 2, width = 0.5, cutoff = nothing
    )
    @test half.b.kernel ≈ [0, 0, 0.5, 0.5, 0]
    third(at) = masses(tree(at), 9)[4]
    slope = (third(1.3 + 1.0e-6) - third(1.3)) / 1.0e-6
    @test ForwardDiff.derivative(third, 1.3) ≈ slope rtol = 1.0e-4
end

@testitem "Expectation lowering: a shared delay is censored once" setup = [
    RecurrenceTrees,
] begin
    import ComposableRecurrences
    struct CountedLeaf <: ContinuousUnivariateDistribution
        calls::Ref{Int}
    end
    function ComposableRecurrences.delay_masses(
            d::CountedLeaf, lags; width = 1
        )
        d.calls[] += 1
        return ComposableRecurrences.delay_masses(Gamma(2.0, 1.0), lags; width)
    end

    # Four events are at or past the counted step.
    calls = Ref(0)
    tree = sequential(
        :a_b => CountedLeaf(calls),
        :b_c => resolve(
            :x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0); share = (; x = 0.3)
        ),
        :c_d => Gamma(3.0, 1.0)
    )
    ops = lower(tree, Expectation; max_delay = 30, cutoff = nothing)
    @test calls[] == 1
    links = (Gamma(2.0, 1.0), Gamma(1.0, 1.0))
    @test ops.x.kernel ≈ 0.3 .* masses(links, 31)
end

@testitem "Expectation lowering: race kernels match a direct sum" setup = [
    RecurrenceTrees,
] begin
    G, L, E = Gamma(2.0, 2.0), LogNormal(1.2, 0.5), Exponential(8.0)
    # Each time counts for the two lags it can end on. The points crowd
    # towards the start, where a density can be infinite.
    function direct(causes, j, l, width)
        n, total = 20_000, 0.0
        for side in (0, 1), i in 1:n
            l + side < 1 && continue
            v = (i - 0.5) / n
            y = (l - 1 + side + v^6) * width
            share = side == 0 ? v^6 : 1 - v^6
            waits = prod(ccdf(d, y) for (k, d) in pairs(causes) if k != j)
            total += share * pdf(causes[j], y) * waits * 6 * v^5 * width / n
        end
        return total
    end
    for (causes, width) in (
            ((G, L), 1.0), ((G, L, E), 1.0), ((G, L), 7.0), ((G, L), 0.125),
            ((Gamma(0.4, 2.0), L), 1.0),
            ((Gamma(400.0, 0.01), Gamma(120.0, 0.3)), 1.0),
        )
        names = (:a, :b, :c)[1:length(causes)]
        race = compete(map(=>, names, causes)...)
        ops = lower(
            race, Expectation; max_delay = 5 * width, cutoff = nothing, width
        )
        for j in eachindex(causes), l in 0:5
            mass = direct(causes, j, l, width)
            @test ops[j].kernel[l + 1] ≈ mass atol = 1.0e-6
        end
    end
end

@testitem "Expectation lowering: a child that reads its parent's event" setup = [
    RecurrenceTrees,
] begin
    using ConvolvedDistributions: convolved
    using ModifiedDistributions: affine, thin
    using ForwardDiff: ForwardDiff
    using Random, Statistics

    # The masses of a birth, from the lag-0 weight and the recurrence's kernel.
    n = 40
    function births(course, child)
        b = branching(Dirac(1), course, child)
        # Two lags are enough for the births of one individual to add up.
        ops = @inferred lower(
            b, Expectation; max_delay = n - 1, cutoff = nothing
        )
        return masses(ops.birth)
    end
    function masses(op)
        k = op.kernel.kernel
        # With one ancestor on lag 0, lag 0 holds 1 / (1 - k0) births.
        k0 = 1 - 1 / first(op(ones(1); add = [1.0]))
        return [k0; k]
    end
    race(causes...) = lower(
        compete(causes...), Expectation; max_delay = n - 1, cutoff = nothing
    ).birth.kernel
    agree(a, b) = maximum(abs, a .- b) < 1.0e-6
    at(name) = varying(Dirac; covariate = name, reference = Dirac(Inf))

    # Blocked at the event, a child is a race with the event's own delay.
    G, H = Gamma(2.0, 2.0), Gamma(3.0, 1.5)
    # A mixture of two families whose weights do not depend on the event gives
    # the same mixture of births. Its type does not say what number it scores.
    early(t) = Gamma(2.0, 1.5 + 0.1 * min(t, 5.0))
    mixed = lower(
        branching(
            Dirac(1), H, varying(
                t -> MixtureModel([early(t), LogNormal(1.0, 0.5)], [0.4, 0.6]);
                covariate = :parent_course
            )
        ), Expectation; max_delay = n - 1, cutoff = nothing
    )
    parts = (
        births(H, varying(early; covariate = :parent_course)),
        births(H, LogNormal(1.0, 0.5)),
    )
    @test agree(masses(mixed.birth), 0.4 .* parts[1] .+ 0.6 .* parts[2])
    blocked(B, name) = compete(:birth => B, :blocked => at(name))
    for event in (
                H, LogNormal(1.5, 0.5), Weibull(0.7, 4.0), Dirac(4.3),
                Poisson(3.0),
            ), B in (G, Gamma(0.4, 2.0))
        @test agree(
            births(event, blocked(B, :parent_course)),
            race(:birth => B, :blocked => event)
        )
    end
    @test agree(
        births(H, blocked(Dirac(3.4), :parent_course)),
        race(:birth => Dirac(3.4), :blocked => H)
    )
    # An event that may never happen, one inside a course, and one of a split.
    never = masses(G, n)
    @test agree(
        births(thin(H, 0.7), blocked(G, :parent_course)),
        0.7 .* race(:birth => G, :blocked => H) .+ 0.3 .* never
    )
    split = resolve(:x => H, :y => G; share = (; x = 0.4))
    @test agree(
        births(split, blocked(G, :parent_x)),
        0.4 .* race(:birth => G, :blocked => H) .+ 0.6 .* never
    )
    nested = parallel(
        :a => G, :b => sequential(:c => Gamma(1.0, 1.0), :d => Gamma(2.0, 1.0))
    )
    @test agree(
        births(nested, blocked(G, :parent_b_d)),
        race(:birth => G, :blocked => Gamma(3.0, 1.0))
    )

    # Births that start at the event, or come exactly then.
    from(d) = varying(
        t -> affine(d; shift = t); covariate = :parent_course, reference = d
    )
    for (event, d) in (
            H => Gamma(2.0, 1.0), LogNormal(1.5, 0.5) => Gamma(1.3, 1.0),
        )
        @test agree(
            births(event, from(d)),
            masses(convolved(event, d), n)
        )
    end
    @test agree(
        births(H, at(:parent_course)),
        masses(H, n)
    )
    # An event, or births after it, with a density that is infinite at zero.
    for shape in (0.1, 0.4, 0.9)
        event = Gamma(shape, 1.5)
        @test agree(births(event, at(:parent_course)), masses(event, n))
        @test agree(
            births(event, from(Gamma(2.0, 1.5))),
            masses(Gamma(shape + 2, 1.5), n)
        )
        # Up to 2.5e-5 out when the births' own shape is below about 0.5.
        found = births(event, from(Gamma(0.4, 1.5)))
        total = masses(Gamma(shape + 0.4, 1.5), n)
        @test maximum(abs, found .- total) < 2.0e-5
    end
    # Up to 3e-4 out when nearly all of the event or the births is at its start.
    for a in (0.02, 0.1, 1.0), b in (0.03, 0.1)
        found = births(Gamma(a, 1.5), from(Gamma(b, 1.5)))
        @test maximum(abs, found .- masses(Gamma(a + b, 1.5), n)) < 4.0e-4
    end
    # The derivative in the event's shape, against that of the exact masses.
    after(shape) = births(Gamma(shape, 1.5), from(Gamma(0.5, 1.5)))
    exact(shape) = masses(Gamma(shape + 0.5, 1.5), n)
    slope = (exact(0.4001) .- exact(0.3999)) ./ 0.0002
    @test maximum(abs, ForwardDiff.derivative(after, 0.4) .- slope) < 2.0e-5
    # Births at close to two days after the event.
    two_later = varying(
        t -> Dirac(t + 2); covariate = :parent_course, reference = Dirac(2)
    )
    for event in (Gamma(2.0, 1.5), LogNormal(1.0, 0.5))
        close(s) = Gamma((2 / s)^2, s^2 / 2)
        for s in (0.5, 0.35, 0.1)
            total = masses(convolved(event, close(s)), n)
            @test agree(births(event, from(close(s))), total)
        end
        near = births(event, from(close(0.001)))
        @test agree(near, births(event, two_later))
    end
    @test agree(
        births(Poisson(3.0), at(:parent_course)),
        masses(Poisson(3.0), n)
    )
    @test agree(
        births(thin(H, 0.7), at(:parent_course)), 0.7 .* masses(H, n)
    )

    # Births that start with the event only once it is late enough, or at some
    # other function of it, against an integral over the event's time.
    reads(f) = varying(f; covariate = :parent_course, reference = G)
    shifted(d, start) = reads(t -> affine(d; shift = start(t)))
    late(t) = max(t, 3.0)
    fine = [(k - 0.5) / 200 for k in 1:200]
    function direct(start)
        times = [(k - 0.5) / 100 for k in 1:4000]
        weights = pdf.(H, times) ./ 100
        by(y) = sum(w * cdf(G, y - start(c)) for (c, w) in zip(times, weights))
        totals = [sum(by.(l .- fine)) / 200 for l in 1:n]
        return diff([0.0; totals])
    end
    for (start, within) in (late => 1.0e-4, (t -> t / 2) => 2.0e-4)
        found = births(H, shifted(G, start))
        @test maximum(abs, found .- direct(start)) < within
    end
    # At a fixed time they have to move with it, at each of its times.
    for f in (t -> Dirac(late(t) + 1), t -> Dirac(t < 3 ? 3.0 : t)),
            event in (H, Poisson(3.0))
        @test_throws "move one for one" births(event, reads(f))
    end
    @test_throws "move one for one" births(
        thin(H, 0.7), reads(t -> Dirac(isfinite(t) ? t + 1 : 5.0))
    )
    # A chance that reads the event.
    chance = resolve(
        :birth => G, :none => no_event();
        share = (; birth = t -> 0.6), covariate = :parent_course
    )
    @test agree(births(H, chance), 0.6 .* never)

    # Contacts timed around symptoms, in simulated trees, with some cases that
    # never have any.
    around = varying(
        t -> isfinite(t) ? truncated(Normal(t - 1, 2.0); lower = 0.0) :
            Gamma(2.0, 3.0);
        covariate = :parent_onset, reference = Gamma(2.0, 3.0)
    )
    b = branching(
        Poisson(2.0), sequential(:onset => thin(H, 0.7)),
        compete(:birth => around, :blocked => Exponential(10.0))
    )
    days, per_day, runs = 9, 16, 8_000
    steps = days * per_day
    ops = lower(b, Expectation; width = 1 / per_day)
    expected = sum(ops.birth(ones(steps); add = ops.seeds(steps)))
    rng = Xoshiro(5)
    seen = map(1:runs) do _
        tree = rand(rng, b; max_time = days)
        count(c -> c.birth_time < days, tree.individuals)
    end
    @test abs(expected - mean(seen)) < 4 * std(seen) / sqrt(runs)
    # Without a longest delay the kernel finds its own length.
    @test length(ops.birth.kernel.kernel) > per_day
    @test_throws "larger max_delay" lower(b, Expectation; max_delay = 5)
end

@testitem "Expectation lowering: a birth after a race with the parent's event" setup = [
    RecurrenceTrees,
] begin
    # The first step races the parent's event, and the birth follows its win.
    ready, wait, onset = Gamma(2.0, 1.5), Gamma(2.0, 2.0), Gamma(3.0, 1.5)
    course = sequential(:onset => onset, :stay => Exponential(3.0))
    blocked = varying(
        Dirac; covariate = :parent_onset, reference = Dirac(Inf)
    )
    n = 60
    function births(child, course)
        b = branching(Dirac(1), course, child)
        ops = lower(b, Expectation; max_delay = n - 1, cutoff = nothing)
        return ops.birth(ones(n); history = [0.0], add = ops.seeds(n))
    end
    chain = sequential(:ready => ready, :birth => wait)
    reads = births(compete(:birth => chain, :blocked => blocked), course)
    plain = births(compete(:birth => chain, :blocked => onset), nothing)
    @test reads ≈ plain rtol = 1.0e-6

    # A chain that blocks does so at its first step.
    slow = sequential(:start => blocked, :end => Exponential(5.0))
    reads = births(compete(:birth => ready, :blocked => slow), course)
    plain = births(compete(:birth => ready, :blocked => onset), nothing)
    @test reads ≈ plain rtol = 1.0e-6

    late = sequential(:ready => ready, :birth => blocked)
    @test_throws "later steps read" births(
        compete(:birth => late, :blocked => onset), course
    )
end
