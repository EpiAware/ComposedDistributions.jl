# Acceptance tests for the ComposableRecurrences extension (#396; design #409).
#
# Ported from `test/composers/recur_seam.jl` and the "renewal convolution
# through a delay chain" scenario in `test/composers/stack_scenarios.jl`, which
# exercised the removed `convolve_series` forwarding (#403).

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

    trees = map(t -> instantiate(chain, Context(time = t)), times)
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

    ops = event_convolutions(chain; lags)
    @test keys(ops) == (:admit, :death)
    by_event = map(op -> op(infections), ops)
    @test all(s -> length(s) == length(infections), by_event)

    # Each event's series is the chain prefix up to it, one CR link per step.
    admit = Convolution((Gamma(2.0, 1.0),); lags)(infections)
    death = Convolution((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)); lags)(
        infections
    )
    @test by_event.admit ≈ admit
    @test by_event.death ≈ death

    # The tree as a kernel is the single-output case: the terminal event.
    @test Convolution(chain; lags)(infections) ≈ by_event.death

    # Later events receive less mass within the window.
    @test sum(by_event.death) < sum(by_event.admit)
end

@testsnippet RecurrenceTrees begin
    using ComposableRecurrences: ComposableRecurrences, Convolution
    using CensoredDistributions
    using Distributions

    masses(d, lags) = ComposableRecurrences.delay_masses(d, lags)
    kernel(op) = op.kernel
    lags = 12
end

@testitem "event_convolutions: keys follow event_names" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    @test keys(event_convolutions(tree; lags)) ==
        Base.tail(event_names(tree))

    # A NamedTuple composes to a Parallel; the inner vector to a chain.
    branched = compose(
        (
            admit_path = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],
            onset_recover = Gamma(3.0, 1.0),
        )
    )
    ops = event_convolutions(branched; lags)
    names = Base.tail(event_names(branched))
    @test keys(ops) == names
    # Each branch starts from the shared origin; the chain accumulates.
    k = map(kernel, values(ops))
    @test k[1] ≈ masses(Gamma(2.0, 1.0), lags)
    @test k[2] ≈ masses((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), lags)
    @test k[3] ≈ masses(Gamma(3.0, 1.0), lags)
end

@testitem "event_convolutions: Parallel branches after a chain step" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :fork => parallel(
            :admit_death => LogNormal(0.5, 0.4),
            :admit_discharge => Gamma(1.5, 2.0)
        )
    )
    ops = event_convolutions(tree; lags)
    @test keys(ops) == Base.tail(event_names(tree))
    @test kernel(ops.death) ≈
        masses((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), lags)
    @test kernel(ops.discharge) ≈
        masses((Gamma(2.0, 1.0), Gamma(1.5, 2.0)), lags)
    # No single terminal event, so the tree is not one kernel.
    @test_throws ArgumentError masses(tree, lags)
    # And nothing can follow the fork.
    @test_throws ArgumentError event_convolutions(
        sequential(
            :a => parallel(:b => Gamma(1.0, 1.0), :c => Gamma(2.0, 1.0)),
            :d => Gamma(1.0, 1.0)
        ); lags
    )
end

@testitem "event_convolutions: Resolve weights and NoEvent deficit" setup = [
    RecurrenceTrees,
] begin
    node = resolve(
        :death => (Gamma(2.0, 1.0), 0.2),
        :discharge => (LogNormal(1.0, 0.5), 0.5),
        :none => (NoEvent(), 0.3)
    )
    tree = sequential(:onset_admit => Gamma(1.5, 1.0), :outcome => node)
    ops = event_convolutions(tree; lags)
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
        :death => (Gamma(2.0, 1.0), 0.4),
        :discharge => (LogNormal(1.0, 0.5), 0.6)
    )
    marginal = masses(as_mixture(leafnode), lags)
    @test masses(leafnode, lags) ≈ marginal
end

@testitem "event_convolutions: Compete splits by cause" setup = [
    RecurrenceTrees,
] begin
    node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    ops = event_convolutions(node; lags)
    @test keys(ops) == (:death, :recover)
    # The defective per-cause kernels add up to the marginal's kernel.
    @test kernel(ops.death) .+ kernel(ops.recover) ≈ masses(node, lags)
    # Each is its cause-resolved delay, defective (not renormalised).
    cause = ComposedDistributions._HazardCauseDelay(node, 1)
    @test kernel(ops.death) ≈ masses(cause, lags)
    @test sum(kernel(ops.death)) < sum(masses(node, lags))

    nested = compete(
        :death => sequential(:a => Gamma(1.0, 1.0), :b => Gamma(1.0, 1.0)),
        :recover => Gamma(3.0, 2.0)
    )
    @test_throws ArgumentError event_convolutions(nested; lags)
    @test_throws ArgumentError masses(nested, lags)
end

@testitem "event_convolutions: rejected trees" setup = [RecurrenceTrees] begin
    pick = choose(:a => Gamma(1.0, 1.0), :b => Gamma(2.0, 1.0))
    @test_throws ArgumentError event_convolutions(pick; lags)
    @test_throws ArgumentError masses(pick, lags)

    unsure = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    @test_throws ArgumentError event_convolutions(unsure; lags)
    @test_throws ArgumentError masses(unsure, lags)
    # A bare uncertain leaf is not silently censored as its template.
    @test_throws ArgumentError masses(
        uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)), lags
    )
    @test_throws ArgumentError masses(varying(t -> Gamma(2.0, 1.0 + t)), lags)
    @test_throws ArgumentError masses(NoEvent(), lags)
end

@testitem "event_convolutions: shared and discrete leaves" setup = [
    RecurrenceTrees,
] begin
    tree = sequential(
        :onset_admit => shared(:inc, Poisson(2.0)),
        :admit_death => NegativeBinomial(3, 0.5)
    )
    ops = event_convolutions(tree; lags)
    @test kernel(ops.admit) ≈ pdf.(Poisson(2.0), 0:(lags - 1))
    @test kernel(ops.death) ≈
        masses((Poisson(2.0), NegativeBinomial(3, 0.5)), lags)
    @test masses(tree, lags) ≈ kernel(ops.death)
end

@testitem "event_convolutions: gradients reach leaf and outcome" setup = [
    RecurrenceTrees,
] begin
    using ForwardDiff

    x = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
    function total(θ)
        node = resolve(
            :death => (Gamma(θ[1], 1.0), θ[3]),
            :discharge => (LogNormal(θ[2], 0.5), 1 - θ[3])
        )
        tree = sequential(:onset_admit => Gamma(1.5, 1.0), :outcome => node)
        ops = event_convolutions(tree; lags = length(x))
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

@testitem "event_convolutions: event order on a mixed tree" setup = [
    RecurrenceTrees,
] begin
    # A Resolve with a chain outcome and a nested Resolve outcome: the
    # kernels must line up with event_names, not just match in number.
    inner = resolve(
        :z => (Gamma(1.0, 1.0), 0.4),
        :x => (Gamma(2.0, 1.0), 0.6)
    )
    node = resolve(
        :ad => (Gamma(1.5, 1.0), 0.5),
        :chain => (
            sequential(
                :ad_burial => LogNormal(0.5, 0.4),
                :burial_w => Gamma(3.0, 1.0)
            ),
            0.3,
        ),
        :later => (inner, 0.2)
    )
    tree = sequential(:onset_admit => Gamma(2.0, 1.0), :outcome => node)
    ops = event_convolutions(tree; lags)
    @test keys(ops) == Base.tail(event_names(tree))
    k = Dict(pairs(map(kernel, ops)))
    first_link = Gamma(2.0, 1.0)
    @test k[:admit] ≈ masses(first_link, lags)
    @test k[:ad] ≈ 0.5 .* masses((first_link, Gamma(1.5, 1.0)), lags)
    @test k[:burial] ≈ 0.3 .* masses((first_link, LogNormal(0.5, 0.4)), lags)
    @test k[:z] ≈ 0.2 .* 0.4 .* masses((first_link, Gamma(1.0, 1.0)), lags)
end

@testitem "event_convolutions: more rejections and edge cases" setup = [
    RecurrenceTrees,
] begin
    using Distributions: Dirichlet

    # A Resolve whose branch probabilities carry a prior is uncertain.
    using ComposedDistributions: update
    priored = update(
        resolve(:a => (Gamma(1.0, 1.0), 0.5), :b => (Gamma(2.0, 1.0), 0.5)),
        (branch_probs = Dirichlet(2, 1.0),)
    )
    @test_throws ArgumentError event_convolutions(priored; lags)
    @test_throws ArgumentError masses(priored, lags)

    # A nested Choose, and a chain step after a one_of, have no fixed events,
    # for both the per-event and the single-kernel views.
    nested_choose = sequential(
        :a_b => Gamma(1.0, 1.0),
        :pick => choose(:x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0))
    )
    @test_throws ArgumentError event_convolutions(nested_choose; lags)
    after_oneof = sequential(
        :a_b => Gamma(1.0, 1.0),
        :o => resolve(
            :c => (Gamma(1.0, 1.0), 0.5), :d => (Gamma(2.0, 1.0), 0.5)
        ),
        :z => Gamma(1.0, 1.0)
    )
    @test_throws ArgumentError event_convolutions(after_oneof; lags)
    @test_throws ArgumentError masses(after_oneof, lags)

    # A single delay is not a tree.
    @test_throws ArgumentError event_convolutions(Gamma(2.0, 1.0); lags)

    # A composite Resolve outcome keeps the per-link chain in the kernel.
    node = resolve(
        :a => (sequential(:x => Gamma(1.0, 1.0), :y => Gamma(2.0, 1.0)), 0.4),
        :b => (Gamma(3.0, 1.0), 0.6)
    )
    @test masses(node, lags) ≈
        0.4 .* masses((Gamma(1.0, 1.0), Gamma(2.0, 1.0)), lags) .+
        0.6 .* masses(Gamma(3.0, 1.0), lags)

    # `width` reaches every link.
    chain = sequential(:a_b => Gamma(2.0, 1.0), :b_c => LogNormal(0.5, 0.4))
    ops = event_convolutions(chain; lags, width = 0.5)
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
    node = resolve(:a => (Gamma(1.0, 1.0), 0.4), :b => (Gamma(3.0, 1.0), 0.6))
    @inferred masses(node, lags)
end

@testitem "event_convolutions: gradients reach Compete cause params" setup = [
    RecurrenceTrees,
] begin
    using ForwardDiff

    function f(θ)
        node = compete(:d => Gamma(θ[1], 3.0), :r => Gamma(3.0, θ[2]))
        return sum(event_convolutions(node; lags = 8).d.kernel)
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

# A stand-in for a leaf with masses of its own (such as a thinned delay from
# another package): its cdf is the inner delay's, its masses are scaled.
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
    # The scaling is an occurrence probability: the leaf fires with
    # probability `factor`, and draws `missing` when it does not.
    ComposedDistributions.occurrence_probability(d::ScaledLeaf) = d.factor
    function Base.rand(rng::Distributions.AbstractRNG, d::ScaledLeaf)
        return rand(rng) < d.factor ? rand(rng, d.dist) : missing
    end
    function ComposableRecurrences.delay_masses(d::ScaledLeaf, lags; width = 1)
        return d.factor .* ComposableRecurrences.delay_masses(
            d.dist, lags; width
        )
    end
    # A race cause is rebuilt from AD-stripped parameters by the censoring
    # quadrature, so a custom leaf in a `Compete` provides this method.
    function ComposedDistributions.EpiAwareADTools.primal_distribution(
            d::ScaledLeaf
        )
        return ScaledLeaf(
            ComposedDistributions.EpiAwareADTools.primal_distribution(d.dist),
            d.factor
        )
    end
end

@testitem "event_convolutions: a leaf's own delay_masses" setup = [
    RecurrenceTrees, ScaledLeaf,
] begin
    leaf = ScaledLeaf(Gamma(2.0, 1.0), 0.3)
    # In a chain or a Resolve outcome, the leaf's own masses are used.
    chain = sequential(:a_b => Gamma(1.0, 1.0), :b_c => leaf)
    ops = event_convolutions(chain; lags)
    @test kernel(ops.c) ≈
        0.3 .* masses((Gamma(1.0, 1.0), Gamma(2.0, 1.0)), lags)
    @test masses(chain, lags) ≈ kernel(ops.c)

    # In a race the cause is defective: its kernel carries the factor through
    # its occurrence probability, and the race's kernels add up.
    node = compete(:d => leaf, :r => Gamma(3.0, 2.0))
    ops = event_convolutions(node; lags)
    proper = event_convolutions(
        compete(:d => Gamma(2.0, 1.0), :r => Gamma(3.0, 2.0)); lags
    )
    @test kernel(ops.d) ≈ 0.3 .* kernel(proper.d)
    @test kernel(ops.d) .+ kernel(ops.r) ≈ masses(node, lags)
    tied = compete(:d => shared(:s, leaf), :r => Gamma(3.0, 2.0))
    @test masses(tied, lags) ≈ masses(node, lags)

    # A leaf with masses of its own that does not report an occurrence
    # probability would lose them in a race: rejected rather than silent.
    struct OwnMasses{D} <: ContinuousUnivariateDistribution
        dist::D
    end
    for f in (:cdf, :logpdf, :pdf, :quantile)
        @eval Distributions.$f(d::OwnMasses, x::Real) =
            Distributions.$f(d.dist, x)
    end
    Distributions.minimum(d::OwnMasses) = minimum(d.dist)
    Distributions.maximum(d::OwnMasses) = maximum(d.dist)
    function ComposableRecurrences.delay_masses(d::OwnMasses, lags; width = 1)
        return 0.5 .* ComposableRecurrences.delay_masses(d.dist, lags; width)
    end
    lost = compete(:d => OwnMasses(Gamma(2.0, 1.0)), :r => Gamma(3.0, 2.0))
    @test_throws ArgumentError event_convolutions(lost; lags)
    @test_throws ArgumentError masses(lost, lags)
end

@testitem "event_convolutions: a plain Compete under any censoring path" setup = [
    RecurrenceTrees,
] begin
    using ComposedDistributions: EpiAwareADTools, _HazardCauseDelay

    # Reported from ModifiedDistributions' tests: with primary censoring built
    # on ConvolvedDistributions, the quadrature window rebuilds each delay
    # from AD-stripped parameters, which needs a method for the race and its
    # cause-resolved delays.
    node = compete(:death => Gamma(2, 1), :recover => Gamma(3, 1))
    ops = event_convolutions(node; lags = 10)
    @test keys(ops) == (:death, :recover)
    @test all(isfinite, kernel(ops.death))
    @test EpiAwareADTools.primal_distribution(node) == node
    shared_cause = compete(:a => shared(:s, Gamma(2, 1)), :b => Gamma(3, 1))
    @test EpiAwareADTools.primal_distribution(shared_cause) == shared_cause
    cause = _HazardCauseDelay(node, 1)
    rebuilt = EpiAwareADTools.primal_distribution(cause)
    @test rebuilt.node == node
    @test rebuilt.cause == 1
    # A finite quadrature window on the race's time axis.
    @test quantile(cause, 0.5) ≈ quantile(node, 0.5)
    @test isfinite(quantile(cause, 0.99))
end
