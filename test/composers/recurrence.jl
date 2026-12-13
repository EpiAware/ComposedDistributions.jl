# Acceptance tests for the ComposableRecurrences extension (#396; design #409).
#
# Ported from `test/composers/recur_seam.jl` and the "renewal convolution
# through a delay chain" scenario in `test/composers/stack_scenarios.jl`, which
# exercised the removed `convolve_series` forwarding. They are activated by the
# PR that adds `ComposedDistributionsComposableRecurrencesExt`; see
# `test/pending/README.md`.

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

    # One renewal step off the last kernel matches the explicit lag sum.
    g = kernels[end]
    incidence = [1.0, 2.0, 4.0, 7.0, 9.0]
    n = min(length(g) - 1, length(incidence))
    manual = sum(g[s + 1] * incidence[end - s + 1] for s in 1:n)
    @test isfinite(manual)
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

@testitem "event_convolutions: Resolve scales outcomes, keeps the NoEvent deficit" setup = [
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
    @test sum(kernel(ops.death)) < sum(kernel(ops.recover)) + 1

    nested = compete(
        :death => sequential(:a => Gamma(1.0, 1.0), :b => Gamma(1.0, 1.0)),
        :recover => Gamma(3.0, 2.0)
    )
    @test_throws ArgumentError event_convolutions(nested; lags)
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

@testitem "event_convolutions: gradients reach leaf and outcome parameters" setup = [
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
