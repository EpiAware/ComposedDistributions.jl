# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. Add/trim backends and categories to match the package.

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers] begin
    test_working_backend("ForwardDiff")
end

@testitem "ReverseDiff gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (tape)")
end

@testitem "Enzyme reverse gradients (marginal)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend("Enzyme reverse")
end

@testitem "Enzyme forward gradients (marginal)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend("Enzyme forward")
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# `_ctor_has_check_args` (src/composers/introspection.jl) is not yet called
# from any scored path in this package — it is dormant reflection for a
# future leaf reconstruction (the DynamicPPL composer-half extension, issue
# #9) — so it never appears inside the `scenarios()` above. This item drives
# it directly through Mooncake reverse to prove
# `ComposedDistributionsMooncakeExt`'s `@zero_adjoint` shield holds ahead of
# that caller landing: without the shield, Mooncake reverse errors tracing
# `hasmethod`'s internals.
@testitem "Mooncake extension: _ctor_has_check_args is AD-safe" tags = [
    :ad, :mooncake, :mooncake_reverse, :mooncake_forward,
] begin
    using ADTypes: AutoMooncake, AutoMooncakeForward
    using ComposedDistributions
    using ComposedDistributions: _ctor_has_check_args
    using DifferentiationInterface: gradient
    using Distributions: Gamma
    using Mooncake

    @test Base.get_extension(
        ComposedDistributions,
        :ComposedDistributionsMooncakeExt
    ) !== nothing

    f(θ) = (_ctor_has_check_args(Gamma, (θ[1], θ[2])) ? 1.0 : 0.0) *
        sum(abs2, θ)
    θ0 = [2.0, 1.5]
    grev = gradient(f, AutoMooncake(config = nothing), θ0)
    @test grev ≈ 2 .* θ0
    gfwd = gradient(f, AutoMooncakeForward(), θ0)
    @test gfwd ≈ 2 .* θ0
end

# Constructing a `Resolve` / `Compete` from a heterogeneous outcome tuple must be
# differentiable under Enzyme: the verb / struct constructors build their tuples
# with `map`, not a `Tuple(gen)` comprehension. A generator-collect lowers to
# `collect_to!` building a non-concrete `Array` temporary Enzyme's type analysis
# rejects (`IllegalTypeAnalysisException`), so differentiating through the
# construction proves the `map` form holds (finding C8). The gradient matches
# ForwardDiff.
@testitem "Enzyme differentiates Resolve/Compete construction (#96)" tags = [
    :ad, :enzyme, :enzyme_reverse, :enzyme_forward,
] begin
    using ADTypes: AutoEnzyme, AutoForwardDiff
    using ComposedDistributions
    using DifferentiationInterface: gradient
    using Distributions: Gamma, logpdf
    using Enzyme, ForwardDiff

    eref = AutoForwardDiff()
    erev = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    efwd = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Forward))
    θ0 = [1.5, 1.0, 2.0, 1.5]

    # A Resolve built (map-constructed) from θ-parameterised delays, scored
    # through its mixture marginal.
    fresolve(θ) = logpdf(
        as_mixture(
            resolve(
                :a => (Gamma(θ[1], θ[2]), 0.3),
                :b => (Gamma(θ[3], θ[4]), 0.7)
            )
        ), 2.0
    )
    gref_resolve = gradient(fresolve, eref, θ0)
    @test gradient(fresolve, erev, θ0) ≈ gref_resolve
    @test gradient(fresolve, efwd, θ0) ≈ gref_resolve

    # A Compete built from θ-parameterised racing delays, scored at a time.
    fcompete(θ) = logpdf(
        compete(:a => Gamma(θ[1], θ[2]), :b => Gamma(θ[3], θ[4])), 2.0
    )
    gref_compete = gradient(fcompete, eref, θ0)
    @test gradient(fcompete, erev, θ0) ≈ gref_compete
    @test gradient(fcompete, efwd, θ0) ≈ gref_compete
end

# `unflatten` (`src/composers/codec_gen.jl`) must differentiate under Mooncake,
# both reverse and forward: it calls `_split_edge` unconditionally on every
# row, and `_split_edge`/the length guards' `DimensionMismatch` messages both
# recurse into Base's UTF-8 string-indexing continuation machinery, for which
# Mooncake's whole-program rule derivation has no rule (a `sub_ptr`
# intrinsic), fixing issue #146. This tree has no shared/pooled parameters, so
# it does not touch the separate Mooncake-reverse wrong-gradient issue on
# pooled reconstructions (#99). Drives `unflatten`/`update` directly rather
# than through the (now DistributionsInference-owned)
# `distribution_to_logdensity`/`logdensity` log-density layer (#185, #317).
@testitem "Mooncake differentiates unflatten/update past the length guard (#146)" tags = [
    :ad, :mooncake, :mooncake_reverse, :mooncake_forward,
] begin
    using ADTypes: AutoMooncake, AutoMooncakeForward, AutoForwardDiff
    using ComposedDistributions
    using ComposedDistributions: update, unflatten
    using DifferentiationInterface: gradient
    using Distributions: Gamma, LogNormal, logpdf
    using ForwardDiff, Mooncake

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                shape = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    data = [[0.5, 2.0], [1.0, 3.0]]
    function f(x)
        d = update(tree, unflatten(tree, x))
        return logpdf(LogNormal(log(2.0), 0.2), x[1]) +
            sum(record -> logpdf(d, record), data)
    end
    θ0 = [2.0]

    gref = gradient(f, AutoForwardDiff(), θ0)

    grev = gradient(f, AutoMooncake(config = nothing), θ0)
    @test grev ≈ gref

    gfwd = gradient(f, AutoMooncakeForward(), θ0)
    @test gfwd ≈ gref
end

# A Gamma-family shape landing exactly on `1.0` routes a nonzero cotangent into
# `LogExpFunctions.xlogy`'s `iszero(x)` branch inside `Distributions.gammalogpdf`
# (`xlogy(shape - 1, x / scale)` with `shape - 1 == 0`). Mooncake has no rule for
# `xlogy`/`xlog1py` and derives a wrong (zero) gradient there instead of the
# correct `log(y)` (#99).
# `EpiAwareADToolsLogExpFunctionsMooncakeExt` imports the ChainRulesCore rules
# for both functions. Importing via `@from_chainrules` (both AD directions)
# rather than `@from_rrule` (reverse only) closes the forward-mode gap too, so
# this exercises `shape == 1.0` under Mooncake forward as well as reverse
# (#214).
@testitem "Mooncake differentiates a Gamma logpdf at shape == 1.0, both directions (#214)" tags = [
    :ad, :mooncake, :mooncake_reverse, :mooncake_forward,
] begin
    using ADTypes: AutoMooncake, AutoMooncakeForward, AutoForwardDiff
    using DifferentiationInterface: gradient
    using Distributions: Gamma, logpdf
    using ForwardDiff, Mooncake
    # Loading this package is what pulls EpiAwareADTools and LogExpFunctions
    # in, triggering the extension that owns the rules; without it the item
    # only passed when a sibling in the same worker had loaded them.
    using ComposedDistributions

    obs = [0.5, 1.2, 2.5, 3.8, 5.1]
    # `θ[1]` is the Gamma shape, evaluated at exactly `1.0`, so the reverse pass
    # sends a nonzero cotangent through `xlogy(0.0, x)`.
    f(θ) = sum(x -> logpdf(Gamma(θ[1], 1.0), x), obs)
    θ0 = [1.0]

    gref = gradient(f, AutoForwardDiff(), θ0)

    grev = gradient(f, AutoMooncake(config = nothing), θ0)
    @test grev ≈ gref

    gfwd = gradient(f, AutoMooncakeForward(), θ0)
    @test gfwd ≈ gref
end
