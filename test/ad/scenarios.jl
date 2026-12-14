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

@testitem "ReverseDiff compiled gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (compiled)")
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

# `_ctor_has_check_args` (src/composers/introspection.jl) decides whether a
# leaf rebuild may skip the argument check. It is settled by dispatch, with no
# method-table reflection, so Mooncake needs no rule for it. This item drives
# it directly through Mooncake, in both directions.
@testsnippet CtorCheckAD begin
    using ComposedDistributions
    using ComposedDistributions: _ctor_has_check_args
    using DifferentiationInterface: gradient
    using Distributions: Gamma
    using Mooncake

    f_ctor(θ) = (_ctor_has_check_args(Gamma, (θ[1], θ[2])) ? 1.0 : 0.0) *
        sum(abs2, θ)
    θ_ctor = [2.0, 1.5]
end

@testitem "Mooncake reverse: _ctor_has_check_args is AD-safe" setup = [
    CtorCheckAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    @test Base.get_extension(
        ComposedDistributions, :ComposedDistributionsMooncakeExt
    ) !== nothing
    using ADTypes: AutoMooncake
    @test gradient(f_ctor, AutoMooncake(config = nothing), θ_ctor) ≈
        2 .* θ_ctor
end

@testitem "Mooncake forward: _ctor_has_check_args is AD-safe" setup = [
    CtorCheckAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    @test Base.get_extension(
        ComposedDistributions, :ComposedDistributionsMooncakeExt
    ) !== nothing
    using ADTypes: AutoMooncakeForward
    @test gradient(f_ctor, AutoMooncakeForward(), θ_ctor) ≈ 2 .* θ_ctor
end

# Constructing a `Resolve` / `Compete` from a heterogeneous outcome tuple must be
# differentiable under Enzyme: the verb / struct constructors build their tuples
# with `map`, not a `Tuple(gen)` comprehension. A generator-collect lowers to
# `collect_to!` building a non-concrete `Array` temporary Enzyme's type analysis
# rejects (`IllegalTypeAnalysisException`), so differentiating through the
# construction proves the `map` form holds (finding C8). The gradient matches
# ForwardDiff. One item per direction, so each backend cell runs only its own.
@testsnippet OneOfConstructionAD begin
    using ADTypes: AutoEnzyme, AutoForwardDiff
    using ComposedDistributions
    using DifferentiationInterface: gradient
    using Distributions: Gamma, logpdf
    using Enzyme, ForwardDiff

    θ_oneof = [1.5, 1.0, 2.0, 1.5]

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
    # A Compete built from θ-parameterised racing delays, scored at a time.
    fcompete(θ) = logpdf(
        compete(:a => Gamma(θ[1], θ[2]), :b => Gamma(θ[3], θ[4])), 2.0
    )
    gref_resolve = gradient(fresolve, AutoForwardDiff(), θ_oneof)
    gref_compete = gradient(fcompete, AutoForwardDiff(), θ_oneof)
end

@testitem "Enzyme reverse differentiates Resolve/Compete construction (#96)" setup = [
    OneOfConstructionAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    backend = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    @test gradient(fresolve, backend, θ_oneof) ≈ gref_resolve
    @test gradient(fcompete, backend, θ_oneof) ≈ gref_compete
end

@testitem "Enzyme forward differentiates Resolve/Compete construction (#96)" setup = [
    OneOfConstructionAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    backend = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Forward))
    @test gradient(fresolve, backend, θ_oneof) ≈ gref_resolve
    @test gradient(fcompete, backend, θ_oneof) ≈ gref_compete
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
@testsnippet UnflattenAD begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions
    using ComposedDistributions: update, unflatten
    using DifferentiationInterface: gradient
    using Distributions: Gamma, LogNormal, logpdf
    using ForwardDiff, Mooncake

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    data = [[0.5, 2.0], [1.0, 3.0]]
    function f_unflatten(x)
        d = update(tree, unflatten(tree, x))
        return logpdf(LogNormal(log(2.0), 0.2), x[1]) +
            sum(record -> logpdf(d, record), data)
    end
    θ_unflatten = [2.0]
    gref_unflatten = gradient(f_unflatten, AutoForwardDiff(), θ_unflatten)
end

@testitem "Mooncake reverse differentiates unflatten/update (#146)" setup = [
    UnflattenAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    @test gradient(f_unflatten, AutoMooncake(config = nothing), θ_unflatten) ≈
        gref_unflatten
end

@testitem "Mooncake forward differentiates unflatten/update (#146)" setup = [
    UnflattenAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using ADTypes: AutoMooncakeForward
    @test gradient(f_unflatten, AutoMooncakeForward(), θ_unflatten) ≈
        gref_unflatten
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
@testsnippet GammaShapeOneAD begin
    using ADTypes: AutoForwardDiff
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
    f_shape(θ) = sum(x -> logpdf(Gamma(θ[1], 1.0), x), obs)
    θ_shape = [1.0]
    gref_shape = gradient(f_shape, AutoForwardDiff(), θ_shape)
end

@testitem "Mooncake reverse: Gamma logpdf at shape == 1.0 (#214)" setup = [
    GammaShapeOneAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    @test gradient(f_shape, AutoMooncake(config = nothing), θ_shape) ≈
        gref_shape
end

@testitem "Mooncake forward: Gamma logpdf at shape == 1.0 (#214)" setup = [
    GammaShapeOneAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using ADTypes: AutoMooncakeForward
    @test gradient(f_shape, AutoMooncakeForward(), θ_shape) ≈ gref_shape
end

# Rebuilding a tree's leaves (`unflatten` then `update`) goes through
# `rebuild_leaf`, which builds each leaf without its argument check where the
# family allows it. That decision must not reflect on the method table on the
# AD path: Mooncake forward has no rule for the lookup (a DistributionsInference
# failure). One item per backend, each against the ForwardDiff reference.
@testsnippet RebuildGammaAD begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions
    using ComposedDistributions: update, unflatten
    using DifferentiationInterface: gradient
    using Distributions: Gamma, LogNormal, logpdf
    using ForwardDiff

    rebuild_tree = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
            b = uncertain(Gamma(3.0, 1.0); theta = LogNormal(0.0, 1.0)),
        )
    )
    f_rebuild(x) = logpdf(
        update(rebuild_tree, unflatten(rebuild_tree, x)), [1.0, 2.0]
    )
    θ_rebuild = [0.7, 1.3]
    gref_rebuild = gradient(f_rebuild, AutoForwardDiff(), θ_rebuild)
end

@testitem "ForwardDiff differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :forwarddiff] begin
    h = 1.0e-6
    fd = map(eachindex(θ_rebuild)) do i
        e = zeros(length(θ_rebuild))
        e[i] = h
        (f_rebuild(θ_rebuild .+ e) - f_rebuild(θ_rebuild .- e)) / (2h)
    end
    @test gref_rebuild ≈ fd rtol = 1.0e-6
end

@testitem "ReverseDiff differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :reversediff] begin
    using ADTypes: AutoReverseDiff
    using ReverseDiff
    @test gradient(f_rebuild, AutoReverseDiff(), θ_rebuild) ≈ gref_rebuild
end

@testitem "Enzyme reverse differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    @test gradient(f_rebuild, backend, θ_rebuild) ≈ gref_rebuild
end

@testitem "Enzyme forward differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Forward))
    @test gradient(f_rebuild, backend, θ_rebuild) ≈ gref_rebuild
end

@testitem "Mooncake reverse differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    using Mooncake
    @test gradient(f_rebuild, AutoMooncake(config = nothing), θ_rebuild) ≈
        gref_rebuild
end

@testitem "Mooncake forward differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using ADTypes: AutoMooncakeForward
    using Mooncake
    @test gradient(f_rebuild, AutoMooncakeForward(), θ_rebuild) ≈
        gref_rebuild
end
