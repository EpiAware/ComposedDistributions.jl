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

# Constructing a `Resolve` / `Compete` from a heterogeneous outcome tuple must
# be differentiable under Enzyme: the verb / struct constructors build their
# tuples with `map`, not a `Tuple(gen)` comprehension. A generator-collect
# lowers to `collect_to!` building a non-concrete `Array` temporary Enzyme's
# type analysis rejects (`IllegalTypeAnalysisException`), so differentiating
# through the construction proves the `map` form holds (finding C8). The
# gradient matches ForwardDiff. One item per direction, so each backend cell
# runs only its own.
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
                :a => Gamma(θ[1], θ[2]), :b => Gamma(θ[3], θ[4]);
                share = (a = 0.3, b = 0.7)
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

@testitem "Enzyme reverse differentiates Resolve/Compete construction" setup = [
    OneOfConstructionAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    # Runtime activity is off by default, and gives the same answer when on.
    for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
        backend = AutoEnzyme(; mode)
        @test gradient(fresolve, backend, θ_oneof) ≈ gref_resolve
        @test gradient(fcompete, backend, θ_oneof) ≈ gref_compete
    end
end

@testitem "Enzyme forward differentiates Resolve/Compete construction" setup = [
    OneOfConstructionAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    # Runtime activity is off by default, and gives the same answer when on.
    for mode in (Enzyme.Forward, Enzyme.set_runtime_activity(Enzyme.Forward))
        backend = AutoEnzyme(; mode)
        @test gradient(fresolve, backend, θ_oneof) ≈ gref_resolve
        @test gradient(fcompete, backend, θ_oneof) ≈ gref_compete
    end
end

# `unflatten` (`src/composers/codec_gen.jl`) must differentiate under Mooncake,
# both reverse and forward: it calls `_split_edge` unconditionally on every
# row, and `_split_edge`/the length guards' `DimensionMismatch` messages both
# recurse into Base's UTF-8 string-indexing continuation machinery, for which
# Mooncake's whole-program rule derivation has no rule (a `sub_ptr`
# intrinsic), so the messages must stay off the differentiated path. This tree
# has no shared/pooled parameters, so it does not touch pooled
# reconstructions. Drives `unflatten`/`update` directly rather than through
# the DistributionsInference-owned `to_logdensity`/`logdensity`
# log-density layer.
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

@testitem "Mooncake reverse differentiates unflatten/update" setup = [
    UnflattenAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    @test gradient(f_unflatten, AutoMooncake(config = nothing), θ_unflatten) ≈
        gref_unflatten
end

@testitem "Mooncake forward differentiates unflatten/update" setup = [
    UnflattenAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using ADTypes: AutoMooncakeForward
    @test gradient(f_unflatten, AutoMooncakeForward(), θ_unflatten) ≈
        gref_unflatten
end

# A Gamma-family shape landing exactly on `1.0` routes a nonzero cotangent into
# `LogExpFunctions.xlogy`'s `iszero(x)` branch inside
# `Distributions.gammalogpdf` (`xlogy(shape - 1, x / scale)` with
# `shape - 1 == 0`). Mooncake has no rule for `xlogy`/`xlog1py` and derives a
# wrong (zero) gradient there instead of the correct `log(y)`.
# `EpiAwareADToolsLogExpFunctionsMooncakeExt` imports the ChainRulesCore rules
# for both functions. Importing via `@from_chainrules` (both AD directions)
# rather than `@from_rrule` (reverse only) closes the forward-mode gap too, so
# this exercises `shape == 1.0` under Mooncake forward as well as reverse.
@testsnippet GammaShapeOneAD begin
    using ADTypes: AutoForwardDiff
    using DifferentiationInterface: gradient
    using Distributions: Gamma, logpdf
    using ForwardDiff, Mooncake
    # Loading this package is what pulls EpiAwareADTools and LogExpFunctions
    # in, triggering the extension that owns the rules; without it the item
    # depends on a sibling in the same worker having loaded them.
    using ComposedDistributions

    obs = [0.5, 1.2, 2.5, 3.8, 5.1]
    # `θ[1]` is the Gamma shape, evaluated at exactly `1.0`, so the reverse pass
    # sends a nonzero cotangent through `xlogy(0.0, x)`.
    f_shape(θ) = sum(x -> logpdf(Gamma(θ[1], 1.0), x), obs)
    θ_shape = [1.0]
    gref_shape = gradient(f_shape, AutoForwardDiff(), θ_shape)
end

@testitem "Mooncake reverse: Gamma logpdf at shape == 1.0" setup = [
    GammaShapeOneAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    @test gradient(f_shape, AutoMooncake(config = nothing), θ_shape) ≈
        gref_shape
end

@testitem "Mooncake forward: Gamma logpdf at shape == 1.0" setup = [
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
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    @test gradient(f_rebuild, backend, θ_rebuild) ≈ gref_rebuild
end

@testitem "Enzyme forward differentiates a Gamma leaf rebuild" setup = [
    RebuildGammaAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.Forward)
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

# A table row or a vector of records types a field that can be missing as
# `Union{Missing, Float64}`. The scores are the same as with a plain type for
# each field, so the gradients must be too. Mooncake refuses such an argument,
# whatever the function does with it, so the items are for the other backends.
@testsnippet OpenRecordAD begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions
    using DifferentiationInterface: Constant, gradient
    using Distributions: Gamma, LogNormal, logpdf, truncated
    using ForwardDiff

    const Cell = Union{Missing, Float64}
    open_type(v) = Cell
    open_type(v::NamedTuple{K}) where {K} =
        NamedTuple{K, Tuple{map(open_type, values(v))...}}
    open_record(v) = v
    open_record(v::NamedTuple) = open_type(v)(map(open_record, values(v)))

    chain(θ) = sequential(
        :onset_admit => Gamma(θ[1], 1.0), :admit_death => LogNormal(0.5, θ[2])
    )
    split(θ) = sequential(
        :onset_admit => Gamma(θ[1], 1.0),
        :admit_end => resolve(
            :death => Gamma(1.5, 1.0), :recover => Gamma(2.0, θ[2]);
            share = (; death = 0.3)
        )
    )
    race(θ) = compose(
        (
            onset = Gamma(θ[1], 1.0),
            contact = compete(
                :transmit => Gamma(1.5, 1.0), :isolate => Gamma(2.0, θ[2])
            ),
        )
    )
    ended = (death = missing, recover = 2.0)
    won = (transmit = 1.2, isolate = missing)
    open_cases = (
        (split, (onset_admit = 1.0, admit_end = ended)),
        (race, (onset = 1.0, contact = won)),
        (chain, (onset_admit = 1.0, admit_death = missing)),
        (chain, (onset_admit = 1.0, admit_death = missing, obs_time = 4.0)),
        (chain, (onset = 0.0, admit = missing, death = 3.0)),
        (
            θ -> truncated(chain(θ); on = :admit),
            (onset = 0.0, admit = 1.0, death = missing, obs_time = 6.0),
        ),
    )
    score(θ, model, data) = sum(r -> logpdf(model(θ), r), data)
    θ_open = [1.5, 0.4]
    function open_gradients_match(backend)
        return all(open_cases) do (model, record)
            exact = gradient(
                score, AutoForwardDiff(), θ_open, Constant(model),
                Constant((record,))
            )
            isapprox(
                exact, gradient(
                    score, backend, θ_open, Constant(model),
                    Constant([open_record(record)])
                )
            )
        end
    end
end

@testitem "ForwardDiff: records with fields that may be missing" setup = [
    OpenRecordAD,
] tags = [:ad, :forwarddiff] begin
    @test open_gradients_match(AutoForwardDiff())
end

@testitem "ReverseDiff: records with fields that may be missing" setup = [
    OpenRecordAD,
] tags = [:ad, :reversediff] begin
    using ADTypes: AutoReverseDiff
    using ReverseDiff
    @test open_gradients_match(AutoReverseDiff())
end

@testitem "Enzyme reverse: records with fields that may be missing" setup = [
    OpenRecordAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    @test open_gradients_match(backend)
end

@testitem "Enzyme forward: records with fields that may be missing" setup = [
    OpenRecordAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.Forward)
    @test open_gradients_match(backend)
end

# The registry checks the other backends against ForwardDiff, so its gradient at
# a fitted event time is checked here against a central difference.
@testitem "ForwardDiff: a fitted event time in an outcome record" tags = [
    :ad, :forwarddiff,
] begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions
    using DifferentiationInterface: derivative
    using Distributions: Exponential, Gamma, logpdf
    using ForwardDiff

    race = compete(:die => Exponential(5.0), :leave => Gamma(2.0, 1.5))
    split = resolve(
        :die => Exponential(5.0), :leave => Gamma(2.0, 1.5);
        share = (; die = 0.3)
    )
    record(t) = (origin = 0.0, die = t, leave = missing)
    # The race's density has the hazard of leaving at 3, which is 4 / 9.
    for (node, exact) in ((race, -1 / 5 - 4 / 9), (split, -1 / 5))
        f(t) = logpdf(node, record(t))
        slope = (f(3.0 + 1.0e-5) - f(3.0 - 1.0e-5)) / 2.0e-5
        @test derivative(f, AutoForwardDiff(), 3.0) ≈ exact
        @test slope ≈ exact rtol = 1.0e-6
    end
    rows(t) = [record(t), (origin = 0.0, die = missing, leave = 2.0)]
    @test_throws "differ in type" derivative(
        t -> logpdf(race, rows(t)), AutoForwardDiff(), 3.0
    )
end

# Enzyme reads a record whose fields may be `missing` as data, so a fitted time
# there is an error, not a zero gradient. Records that are data score as usual,
# with runtime activity on or off.
@testsnippet OutcomeRowsAD begin
    using ADTypes: AutoEnzyme
    using ComposedDistributions
    using DifferentiationInterface: gradient
    using Distributions: Exponential, Gamma, logpdf
    using Enzyme

    const Cell = Union{Missing, Float64}
    const Row = NamedTuple{(:origin, :die, :leave), NTuple{3, Cell}}
    race(θ) = compete(:die => Exponential(θ[1]), :leave => Gamma(2.0, 1.5))
    mixed = [
        (origin = 0.0, die = 3.0, leave = missing),
        (origin = 0.5, die = missing, leave = 2.0),
    ]
    columns = (
        origin = [0.0, 0.5], die = [3.0, missing], leave = [missing, 2.0],
    )
    # `(3 - θ) / θ^2 + 1.5 / θ^2` at `θ = 3`.
    tables = (mixed, Row[Row(values(r)) for r in mixed], columns)
    data_match(mode) = all(tables) do d
        f = Enzyme.Const(θ -> logpdf(race(θ), d))
        only(only(Enzyme.gradient(mode, f, [3.0]))) ≈ 1 / 6
    end
    fitted_rows(θ) = logpdf(
        race([5.0]), [Row((0.0, θ[1], missing)), Row((0.5, missing, 2.0))]
    )
    fitted_columns(θ) = logpdf(
        race([5.0]),
        (origin = [0.0, 0.5], die = [θ[1], missing], leave = [missing, 2.0])
    )
    fitted_record(θ) = logpdf(race([5.0]), Row((0.0, θ[1], missing)))
    fitted_chain(θ) = logpdf(
        sequential(:onset => Gamma(2.0, 1.0), :death => Gamma(3.0, 1.0)),
        NamedTuple{(:onset, :death), NTuple{2, Cell}}((θ[1], missing))
    )
    fitted = (fitted_rows, fitted_columns, fitted_record, fitted_chain)
end

@testitem "Enzyme reverse: outcome rows as data and as parameters" setup = [
    OutcomeRowsAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    # Before Julia 1.13 Enzyme refuses a column table with an error of its own.
    refusal(f) = VERSION < v"1.13" && f === fitted_columns ?
        Enzyme.Compiler.EnzymeNoTypeError : "may also be `missing`"
    for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
        @test data_match(mode)
        for f in fitted
            @test_throws refusal(f) gradient(f, AutoEnzyme(; mode), [3.0])
        end
    end
end

@testitem "Enzyme forward: outcome rows as data and as parameters" setup = [
    OutcomeRowsAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    for mode in (Enzyme.Forward, Enzyme.set_runtime_activity(Enzyme.Forward))
        @test data_match(mode)
        for f in fitted
            @test_throws "may also be `missing`" gradient(
                f, AutoEnzyme(; mode), [3.0]
            )
        end
    end
end

# A transmission tree whose infection and contact times are fitted. ForwardDiff
# cannot follow such a time, so the reference is a central difference rather
# than the registry's ForwardDiff gradient.
@testsnippet FittedTreeAD begin
    using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake
    using ADTypes: AutoMooncakeForward, AutoReverseDiff
    using ComposedDistributions
    using DifferentiationInterface: gradient
    using Distributions: Dirac, Exponential, LogNormal, Poisson, logpdf

    law(m) = branching(
        Poisson(3.0),
        sequential(
            :onset => LogNormal(1.5, 0.5), :isolation => Exponential(2.0)
        ),
        compete(
            :birth => Exponential(m),
            :isolate => varying(
                Dirac; covariate = :parent_isolation,
                reference = Dirac(Inf)
            )
        )
    )
    case(id, parent, generation, time, onset, isolation, n) = (;
        id, parent, generation, birth_time = time, n_children = n,
        open = false, course = (; onset, isolation),
    )
    function infections_tree(t; unseen = 0)
        return (
            individuals = [
                case(1, missing, 0, 0.0, 1.0, 2.0, 1),
                case(2, 1, 1, t, 1.0, missing, unseen),
            ],
            children = [
                (parent = 1, child = 2, outcome = :birth, time = t),
            ],
            obs_time = 4.0, observed = :births,
        )
    end
    function contacts_tree(t)
        (; individuals, children, obs_time) = infections_tree(t; unseen = 1)
        unseen = (
            parent = 2, child = missing, outcome = missing, time = missing,
        )
        return (; individuals, children = [children; unseen], obs_time)
    end
    fitted_infections(θ) = logpdf(law(θ[2]), infections_tree(θ[1]))
    fitted_contacts(θ) = logpdf(law(θ[2]), contacts_tree(θ[1]))
    fitted_end(θ) = logpdf(
        law(θ[2]), merge(infections_tree(1.7), (obs_time = 2.3 + θ[1],))
    )
    # Trees read by `group_records` are data, so reading one with a fitted
    # time is an error on every backend, never a zero.
    grouped_infections(θ) = logpdf(
        law(θ[2]),
        ComposedDistributions.group_records(
            law(θ[2]), [infections_tree(θ[1])]
        )
    )
    # A drawn tree's rows are data. To fit a time in one, its rows are first
    # rebuilt as an ordinary table with plain fields; one whose fields admit
    # `missing` is scored as data, which Mooncake refuses to follow.
    using Random: Xoshiro
    draws = (rand(Xoshiro(s), law(5.0); max_individuals = 6) for s in 1:200)
    drawn = first(
        t for t in draws
            if any(c -> c.parent isa Int && c.n_children === 0, t.individuals)
    )
    leaf = findfirst(
        c -> c.parent isa Int && c.n_children === 0, drawn.individuals
    )
    plain_row(x::NamedTuple) =
        NamedTuple{keys(x)}(map(plain_row, Tuple(values(x))))
    plain_row(x) = x
    # Held as tuples, whose types are known, and made into vectors inside.
    # The leaf's onset is fitted; every row is rebuilt, so that none is the
    # stored constant.
    plain_individuals = Tuple(plain_row(c) for c in drawn.individuals)
    plain_children = Tuple(plain_row(r) for r in drawn.children)
    fitted_drawn = let rows = plain_individuals, kids = [plain_children...]
        obs_time, k = drawn.obs_time, leaf
        function (θ)
            shift = θ[1] - 1.7
            individuals = map(rows) do c
                onset = c.course.onset + (c.id == k ? shift : zero(shift))
                merge(c, (course = merge(c.course, (; onset)),))
            end
            tree = (; individuals = [individuals...], children = kids, obs_time)
            return logpdf(law(θ[2]), tree)
        end
    end
    open_tree = (;
        drawn..., individuals = collect(drawn.individuals),
        children = collect(drawn.children),
    )
    open_rows(θ) = logpdf(law(θ[2]), open_tree)
    θ_tree = [1.7, 5.0]
    function slopes(f)
        h = 1.0e-5
        return map(([h, 0.0], [0.0, h])) do e
            (f(θ_tree + e) - f(θ_tree - e)) / 2h
        end
    end
    # The right gradient, or an error, but never a wrong one or a zero.
    function right_or_error(f, backend)
        g = try
            gradient(f, backend, θ_tree)
        catch
            return true
        end
        return isapprox(g, collect(slopes(f)); rtol = 1.0e-6)
    end
    function tree_gradient_matches(f, backend)
        exact = collect(slopes(f))
        return isapprox(gradient(f, backend, θ_tree), exact; rtol = 1.0e-6)
    end
end

@testitem "ForwardDiff: a fitted time in a tree is an error" setup = [
    FittedTreeAD,
] tags = [:ad, :forwarddiff] begin
    using ForwardDiff
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_infections, AutoForwardDiff(), θ_tree
    )
end

@testitem "ReverseDiff: a fitted time in a tree is an error" setup = [
    FittedTreeAD,
] tags = [:ad, :reversediff] begin
    using ReverseDiff
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_infections, AutoReverseDiff(), θ_tree
    )
end

@testitem "Mooncake reverse: fitted times in a tree" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using Mooncake
    backend = AutoMooncake(config = nothing)
    @test tree_gradient_matches(fitted_infections, backend)
    @test tree_gradient_matches(fitted_contacts, backend)
    @test tree_gradient_matches(fitted_end, backend)
end

@testitem "Mooncake forward: fitted times in a tree" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using Mooncake
    @test tree_gradient_matches(fitted_infections, AutoMooncakeForward())
    @test tree_gradient_matches(fitted_contacts, AutoMooncakeForward())
    @test tree_gradient_matches(fitted_end, AutoMooncakeForward())
end

@testitem "Enzyme reverse: fitted times in a tree" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using Enzyme
    plain = AutoEnzyme(mode = Enzyme.Reverse)
    @test tree_gradient_matches(fitted_infections, plain)
    # A fitted `obs_time` alone gives the right gradient or `NaN`, never zero.
    slope = first(gradient(fitted_end, plain, θ_tree))
    exact = first(slopes(fitted_end))
    @test isnan(slope) || isapprox(slope, exact; rtol = 1.0e-6)
    active = Enzyme.set_runtime_activity(Enzyme.Reverse)
    @test_throws "runtime activity" gradient(
        fitted_infections, AutoEnzyme(mode = active), θ_tree
    )
end

@testitem "Enzyme forward: fitted times in a tree" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using Enzyme
    plain = AutoEnzyme(mode = Enzyme.Forward)
    @test tree_gradient_matches(fitted_infections, plain)
    @test tree_gradient_matches(fitted_contacts, plain)
    @test tree_gradient_matches(fitted_end, plain)
    active = Enzyme.set_runtime_activity(Enzyme.Forward)
    @test_throws "runtime activity" gradient(
        fitted_infections, AutoEnzyme(mode = active), θ_tree
    )
end

@testitem "ForwardDiff: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :forwarddiff] begin
    using ForwardDiff
    @test_throws "a fitted time in a branching tree" gradient(
        grouped_infections, AutoForwardDiff(), θ_tree
    )
end

@testitem "ReverseDiff: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :reversediff] begin
    using ReverseDiff
    @test_throws "a fitted time in a branching tree" gradient(
        grouped_infections, AutoReverseDiff(), θ_tree
    )
end

@testitem "ReverseDiff compiled: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :reversediff_compiled] begin
    using ReverseDiff
    @test_throws "a fitted time in a branching tree" gradient(
        grouped_infections, AutoReverseDiff(; compile = true), θ_tree
    )
end

@testitem "Enzyme reverse: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using Enzyme
    @test_throws "reads the times of a tree as data" gradient(
        grouped_infections, AutoEnzyme(mode = Enzyme.Reverse), θ_tree
    )
end

@testitem "Enzyme forward: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using Enzyme
    @test_throws "reads the times of a tree as data" gradient(
        grouped_infections, AutoEnzyme(mode = Enzyme.Forward), θ_tree
    )
end

@testitem "Mooncake reverse: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using Mooncake
    @test_throws "Mooncake cannot follow `group_records`" gradient(
        grouped_infections, AutoMooncake(config = nothing), θ_tree
    )
end

@testitem "Mooncake forward: group_records refuses a fitted time" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using Mooncake
    @test_throws "Mooncake cannot follow `group_records`" gradient(
        grouped_infections, AutoMooncakeForward(), θ_tree
    )
end

# A tree with a parent's isolation not yet seen: a child that reads it as a
# cut-off is scored as it is, and one that reads it otherwise is averaged over
# when the isolation comes. A fitted birth time moves the start of that
# average, which the backends that follow fitted times must follow too.
@testsnippet UnseenEventAD begin
    using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake
    using ADTypes: AutoMooncakeForward, AutoReverseDiff
    using ComposedDistributions
    using DifferentiationInterface: gradient
    using Distributions: Dirac, Exponential, LogNormal, Poisson, logpdf,
        truncated

    course = sequential(
        :onset => LogNormal(1.5, 0.5), :isolation => Exponential(2.0)
    )
    cut_law(m) = branching(
        Poisson(3.0), course,
        compete(
            :birth => Exponential(m),
            :isolate => varying(
                Dirac; covariate = :parent_isolation, reference = Dirac(Inf)
            )
        )
    )
    open_law(m) = branching(
        Poisson(3.0), course,
        varying(
            t -> isinf(t) ? Exponential(m) :
                truncated(Exponential(m); upper = t);
            covariate = :parent_isolation, reference = Exponential(m)
        )
    )
    case(id, parent, time, onset, n) = (;
        id, parent, birth_time = time, n_children = n,
        course = (; onset, isolation = missing),
    )
    unseen_tree = (
        individuals = [
            case(1, missing, 0.0, 1.0, 1), case(2, 1, 1.5, missing, missing),
        ],
        children = [(parent = 1, child = 2, outcome = :birth, time = 1.5)],
        obs_time = 3.0,
    )
    # The second case, born at `t`, has a child of its own, so its average
    # starts at a time that moves with `t`.
    fitted_tree(t) = (
        individuals = [
            case(1, missing, 0.0, 1.0, 1), case(2, 1, t, 0.3, 1),
            case(3, 2, t + 0.8, missing, missing),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = t),
            (parent = 2, child = 3, outcome = :birth, time = 0.8),
        ],
        obs_time = 3.0,
    )
    θ_unseen = [2.0]
    θ_fitted = [2.0, 1.2]
    cut_score(θ) = logpdf(cut_law(θ[1]), unseen_tree)
    open_score(θ) = logpdf(open_law(θ[1]), unseen_tree)
    fitted_score(θ) = logpdf(open_law(θ[1]), fitted_tree(θ[2]))
    function slopes(f, θ)
        h = 1.0e-6
        return map(eachindex(θ)) do i
            e = zeros(length(θ))
            e[i] = h
            (f(θ + e) - f(θ - e)) / 2h
        end
    end
    gradient_matches(f, backend, θ; rtol = 1.0e-6) =
        isapprox(gradient(f, backend, θ), slopes(f, θ); rtol)
end

@testitem "ForwardDiff: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :forwarddiff] begin
    using ForwardDiff
    backend = AutoForwardDiff()
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_score, backend, θ_fitted
    )
end

@testitem "ReverseDiff: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :reversediff] begin
    using ReverseDiff
    backend = AutoReverseDiff()
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_score, backend, θ_fitted
    )
end

@testitem "ReverseDiff compiled: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :reversediff_compiled] begin
    using ReverseDiff
    backend = AutoReverseDiff(; compile = true)
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_score, backend, θ_fitted
    )
end

@testitem "Enzyme reverse: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test gradient_matches(
        fitted_score, backend, θ_fitted; rtol = 1.0e-5
    )
end

@testitem "Enzyme forward: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using Enzyme
    backend = AutoEnzyme(mode = Enzyme.Forward)
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test gradient_matches(
        fitted_score, backend, θ_fitted; rtol = 1.0e-5
    )
end

@testitem "Mooncake reverse: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using Mooncake
    backend = AutoMooncake(config = nothing)
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test gradient_matches(
        fitted_score, backend, θ_fitted; rtol = 1.0e-5
    )
end

@testitem "Mooncake forward: a parent's event not seen" setup = [
    UnseenEventAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using Mooncake
    backend = AutoMooncakeForward()
    @test gradient_matches(cut_score, backend, θ_unseen)
    @test gradient_matches(
        open_score, backend, θ_unseen; rtol = 1.0e-5
    )
    @test gradient_matches(
        fitted_score, backend, θ_fitted; rtol = 1.0e-5
    )
end

@testitem "ForwardDiff: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :forwarddiff] begin
    using ForwardDiff
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_drawn, AutoForwardDiff(), θ_tree
    )
    @test tree_gradient_matches(open_rows, AutoForwardDiff())
end

@testitem "ReverseDiff: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :reversediff] begin
    using ReverseDiff
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_drawn, AutoReverseDiff(), θ_tree
    )
    @test tree_gradient_matches(open_rows, AutoReverseDiff())
end

@testitem "ReverseDiff compiled: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :reversediff_compiled] begin
    using ReverseDiff
    @test_throws "a fitted time in a branching tree" gradient(
        fitted_drawn, AutoReverseDiff(; compile = true), θ_tree
    )
    @test tree_gradient_matches(open_rows, AutoReverseDiff(; compile = true))
end

@testitem "Enzyme reverse: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using Enzyme
    @test right_or_error(fitted_drawn, AutoEnzyme(mode = Enzyme.Reverse))
    @test tree_gradient_matches(open_rows, AutoEnzyme(mode = Enzyme.Reverse))
end

@testitem "Enzyme forward: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using Enzyme
    @test right_or_error(fitted_drawn, AutoEnzyme(mode = Enzyme.Forward))
    @test tree_gradient_matches(open_rows, AutoEnzyme(mode = Enzyme.Forward))
end

@testitem "Mooncake reverse: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using Mooncake
    @test tree_gradient_matches(fitted_drawn, AutoMooncake(config = nothing))
    @test_throws "Mooncake cannot follow a tree whose rows" gradient(
        open_rows, AutoMooncake(config = nothing), θ_tree
    )
end

@testitem "Mooncake forward: a fitted time put into a drawn tree" setup = [
    FittedTreeAD,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using Mooncake
    @test tree_gradient_matches(fitted_drawn, AutoMooncakeForward())
    @test_throws "Mooncake cannot follow a tree whose rows" gradient(
        open_rows, AutoMooncakeForward(), θ_tree
    )
end

# Every backend can agree on a wrong gradient when a term is lost before any of
# them sees it, so these are checked against values worked out by hand.
@testitem "ForwardDiff: a fitted edge of a race's delay" tags = [
    :ad, :forwarddiff,
] begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions
    using DifferentiationInterface: derivative
    using Distributions: Dirac, Exponential, Uniform, logpdf, mean, probs
    using ForwardDiff

    slope(f, x) = derivative(f, AutoForwardDiff(), x)
    other = Exponential(5.0)
    shifted(m) = probs(compete(:a => m + Exponential(2.0), :b => other))
    @test slope(m -> shifted(m).a, 3.0) ≈ -exp(-3 / 5) / 7 rtol = 1.0e-6
    @test slope(m -> shifted(m).b, 3.0) ≈ exp(-3 / 5) / 7 rtol = 1.0e-6

    # `P(U < E) = 5 (1 - exp(-u / 5)) / u` for `U` uniform on `[0, u]`.
    bounded(u) = probs(compete(:a => Uniform(0.0, u), :b => other)).a
    share = 5 * (1 - exp(-3 / 5)) / 3
    @test slope(bounded, 3.0) ≈ (exp(-3 / 5) - share) / 3 rtol = 1.0e-6

    # The mean of the first of two uniforms, on `[0, u]` and `[0, u + 1]`, is
    # `u / 2 - u^2 / (6 (u + 1))`.
    first_of(u) = mean(
        compete(:a => Uniform(0.0, u), :b => Uniform(0.0, u + 1))
    )
    @test slope(first_of, 3.0) ≈ 0.34375 rtol = 1.0e-6

    # A fixed time cuts the other delay off: the density at 1 is divided by the
    # chance of an exponential time before the cut.
    cut(t) = logpdf(outcome_time(compete(:a => other, :b => Dirac(t)), :a), 1.0)
    @test slope(cut, 3.0) ≈ -exp(-3 / 5) / (5 * (1 - exp(-3 / 5))) rtol = 1.0e-6
end

# A tape recorded at one point must be right at a distant one, where the panels,
# searches and tails chosen from the parameters are different. The tapes are
# compiled here, as DifferentiationInterface does not compile one for a scenario
# with contexts.
@testitem "ReverseDiff compiled: replays far from the recording" tags = [
    :ad, :reversediff_compiled,
] begin
    using ADFixtures, ForwardDiff, ReverseDiff

    function is_scored(f, x)
        try
            return isfinite(f(x))
        catch e
            e isa ArgumentError || rethrow()
            return false
        end
    end
    # A tape that keeps the points of an average is an error far away, which
    # "averages over an event not seen" tests.
    keeps_points = "Branching birth before an unseen onset logpdf"
    far = filter(s -> s.name != keeps_points, ADFixtures.scenarios())
    @testset "$(scenario.name)" for scenario in far
        data = map(c -> c.data, scenario.contexts)
        f = θ -> scenario.f(θ, data...)
        x = scenario.x
        points = filter(
            p -> is_scored(f, p), [
                x, 1.7 .* x, [isodd(i) ? 2.5v : 0.4v for (i, v) in pairs(x)],
                [isodd(i) ? 0.4v : 2.5v for (i, v) in pairs(x)],
            ]
        )
        @test length(points) > 1
        # A score with a value has a gradient, and one that is zero at every
        # point tests nothing.
        gradients = [ForwardDiff.gradient(f, p) for p in points]
        @test all(g -> all(isfinite, g), gradients)
        @test any(g -> maximum(abs, g) > 1.0e-12, gradients)
        for recorded in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
            for (p, gradient) in zip(points, gradients)
                replayed = ReverseDiff.gradient!(zero(p), tape, p)
                @test replayed ≈ gradient rtol = 1.0e-7
            end
        end
    end
end

@testitem "ReverseDiff compiled: steps whose range is fitted" tags = [
    :ad, :reversediff_compiled,
] begin
    using ComposedDistributions, Distributions, ForwardDiff, Random, ReverseDiff
    using ComposedDistributions: group_records

    other, onset = Gamma(2.0, 2.5), LogNormal(0.5, 0.6)
    # Each with the numbers at which it can end after 3 days, and those at which
    # it cannot. In the first, every step of the drawn trees is possible.
    steps = (
        shift = (θ -> Gamma(2.0, θ[1]) + θ[2], [1.2, 0.01], [1.2, 9.0]),
        uniform = (θ -> Uniform(0.0, θ[1] * θ[2]), [1.2, 20.0], [1.2, 0.1]),
        cut = (
            θ -> truncated(Normal(3 * θ[1], 2.0); lower = θ[2]),
            [1.2, 0.01], [1.2, 9.0],
        ),
        mixed_shifts = (
            θ -> MixtureModel(
                [Gamma(2.0, θ[1]) + θ[2], Gamma(3.0, θ[1]) + θ[2]], [0.4, 0.6]
            ), [1.2, 0.01], [1.2, 9.0],
        ),
    )
    race(L) = compete(:x => L, :y => other)
    split(L) = resolve(:x => L, :y => other; share = (x = 0.3, y = 0.7))
    # The largest of some drawn trees.
    drawn(law) = argmax(
        tree -> length(tree.individuals),
        [
            rand(Xoshiro(i), law; max_time = 12.0, max_individuals = 10)
                for i in 1:20
        ]
    )
    alike(L, child) = branching(Poisson(1.5), L, child)
    grouped(L) = branching(
        Poisson, L, other; groups = [1.0 0.3; 0.4 0.7], start = [0.6, 0.4]
    )
    tree = drawn(alike(other, other))
    trees = group_records(alike(other, other), [tree, tree])
    raced = drawn(alike(other, compete(:birth => other, :stop => other)))
    chained = drawn(alike(sequential(:on => other, :off => other), other))
    in_groups = drawn(grouped(other))
    hidden = merge(
        in_groups, (
            individuals = [
                (; r..., group = missing) for r in in_groups.individuals
            ],
        )
    )
    won = (origin = 0.0, x = 3.0, y = missing)
    scorers = (
        step = L -> logpdf(
            sequential(:a_b => L, :b_c => onset), (a_b = 3.0, b_c = 1.0)
        ),
        events = L -> logpdf(
            sequential(:a_b => L, :b_c => onset), (a = 0.0, b = 3.0, c = 5.0)
        ),
        chosen = L -> logpdf(choose(:p => L, :q => other), 3.0; kind = :p),
        chosen_record = L -> logpdf(
            choose(:p => L, :q => other), (kind = :p, value = 3.0)
        ),
        race = L -> logpdf(race(L), won),
        split = L -> logpdf(split(L), won),
        any_of_race = L -> logpdf(race(L), 3.0),
        any_of_split = L -> logpdf(split(L), 3.0),
        time_in_race = L -> logpdf(outcome_time(race(L), :x), 3.0),
        time_in_split = L -> logpdf(outcome_time(split(L), :x), 3.0),
        course = L -> logpdf(alike(L, other), tree),
        child = L -> logpdf(alike(other, L), tree),
        read_once = L -> logpdf(alike(L, other), trees),
        chained = L -> logpdf(
            alike(sequential(:on => L, :off => other), other), chained
        ),
        raced_child = L -> logpdf(
            alike(other, compete(:birth => L, :stop => other)), raced
        ),
        groups = L -> logpdf(grouped(L), hidden),
    )
    @testset "$score, $step" for score in keys(scorers), step in keys(steps)
        law, possible, impossible = steps[step]
        f(θ) = scorers[score](law(θ))
        for (from, to) in ((possible, impossible), (impossible, possible))
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, from))
            gradient = ReverseDiff.gradient!(zeros(2), tape, to)
            @test all(isfinite, gradient)
            f(to) == -Inf || @test gradient ≈ ForwardDiff.gradient(f, to)
        end
        @test isfinite(f(possible))
    end
end

@testitem "ReverseDiff compiled: averages over an event not seen" tags = [
    :ad, :reversediff_compiled,
] begin
    using ADFixtures, ComposedDistributions, Distributions, ForwardDiff
    using ReverseDiff

    # One infection by a case whose onset had not been seen by day 6.
    row(id, parent, birth_time, n_children) = (;
        id, parent, birth_time, n_children, course = missing,
    )
    tree = (;
        individuals = [row(1, missing, 0.0, 1), row(2, 1, 2.0, missing)],
        children = [(; parent = 1, child = 2, outcome = :birth, time = 2.0)],
        obs_time = 6.0,
    )
    by_onset(f) = varying(f; covariate = :parent_course)
    law(course, child) = branching(Poisson(1.5), course, by_onset(child))
    replayed(f, from, to) = ReverseDiff.gradient!(
        zero(to), ReverseDiff.compile(ReverseDiff.GradientTape(f, from)), to
    )

    # No function holds a fitted number, so the average is worked out again.
    spread = 2.0
    fixed(θ) = law(Gamma(2.0, θ[1]) + θ[2], onset -> Normal(onset, spread))
    capped(θ) = law(Uniform(0.0, θ[1] * θ[2]), onset -> Normal(onset, spread))
    for (b, points) in (
            fixed => ([1.2, 0.1], [1.5, 9.0], [4.0, 3.0]),
            capped => ([1.0, 9.0], [1.0, 5.0], [2.0, 20.0]),
        )
        f(θ) = logpdf(b(θ), tree)
        for from in points, to in points
            gradient = replayed(f, from, to)
            @test all(isfinite, gradient)
            f(to) == -Inf || @test gradient ≈ ForwardDiff.gradient(f, to)
        end
    end

    # One that does keeps the points, and says so where they do not serve.
    held(θ) = logpdf(
        law(Gamma(2.0, θ[1]), onset -> Normal(onset + θ[2], 2.0)), tree
    )
    at = [2.5, 0.5]
    near = replayed(held, 1.05 .* at, at)
    @test near ≈ ForwardDiff.gradient(held, at) rtol = 1.0e-6
    @test_throws "keeps the times" replayed(held, [0.4, 0.5], at)
    # The birth starts at a fitted time from the onset, which moves.
    starts(θ) = logpdf(
        law(Gamma(2.0, 2.5), onset -> Gamma(θ[1], 2.0) + (onset - θ[2])), tree
    )
    @test replayed(starts, [2.0, 9.0], [2.2, 9.0]) ≈
        ForwardDiff.gradient(starts, [2.2, 9.0]) rtol = 1.0e-6
    @test_throws "keeps the times" replayed(starts, [2.0, 9.0], [2.0, 8.0])

    # The same far points with fitted numbers in the function and without. With
    # them a replay is right or this error, and never a wrong gradient.
    function scored(name)
        scenario = only(s for s in ADFixtures.scenarios() if s.name == name)
        data = map(c -> c.data, scenario.contexts)
        return θ -> scenario.f(θ, data...)
    end
    onsets = ([1.5, 0.5], [1.9, 0.9], [3.0, 0.5], [1.5, 0.2])
    again = scored("Branching birth before an unseen fitted onset logpdf")
    kept = scored("Branching birth before an unseen onset logpdf")
    function kept_or_refused(from, to)
        try
            return replayed(kept, from, to)
        catch e
            e isa ArgumentError && occursin("keeps the times", e.msg) ||
                rethrow()
            return nothing
        end
    end
    refused = map(Iterators.product(onsets, onsets)) do (from, to)
        point = [to; 1.3]
        @test replayed(again, [from; 1.0], point) ≈
            ForwardDiff.gradient(again, point) rtol = 1.0e-7
        point = [to; 0.7; 1.2]
        gradient = kept_or_refused([from; 0.2; 1.5], point)
        gradient === nothing && return true
        @test gradient ≈ ForwardDiff.gradient(kept, point) rtol = 1.0e-7
        return false
    end
    @test sum(refused) == 5
end

@testitem "ReverseDiff compiled: groups that become possible" tags = [
    :ad, :reversediff_compiled,
] begin
    using ComposedDistributions, Distributions, ForwardDiff, Random, ReverseDiff

    law(θ) = branching(
        Poisson, Gamma(θ[1], 1.5), Gamma(2.0, 2.5);
        groups = [1.0 θ[2]; θ[3] 0.7], start = [θ[4], 1 - θ[4]]
    )
    at = [2.0, 0.3, 0.4, 0.6]
    drawn = argmax(
        tree -> length(tree.individuals),
        [rand(Xoshiro(s), law(at); max_individuals = 12) for s in 1:20]
    )
    @test length(drawn.individuals) >= 10
    @test Set(r.group for r in drawn.individuals) == Set(1:2)
    # The group of every other individual is not known.
    hidden = merge(
        drawn, (
            individuals = [
                (; r..., group = iseven(i) ? missing : r.group)
                    for (i, r) in enumerate(drawn.individuals)
            ],
        )
    )
    f(θ) = logpdf(law(θ), hidden)
    # Groups that never mix, in one way or both, and an ancestor's group.
    for zero_at in ([2], [2, 3], [4])
        none = [i in zero_at ? 0.0 : v for (i, v) in enumerate(at)]
        for (from, to) in ((none, at), (at, none))
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, from))
            gradient = ReverseDiff.gradient!(zeros(4), tape, to)
            @test all(isfinite, gradient)
            isfinite(f(to)) &&
                @test gradient ≈ ForwardDiff.gradient(f, to)
        end
    end
end

@testitem "ReverseDiff: covariate functions and second derivatives" tags = [
    :ad, :reversediff_compiled,
] begin
    using ComposedDistributions, Distributions, ForwardDiff, ReverseDiff
    using ComposedDistributions: instantiate, varying

    hidden = (onset = 0.0, admit = missing, death = 6.0, interval = 1.0)
    # The function of age holds a fitted value.
    function by_age(θ)
        level = θ[1]
        tree = sequential(
            :onset_admit => varying(
                age -> Gamma(exp(level + θ[2] * age), 1.0); covariate = :age
            ),
            :admit_death => LogNormal(0.5, 0.5)
        )
        return logpdf(instantiate(tree; age = 2.0), hidden)
    end
    at, far = [0.3, 0.1], [0.8, -0.2]
    @test ReverseDiff.gradient(by_age, at) ≈ ForwardDiff.gradient(by_age, at)
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(by_age, at))
    @test ReverseDiff.gradient!(zeros(2), tape, far) ≈
        ForwardDiff.gradient(by_age, far)

    dated(θ) = logpdf(
        sequential(
            :onset_admit => Gamma(θ[1], θ[2]),
            :admit_death => LogNormal(θ[3], 0.5)
        ), hidden
    )
    x = [2.0, 1.0, 0.5]
    @test ForwardDiff.jacobian(y -> ReverseDiff.gradient(dated, y), x) ≈
        ForwardDiff.hessian(dated, x)
end

# A child whose function of its parent's event holds fitted numbers. A compiled
# ReverseDiff tape cannot replay such a function, so this is not in the
# registry, which runs on every backend: that one is held to its error here.
@testsnippet FittedInFunction begin
    using ADFixtures: backends
    using ComposedDistributions
    using ComposableRecurrences, CensoredDistributions
    using DifferentiationInterface: gradient
    using Distributions: Gamma, Normal, Poisson, truncated
    using LoweredDistributions: lower, Expectation
    using ForwardDiff, ReverseDiff, Mooncake, Enzyme

    function expected(course, delay)
        child = varying(
            delay; covariate = :parent_course, reference = course
        )
        ops = lower(
            branching(Poisson(1.5), course, child), Expectation;
            max_delay = 25, cutoff = nothing
        )
        return sum(ops.birth(ones(20); add = ops.seeds(20)))
    end
    # Births that can come before the event, and births that start with it, over
    # a time that is narrow beside the event's.
    function around_onset(θ)
        course = Gamma(θ[3], θ[4])
        before = t -> truncated(Normal(t - θ[1], θ[2]); lower = 0.0)
        after = t -> Gamma(0.5, θ[1]) + t
        return expected(course, before) + expected(course, after)
    end
    θ_onset = [1.0, 2.0, 3.0, 1.5]
    function right_on(name)
        backend = only(b.backend for b in backends() if b.name == name)
        reference = ForwardDiff.gradient(around_onset, θ_onset)
        return isapprox(
            gradient(around_onset, backend, θ_onset), reference; rtol = 1.0e-6
        )
    end
end

@testitem "ForwardDiff: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :forwarddiff] begin
    h = 1.0e-5
    slopes = map(1:4) do i
        step = [j == i ? h : 0.0 for j in 1:4]
        (around_onset(θ_onset + step) - around_onset(θ_onset - step)) / 2h
    end
    @test ForwardDiff.gradient(around_onset, θ_onset) ≈ slopes rtol = 1.0e-5
end

@testitem "ReverseDiff: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :reversediff] begin
    @test right_on("ReverseDiff (tape)")
end

@testitem "ReverseDiff compiled: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :reversediff_compiled] begin
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(around_onset, θ_onset))
    @test_throws "cannot replay a compiled tape" ReverseDiff.gradient!(
        zeros(4), tape, 1.1 .* θ_onset
    )
end

@testitem "Mooncake reverse: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    @test right_on("Mooncake reverse")
end

@testitem "Mooncake forward: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    @test right_on("Mooncake forward")
end

@testitem "Enzyme reverse: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    @test right_on("Enzyme reverse")
end

@testitem "Enzyme forward: a fitted number in a child's function" setup = [
    FittedInFunction,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    @test right_on("Enzyme forward")
end

# Grouped records are one step for a reverse pass, which takes a first
# derivative only. Inside another derivative each record is scored as usual.
@testsnippet SecondDerivative begin
    using ADTypes: AutoForwardDiff
    using ComposedDistributions, ForwardDiff
    using ComposedDistributions: group_records
    using DifferentiationInterface: Constant, SecondOrder, hessian
    using Distributions: Gamma, LogNormal, logpdf

    dated(θ) = sequential(
        :a_b => LogNormal(θ[1], 0.5), :b_c => Gamma(2.0, θ[2])
    )
    score(θ, records) = logpdf(dated(θ), records)
    θ_dated = [1.0, 1.2]
    open_dates = group_records(
        dated(θ_dated), NamedTuple[
            (a = 0.0, b = missing, c = 3.0), (a = 0.0, b = 1.0, c = 2.5),
        ]
    )
    function second_is_right(backend)
        found = hessian(
            score, SecondOrder(backend, AutoForwardDiff()), θ_dated,
            Constant(open_dates)
        )
        right = ForwardDiff.hessian(θ -> score(θ, open_dates), θ_dated)
        return found ≈ right
    end
end

@testitem "ReverseDiff: a second derivative of grouped records" setup = [
    SecondDerivative,
] tags = [:ad, :reversediff] begin
    using ReverseDiff
    f(θ) = score(θ, open_dates)
    @test ForwardDiff.jacobian(θ -> ReverseDiff.gradient(f, θ), θ_dated) ≈
        ForwardDiff.hessian(f, θ_dated)
end

@testitem "Mooncake reverse: a second derivative of grouped records" setup = [
    SecondDerivative,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    using Mooncake
    @test second_is_right(AutoMooncake(config = nothing))
end

# With runtime activity on, Enzyme passes a constant vector as its own
# derivative, and a slope added to it would change the data.
@testitem "Enzyme: a plan's vector that is its own derivative" tags = [
    :ad, :enzyme, :enzyme_reverse,
] begin
    using ComposedDistributions, Distributions, Enzyme
    using ComposedDistributions: group_records, _plan_gradient, _run_plan,
        _step_laws, _step_values
    tree = sequential(:a_b => Gamma(2.0, 1.5), :b_c => LogNormal(0.5, 0.8))
    records = [
        (a = 0.0, b = 1.0 * i, c = 1.0 * (i + j), interval = 1.0)
            for i in 1:6 for j in 1:5
    ]
    plan = group_records(tree, records).days.plan
    values = Tuple(
        map(_step_laws(tree), plan.steps) do law, steps
            _step_values(law, plan.width, steps)
        end
    )
    _, slopes = _plan_gradient(values, plan)
    slope_along(back) =
        sum(sum(v .* slope) for (v, slope) in zip(back, slopes))
    for on in (false, true)
        mode(m) = on ? Enzyme.set_runtime_activity(m) : m
        held = deepcopy(values)
        back = (zero(held[1]), held[2])
        Enzyme.autodiff(
            mode(Enzyme.Reverse), _run_plan, Active,
            Duplicated(held, back), Const(plan)
        )
        @test back[1] ≈ slopes[1]
        @test held[2] ≈ (on ? values[2] : values[2] .+ slopes[2])

        held = deepcopy(values)
        along = only(
            Enzyme.autodiff(
                mode(Enzyme.Forward), _run_plan,
                Duplicated(held, held), Const(plan)
            )
        )
        @test along ≈ (on ? 0.0 : slope_along(values)) atol = 1.0e-8
        @test held == values
    end
end

@testitem "Enzyme reverse: a second derivative of grouped records" setup = [
    SecondDerivative,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    @test second_is_right(AutoEnzyme(mode = Enzyme.Reverse))

    # Enough records for a plan, whose rule would be wrong for ForwardDiff's
    # numbers.
    planned = group_records(
        dated(θ_dated), [
            (a = 0.0, b = 1.0 * b, c = 1.0 * (b + c), interval = 1.0)
                for b in 0:6 for c in 0:4
        ]
    )
    plan = planned.days.plan
    laws = ComposedDistributions._step_laws(dated(θ_dated))
    values = Tuple(
        map(laws, plan.steps) do law, steps
            ComposedDistributions._step_values(law, plan.width, steps)
        end
    )
    duals = map(v -> ForwardDiff.Dual{:tag}.(v, 1.0), values)
    slope(vs, plan) =
        ForwardDiff.partials(ComposedDistributions._run_plan(vs, plan), 1)
    @test_throws "second derivative" Enzyme.autodiff(
        Enzyme.Reverse, Enzyme.Const(slope), Enzyme.Active,
        Enzyme.Duplicated(duals, Enzyme.make_zero(duals)), Enzyme.Const(plan)
    )
end

@testitem "Enzyme reverse: a constant global of records" tags = [
    :ad, :enzyme, :enzyme_reverse,
] begin
    using ADTypes: AutoEnzyme
    using ComposedDistributions, Distributions
    using DifferentiationInterface: gradient
    using Enzyme
    using ForwardDiff: ForwardDiff
    const RECORDS = [
        (a = 0.0, b = 1.0, c = 3.0), (a = 0.0, b = 2.0, c = 2.5),
    ]
    score(θ) = logpdf(
        sequential(:a_b => Gamma(θ[1], θ[2]), :b_c => Gamma(θ[3], θ[4])),
        RECORDS
    )
    at = [2.0, 1.5, 1.4, 3.0]
    @test gradient(score, AutoEnzyme(mode = Enzyme.Reverse), at) ≈
        ForwardDiff.gradient(score, at)
end

@testsnippet ImpossibleRecords begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: group_records
    using DifferentiationInterface: Constant, gradient

    chain(θ) = sequential(
        :a_b => LogNormal(θ[1], θ[2]), :b_c => Gamma(θ[3], θ[4])
    )
    seen(θ) = truncated(chain(θ); on = :b)
    ends(node) = θ -> sequential(
        :a_b => LogNormal(θ[1], θ[2]), :end => node(Gamma(θ[3], θ[4]))
    )
    split = ends(
        d -> resolve(
            :x => d, :y => Gamma(2.0, 1.0); share = (x = 0.3, y = 0.7)
        )
    )
    race = ends(d -> compete(:x => d, :y => Gamma(2.0, 1.0)))
    order = (a = 5.0, b = 2.0, c = 6.0)
    unseen = (a = 5.0, b = missing, c = 2.0)
    outcome = (a = 1.0, b = 5.0, x = 3.0, y = missing)
    daily(r) = merge(r, (interval = 1.0,))
    at = [1.5, 0.8, 2.0, 1.1]
    many = [
        (a = 1.0 * i, b = 1.0 * i + i % 5 - 1, c = 1.0 * i + j, interval = 1.0)
            for i in 1:6 for j in 0:3
    ]
    impossible = (
        (chain, order), (chain, daily(order)), (chain, unseen),
        (chain, daily(unseen)), (chain, (a_b = -3.0, b_c = 1.0)),
        (seen, merge(daily(order), (obs_time = 9.0,))),
        (split, outcome), (split, daily(outcome)),
        (race, outcome), (race, daily(outcome)),
        (chain, group_records(chain(at), [order, unseen])),
        (chain, group_records(chain(at), [daily(order), daily(unseen)])),
        (chain, group_records(chain(at), many)),
    )
    # Records that cannot happen score `-Inf`, with a derivative that a sum over
    # what may have happened can use.
    function have_gradients(backend)
        return all(impossible) do (tree, record)
            score(θ, r) = logpdf(tree(θ), r)
            score(at, record) == -Inf || return false
            return all(isfinite, gradient(score, backend, at, Constant(record)))
        end
    end
end

@testitem "ForwardDiff: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :forwarddiff] begin
    using ADTypes: AutoForwardDiff
    using ForwardDiff
    @test have_gradients(AutoForwardDiff())
end

@testitem "ReverseDiff: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :reversediff] begin
    using ADTypes: AutoReverseDiff
    using ReverseDiff
    @test have_gradients(AutoReverseDiff())
end

@testitem "ReverseDiff compiled: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :reversediff_compiled] begin
    using ADTypes: AutoReverseDiff
    using ReverseDiff
    @test have_gradients(AutoReverseDiff(compile = true))
end

@testitem "Mooncake reverse: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :mooncake, :mooncake_reverse] begin
    using ADTypes: AutoMooncake
    using Mooncake
    @test have_gradients(AutoMooncake(config = nothing))
end

@testitem "Mooncake forward: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :mooncake, :mooncake_forward] begin
    using ADTypes: AutoMooncakeForward
    using Mooncake
    @test have_gradients(AutoMooncakeForward(config = nothing))
end

@testitem "Enzyme reverse: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :enzyme, :enzyme_reverse] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    @test have_gradients(AutoEnzyme(mode = Enzyme.Reverse))
end

@testitem "Enzyme forward: records that cannot happen" setup = [
    ImpossibleRecords,
] tags = [:ad, :enzyme, :enzyme_forward] begin
    using ADTypes: AutoEnzyme
    using Enzyme
    @test have_gradients(AutoEnzyme(mode = Enzyme.Forward))
end

# A tape recorded where the record cannot happen and replayed where it can, and
# the other way round.
@testitem "ReverseDiff compiled: replays in and out of order" tags = [
    :ad, :reversediff_compiled,
] begin
    using ComposedDistributions, Distributions, ForwardDiff, ReverseDiff
    using ComposedDistributions: group_records

    shifted(θ, start) = sequential(
        :a_b => LogNormal(θ[1], θ[2]) + start, :b_c => Gamma(θ[3], θ[4])
    )
    plain(θ) = sequential(
        :a_b => LogNormal(θ[1], θ[2]), :b_c => Gamma(θ[3], θ[4])
    )
    times = (a = 0.0, b = 2.5, c = 6.0)
    groups = group_records(
        plain([1.5, 0.8, 2.0, 1.1]), [times, (a = 0.0, b = missing, c = 5.0)]
    )
    # The last number is a fitted time or a fitted shift: the record can happen
    # with the first of the two given, and not with the second.
    by_time(record) = (θ -> logpdf(plain(θ), record(θ[5])), 2.0, -3.0)
    by_shift(record, no) = (θ -> logpdf(shifted(θ, θ[5]), record), 1.0, no)
    cases = (
        by_time(t -> (a_b = t, b_c = 1.0)),
        by_time(t -> (a_b = t, b_c = 1.0, count = 3)),
        by_time(t -> (a = 0.0, b = t, c = 6.0)),
        by_time(t -> (a = 0.0, b = t, c = 6.0, count = 3)),
        by_time(t -> (a = 0.3 * t, b = t + 0.5, c = 6.0, interval = 1.0)),
        by_time(t -> (a = 0.0, b = missing, c = t)),
        by_shift(times, 3.0), by_shift((a_b = 2.5, b_c = 1.0), 3.0),
        by_shift((a = 0.0, b = 2.0, c = 6.0, interval = 1.0), 5.0),
        by_shift(groups, 3.0),
    )
    for (f, can, cannot) in cases
        possible, impossible =
            [1.5, 0.8, 2.0, 1.1, can], [1.5, 0.8, 2.0, 1.1, cannot]
        @test isfinite(f(possible))
        @test f(impossible) == -Inf
        tape(θ) = ReverseDiff.compile(ReverseDiff.GradientTape(f, θ))
        for recorded in (possible, impossible)
            replayed = ReverseDiff.gradient!(zeros(5), tape(recorded), possible)
            @test replayed ≈ ForwardDiff.gradient(f, possible)
            @test all(
                isfinite, ReverseDiff.gradient!(
                    zeros(5), tape(recorded), impossible
                )
            )
        end
    end

    # A step that mixes two families.
    mixed(θ) = sequential(
        :a_b => MixtureModel(
            [Gamma(θ[1], θ[2]), LogNormal(0.5, θ[3])], [0.3, 0.7]
        ), :b_c => Gamma(2.0, 1.0)
    )
    at = [2.0, 1.1, 0.4]
    for record in ((a_b = 3.0, b_c = 1.0), (a = 0.0, b = 3.0, c = 4.0))
        f(θ) = logpdf(mixed(θ), record)
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, 1.1 .* at))
        @test ReverseDiff.gradient!(zeros(3), tape, at) ≈
            ForwardDiff.gradient(f, at)
    end
end

# Enzyme forward failed on this only when it was the first to compile the call,
# so no other test uses this tree, and it is not among the scenarios, which are
# compiled before.
@testitem "Enzyme forward: a step read by its name" tags = [
    :ad, :enzyme, :enzyme_forward,
] begin
    using ADTypes: AutoEnzyme
    using ComposedDistributions, Distributions, Enzyme
    using ComposedDistributions: event, reconstruct
    using DifferentiationInterface: Constant, gradient

    tree = sequential(
        :read_first => LogNormal(1.6, 0.4), :read_again => uncertain(
            LogNormal(1.0, 0.5); mu = Normal(1.0, 1.0),
            sigma = truncated(Normal(); lower = 0)
        )
    )
    function score(laws, times)
        total = logpdf(laws[1], times[1])
        for i in 2:length(times)
            total += logpdf(laws[i], times[i])
        end
        return total
    end
    function objective(x, tree, times)
        drawn = reconstruct(tree, x)
        return score([event(drawn, :read_again) for _ in 1:3], times)
    end
    times, (mu, sigma) = [2.0, 3.0, 5.0], (1.0, 0.5)
    z = (log.(times) .- mu) ./ sigma
    backend = AutoEnzyme(; mode = Enzyme.Forward, function_annotation = Const)
    @test gradient(
        objective, backend, [mu, sigma], Constant(tree), Constant(times)
    ) ≈ [sum(z), sum(abs2, z) - 3] ./ sigma
end
