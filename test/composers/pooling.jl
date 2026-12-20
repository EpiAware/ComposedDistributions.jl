# Partial-pooling tests: a `pool` spec inside `uncertain` drawing each member's
# parameter from a shared population distribution. Covers the non-centred
# (location-scale) and centred (general population) paths, the pooling spectrum
# (tie / independent / pool), the CD-aligned flat layout, the codec round-trip
# and collapse, and a prior-predictive shrinkage check.
#
# The distribution_to_logdensity/logdensity-dependent scoring/gradient tests
# live in DistributionsInference.jl with the rest of the inference layer.

@testitem "pool: constructor and validation" begin
    using ComposedDistributions: Uncertain, Pool
    using ComposedDistributions: pool
    using Distributions

    using ComposedDistributions: pool_group, pool_noncentred

    # Default: an estimated-LogNormal population, reparameterised non-centred.
    p = pool(:district)
    @test p isa Pool
    @test pool_group(p) === :district
    @test pool_noncentred(p)
    @test p.population isa Uncertain

    # An explicit location-scale population stays non-centred.
    q = pool(
        :region,
        uncertain(
            Normal(0.0, 1.0);
            mu = Normal(0.5, 0.3), sigma = truncated(
                Normal(0.0, 0.2); lower = 0
            )
        )
    )
    @test pool_noncentred(q)

    # A general population takes the centred path.
    r = pool(
        :g, uncertain(
            Gamma(2.0, 1.0);
            alpha = truncated(Normal(2, 1); lower = 0)
        )
    )
    @test !pool_noncentred(r)

    # A fixed (non-uncertain) population is allowed (no hyperparameters).
    @test pool(:g, LogNormal(0.5, 0.3)).population == LogNormal(0.5, 0.3)

    # Equality by group, population and parameterisation.
    @test pool(:g) == pool(:g)
    @test pool(:g) != pool(:h)
    @test pool(:g, Normal(0.0, 1.0)) != pool(:g, LogNormal(0.0, 1.0))

    # Non-centred cannot be forced on a general population.
    @test_throws ArgumentError pool(:g, Gamma(2.0, 1.0); noncentred = true)
    # But it can be forced off on a location-scale one (centred LogNormal).
    @test !pool_noncentred(pool(:g, LogNormal(0.0, 1.0); noncentred = false))
end

@testitem "pool: rides an uncertain leaf and is seen as uncertain" begin
    using ComposedDistributions: Uncertain, Pool
    using ComposedDistributions: event, pool
    using ComposedDistributions: update
    using Distributions

    leaf = uncertain(Gamma(2.0, 1.0); alpha = pool(:district))
    @test leaf isa Uncertain
    @test leaf.specs.alpha isa Pool
    @test has_uncertain(leaf)

    # An unknown parameter is rejected like any spec.
    @test_throws ArgumentError uncertain(Gamma(2.0, 1.0); rate = pool(:g))

    # `update` can also attach a pool spec (merge mode).
    attached = update(
        compose((a = Gamma(2.0, 1.0),)),
        (a = (alpha = pool(:g),),)
    )
    @test has_uncertain(attached)
    @test event(attached, :a).specs.alpha isa Pool
end

@testitem "pool: the pooling spectrum (tie / independent / pool)" begin
    using ComposedDistributions: pool
    using Distributions
    using ComposedDistributions: flat_dimension

    # Three strata whose `alpha` is estimated three ways; `theta` fixed at 1.0.
    # Complete pooling: one shared free `alpha` across every stratum (tie).
    complete = compose(
        (
            north = shared(
                :sh, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
            ),
            east = shared(
                :sh, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
            ),
            south = shared(
                :sh, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
            ),
        )
    )
    @test flat_dimension(complete) == 1

    # No pooling: three independent free shapes.
    independent = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
            east = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
            south = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
        )
    )
    @test flat_dimension(independent) == 3

    # Partial pooling: the default population's two hyperparameters (mu, sigma)
    # plus one latent per stratum, so 2 + K over K = 3 strata.
    partial = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        )
    )
    @test flat_dimension(partial) == 2 + 3
end

@testitem "pool: parameter rows are the population hypers plus one latent per member" begin
    using ComposedDistributions: pool
    using ComposedDistributions: _param_rows
    using Distributions
    using ComposedDistributions: flat_dimension

    model = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        )
    )
    tbl = _param_rows(model)

    # The population's hyperparameters are inventoried once under the group
    # edge.
    hyper = findall(==(:district), tbl.edge)
    @test tbl.param[hyper] == [:mu, :sigma]
    @test tbl.prior[hyper[1]] == Normal(0.0, 1.0)
    @test tbl.prior[hyper[2]] == truncated(Normal(0.0, 1.0); lower = 0.0)

    # One non-centred latent per member, labelled `<edge>.<param>.z`.
    z_rows = findall(==(:z), tbl.param)
    @test tbl.edge[z_rows] ==
        [Symbol("north.alpha"), Symbol("east.alpha"), Symbol("south.alpha")]
    @test all(tbl.prior[i] == Normal(0.0, 1.0) for i in z_rows)

    # 2 hyperparameters plus one latent per member (3 strata) = 5.
    @test flat_dimension(model) == 5
end

@testitem "pool: non-centred codec round-trip and reconstruction" begin
    using ComposedDistributions: event, pool
    using ComposedDistributions: update
    using Distributions
    using ComposedDistributions: flatten, unflatten

    model = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        )
    )

    x = [0.1, 0.5, 0.3, -0.2, 0.8]      # mu, sigma, z_north, z_east, z_south
    nt = unflatten(model, x)
    @test flatten(model, nt) == x

    # Collapsing at the draw reconstructs each stratum's alpha as
    # exp(mu + sigma*z_k), theta held at the template.
    collapsed = update(model, nt)
    @test !has_uncertain(collapsed)
    mu, sigma = 0.1, 0.5
    @test params(event(collapsed, :north))[1] ≈ exp(mu + sigma * 0.3)
    @test params(event(collapsed, :east))[1] ≈ exp(mu + sigma * -0.2)
    @test params(event(collapsed, :south))[1] ≈ exp(mu + sigma * 0.8)
    @test params(event(collapsed, :north))[2] ≈ 1.0    # theta fixed

    # A Normal population uses the identity link mu + sigma*z.
    real_model = compose(
        (
            a = uncertain(
                Normal(0.0, 1.0);
                mu = pool(
                    :g,
                    uncertain(
                        Normal(0.0, 1.0);
                        mu = Normal(0.0, 1.0),
                        sigma = truncated(Normal(0.0, 1.0); lower = 0)
                    )
                )
            ),
            b = uncertain(
                Normal(0.0, 1.0);
                mu = pool(
                    :g,
                    uncertain(
                        Normal(0.0, 1.0);
                        mu = Normal(0.0, 1.0),
                        sigma = truncated(Normal(0.0, 1.0); lower = 0)
                    )
                )
            ),
        )
    )
    rc = update(real_model, unflatten(real_model, [0.2, 0.4, 1.0, -1.0]))
    @test params(event(rc, :a))[1] ≈ 0.2 + 0.4 * 1.0
    @test params(event(rc, :b))[1] ≈ 0.2 + 0.4 * -1.0
end

# `_leaf_flatten_grouped`/`_leaf_flatten_walk_grouped` drive their recursion
# off `Val{names}` (mirroring `_leaf_extract` in introspection.jl and
# `_hyper_flatten_walk`) so `pname`'s value lives in the TYPE at every step,
# regardless of whether `leaf_param_names` itself folds. Every BUILT-IN leaf's
# `param_names` is a literal-tuple return that `@inferred`-folds anyway, so
# this needs a leaf whose parameter names come from something the compiler
# cannot constant-fold (here, a `Ref` read -- a realistic stand-in for a
# third-party distribution that just implements the plain Distributions.jl
# contract). Walking the names as a plain runtime `Tuple` would stop `pname`
# being a `Core.Const`, so `specs[pname]` could not resolve which field of the
# (heterogeneous) spec `NamedTuple` it needs, and the walk -- and `flatten`
# after it -- would silently widen to `Union`/`Any`.
#
# `unflatten`'s dual (`_leaf_entry_grouped`/`_leaf_walk_grouped`) has the
# same runtime-name-walk shape and is NOT `@inferred` below: this item covers
# only the flatten-direction walker.
@testitem "pool: flatten stays inferred when a leaf's param names are not \
    compile-time constants" begin
    using ComposedDistributions: pool
    using ComposedDistributions: flatten, unflatten
    using Distributions

    struct NonFoldableNameLeaf <: Distributions.ContinuousUnivariateDistribution
        mean::Float64
        sd::Float64
    end
    Distributions.params(m::NonFoldableNameLeaf) = (m.mean, m.sd)
    Distributions.logpdf(m::NonFoldableNameLeaf, x::Real) = logpdf(
        Normal(m.mean, m.sd), x
    )
    Base.minimum(::NonFoldableNameLeaf) = -Inf
    Base.maximum(::NonFoldableNameLeaf) = Inf
    # A `Ref` read is not effect-free, so this can't constant-fold even
    # though `leaf_param_names` still infers the concrete `Tuple{Symbol,
    # Symbol}` type -- exactly the "concrete type but not `Core.Const`" gap
    # the runtime name walk depended on being absent.
    names_ref = Ref{Tuple{Symbol, Symbol}}((:mean, :sd))
    ComposedDistributions.param_names(::NonFoldableNameLeaf) = names_ref[]
    function ComposedDistributions.leaf_ctor(::NonFoldableNameLeaf)
        return (a, b) -> NonFoldableNameLeaf(a, b)
    end

    tree = compose(
        (
            a = uncertain(NonFoldableNameLeaf(1.0, 2.0); mean = pool(:grp)),
            b = uncertain(NonFoldableNameLeaf(1.0, 2.0); mean = pool(:grp)),
        )
    )

    x = [0.3, -0.1, 0.5, 0.2]      # z_a, z_b, mu, sigma
    nt = unflatten(tree, x)
    @test @inferred(flatten(tree, nt)) == x
end

@testitem "pool: centred general population" begin
    using ComposedDistributions: event, pool
    using ComposedDistributions: update, _param_rows
    using Distributions
    using ComposedDistributions: flatten, unflatten, flat_dimension

    # A Gamma population (not location-scale) takes the centred path: each
    # member's alpha IS its latent, scored directly against the population.
    pop = uncertain(
        Gamma(2.0, 1.0);
        alpha = truncated(Normal(2.0, 1.0); lower = 0),
        theta = truncated(Normal(1.0, 1.0); lower = 0)
    )
    model = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
        )
    )

    tbl = _param_rows(model)
    # Two hyperparameters under the group edge, then each member's own alpha.
    @test tbl.param[findall(==(:g), tbl.edge)] == [:alpha, :theta]
    @test flat_dimension(model) == 4   # 2 hypers + 2 member latents

    x = [2.5, 1.2, 3.0, 1.5]           # pop alpha, pop theta, theta_a, theta_b
    nt = unflatten(model, x)
    @test flatten(model, nt) == x

    # Centred: the member's alpha is its latent directly.
    collapsed = update(model, nt)
    @test params(event(collapsed, :a))[1] ≈ 3.0
    @test params(event(collapsed, :b))[1] ≈ 1.5
end

@testitem "pool: centred rows and their population prior term" begin
    using ComposedDistributions: pool
    using Distributions
    using ComposedDistributions: centred_pool_rows, pool_centred_logprior,
        unflatten

    # A centred pooled parameter's prior is parameter-dependent (the population
    # is reconstructed at the current hyperparameters), so it is not in the
    # fixed per-row prior vector. These two are how DistributionsInference.jl
    # scores it: `centred_pool_rows` once at construction, then
    # `pool_centred_logprior` per draw.
    pop = uncertain(
        Gamma(2.0, 1.0);
        alpha = truncated(Normal(2.0, 1.0); lower = 0),
        theta = truncated(Normal(1.0, 1.0); lower = 0)
    )
    model = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
        )
    )

    rows = centred_pool_rows(model)
    @test length(rows) == 2
    @test [r[1] for r in rows] == [(:a,), (:b,)]
    @test [r[2] for r in rows] == [:alpha, :alpha]
    @test all(r -> r[3] == pool(:g, pop), rows)

    # pop alpha, pop theta, theta_a, theta_b: each member's latent IS its
    # alpha, scored against the population at the drawn hyperparameters.
    nt = unflatten(model, [2.5, 1.2, 3.0, 1.5])
    @test pool_centred_logprior(rows, nt) ≈
        logpdf(Gamma(2.5, 1.2), 3.0) + logpdf(Gamma(2.5, 1.2), 1.5)

    # A fixed population needs no hyperparameters and is scored as-is.
    fixed = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, Beta(2.0, 3.0))),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, Beta(2.0, 3.0))),
        )
    )
    fixed_rows = centred_pool_rows(fixed)
    fixed_nt = unflatten(fixed, [0.4, 0.7])
    @test pool_centred_logprior(fixed_rows, fixed_nt) ≈
        logpdf(Beta(2.0, 3.0), 0.4) + logpdf(Beta(2.0, 3.0), 0.7)

    # A non-centred (location-scale) population contributes no rows and no
    # term: its latents are ordinary `Normal(0, 1)` per-row priors.
    noncentred = compose(
        (
            a = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
            b = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
        )
    )
    @test isempty(centred_pool_rows(noncentred))
    @test pool_centred_logprior(
        centred_pool_rows(noncentred),
        unflatten(noncentred, [0.1, 0.2])
    ) == 0.0

    # A bare pooled leaf (no enclosing composer) has no name path, so its
    # row's path is the single empty-`Symbol` component — the same root-row
    # convention `required_parameters` pins for a bare uncertain leaf.
    bare = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, Beta(2.0, 3.0)))
    bare_rows = centred_pool_rows(bare)
    @test length(bare_rows) == 1
    @test bare_rows[1][1] == (Symbol(""),)
    @test bare_rows[1][2] == :alpha
end

@testitem "pool: rejects a hand-built update missing the population entry" begin
    using ComposedDistributions: pool
    using ComposedDistributions: update
    using Distributions

    # A hand-built update missing the population entry errors clearly.
    model = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g)),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g)),
        )
    )
    @test_throws ArgumentError update(
        model,
        (
            a = (alpha = (z = 0.1,), theta = 1.0),
            b = (alpha = (z = 0.2,), theta = 1.0),
        )
    )
end

@testitem "pool: rejects an inconsistent group" begin
    using ComposedDistributions: pool
    using Distributions
    using ComposedDistributions: validate_pool_groups

    # Every member of a group is one population, so two members declaring
    # different populations under the same group name are rejected. The guard
    # runs once at construction time in DistributionsInference.jl's fit
    # protocol, so drive it directly here.
    bad = compose(
        (
            a = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, Normal(0.0, 1.0))),
        )
    )
    @test_throws ArgumentError validate_pool_groups(bad)

    # A mismatched parameterisation on one shared population is the same
    # error: centred and non-centred members cannot share a group.
    mixed = compose(
        (
            a = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
            b = uncertain(
                Gamma(2.0, 1.0);
                alpha = pool(:g, LogNormal(0.0, 1.0); noncentred = false)
            ),
        )
    )
    @test_throws ArgumentError validate_pool_groups(mixed)

    # A consistent group passes and returns the tree.
    good = compose(
        (
            a = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
            b = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, LogNormal(0.0, 1.0))
            ),
        )
    )
    @test validate_pool_groups(good) === good
end

@testitem "pool/shared: rejects a name shared across roles" begin
    using ComposedDistributions: pool
    using Distributions
    using ComposedDistributions: validate_tree_names

    # A pool group and a shared tag with the same name silently clobber each
    # other in the readback merge; the name-collision guard rejects it.
    pool_vs_shared = compose(
        (
            a = shared(:g, Gamma(2.0, 1.0)),
            b = uncertain(Gamma(3.0, 1.0); alpha = pool(:g)),
        )
    )
    @test_throws ArgumentError validate_tree_names(pool_vs_shared)

    # A pool group colliding with a sibling root-level edge name collides at
    # the same root-lifted level.
    pool_vs_edge = compose(
        (
            g = Gamma(2.0, 1.0),
            b = uncertain(Gamma(3.0, 1.0); alpha = pool(:g)),
        )
    )
    @test_throws ArgumentError validate_tree_names(pool_vs_edge)

    # A shared tag colliding with a sibling root-level edge name, same guard.
    shared_vs_edge = compose(
        (
            g = Gamma(2.0, 1.0),
            b = shared(:g, LogNormal(0.5, 0.4)),
        )
    )
    @test_throws ArgumentError validate_tree_names(shared_vs_edge)
end

@testitem "pool/shared: legitimate tying is not a false positive" begin
    using ComposedDistributions: pool
    using Distributions
    using ComposedDistributions: validate_tree_names

    # The same shared tag tying a parameter across two branches is the
    # intended feature, not a collision, so it must still gate cleanly. The
    # tag name (`:inc`) is distinct from both root edge names (`:a`, `:b`)
    # and any pool group, so no guard fires.
    inc = shared(:inc, Gamma(2.0, 1.0))
    tied = compose(
        (
            a = inc,
            b = compose((src = LogNormal(0.5, 0.4), inc = inc)),
        )
    )
    @test validate_tree_names(tied) === nothing

    # Two distinct pool groups and a distinct shared tag, none colliding with
    # each other or with the root edge names, also gate cleanly.
    clean = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            b = uncertain(Gamma(3.0, 1.0); alpha = pool(:region)),
            c = shared(:tag1, LogNormal(0.5, 0.4)),
        )
    )
    @test validate_tree_names(clean) === nothing

    # A pool group name equal to a NESTED (non-root) edge name is not a
    # collision: the guard only checks the tree's own ROOT edge names
    # (`:a`, `:branch` here), not `:g` two levels down inside `:branch`.
    nested_reuse = compose(
        (
            a = Gamma(2.0, 1.0),
            branch = compose(
                (
                    g = Gamma(2.0, 1.0),
                    b = uncertain(Gamma(3.0, 1.0); alpha = pool(:g)),
                )
            ),
        )
    )
    @test validate_tree_names(nested_reuse) === nothing
end

@testitem "pool: rand draws a single-parameter marginal" begin
    using ComposedDistributions: pool
    using Distributions, Random

    # A tight population concentrates the marginal near exp(0) = 1.
    p = pool(
        :g,
        uncertain(
            LogNormal(0.0, 1.0);
            mu = Normal(0.0, 0.01),
            sigma = truncated(Normal(0.0, 0.01); lower = 0)
        )
    )
    draws = [rand(Xoshiro(i), p) for i in 1:500]
    @test all(>(0), draws)
    @test abs(sum(draws) / length(draws) - 1.0) < 0.1

    # `rand` on a pooled leaf draws its marginal (rebuilds the concrete leaf).
    leaf = uncertain(Gamma(2.0, 1.0); alpha = p)
    @test rand(Xoshiro(1), leaf) > 0
end

@testitem "pool: prior-predictive draws shrink toward the population" begin
    using ComposedDistributions: event, pool
    using ComposedDistributions: update
    using Distributions, Random, Statistics
    using ComposedDistributions: unflatten

    # A tight population theta, so pooled strata cluster; the unpooled strata
    # each carry the full spread.
    tight = uncertain(
        LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0),
        sigma = truncated(Normal(0.0, 0.15); lower = 0)
    )
    pooled = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, tight)),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, tight)),
            c = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, tight)),
        )
    )
    unpooled = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
            b = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
            c = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)),
        )
    )

    # Draw the joint prior-predictive by sampling the flat priors (the pooled
    # population is shared across strata within each draw) and reconstructing.
    # `composed_to_table`'s row order is the codec's own flat-slot order (the
    # codec/table consistency invariant, codec_consistency.jl), so the
    # estimated rows' `prior` column, filtered in table order, IS the flat
    # prior vector `flatten`/`unflatten` work with — no nested reassembly
    # needed.
    function within_draw_spread(tree, rng, n)
        tbl = composed_to_table(tree)
        fp = filter(!isnothing, tbl.prior[tbl.role .== :param])
        spreads = Float64[]
        for _ in 1:n
            x = [rand(rng, fp[i]) for i in eachindex(fp)]
            d = update(tree, unflatten(tree, x))
            shapes = [log(params(event(d, k))[1]) for k in (:a, :b, :c)]
            push!(spreads, std(shapes))
        end
        return mean(spreads)
    end

    rng = Xoshiro(42)
    pooled_spread = within_draw_spread(pooled, rng, 4000)
    unpooled_spread = within_draw_spread(unpooled, rng, 4000)
    # Pooled strata sit near the shared population, so their within-draw
    # cross-stratum spread is far smaller than the unpooled strata's.
    @test pooled_spread < 0.4 * unpooled_spread
end

@testitem "pool: a boundary proposal rebuilds without throwing" begin
    using ComposedDistributions: event, pool
    using ComposedDistributions: update, unflatten
    using Distributions
    using ForwardDiff

    # A non-centred pooled Gamma shape is exp(mu + sigma * z). With a very
    # negative mu it underflows to zero, as an AD or HMC proposal can. The
    # rebuild skips the argument check, so the log density is non-finite
    # instead of the constructor throwing `DomainError`.
    model = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        )
    )
    x = ForwardDiff.Dual.([-800.0, 0.5, 0.3, -0.2], 1.0)
    collapsed = update(model, unflatten(model, x))
    leaf = event(collapsed, :north)
    @test ForwardDiff.value(params(leaf)[1]) == 0.0
    @test !isfinite(ForwardDiff.value(logpdf(leaf, 1.0)))
    # The user-facing constructor still validates.
    @test_throws DomainError Gamma(0.0, 1.0)
end
