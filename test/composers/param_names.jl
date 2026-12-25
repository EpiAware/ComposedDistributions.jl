# Type-level leaf parameter names: `param_names`/`leaf_param_names`
# derive their answer from the leaf's own TYPE (fieldnames transliterated,
# matched against the arity of `params`), not from a curated table and not
# from the leaf's runtime values. These items pin the derived names for a
# representative slice of Distributions.jl, the value-tie stability property
# that is the whole point of a type-level (not value-level) derivation, the
# structural fallbacks, explicit-override precedence, wrapper read-through,
# and the identity guard that catches a field/params order mismatch a purely
# structural (type-only) rule cannot see.

@testitem "param_names: derived names for a representative slice" begin
    using Distributions

    @test ComposedDistributions.param_names(Normal(0.0, 1.0)) == (:mu, :sigma)
    @test ComposedDistributions.param_names(LogNormal(0.0, 1.0)) ==
        (:mu, :sigma)
    @test ComposedDistributions.param_names(Gamma(2.0, 1.0)) ==
        (:alpha, :theta)
    @test ComposedDistributions.param_names(Weibull(2.0, 1.0)) ==
        (:alpha, :theta)
    @test ComposedDistributions.param_names(Erlang(2, 1.0)) == (:alpha, :theta)
    @test ComposedDistributions.param_names(Exponential(1.0)) == (:theta,)
    @test ComposedDistributions.param_names(Uniform(0.0, 1.0)) == (:a, :b)
    @test ComposedDistributions.param_names(Beta(1.0, 1.0)) == (:alpha, :beta)
    @test ComposedDistributions.param_names(Cauchy(0.0, 1.0)) == (:mu, :sigma)
    @test ComposedDistributions.param_names(Laplace(0.0, 1.0)) ==
        (:mu, :theta)
    @test ComposedDistributions.param_names(TDist(3.0)) == (:nu,)
    @test ComposedDistributions.param_names(Poisson(1.0)) == (:lambda,)
    @test ComposedDistributions.param_names(VonMises(1.0, 1.0)) ==
        (:mu, :kappa)
    @test ComposedDistributions.param_names(NormalCanon(1.0, 1.0)) ==
        (:eta, :lambda)
    @test ComposedDistributions.param_names(JohnsonSU(0.0, 1.0, 0.0, 1.0)) ==
        (:xi, :lambda, :gamma, :delta)
    @test ComposedDistributions.param_names(TriangularDist(0.0, 1.0, 0.5)) ==
        (:a, :b, :c)
end

@testitem "param_names: stable under value ties" begin
    # The whole point of a type-level derivation: names come from the type
    # alone, so two instances of the same family with tied/equal parameter
    # values must still derive the same names as their non-tied counterparts.
    using Distributions

    @test ComposedDistributions.param_names(Gamma(2.0, 2.0)) == (:alpha, :theta)
    @test ComposedDistributions.param_names(DiscreteUniform(1, 1)) == (:a, :b)
    @test ComposedDistributions.param_names(NormalCanon(1.0, 1.0)) ==
        (:eta, :lambda)
    @test ComposedDistributions.param_names(VonMises(1.0, 1.0)) ==
        (:mu, :kappa)
    @test ComposedDistributions.param_names(Beta(1.0, 1.0)) == (:alpha, :beta)
    @test ComposedDistributions.param_names(TriangularDist(1.0, 1.0, 1.0)) ==
        (:a, :b, :c)
    @test ComposedDistributions.param_names(Hypergeometric(2, 2, 2)) ==
        (:ns, :nf, :n)
end

@testitem "param_names: structural fallbacks" begin
    using Distributions

    # `params` arity does not line up 1:1 with the struct's own fields.
    @test ComposedDistributions.param_names(Categorical([0.5, 0.5])) ==
        (:param_1,)
    @test ComposedDistributions.param_names(OrderStatistic(Normal(), 5, 2)) ==
        (:param_1, :param_2, :param_3, :param_4)
    # Zero parameters derives the empty tuple, not a fallback.
    @test ComposedDistributions.param_names(Kolmogorov()) == ()
end

@testitem "param_names: an explicit override still wins" begin
    using Distributions

    struct P372MomentLeaf <: ContinuousUnivariateDistribution
        mean::Float64
        sd::Float64
    end
    Distributions.params(d::P372MomentLeaf) = (d.mean, d.sd)
    ComposedDistributions.param_names(::P372MomentLeaf) = (:mean, :sd)

    @test ComposedDistributions.param_names(P372MomentLeaf(1.0, 2.0)) ==
        (:mean, :sd)
end

@testitem "param_names: reads through wrapper layers via get_dist" begin
    using Distributions

    @test ComposedDistributions.param_names(
        truncated(Gamma(2.0, 1.0); upper = 10.0)
    ) == (:alpha, :theta)
    @test ComposedDistributions.param_names(
        censored(Gamma(2.0, 1.0); upper = 10.0)
    ) == (:alpha, :theta)
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    @test ComposedDistributions.param_names(u) == (:alpha, :theta)
end

@testitem "param_names / leaf_param_names: inferred and allocation-free" begin
    using Distributions, Test

    g = Gamma(2.0, 1.0)
    f(d) = ComposedDistributions.param_names(d)
    h(d) = ComposedDistributions.leaf_param_names(d)
    @test (@inferred f(g)) == (:alpha, :theta)
    @test (@inferred h(g)) == (:alpha, :theta)
    f(g) # warm up
    h(g)
    @test (@allocated f(g)) == 0
    @test (@allocated h(g)) == 0
end

@testitem "param_names: field/params order mismatch is caught at \
    uncertain(...)" begin
    using Distributions

    # A contract-conforming leaf (params/fieldtypes structurally line up, both
    # Float64) whose field ORDER differs from its `params` order -- the type
    # rule cannot see this (the structural check only compares types, not
    # position semantics), so it must be caught by the identity guard at
    # `uncertain(...)` construction. Distinct values are required: the guard
    # is itself value-dependent and would pass on a degenerate tie.
    struct P372Swapped <: ContinuousUnivariateDistribution
        sigma::Float64
        mu::Float64
    end
    Distributions.params(d::P372Swapped) = (d.mu, d.sigma)

    # The derivation itself gives the wrong labels (measured, documented
    # behaviour of a type-only rule).
    @test ComposedDistributions.param_names(P372Swapped(1.0, 2.0)) ==
        (:sigma, :mu)

    err = try
        uncertain(P372Swapped(1.0, 2.0); sigma = LogNormal(0.0, 1.0))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("param_names", err.msg)

    # A conforming leaf (correct field order) is untouched by the guard.
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    @test u isa ComposedDistributions.Uncertain
end

@testitem "param_supports: the ranges the constructors accept" begin
    using ComposedDistributions: param_names, param_supports
    using Distributions

    families = (
        Normal(0.5, 1.2), LogNormal(0.5, 0.4), LogitNormal(0.5, 1.2),
        NormalCanon(0.5, 1.2), Cauchy(0.5, 1.2), Laplace(0.5, 1.2),
        Logistic(0.5, 1.2), Gumbel(0.5, 1.2), Levy(0.5, 1.2), Gamma(2.0, 1.2),
        Weibull(2.0, 1.2), InverseGamma(2.0, 1.2), InverseGaussian(2.0, 1.2),
        Frechet(2.0, 1.2), LogLogistic(2.0, 1.2), Pareto(2.0, 1.2),
        Beta(2.0, 1.2), BetaPrime(2.0, 1.2),
        FDist(2.0, 1.2), Skellam(2.0, 1.2), Exponential(2.0), Rayleigh(2.0),
        Chi(2.0), Chisq(2.0), TDist(2.0), Poisson(2.0), Geometric(0.3),
        Bernoulli(0.3), NegativeBinomial(2.0, 0.3),
        GeneralizedExtremeValue(0.5, 1.2, 0.1),
        GeneralizedPareto(0.5, 1.2, 0.1),
        SkewNormal(0.5, 1.2, 0.1), Dirac(2.0),
    )
    function accepts(d, i, value)
        args = Base.setindex(params(d), value, i)
        return try
            Base.typename(typeof(d)).wrapper(args...)
            true
        catch
            false
        end
    end
    for d in families
        supports = param_supports(d)
        @test length(supports) == length(params(d))
        for (i, (lower, upper)) in enumerate(supports)
            # Just inside each bound is accepted, and past it is not.
            @test accepts(d, i, isfinite(lower) ? lower + 1.0e-3 : -50.0)
            @test accepts(d, i, isfinite(upper) ? upper - 1.0e-3 : 50.0)
            isfinite(lower) && @test !accepts(d, i, lower - 1.0e-3)
            isfinite(upper) && @test !accepts(d, i, upper + 1.0e-3)
        end
    end
    @test param_supports(Uniform(0.0, 1.0)) == ((-Inf, Inf), (-Inf, Inf))

    # Each of them has names of its own for its parameters.
    others = (Uniform(0.0, 1.0), Erlang(2, 1.2), Binomial(5, 0.3))
    for d in (families..., others...)
        names = @inferred param_names(d)
        @test length(names) == length(params(d))
        @test !any(name -> startswith(string(name), "param_"), names)
    end
    @test param_names(InverseGamma(2.0, 1.2)) == (:alpha, :theta)
    fitted = uncertain(InverseGamma(2.0, 1.2); alpha = LogNormal(0.7, 0.2))
    @test ComposedDistributions.reconstruct(fitted, [3.0]) ==
        InverseGamma(3.0, 1.2)
end

@testitem "param_supports: wrappers, unknown families and the table" begin
    using ComposedDistributions
    using ComposedDistributions: param_supports, pool, update
    using Distributions
    using ModifiedDistributions: thin

    range = ((-Inf, Inf), (0.0, Inf))
    delay = LogNormal(-0.5, 0.4)
    for leaf in (
            truncated(delay; upper = 9.0), censored(delay; upper = 9.0),
            shared(:g, delay), uncertain(delay; mu = Normal()),
            thin(delay, 0.4),
        )
        @test param_supports(leaf) == range
    end
    # A family with no ranges says so, and does not report its own support.
    @test param_supports(Semicircle(2.0)) == (nothing,)

    # The table has the range of the parameter, not the support of the delay.
    member() = uncertain(
        delay; mu = pool(
            :site, uncertain(Normal(-0.5, 0.3); mu = Normal());
            noncentred = false
        )
    )
    tree = compose((north = member(), south = thin(delay, 0.4)))
    table = composed_to_table(tree)
    function support(edge, param)
        rows = (table.edge .== edge) .& (table.param .== param)
        return only(table.support[rows .& (table.role .== :param)])
    end
    @test support(:north, :mu) == (-Inf, Inf)
    @test support(:site, :mu) == (-Inf, Inf)
    @test support(:south, :mu) == (-Inf, Inf)
    @test support(:south, :sigma) == (0.0, Inf)
    @test support(:south, :thin) == (0.0, 1.0)
end
