@testitem "@uncertain: a marked parameter equals uncertain(D, ...)" begin
    using ComposedDistributions: Uncertain
    using Distributions

    u = @uncertain LogNormal(mu ~ Normal(0.0, 1.0), sigma = 0.5)
    @test u == uncertain(LogNormal, Normal(0.0, 1.0), 0.5)
    @test u isa Uncertain
end

@testitem "@uncertain: ~ marks one parameter" begin
    using Distributions

    u = @uncertain Gamma(alpha ~ Normal(0.7, 0.2), 1.0)
    @test u == uncertain(Gamma, Normal(0.7, 0.2), 1.0)

    # alpha uncertain (a prior), theta fixed at 1.0.
    @test keys(u.specs) == (:alpha,)
    @test params(u.template)[2] == 1.0

    tree = compose((onset = u, admit = LogNormal(0.5, 0.4)))
    tbl = composed_to_table(tree)
    alpha_idx = findfirst(
        i -> tbl.edge[i] == :onset &&
            tbl.param[i] == :alpha, eachindex(tbl.edge)
    )
    theta_idx = findfirst(
        i -> tbl.edge[i] == :onset &&
            tbl.param[i] == :theta, eachindex(tbl.edge)
    )
    @test tbl.prior[alpha_idx] == Normal(0.7, 0.2)
    @test tbl.prior[theta_idx] === nothing

    # Bare uncertain(tree) keeps the attached spec and marks theta no_prior().
    promoted = uncertain(tree)
    ptbl = composed_to_table(promoted)
    @test ptbl.prior[alpha_idx] == Normal(0.7, 0.2)
    @test ptbl.prior[theta_idx] == no_prior()
end

@testitem "@uncertain: rewrites leaves inside a composed tree" begin
    using Distributions
    using ComposedDistributions: flat_dimension

    tree = @uncertain compose(
        (
            onset = Gamma(alpha ~ LogNormal(log(2.0), 0.2), 1.0),
            admit = LogNormal(0.5, 0.4),
        )
    )

    explicit = compose(
        (
            onset = uncertain(Gamma, LogNormal(log(2.0), 0.2), 1.0),
            admit = LogNormal(0.5, 0.4),
        )
    )
    @test tree == explicit

    # onset uncertain (one estimated param), admit fully fixed.
    @test flat_dimension(tree) == 1
    tbl = composed_to_table(tree)
    onset_alpha = findfirst(
        i -> tbl.edge[i] == :onset &&
            tbl.param[i] == :alpha, eachindex(tbl.edge)
    )
    @test tbl.prior[onset_alpha] == LogNormal(log(2.0), 0.2)
    admit_rows = findall(i -> tbl.edge[i] == :admit, eachindex(tbl.edge))
    @test all(tbl.prior[i] === nothing for i in admit_rows)
end

@testitem "@uncertain: names, order and any call" begin
    using ComposedDistributions, Distributions, ModifiedDistributions
    using ComposedDistributions: uncertain_specs, update
    import Distributions as Dists

    prior = Normal(2.0, 0.2)
    expected = uncertain(Gamma(1.0, 3.0); alpha = prior)
    for leaf in (
            (@uncertain Gamma(alpha ~ prior, theta = 3.0)),
            (@uncertain Gamma(alpha ~ prior, 3.0)),
            (@uncertain Gamma(3.0, alpha ~ prior)),
            (@uncertain Gamma(; theta = 3.0, alpha ~ prior)),
            (@uncertain Dists.Gamma(alpha ~ prior; theta = 3.0)),
            uncertain(Gamma; alpha = prior, theta = 3.0),
            uncertain(Gamma, :alpha => prior, 3.0),
            uncertain(Gamma, prior, 3.0),
        )
        @test leaf == expected
        @test leaf.template == Gamma(1.0, 3.0)
    end
    # Priors have unknown parameters themselves, and fixed values are code.
    fixed = 2.0
    nested = @uncertain Gamma(alpha ~ LogNormal(mu ~ prior, 0.1), fixed + 1)
    @test nested == uncertain(
        Gamma(1.0, 3.0); alpha = uncertain(LogNormal(0.0, 0.1); mu = prior)
    )

    # A function that builds a leaf, by position or keyword, and in a tree.
    g, chance = Gamma(2.0, 1.0), Beta(2.0, 2.0)
    @test (@uncertain thin(g, thin ~ chance)) ==
        uncertain(thin(g, 0.5); thin = chance)
    @test (@uncertain affine(g; scale ~ prior, shift = 1.0)) ==
        uncertain(affine(g; scale = 2.0, shift = 1.0); scale = prior)
    both = @uncertain thin(Gamma(alpha ~ prior, 1.0), thin ~ chance)
    @test uncertain_specs(both) == (alpha = prior, thin = chance)
    @test uncertain(both.template; alpha = 3.0, thin = chance) |>
        uncertain_specs == (thin = chance,)
    tree = @uncertain sequential(
        :a => truncated(Gamma(alpha ~ prior, 1.0); upper = 9.0),
        :b => varying(t -> Gamma(alpha ~ Normal(t, 0.1), 1.0))
    )
    @test instantiate(tree; time = 4.0) == sequential(
        :a => uncertain(truncated(Gamma(1.0, 1.0); upper = 9.0); alpha = prior),
        :b => uncertain(Gamma(1.0, 1.0); alpha = Normal(4.0, 0.1))
    )
    # A leaf is printed as it is written here, and one that cannot be as a call
    # to `uncertain`. Each gives the same leaf back.
    printed = "Gamma(alpha ~ LogNormal(mu ~ Normal(2.0, 0.2), sigma = 0.1), " *
        "theta = 3.0)"
    @test repr(nested) == sprint(show, MIME("text/plain"), nested) == printed
    tree = compose((onset = nested,))
    @test occursin("onset: $printed", repr("text/plain", tree))
    cut = truncated(nested; upper = 9.0)
    @test startswith(repr(cut), "uncertain(truncated(Gamma(1.0, 3.0)")
    for leaf in (nested, cut)
        code = "@uncertain begin $(repr(leaf)) end"
        @test eval(Meta.parse(code)) == leaf
    end
end

@testitem "@uncertain: a prior without a mean" begin
    using ComposedDistributions, Distributions, ModifiedDistributions
    using ComposedDistributions: uncertain_specs

    # A prior that only scores a number.
    struct Scored end
    Distributions.logpdf(::Scored, x::Real) = -abs2(x)

    delay = Gamma(2.0, 1.0)
    for (prior, start) in (
            Cauchy(3.0, 1.0) => 3.0, Levy(0.0, 1.0) => median(Levy(0.0, 1.0)),
            truncated(Cauchy(0.0, 1.0); lower = 0.0) => 1.0,
        )
        leaf = @uncertain affine(delay; scale ~ prior)
        @test mean(leaf.template) ≈ start * mean(delay)
        @test uncertain_specs(leaf).scale === prior
    end
    @test_throws "the prior of `scale`" @uncertain affine(
        delay; scale ~ Scored()
    )
end

@testitem "@uncertain: what it does not take is an error" begin
    using ComposedDistributions, Distributions, ModifiedDistributions

    prior = Normal(2.0, 0.2)
    @test_throws "`shape` is not a parameter of Gamma" @uncertain Gamma(
        shape ~ prior, 1.0
    )
    @test_throws "`check_args` is not a parameter" @uncertain Gamma(
        alpha ~ prior, theta = 1.0, check_args = false
    )
    @test_throws "not given by name are theta" @uncertain Gamma(alpha ~ prior)
    @test_throws "`alpha` more than once" @uncertain Gamma(
        alpha ~ prior, alpha = 1.0, theta = 1.0
    )
    @test_throws "`chance` is not a parameter of what `thin`" @uncertain thin(
        Gamma(2.0, 1.0), chance ~ Beta(2.0, 2.0)
    )
    @test_throws "gives no value to build" @uncertain thin(
        Gamma(2.0, 1.0), thin ~ no_prior()
    )
    # A function of one's own is called with what its arguments build.
    pathway(delay; more) = sequential(:a => delay, :b => more)
    unknown = uncertain(LogNormal; mu = prior, sigma = 0.5)
    @test (@uncertain pathway(LogNormal(mu ~ prior, 0.5); more = 2.0)) ==
        sequential(:a => unknown, :b => 2.0)
    @test_throws "`pathway` gives a Sequential" @uncertain pathway(
        Gamma(2.0, 1.0); more ~ prior
    )
    # Errors as the macro is expanded.
    expand(ex) = macroexpand(@__MODULE__, ex)
    @test_throws "write `name ~ prior`" expand(
        :(@uncertain Gamma(Normal(0.7, 0.2), 1.0))
    )
    @test_throws "marks a parameter inside a call" expand(
        :(@uncertain alpha ~ Normal(0.7, 0.2))
    )
    @test_throws "follows the name of a parameter" expand(
        :(@uncertain Gamma(1 ~ Normal(0.7, 0.2), 1.0))
    )
end
