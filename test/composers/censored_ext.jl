@testitem "CensoredDistributions extension: censoring wrappers as leaves" begin
    using ComposedDistributions: Context
    using CensoredDistributions
    using CensoredDistributions: get_primary_event
    using ComposedDistributions
    using ComposedDistributions: Context, compose, composed_to_table, free_leaf,
        has_uncertain, has_varying, _peel,
        instantiate, leaf_mean, leaf_var,
        node_attributes, rewrap_leaf, shared,
        shared_tag, uncertain, uncertain_specs
    using ComposedDistributions.TestUtils: test_leaf_protocol_completeness,
        test_node_interface
    using Distributions

    @test Base.get_extension(
        ComposedDistributions, :ComposedDistributionsCensoredDistributionsExt
    ) !== nothing

    # The leaf-protocol completeness suite for both wrappers and their nesting
    test_leaf_protocol_completeness(
        d -> primary_censored(d, Uniform(0.0, 1.0)); name = "PrimaryCensored"
    )
    test_leaf_protocol_completeness(
        d -> interval_censored(d, 1.0); name = "IntervalCensored"
    )
    test_leaf_protocol_completeness(
        d -> double_interval_censored(
            d, Uniform(0.0, 1.0); interval = 1.0, upper = 10.0
        );
        name = "DoubleIntervalCensored"
    )

    # Single-layer peel (`_peel`) and nested rewrap preservation
    dic = double_interval_censored(
        uncertain(LogNormal(1.5, 0.5); mu = Normal(1.5, 0.5)),
        Uniform(0.0, 2.0); interval = 1.0, upper = 12.0
    )
    @test dic isa ComposedDistributions.Uncertain
    @test _peel(dic) isa CensoredDistributions.IntervalCensored
    @test free_leaf(dic) == LogNormal(1.5, 0.5)
    @test uncertain_specs(dic) == (; mu = Normal(1.5, 0.5))
    @test has_uncertain(dic)

    rebuilt = rewrap_leaf(dic, LogNormal(2.0, 0.3))
    @test rebuilt isa CensoredDistributions.IntervalCensored
    @test free_leaf(rebuilt) == LogNormal(2.0, 0.3)
    @test get_dist(rebuilt) isa Distributions.Truncated
    @test get_dist(rebuilt).untruncated isa
        CensoredDistributions.PrimaryCensored
    @test get_primary_event(get_dist(rebuilt).untruncated) ==
        Uniform(0.0, 2.0)

    # Full composed_to_table <-> compose(table) round-trip with DIC + uncertain
    tree = compose(
        (
            onset = dic,
            report = interval_censored(
                shared(:rep, Gamma(2.0, 1.0)), [0.0, 1.0, 3.0, 7.0]
            ),
        )
    )
    tbl = composed_to_table(tree)
    @test any(
        (tbl.role .=== :param) .&& (tbl.param .=== :mu) .&&
            .!isnothing.(tbl.prior)
    )
    @test any(tbl.role .=== :attribute .&& tbl.param .=== :primary_event)
    @test any(tbl.role .=== :attribute .&& tbl.param .=== :boundaries)
    tree_rt = compose(tbl)
    @test composed_to_table(tree_rt).edge == tbl.edge
    @test composed_to_table(tree_rt).value == tbl.value

    # Flat codec parity (unflatten / reconstruct preserves censoring structure)
    @test ComposedDistributions.flat_dimension(tree) == 1
    tree_concrete = ComposedDistributions.reconstruct(tree, [1.8])
    @test !has_uncertain(tree_concrete)
    first_leaf = first(ComposedDistributions.node_children(tree_concrete))
    @test free_leaf(first_leaf) == LogNormal(1.8, 0.5)

    # Shared + uncertain tie deduplicates across branches
    rep_u = shared(
        :rep_u, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.5))
    )
    tied = interval_censored(rep_u, 1.0)
    tied_tree = compose(
        (
            onset = dic, r1 = tied,
            r2 = interval_censored(rep_u, 2.0),
        )
    )
    @test ComposedDistributions.flat_dimension(tied_tree) == 2

    # Covariate-varying leaves propagate cleanly through both wrappers
    vleaf = ComposedDistributions.varying(
        t -> Gamma(2.0, 1.0 + 0.1t); covariate = :day
    )
    vcens = double_interval_censored(vleaf, Uniform(0.0, 1.0); interval = 1)
    vtree = compose((onset = vcens,))
    @test has_varying(vtree)
    inst = instantiate(vtree; day = 3.0)
    @test !has_varying(inst)
    @test free_leaf(first(ComposedDistributions.node_children(inst))) ==
        Gamma(2.0, 1.3)

    # Reject uncertain/varying/shared primary_event cleanly
    bad_u = primary_censored(
        Gamma(2.0, 1.0), uncertain(Uniform(0.0, 1.0); b = Uniform(0.5, 2.0))
    )
    @test_throws ArgumentError free_leaf(bad_u)
    @test_throws ArgumentError node_attributes(bad_u)
    bad_v = primary_censored(Gamma(2.0, 1.0), vleaf)
    @test_throws ArgumentError has_varying(bad_v)

    # leaf_mean / leaf_var preserve wrapper moments + show stays inline
    pc_trunc = primary_censored(
        truncated(Normal(0.0, 1.0); lower = 0.0), Uniform(0.0, 2.0)
    )
    @test leaf_mean(pc_trunc) ≈
        mean(truncated(Normal(0.0, 1.0); lower = 0.0)) +
        mean(Uniform(0.0, 2.0))
    @test leaf_var(pc_trunc) ≈
        var(truncated(Normal(0.0, 1.0); lower = 0.0)) +
        var(Uniform(0.0, 2.0))
    @test node_attributes(interval_censored(Gamma(2.0, 1.0), 1.0)) ==
        (; boundaries = 1.0)
    inspect_str = sprint(ComposedDistributions.inspect, tree_concrete)
    @test occursin("LogNormal", inspect_str)
    @test occursin("Gamma", inspect_str)

    # End-to-end conformance with Distributions.Censored and Truncated.
    c_leaf = censored(LogNormal(1.5, 0.75); upper = 10.0)
    t_leaf = truncated(Gamma(2.0, 1.5); lower = 0.5)
    ic_t = interval_censored(t_leaf, 1.0)
    pc_c = primary_censored(c_leaf, Uniform(0.0, 1.0))
    std_tree = compose((c_branch = ic_t, p_branch = pc_c))
    test_node_interface(std_tree; name = "Censored/Truncated tree")
    @test ComposedDistributions.reconstruct(
        compose(
            (
                c = uncertain(c_leaf; mu = Normal(1.5, 0.5)),
                t = uncertain(t_leaf; alpha = Gamma(2.0, 1.0)),
            )
        ),
        [1.2, 2.5]
    ) isa ComposedDistributions.AbstractComposedDistribution
end

@testitem "censoring and truncating a tree with an uncertain step" begin
    using CensoredDistributions
    using ComposedDistributions
    using ComposedDistributions: flat_dimension, reconstruct, unflatten,
        update
    using Distributions

    unsure = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.5, 0.2))
    rest = LogNormal(0.5, 0.4)
    chain(a) = sequential(:onset_admit => a, :admit_death => rest)
    split(a) = resolve(
        :death => a, :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    day = Uniform(0.0, 1.0)
    verbs = (
        d -> double_interval_censored(d, day; interval = 1.0),
        d -> double_interval_censored(d, day; upper = 10.0),
        d -> double_interval_censored(d, day; lower = 1.0, upper = 10.0),
        d -> double_interval_censored(d, day; interval = 1.0, upper = 10.0),
        d -> interval_censored(truncated(d; upper = 10.0), 1.0),
        d -> interval_censored(d, 1.0),
        d -> primary_censored(truncated(d; lower = 1.0), day),
        d -> censored(truncated(d, 1.0, 10), 2.0, 6.0),
        d -> truncated(censored(d; upper = 8.0); lower = 1.0),
    )
    for tree in (chain, split), verb in verbs
        fitted = verb(tree(unsure))
        fixed = verb(tree(Gamma(3.0, 1.0)))
        set = update(fitted, unflatten(tree(unsure), [3.0]))
        @test [logpdf(set, t) for t in 0:9] ≈ [logpdf(fixed, t) for t in 0:9]
        @test flat_dimension(fitted) == 1
        @test logpdf(reconstruct(fitted, [3.0]), 4.0) ≈ logpdf(fixed, 4.0)
        @test 0 <= rand(fitted) <= 1.0e3
        @test_throws "until the leaf is resolved" logpdf(fitted, 3.0)
    end
end

@testitem "CensoredDistributions extension: censoring a whole tree" begin
    using ComposedDistributions: Sequential
    using CensoredDistributions
    using ComposedDistributions
    using Distributions
    using QuadGK

    # Censoring a tree with a single observed time censors that time.
    seq = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
    res = resolve(
        :death => Gamma(4.0, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    cmp = compete(:death => Gamma(4.0, 1.0), :disch => Gamma(2.0, 1.5))
    for node in (seq, res, cmp)
        time = node isa Sequential ? observed_distribution(node) : node
        pc = primary_censored(node, Uniform(0.0, 1.0))
        ref = quadgk(s -> pdf(time, 5.0 - s), 0.0, 1.0)[1]
        @test pdf(pc, 5.0) ≈ ref rtol = 1.0e-6
        ic = interval_censored(node, 1.0)
        @test pdf(ic, 5.0) ≈ cdf(time, 6.0) - cdf(time, 5.0)
        icb = interval_censored(node, [0.0, 2.0, 5.0, 10.0])
        @test pdf(icb, 2.0) ≈ cdf(time, 5.0) - cdf(time, 2.0)
        @test rand(pc) isa Real
        @test rand(ic) isa Real
    end

    # A tree with several endpoints refuses.
    fork = compose(
        (onset_admit = Gamma(2.0, 1.0), onset_test = Gamma(1.0, 1.0))
    )
    @test_throws "acts on a single observed time" primary_censored(
        fork, Uniform(0.0, 1.0)
    )
    @test_throws "acts on a single observed time" interval_censored(fork, 1.0)

    # A tree that may end with no event censors a defective time.
    death = Gamma(4.0, 1.0)
    defective = resolve(
        :death => death, :rec => no_event(); share = (; death = 0.3)
    )
    pc = primary_censored(defective, Uniform(0.0, 1.0))
    ref = quadgk(s -> 0.3 * pdf(death, 5.0 - s), 0.0, 1.0)[1]
    @test pdf(pc, 5.0) ≈ ref rtol = 1.0e-6
    ic = interval_censored(defective, 1.0)
    @test pdf(ic, 5.0) ≈ 0.3 * (cdf(death, 6.0) - cdf(death, 5.0))
end
