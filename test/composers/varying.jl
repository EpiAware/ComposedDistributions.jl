# Context-indexed leaves (`Varying`) and the `instantiate` resolution seam:
# a leaf varies with a covariate, and resolving a tree against a `Context`
# yields a concrete stationary tree that scores/samples/convolves unchanged.

@testitem "Varying: constructor and reference delegation" begin
    using Distributions

    f = t -> Gamma(2.0, 1.0 + 0.1 * t)

    # Default reference is the map at the origin (t = 0).
    d = varying(f)
    @test d isa ComposedDistributions.Varying
    @test d.covariate === :time
    @test d.reference == Gamma(2.0, 1.0)

    # A Varying leaf delegates every scalar query to its reference.
    @test mean(d) == mean(Gamma(2.0, 1.0))
    @test var(d) == var(Gamma(2.0, 1.0))
    @test logpdf(d, 1.5) == logpdf(Gamma(2.0, 1.0), 1.5)
    @test cdf(d, 2.0) == cdf(Gamma(2.0, 1.0), 2.0)
    @test quantile(d, 0.5) == quantile(Gamma(2.0, 1.0), 0.5)
    @test params(d) == params(Gamma(2.0, 1.0))
    @test minimum(d) == minimum(Gamma(2.0, 1.0))
    @test insupport(d, 1.0) == insupport(Gamma(2.0, 1.0), 1.0)

    # An explicit reference wins (needed for a non-numeric covariate where
    # `f(0.0)` is not meaningful).
    ref = Gamma(3.0, 2.0)
    d2 = varying(
        k -> k === :a ? Gamma(1.0, 1.0) : Gamma(5.0, 1.0);
        covariate = :region, reference = ref
    )
    @test d2.covariate === :region
    @test d2.reference == ref
    @test mean(d2) == mean(ref)

    # A non-distribution reference is rejected.
    @test_throws ArgumentError varying(t -> Gamma(2.0, 1.0); reference = 3.0)
end

@testitem "instantiate: leaf resolution and identity defaults" begin
    using Distributions

    d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t))

    # A Varying leaf resolves to its map at the context covariate.
    @test instantiate(d; time = 5.0) == Gamma(2.0, 1.5)
    @test instantiate(d; time = 0.0) == Gamma(2.0, 1.0)

    # A fixed leaf is the identity under any context.
    fixed = LogNormal(0.5, 0.4)
    @test instantiate(fixed; time = 5.0) === fixed

    # `nothing` context is always a no-op.
    @test instantiate(d, nothing) === d
    @test instantiate(fixed, nothing) === fixed

    # A strata-style categorical covariate resolves by lookup.
    strat = varying(
        k -> k === :north ? Gamma(2.0, 1.0) : Gamma(4.0, 1.0);
        covariate = :region, reference = Gamma(2.0, 1.0)
    )
    @test instantiate(strat; region = :north) == Gamma(2.0, 1.0)
    @test instantiate(strat; region = :south) == Gamma(4.0, 1.0)

    # A missing covariate is a clear error.
    @test_throws ArgumentError instantiate(d; region = :north)
end

@testitem "instantiate: resolves a tree to a concrete stationary tree" begin
    using Distributions

    # A two-step chain with a time-varying first step.
    tree = compose(
        (
            onset_admit = varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    resolved = instantiate(tree; time = 5.0)

    # The resolved tree equals the hand-built stationary tree at t = 5, so it
    # scores / samples / convolves identically. Structure and names are kept.
    expected = compose(
        (
            onset_admit = Gamma(2.0, 1.5),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    @test resolved == expected
    @test event_names(resolved) == event_names(tree)

    # Resolving at the origin reproduces the reference tree.
    @test instantiate(tree; time = 0.0) ==
        compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # A stationary tree is untouched.
    stat = compose((a = Gamma(2.0, 1.0), b = LogNormal(0.5, 0.4)))
    @test instantiate(stat; time = 5.0) == stat
end

@testitem "instantiate: through Sequential / Parallel / Resolve / Choose" begin
    using ComposedDistributions: Sequential, Parallel
    using Distributions

    v(a) = varying(t -> Gamma(a, 1.0 + 0.1 * t))

    seq = Sequential(v(2.0), LogNormal(0.5, 0.4))
    @test instantiate(seq; time = 10.0) ==
        Sequential(Gamma(2.0, 2.0), LogNormal(0.5, 0.4))

    par = Parallel((v(1.0), v(3.0)), (:a, :b))
    @test instantiate(par; time = 10.0) ==
        Parallel((Gamma(1.0, 2.0), Gamma(3.0, 2.0)), (:a, :b))

    # A Resolve node: its varying delays resolve, branch probs preserved.
    res = resolve(:death => (v(1.5), 0.3), :disch => Gamma(2.0, 1.5))
    rres = instantiate(res; time = 10.0)
    @test rres isa ComposedDistributions.Resolve
    @test rres == resolve(
        :death => (Gamma(1.5, 2.0), 0.3),
        :disch => Gamma(2.0, 1.5)
    )

    # A Choose node: the selected alternative resolves.
    ch = choose(:index => v(2.0), :sourced => Gamma(4.0, 1.5))
    rch = instantiate(ch; time = 10.0)
    @test logpdf(rch, 3.0; kind = :index) == logpdf(Gamma(2.0, 2.0), 3.0)

    # A Compete racing-hazard node: its varying delays resolve in place.
    cmp = compete(:death => v(1.5), :recover => Gamma(3.0, 2.0))
    rcmp = instantiate(cmp; time = 10.0)
    @test rcmp isa ComposedDistributions.Compete
    @test rcmp == compete(
        :death => Gamma(1.5, 2.0), :recover => Gamma(3.0, 2.0)
    )
end

@testitem "has_varying: flags an un-instantiated tree" begin
    using Distributions

    chain = sequential(
        :a => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :b => LogNormal(0.5, 0.4)
    )

    # A raw tree with a Varying leaf is flagged; the resolved tree is clean.
    @test has_varying(chain)
    @test !has_varying(instantiate(chain; time = 3.0))

    # A stationary tree and a plain leaf are never flagged; a bare Varying is.
    @test !has_varying(
        sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    )
    @test !has_varying(Gamma(2.0, 1.0))
    @test has_varying(varying(t -> Gamma(2.0, 1.0 + 0.1 * t)))

    # It sees a Varying nested inside a one_of node.
    @test has_varying(
        resolve(
            :death => (varying(t -> Gamma(1.5, 1.0 + 0.1 * t)), 0.3),
            :disch => Gamma(2.0, 1.5)
        )
    )
end

@testitem "required_covariates / required_parameters / missing_covariates" begin
    using ComposedDistributions: Context
    using Distributions

    # A stationary, fully-concrete tree needs neither covariates nor parameters.
    stationary = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    @test isempty(required_covariates(stationary))
    @test isempty(required_parameters(stationary))
    @test isempty(missing_covariates(stationary, Context()))

    # A single Varying leaf: the covariate is keyed to its edge path.
    tree = sequential(
        :onset => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :admit => LogNormal(0.5, 0.4)
    )
    rc = required_covariates(tree)
    @test rc == Dict(:time => [:onset])
    @test missing_covariates(tree, Context(region = "a")) == [:time]
    @test isempty(missing_covariates(tree, Context(time = 4.0)))

    # Two leaves sharing the same covariate name both land under one key.
    both = sequential(
        :onset => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :admit => varying(t -> LogNormal(0.5, 0.4 + 0.01 * t))
    )
    @test Set(required_covariates(both)[:time]) == Set([:onset, :admit])

    # A Varying leaf nested inside a Resolve outcome is still found.
    nested = resolve(
        :death => (varying(t -> Gamma(1.5, 1.0 + 0.1 * t)), 0.3),
        :disch => Gamma(2.0, 1.5)
    )
    @test required_covariates(nested) == Dict(:time => [:death])

    # A data-selected `Choose` reads its own `selector` covariate, labelled
    # with a `:selector` suffix (mirroring how `composed_to_table` labels a
    # `Resolve`'s own `branch_probs` row), in addition to whatever its
    # alternatives read.
    ch = choose(:index => Gamma(2.0, 1.0), :sourced => Gamma(4.0, 1.5))
    @test required_covariates(ch) == Dict(:kind => [:selector])

    mixed = sequential(
        :br => choose(
            :a => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)), :b => Gamma(1.0, 1.0)
        )
    )
    rc_mixed = required_covariates(mixed)
    @test rc_mixed[:kind] == [Symbol("br.selector")]
    @test rc_mixed[:time] == [Symbol("br.a")]

    # An uncertain leaf's estimated parameter is reported by
    # `required_parameters`; a fixed leaf contributes nothing.
    utree = sequential(
        :onset => uncertain(
            Gamma(2.0, 1.0);
            alpha = LogNormal(0.0, 0.3)
        ),
        :admit => LogNormal(0.5, 0.4)
    )
    @test required_parameters(utree) == [(edge = :onset, param = :alpha)]

    # A bare uncertain leaf (no enclosing composer) has no name path, so its
    # edge is the empty `Symbol` — the same root-row convention
    # `composed_to_table` uses for a leaf at the tree root.
    bare = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.3))
    @test required_parameters(bare) == [(edge = Symbol(""), param = :alpha)]
end

@testitem "instantiate: the convolution kernel varies with the context" begin
    using Distributions

    # A Sequential chain collapses to a Convolved kernel; with a varying step
    # that kernel is context-dependent — resolve, then convolve. (A `compose`
    # NamedTuple would build a Parallel, which has no single observed scalar.)
    chain = sequential(
        :onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :admit_death => LogNormal(0.5, 0.4)
    )

    k0 = observed_distribution(instantiate(chain; time = 0.0))
    k5 = observed_distribution(instantiate(chain; time = 5.0))

    # Different contexts give different kernels; each equals the stationary
    # collapse of the chain resolved at that context.
    @test k0 == observed_distribution(
        sequential(
            :onset_admit => Gamma(2.0, 1.0),
            :admit_death => LogNormal(0.5, 0.4)
        )
    )
    @test k5 == observed_distribution(
        sequential(
            :onset_admit => Gamma(2.0, 1.5),
            :admit_death => LogNormal(0.5, 0.4)
        )
    )
    @test mean(k5) > mean(k0)
end

@testitem "Varying: introspection is transparent to the reference" begin
    using ComposedDistributions: _param_rows
    using Distributions

    # The varying map is fixed structure; the parameter-only walk shows the
    # reference's free parameters and a Varying leaf peels/rewraps like any
    # wrapper.
    inner = Gamma(2.0, 1.0)
    d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t))
    @test ComposedDistributions.free_leaf(d) == inner

    rebuilt = ComposedDistributions.rewrap_leaf(d, Gamma(3.0, 1.5))
    @test rebuilt isa ComposedDistributions.Varying
    @test rebuilt.reference == Gamma(3.0, 1.5)
    @test rebuilt.covariate === d.covariate

    # A shared tag is visible through a Varying leaf.
    tagged = varying(
        t -> Gamma(2.0, 1.0 + 0.1 * t);
        reference = ComposedDistributions.shared(:inc, Gamma(2.0, 1.0))
    )
    @test ComposedDistributions.shared_tag(tagged) == :inc

    # The parameter-only walk over a tree with a varying leaf matches the same
    # tree built from the leaf's reference: the varying map is fixed
    # structure, so only the reference's free parameters are inventoried.
    # Compare the columns (a _ComposedTable has no value-`==`), reached via the
    # forwarded property access.
    tbl = _param_rows(
        compose((onset_admit = d, admit_death = LogNormal(0.5, 0.4)))
    )
    ref = _param_rows(
        compose(
            (
                onset_admit = Gamma(2.0, 1.0),
                admit_death = LogNormal(0.5, 0.4),
            )
        )
    )
    @test tbl.edge == ref.edge
    @test tbl.param == ref.param
    @test tbl.value == ref.value
    @test tbl.support == ref.support
end

@testitem "Varying prints as its constructor form" begin
    using Distributions

    # Constructor form, matching `uncertain` / `shared` / `pool`.
    d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t))
    @test startswith(repr(d), "varying(time -> ")
    @test occursin("Gamma", repr(d))

    # A censored reference labels on one line, not as a struct dump.
    c = varying(t -> censored(Gamma(2.0, 1.0 + 0.1 * t); upper = 5.0))
    @test !occursin('\n', repr(c))
    @test occursin("Censored(", repr(c))
end

@testitem "instantiate: node-level variation (a time-varying Resolve CFR)" begin
    using ComposedDistributions: Sequential
    using Distributions

    # A whole Resolve node varies with the context: the death-branch probability
    # (the CFR) rises with calendar time. A univariate node (Resolve) IS a
    # UnivariateDistribution, so it wraps in a Varying and rides the same seam —
    # node-level variation falls out of the leaf seam for univariate nodes.
    cfr(t) = 0.2 + 0.02 * t
    node = varying(
        t -> resolve(
            :death => (Gamma(1.5, 1.0), cfr(t)),
            :disch => Gamma(2.0, 1.5)
        )
    )

    # The reference is the node at t = 0 (CFR 0.2, residual 0.8).
    @test node.reference == resolve(
        :death => (Gamma(1.5, 1.0), 0.2),
        :disch => Gamma(2.0, 1.5)
    )

    # Resolving at t = 10 gives the concrete Resolve with CFR 0.4.
    @test instantiate(node; time = 10.0) ==
        resolve(:death => (Gamma(1.5, 1.0), 0.4), :disch => Gamma(2.0, 1.5))

    # It nests as a univariate child of a chain and resolves in place.
    chain = Sequential(Gamma(2.0, 1.0), node)
    @test instantiate(chain; time = 10.0) ==
        Sequential(
        Gamma(2.0, 1.0),
        resolve(:death => (Gamma(1.5, 1.0), 0.4), :disch => Gamma(2.0, 1.5))
    )
end

@testitem "instantiate: a latent (sampled) parameter is just a covariate" begin
    using ComposedDistributions: Context, with_covariates, rebind_covariates
    using Distributions

    # An uncertain leaf: its shape is a parameter the sampler draws, named as a
    # covariate. The same Varying/Context seam resolves it — the index is LATENT
    # (filled by the sampler) rather than OBSERVED (filled by the data). This is
    # the integration point for the uncertain-distributions work.
    leaf = varying(
        θ -> Gamma(θ, 1.0); covariate = :inc_shape,
        reference = Gamma(2.0, 1.0)
    )
    @test instantiate(leaf; inc_shape = 3.0) == Gamma(3.0, 1.0)

    # `with_covariates` threads a sampled parameter onto an observed context, so
    # observed covariates (time) and latent parameters (inc_shape) share one
    # bag.
    obs = Context(time = 4.0)
    full = with_covariates(obs; inc_shape = 2.5)
    @test full.covariates.time == 4.0
    @test full.covariates.inc_shape == 2.5
    @test instantiate(leaf, full) == Gamma(2.5, 1.0)

    # Adding a covariate the context already carries is refused: two
    # components picking the same name must not overwrite each other silently.
    @test_throws "already carries covariate :a" with_covariates(
        Context(a = 1); a = 9
    )
    # An existing covariate is re-bound explicitly instead.
    @test rebind_covariates(Context(a = 1, b = 2); a = 9).covariates ==
        (a = 9, b = 2)
    # Re-binding a name the context does not carry is refused, naming the
    # closest covariate it does carry.
    @test_throws "Did you mean :time?" rebind_covariates(
        Context(time = 4.0); tmie = 5.0
    )
    @test_throws "Did you mean :inc_shap?" instantiate(
        leaf; inc_shap = 3.0
    )
end

@testitem "instantiate: Choose selects on the seam when the selector is present" begin
    using Distributions

    ch = choose(
        :index => varying(t -> Gamma(2.0, 1.0 + 0.1 * t)),
        :sourced => Gamma(4.0, 1.5); selector = :kind
    )

    # No selector in the context: every alternative is resolved, the Choose kept
    # (the forward-simulation form, where no data has named the branch).
    resolved_all = instantiate(ch; time = 10.0)
    @test resolved_all isa ComposedDistributions.Choose
    @test logpdf(resolved_all, 3.0; kind = :index) == logpdf(
        Gamma(2.0, 2.0), 3.0
    )

    # Selector present: collapse to the chosen alternative, resolved at the
    # context — the categorical selection unified with covariate indexing.
    @test instantiate(ch; kind = :index, time = 10.0) == Gamma(
        2.0, 2.0
    )

    # A stationary alternative selects with no other covariate needed.
    @test instantiate(ch; kind = :sourced) == Gamma(4.0, 1.5)
end

@testitem "Varying wrapping a Resolve: node-aware, stable BEFORE resolution" begin
    using Distributions, Random

    node_v = varying(
        t -> resolve(
            :death => (Gamma(1.5, 1.0), 0.2 + 0.02 * t),
            :disch => Gamma(2.0, 1.5)
        )
    )
    ref_node = node_v.reference

    # The node interface (component_names/event_names/event_tree/probs) sees
    # through the wrapper to the reference's own outcome shape, stable BEFORE
    # any `instantiate` call — not a single flat leaf slot.
    @test ComposedDistributions.component_names(node_v) ==
        ComposedDistributions.component_names(ref_node)
    @test event_names(node_v) == event_names(ref_node)
    @test event_tree(node_v) == event_tree(ref_node)
    @test probs(node_v) == probs(ref_node)

    # A bare draw is usable at the reference, no throw, matching the
    # reference's own record shape exactly. `isequal` (not `==`) since a
    # one_of record can carry `missing` in its un-fired outcome slots, and
    # `==` over `missing` propagates to `missing` rather than a Bool.
    rng = Xoshiro(1)
    rng_ref = Xoshiro(1)
    @test isequal(rand(rng, node_v), rand(rng_ref, ref_node))

    # The `outcome = true` keyword forwards to the reference too.
    rng2 = Xoshiro(2)
    rng2_ref = Xoshiro(2)
    @test rand(rng2, node_v; outcome = true) == rand(
        rng2_ref, ref_node; outcome = true
    )

    # A standalone record round-trips through logpdf at the reference.
    rec = rand(Xoshiro(3), node_v)
    @test logpdf(node_v, rec) == logpdf(ref_node, rec)

    # After instantiate the event-name set is unchanged in shape (stable
    # across resolution, per the wrapper's documented contract).
    resolved = instantiate(node_v; time = 10.0)
    @test event_names(resolved) == event_names(node_v)
end

@testitem "Varying wrapping a Resolve nested as a Sequential child" begin
    using ComposedDistributions: Sequential
    using Distributions, Random

    v_node = varying(
        t -> resolve(
            :death => (Gamma(1.5, 1.0), 0.2 + 0.02 * t),
            :disch => Gamma(2.0, 1.5)
        )
    )
    bare_node = v_node.reference

    seq_v = Sequential(Gamma(2.0, 1.0), v_node)
    seq_bare = Sequential(Gamma(2.0, 1.0), bare_node)

    # The flat value-vector slot count matches the bare (un-wrapped) case: a
    # one_of child is one value slot (its marginal), not the record shape.
    @test ComposedDistributions.child_nleaves(seq_v) ==
        ComposedDistributions.child_nleaves(seq_bare)

    # Sampling, scoring a drawn record (with its outcome), and scoring the
    # flat value vector (the outcome's time alone) work identically.
    rng = Xoshiro(1)
    rng_ref = Xoshiro(1)
    @test isequal(rand(rng, seq_v), rand(rng_ref, seq_bare))
    rec = rand(Xoshiro(2), seq_bare)
    @test logpdf(seq_v, rec) == logpdf(seq_bare, rec)
    draw = [
        v isa NamedTuple ? coalesce(values(v)...) : v for v in values(rec)
    ]
    @test logpdf(seq_v, draw) == logpdf(seq_bare, draw)

    # The flat event-NAME tree expands per outcome (:death/:disch), not a
    # single positional slot, matching the bare-Resolve-child layout exactly.
    @test event_names(seq_v) == event_names(seq_bare)
    @test event_tree(seq_v) == event_tree(seq_bare)
end

@testitem "instantiate on a Varying fully resolves a nested Varying too" begin
    using ComposedDistributions: Context, with_covariates
    using Distributions

    # `f` produces a Resolve whose `:death` outcome is ITSELF a further
    # Varying leaf: one `instantiate` call on the outer node must resolve
    # both levels, not just the outer map.
    inner(t) = varying(s -> Gamma(1.5, 1.0 + 0.05 * s); covariate = :extra)
    outer = varying(
        t -> resolve(
            :death => (inner(t), 0.2 + 0.02 * t),
            :disch => Gamma(2.0, 1.5)
        )
    )

    ctx = with_covariates(Context(time = 10.0); extra = 4.0)
    resolved = instantiate(outer, ctx)
    @test resolved == resolve(
        :death => (Gamma(1.5, 1.2), 0.4),
        :disch => Gamma(2.0, 1.5)
    )
    @test !has_varying(resolved)
end

@testitem "threshold: the below/above activation shape" begin
    using Distributions

    below = Gamma(2.0, 1.0)
    above = Gamma(2.0, 3.0)
    sw = ComposedDistributions.threshold(:x, 10.0; below, above)

    @test sw isa ComposedDistributions.Varying
    @test sw.covariate === :x
    # The reference defaults to `below` (the pre-threshold regime).
    @test sw.reference == below

    @test instantiate(sw; x = 5.0) == below
    # Right-continuous at the cutoff: the cutoff value itself uses `above`,
    # matching the ecosystem's step-function convention.
    @test instantiate(sw; x = 10.0) == above
    @test instantiate(sw; x = 15.0) == above

    # An explicit reference overrides the default.
    sw2 = ComposedDistributions.threshold(
        :x, 10.0; below, above, reference = above
    )
    @test sw2.reference == above

    # A composite node works as either regime too (threshold builds on
    # `varying`, which already admits a univariate composer).
    swc = ComposedDistributions.threshold(
        :x, 10.0;
        below = resolve(:a => (Gamma(1.0, 1.0), 0.5), :b => Gamma(2.0, 1.0)),
        above = Gamma(3.0, 1.0)
    )
    @test instantiate(swc; x = 0.0) isa ComposedDistributions.Resolve
    @test instantiate(swc; x = 20.0) == Gamma(3.0, 1.0)
end

@testitem "Varying: the rng-less and count draw forms delegate too" begin
    using Distributions, Random

    leaf_v = varying(t -> Gamma(2.0, 1.0 + 0.1 * t))
    node_v = varying(
        t -> resolve(
            :death => (Gamma(1.5, 1.0), 0.2 + 0.02 * t),
            :disch => Gamma(2.0, 1.5)
        )
    )

    # The rng-less bare draw threads the default RNG into the reference, so the
    # same seed gives the same draw as sampling the reference directly.
    Random.seed!(20260726)
    wrapped = rand(leaf_v)
    Random.seed!(20260726)
    @test wrapped == rand(leaf_v.reference)

    # ... and carries the reference's own keyword surface with it, so a
    # one_of reference keeps its `outcome` keyword through the wrapper.
    Random.seed!(11)
    wrapped_pair = rand(node_v; outcome = true)
    Random.seed!(11)
    @test isequal(wrapped_pair, rand(node_v.reference; outcome = true))

    # The count forms delegate as well: a leaf reference gives the plain
    # Distributions vector, a one_of reference its vector of records.
    @test rand(Xoshiro(4), leaf_v, 3) == rand(Xoshiro(4), leaf_v.reference, 3)
    @test isequal(
        rand(Xoshiro(5), node_v, 3), rand(Xoshiro(5), node_v.reference, 3)
    )

    Random.seed!(3)
    counted = rand(leaf_v, 3)
    Random.seed!(3)
    @test counted == rand(leaf_v.reference, 3)
    @test length(counted) == 3
end

@testitem "Varying as a one_of outcome and as a chain's first edge" begin
    using Distributions, Random

    v_leaf = varying(t -> Gamma(1.5, 1.0 + 0.05 * t))
    bare = v_leaf.reference
    res_v = resolve(:death => (v_leaf, 0.3), :disch => Gamma(2.0, 1.5))
    res_bare = resolve(:death => (bare, 0.3), :disch => Gamma(2.0, 1.5))

    # A `Varying` OUTCOME wrapping a plain leaf is a TERMINAL outcome occupying
    # one event slot, exactly as the bare reference is — not a composer outcome
    # spanning a subtree — so the standalone record layout is unchanged and the
    # node keeps its marginal `rand`.
    @test !ComposedDistributions._is_composer_outcome(v_leaf)
    @test ComposedDistributions._one_of_outcome_slots(v_leaf) ==
        ComposedDistributions._one_of_outcome_slots(bare)
    @test keys(rand(Xoshiro(1), res_v)) == keys(rand(Xoshiro(1), res_bare))

    # Nested in a chain, the wrapped outcome contributes its own name to the
    # flat event walk rather than falling to the composer-outcome branch.
    chain_v = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => res_v)
    chain_bare = sequential(
        :onset_admit => Gamma(2.0, 1.0), :admit_out => res_bare
    )
    @test event_names(chain_v) == event_names(chain_bare)

    # As the FIRST edge of a chain the wrapper must still yield the edge-name
    # split that anchors the root origin event (`:onset` out of `:onset_admit`).
    first_v = sequential(
        :onset_admit => v_leaf, :admit_death => Gamma(2.0, 1.5)
    )
    first_bare = sequential(
        :onset_admit => bare, :admit_death => Gamma(2.0, 1.5)
    )
    @test event_names(first_v) == event_names(first_bare)
    @test event_names(first_v) == (:onset, :admit, :death)

    # A `Varying` chain child contributes its reference's own event-slot width,
    # not the generic-leaf default the wrapper would otherwise fall to.
    @test ComposedDistributions._event_child_nleaves(v_leaf) ==
        ComposedDistributions._event_child_nleaves(bare)
    @test ComposedDistributions._event_child_nleaves(first_v) ==
        ComposedDistributions._event_child_nleaves(first_bare)
end

@testitem "Varying wrapping a composite as a one_of outcome" begin
    using Distributions, Random

    node_v = varying(
        t -> resolve(
            :icu => (Gamma(1.5, 1.0), 0.4),
            :ward => Gamma(2.0, 1.0)
        )
    )
    bare = node_v.reference
    res_v = resolve(:admit => (node_v, 0.3), :disch => Gamma(2.0, 1.5))
    res_bare = resolve(:admit => (bare, 0.3), :disch => Gamma(2.0, 1.5))

    # The composite side of the terminal/composer outcome split the
    # plain-leaf case above covers: a wrapped composite outcome is
    # NON-terminal and spans its reference's own outcome slots.
    @test ComposedDistributions._is_composer_outcome(node_v)
    @test ComposedDistributions._one_of_outcome_slots(node_v) ==
        ComposedDistributions._one_of_outcome_slots(bare) == 2

    # So the flat event walk expands the outcome's subtree (`:icu`/`:ward`)
    # rather than giving the wrapper one positional slot.
    chain_v = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => res_v)
    chain_bare = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_out => res_bare
    )
    @test event_names(chain_v) == event_names(chain_bare)
    @test event_names(chain_v) == (:onset, :admit, :icu, :ward, :disch)
    @test event_tree(chain_v) == event_tree(chain_bare)

    # The wrapper opens no scalar `rand` its reference refuses: a
    # non-terminal node is multivariate and scores through the event vector.
    @test_throws ArgumentError rand(Xoshiro(1), res_v)
    @test_throws ArgumentError rand(Xoshiro(1), res_bare)
end

@testitem "Varying child: a missing flat slot is integrated out" begin
    using ComposedDistributions: Sequential
    using Distributions

    v_leaf = varying(t -> Gamma(1.5, 1.0 + 0.05 * t))
    seq_v = Sequential(Gamma(2.0, 1.0), v_leaf)
    seq_bare = Sequential(Gamma(2.0, 1.0), v_leaf.reference)

    # A flat record whose element type admits `Missing` selects the wrapper's
    # own missing-aware `child_logpdf` (the method disambiguating against the
    # `UnivariateDistribution` one `Varying` also matches). An unobserved
    # Varying slot integrates out to zero, exactly as the bare reference does.
    unobserved = Union{Missing, Float64}[3.2, missing]
    @test logpdf(seq_v, unobserved) == logpdf(seq_bare, unobserved)
    @test logpdf(seq_v, unobserved) ≈ logpdf(Gamma(2.0, 1.0), 3.2)

    # An observed slot scores at the reference through the same method.
    observed = Union{Missing, Float64}[3.2, 1.7]
    @test logpdf(seq_v, observed) ≈ logpdf(seq_bare, observed)
    @test logpdf(seq_v, observed) ≈ logpdf(seq_v, [3.2, 1.7])
end

@testitem "varying: a tree with fixed varying leaves still encodes" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: reconstruct, flat_dimension

    # The varying leaf has nothing estimated, so the codec can rebuild the
    # tree and a likelihood can instantiate it per record.
    leaf = varying(t -> Gamma(2.0, 1.0 + t); covariate = :time)
    prior = LogNormal(0.7, 0.2)
    tree = sequential(
        :onset_admit => uncertain(Gamma(2.0, 1.0); alpha = prior),
        :admit_death => leaf,
    )
    @test flat_dimension(tree) == 1
    fitted = reconstruct(tree, [2.5])
    rec = (onset_admit = 1.0, admit_death = 2.0)
    ref = logpdf(Gamma(2.5, 1.0), 1.0) + logpdf(Gamma(2.0, 4.0), 2.0)
    @test logpdf(instantiate(fitted; time = 3.0), rec) ≈ ref

    # A varying leaf with estimated parameters is still refused: the map
    # ignores them.
    estimated = sequential(
        :onset_admit => uncertain(Gamma(2.0, 1.0); alpha = prior),
        :admit_death => varying(
            t -> Gamma(2.0, 1.0 + t);
            reference = uncertain(Gamma(2.0, 1.0); alpha = prior)
        ),
    )
    @test_throws ArgumentError reconstruct(estimated, [1.0, 2.0])
end

@testitem "instantiate takes covariates as keywords" begin
    using Distributions
    using ComposedDistributions: Context

    tree = compose(
        (
            onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
            admit = varying(
                r -> r == :north ? Gamma(1.0, 1.0) :
                    Gamma(3.0, 1.0); covariate = :region,
                reference = Gamma(1.0, 1.0)
            ),
        )
    )
    @test instantiate(tree; time = 5.0, region = :south) ==
        instantiate(tree, Context(time = 5.0, region = :south))
    @test missing_covariates(tree, (:region,)) == [:time]
    @test isempty(missing_covariates(tree, [:time, :region]))
    @test resolve(:a => (Gamma(2.0, 1.0), 0.4), :b => no_event()).delays[2] ===
        no_event()
end

@testitem "varying: an uncertain leaf needs an uncertain reference" begin
    using ComposedDistributions, Distributions, Test

    free(t) = uncertain(Gamma(2.0, 1.0 + t); alpha = LogNormal(0.7, 0.2))
    tree(; kw...) = sequential(:a => varying(free; kw...), :b => Gamma())
    resolved = instantiate(tree(); time = 1.0)
    @test has_uncertain(resolved)
    @test_throws "reference" instantiate(tree(reference = Gamma()); time = 1.0)
end

@testitem "Context: a covariate is found by its name without allocating" begin
    using ComposedDistributions
    using ComposedDistributions: Context, _covariate

    ctx = Context(time = 4.0, region = :north, age = 3)
    @test _covariate(ctx, :time) == 4.0
    @test _covariate(ctx, :age) == 3
    lookup(c, n) = @allocated _covariate(c, n)
    name = Ref(:time)
    lookup(ctx, name[])
    @test lookup(ctx, name[]) == 0
    @test_throws ArgumentError _covariate(ctx, :height)
    @test_throws ArgumentError _covariate(Context(), :time)
end
