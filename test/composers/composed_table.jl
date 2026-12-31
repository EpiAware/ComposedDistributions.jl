# `composed_to_table` projection parity (the `role == :param` filter against
# the parameter-only walk), structural recovery, Tables.jl forwarding from the
# tree, and role-aware `update`.

@testitem "composed_to_table: golden projection parity (role == :param filter)" begin
    using ComposedDistributions: NoEvent
    using ComposedDistributions: Sequential, Parallel, Resolve, Compete, Choose
    using ComposedDistributions: pool
    using ComposedDistributions: update, _param_rows
    using Distributions, ConvolvedDistributions
    using ConvolvedDistributions: convolved

    # A locally defined toy leaf-wrapper (mirrors `ToyWrap` in
    # `codec_gen.jl`'s `register_leaf_wrapper!` docstring): extends
    # `free_leaf`/`rewrap_leaf` like a real leaf-wrapper package would, but
    # deliberately does NOT extend `get_dist`/`node_attributes`, so it
    # appears as one opaque node row rather than a peeled one (the "structure
    # is recoverable" testitem below asserts this explicitly).
    struct ToyWrap{D <: UnivariateDistribution} <:
        ContinuousUnivariateDistribution
        dist::D
    end
    function ComposedDistributions.free_leaf(d::ToyWrap)
        return ComposedDistributions.free_leaf(d.dist)
    end
    function ComposedDistributions.rewrap_leaf(d::ToyWrap, inner)
        return ToyWrap(ComposedDistributions.rewrap_leaf(d.dist, inner))
    end

    fixed_resolve = resolve(
        :death => Gamma(2.0, 3.5), :discharge => Gamma(1.0, 8.0);
        share = (death = 0.3, discharge = 0.7)
    )
    uncertain_resolve = update(
        resolve(
            :death => Gamma(2.0, 3.5), :discharge => Gamma(1.0, 8.0);
            share = (death = 0.3, discharge = 0.7)
        ),
        (share = Dirichlet(ones(2)),)
    )
    noevent_resolve = resolve(
        :event => Gamma(1.5, 1.0), :none => no_event();
        share = (event = 0.4, none = 0.6)
    )
    inc = shared(:inc, Gamma(2.0, 1.0))
    shared_tree = choose(
        :index => inc,
        :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc))
    )
    noncentred_pool = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:region)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region)),
        )
    )
    centred_pool = compose(
        (
            north = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, Beta(2.0, 3.0))
            ),
            south = uncertain(
                Gamma(2.0, 1.0); alpha = pool(:g, Beta(2.0, 3.0))
            ),
        )
    )
    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))

    fixtures = [
        "bare Sequential" => sequential(
            :a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)
        ),
        "Parallel" => parallel(
            :a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)
        ),
        "Resolve, fixed probs" => fixed_resolve,
        "Resolve, Dirichlet (stick rows)" => uncertain_resolve,
        "Resolve with a NoEvent branch" => noevent_resolve,
        "Compete" => compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        "Choose" => choose(
            :index => Gamma(2.0, 1.0), :sourced => LogNormal(0.5, 0.4)
        ),
        "nested Sequential-of-Parallel" => sequential(
            :step1 => parallel(
                :x => Gamma(2.0, 1.0), :y => LogNormal(0.5, 0.4)
            ),
            :step2 => Gamma(1.0, 1.0)
        ),
        "shared(:g, ...) tied across two branches" => shared_tree,
        "non-centred pool, two members" => noncentred_pool,
        "centred pool, two members" => centred_pool,
        "uncertain leaf" => compose(
            (
                onset = uncertain(
                    Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)
                ),
            )
        ),
        "truncated leaf" => compose(
            (
                onset = truncated(
                    Gamma(2.0, 1.0); upper = 10.0
                ),
            )
        ),
        "censored leaf" => compose(
            (
                onset = censored(
                    Gamma(2.0, 1.0); lower = 0.5
                ),
            )
        ),
        "varying leaf" => compose(
            (
                onset = varying(
                    t -> Gamma(2.0, 1.0 + 0.1 * t); covariate = :time
                ),
            )
        ),
        "Convolved composite leaf" => compose((total = conv,)),
        "opaque third-party leaf wrapper" => compose(
            (
                a = ToyWrap(
                    Gamma(2.0, 1.0)
                ),
            )
        ),
    ]

    for (label, tree) in fixtures
        full = composed_to_table(tree)
        # `_param_rows` runs the parameter-only `_ParamSink` walk directly,
        # independently of the
        # `_FullSink` walk `composed_to_table` runs — proving the `role ==
        # :param` filter over the full table reproduces it.
        p = _param_rows(tree)
        idx = findall(==(:param), full.role)

        # Elementwise, in order — never sets, never sorted.
        @test p.edge == full.edge[idx]
        @test p.param == full.param[idx]
        @test p.value == full.value[idx]
        @test p.support == full.support[idx]
        @test all(
            i -> p.prior[i] === full.prior[idx][i] ||
                isequal(p.prior[i], full.prior[idx][i]),
            eachindex(p.prior)
        )

        # eltype parity: the projection is a straight column drop, not a
        # rebuild, so the column element types must match exactly.
        @test typeof(p.edge) == typeof(full.edge[idx])
        @test typeof(p.param) == typeof(full.param[idx])
        @test typeof(p.value) == typeof(full.value[idx])
        @test typeof(p.support) == typeof(full.support[idx])
        @test typeof(p.prior) == typeof(full.prior[idx])
    end
end

@testitem "composed_to_table: row invariants" begin
    using ComposedDistributions: update
    using Distributions, ConvolvedDistributions
    using ConvolvedDistributions: convolved

    inc = shared(:inc, Gamma(2.0, 1.0))
    conv = convolved(Gamma(2.0, 1.0), Gamma(1.0, 1.0))

    fixtures = [
        sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        parallel(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        resolve(
            :death => Gamma(2.0, 3.5), :discharge => Gamma(1.0, 8.0);
            share = (death = 0.3, discharge = 0.7)
        ),
        resolve(
            :event => Gamma(1.5, 1.0), :none => no_event();
            share = (event = 0.4, none = 0.6)
        ),
        compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        choose(:index => Gamma(2.0, 1.0), :sourced => LogNormal(0.5, 0.4)),
        choose(
            :index => inc,
            :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc))
        ),
        compose((onset = truncated(Gamma(2.0, 1.0); upper = 10.0),)),
        compose((onset = censored(Gamma(2.0, 1.0); lower = 0.5),)),
        compose((total = conv,)),
    ]

    for tree in fixtures
        full = composed_to_table(tree)
        n = length(full.edge)
        # Every column is the same length.
        @test length(full.param) == n
        @test length(full.node) == n
        @test length(full.role) == n
        @test length(full.value) == n
        @test length(full.support) == n
        @test length(full.prior) == n

        @test issubset(Set(full.role), Set((:node, :attribute, :param)))
        # The `node` column holds type objects (a `UnionAll`, a `DataType` for a
        # parameter-free node), which have no common concrete eltype.
        @test all(x -> x isa Type, full.node)
        @test eltype(full.param) == Symbol

        for i in 1:n
            if full.role[i] == :node
                @test full.param[i] == Symbol("")
                @test full.value[i] === nothing
                @test full.support[i] === nothing
                @test full.prior[i] === nothing
            end
        end

        # The root row is the first row, at the empty edge.
        @test full.role[1] == :node
        @test full.edge[1] == Symbol("")
    end
end

@testitem "_ParamSink walk: leaf hot path never emits layers" begin
    using ComposedDistributions: _param_rows, centred_pool_rows
    using Distributions

    # A leaf-wrapper that counts `node_attributes` calls on itself, so the
    # AD-hot-path guarantee (the parameter-only `_ParamSink` walk must
    # not enter a leaf's layer machinery at all, not merely discard the rows
    # it would produce) is a directly observable assertion rather than an
    # inferred absence of `:node`/`:attribute` rows. `_emit_layers!` is the
    # only caller that asks a leaf layer for its attributes, so a zero count
    # pins that neither the layer fold nor the attribute read runs. Every real
    # `_ParamSink` caller is exercised directly here (`_param_rows`, and the
    # two production hot paths `required_parameters` and
    # `centred_pool_rows`), so a future reimplementation of `composed_to_table`
    # that starts routing one of them back through the `_FullSink` walk fails
    # this test.
    mutable struct CountingLeaf{D <: UnivariateDistribution} <:
        ContinuousUnivariateDistribution
        dist::D
        calls::Int
    end
    CountingLeaf(dist) = CountingLeaf(dist, 0)
    function ComposedDistributions.free_leaf(d::CountingLeaf)
        return ComposedDistributions.free_leaf(d.dist)
    end
    function ComposedDistributions.rewrap_leaf(d::CountingLeaf, inner)
        return CountingLeaf(ComposedDistributions.rewrap_leaf(d.dist, inner))
    end
    function ComposedDistributions.node_attributes(d::CountingLeaf)
        d.calls += 1
        return (;)
    end

    leaf = CountingLeaf(Gamma(2.0, 1.0))
    tree = compose((onset = leaf,))

    _param_rows(tree)
    @test leaf.calls == 0

    required_parameters(tree)
    @test leaf.calls == 0

    centred_pool_rows(tree)
    @test leaf.calls == 0

    composed_to_table(tree)
    @test leaf.calls > 0
end

@testitem "composed_to_table: structure is recoverable" begin
    using ComposedDistributions: Sequential, Parallel, Choose, Shared, Pool
    using ComposedDistributions: pool
    using ComposedDistributions: _param_rows
    using Distributions

    # A Sequential and a Parallel with the same branch names and identical
    # children are byte-identical in their `:param` rows but differ in `node`.
    seq = sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    par = parallel(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    @test _param_rows(seq).edge == _param_rows(par).edge
    @test _param_rows(seq).value == _param_rows(par).value
    @test composed_to_table(seq).node[1] === Sequential
    @test composed_to_table(par).node[1] === Parallel
    @test composed_to_table(seq).node[1] != composed_to_table(par).node[1]

    # A Gamma vs a Weibull leaf differ in `node`.
    gtree = compose((a = Gamma(2.0, 1.0),))
    wtree = compose((a = Weibull(2.0, 1.0),))
    leaf_node(tree) = begin
        tbl = composed_to_table(tree)
        i = findfirst(
            k -> tbl.role[k] == :node && tbl.edge[k] == :a,
            eachindex(tbl.edge)
        )
        tbl.node[i]
    end
    @test leaf_node(gtree) === Gamma
    @test leaf_node(wtree) === Weibull

    # A truncated leaf carries `(Truncated, :lower)`/`(Truncated, :upper)`
    # attribute rows that a bare leaf does not.
    ttree = compose((a = truncated(Gamma(2.0, 1.0); upper = 10.0),))
    tfull = composed_to_table(ttree)
    attrs = [
        (tfull.node[i], tfull.param[i])
            for i in eachindex(tfull.node)
            if tfull.role[i] == :attribute
    ]
    @test (Truncated, :lower) in attrs
    @test (Truncated, :upper) in attrs
    plain = composed_to_table(gtree)
    @test !any(==(:attribute), plain.role)

    # A Choose carries a `(Choose, :selector)` attribute row.
    ctree = choose(:index => Gamma(2.0, 1.0), :sourced => LogNormal(0.5, 0.4))
    cfull = composed_to_table(ctree)
    cattrs = [
        (cfull.node[i], cfull.param[i])
            for i in eachindex(cfull.node)
            if cfull.role[i] == :attribute
    ]
    @test (Choose, :selector) in cattrs

    # Both members of a `shared(:g, ...)` pair get node rows at their real
    # paths, while the param rows stay once under `:g`.
    inc = shared(:inc, Gamma(2.0, 1.0))
    stree = choose(
        :index => inc,
        :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc))
    )
    sfull = composed_to_table(stree)
    node_edges = [
        sfull.edge[i]
            for i in eachindex(sfull.edge)
            if sfull.role[i] == :node && sfull.node[i] === Shared
    ]
    @test Set(node_edges) == Set([:index, Symbol("sourced.inc")])
    inc_param_edges = [
        sfull.edge[i]
            for i in eachindex(sfull.edge)
            if sfull.role[i] == :param && sfull.node[i] === Gamma
    ]
    @test inc_param_edges == [:inc, :inc]

    # A two-group non-centred pool gives each member's `z` row a
    # `(Pool, pname)` attribute row naming its group.
    ptree = compose(
        (
            north = uncertain(Gamma(2.0, 1.0); alpha = pool(:region_a)),
            south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region_a)),
            east = uncertain(Gamma(2.0, 1.0); alpha = pool(:region_b)),
            west = uncertain(Gamma(2.0, 1.0); alpha = pool(:region_b)),
        )
    )
    pfull = composed_to_table(ptree)
    pool_attrs = Dict{Symbol, Any}()
    for i in eachindex(pfull.edge)
        if pfull.role[i] == :attribute && pfull.node[i] === Pool
            pool_attrs[pfull.edge[i]] = pfull.value[i]
        end
    end
    @test pool_attrs[:north].group == :region_a
    @test pool_attrs[:south].group == :region_a
    @test pool_attrs[:east].group == :region_b
    @test pool_attrs[:west].group == :region_b

    # A third-party leaf wrapper extending only `free_leaf`/`rewrap_leaf`
    # (not `get_dist`/`node_attributes`) appears as one opaque node row —
    # its inner delay's node/attribute rows are not separately visible, but
    # its parameters still are.
    struct OpaqueWrap{D <: UnivariateDistribution} <:
        ContinuousUnivariateDistribution
        dist::D
    end
    function ComposedDistributions.free_leaf(d::OpaqueWrap)
        return ComposedDistributions.free_leaf(d.dist)
    end
    otree = compose((a = OpaqueWrap(Gamma(2.0, 1.0)),))
    ofull = composed_to_table(otree)
    node_rows = [
        (ofull.edge[i], ofull.node[i])
            for i in eachindex(ofull.edge)
            if ofull.role[i] == :node
    ]
    @test (:a, OpaqueWrap) in node_rows
    @test !((:a, Gamma) in node_rows)
    oparams = [
        ofull.param[i] for i in eachindex(ofull.edge)
            if ofull.role[i] == :param
    ]
    @test Set(oparams) == Set((:alpha, :theta))
end

@testitem "composed_to_table: Tables interface on the tree" begin
    using ComposedDistributions: update
    using Distributions, Tables

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    other = compose(
        (
            onset_admit = Gamma(3.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    @test Tables.istable(tree)
    @test Tables.columnnames(tree) ==
        (:edge, :param, :node, :role, :value, :support, :prior)
    @test Tables.schema(tree) !== nothing
    @test length(Tables.rowtable(tree)) == length(composed_to_table(tree).edge)

    @test_throws ArgumentError update(tree, other)
end

@testitem "update: role-aware filtering ignores non-param rows" begin
    using ComposedDistributions: event
    using ComposedDistributions: update, _param_rows
    using Distributions, Tables

    inc = shared(:inc, Gamma(2.0, 1.0))
    fixtures = [
        sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        parallel(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        resolve(
            :death => Gamma(2.0, 3.5), :discharge => Gamma(1.0, 8.0);
            share = (death = 0.3, discharge = 0.7)
        ),
        choose(
            :index => inc,
            :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc))
        ),
        compose((onset = truncated(Gamma(2.0, 1.0); upper = 10.0),)),
    ]

    for tree in fixtures
        # `update(tree, composed_to_table(tree))` is a no-op round trip: the
        # `:node`/`:attribute` rows are filtered out, leaving the exact same
        # concrete bulk write a role-less parameter-only table already did.
        @test update(tree, composed_to_table(tree)) == tree
    end

    # An edited full table (change one `:param` row's value) writes exactly
    # that parameter, leaving the node/attribute rows inert.
    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )
    full = composed_to_table(tree)
    rows = Tables.rowtable(full)
    edited = map(rows) do row
        row.role == :param && row.edge == :onset_admit && row.param == :alpha ?
            merge(row, (; value = 5.0)) : row
    end
    written = update(tree, edited)
    @test event(written, :onset_admit) == Gamma(5.0, 1.0)

    # A role-less table (the parameter-only `_param_rows` shape) is handled
    # as a plain update, as in `test/composers/table_update.jl`.
    plain = _param_rows(tree)
    @test update(tree, plain) == tree
end

@testitem "update(tree, table): a role column alone does not make a DI-shaped table acceptable" begin
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # DistributionsInference's dotted-`name` row convention, here with a
    # `role` column too: it must still be refused for lacking `edge`/`param`,
    # not silently accepted because `role` happens to be present.
    di_shaped_rows = [
        (
            name = :onset_admit_alpha, value = 2.0,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
            role = "param",
        ),
    ]
    @test_throws r"(?=.*edge)(?=.*param)" update(tree, di_shaped_rows)
end

@testitem "update(tree, composed_to_table(tree)) is an identity on every shape" begin
    using ComposedDistributions: pool
    using ComposedDistributions: update
    using Distributions, ConvolvedDistributions
    using ConvolvedDistributions: convolved, NumericSolver

    inc = shared(:inc, Gamma(2.0, 1.0))
    fixed = resolve(
        :mild => Gamma(2.0, 1.0), :severe => LogNormal(0.5, 0.4);
        share = (mild = 0.7, severe = 0.3)
    )
    fixtures = Dict(
        :plain => sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        :truncated => compose((a = truncated(Gamma(2.0, 1.0); upper = 10.0),)),
        :censored => compose((a = censored(Gamma(2.0, 1.0); upper = 5.0),)),
        :shared => choose(
            :index => inc,
            :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc))
        ),
        :choose => choose(
            :index => Gamma(2.0, 1.0),
            :sourced => LogNormal(0.5, 0.4)
        ),
        :compete => compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4)),
        :no_event => resolve(
            :event => Gamma(1.5, 1.0), :none => no_event();
            share = (event = 0.4, none = 0.6)
        ),
        :resolve_fixed => fixed,
        # The two node-level shapes: an uncertain `Resolve`'s simplex prior
        # rides an `:attribute` row (its `:param` rows are stick coordinates),
        # as does a pooled parameter's spec, under both parameterisations.
        :resolve_dirichlet => update(
            fixed,
            (share = Dirichlet([1.0, 1.0]),)
        ),
        :resolve_no_prior => update(fixed, (share = no_prior(),)),
        :pool_noncentred => compose(
            (
                w = uncertain(Gamma(2.0, 1.0); alpha = pool(:d)),
            )
        ),
        :pool_centred => compose(
            (
                w = uncertain(
                    Gamma(2.0, 1.0);
                    alpha = pool(:d, LogNormal(0.0, 1.0); noncentred = false)
                ),
            )
        ),
        :uncertain => compose(
            (
                u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.5, 0.2)),
                v = update(Gamma(2.0, 1.0), (theta = no_prior(),)),
            )
        ),
        :varying => compose(
            (
                v = varying(
                    x -> Gamma(2.0, x);
                    covariate = :temp, reference = Gamma(2.0, 1.0)
                ),
            )
        ),
        :convolved => compose(
            (
                c = convolved(Gamma(2.0, 1.0), LogNormal(0.5, 0.4)),
            )
        ),
        # A non-default solver: the `method` attribute row is the only place
        # the table records it.
        :convolved_numeric => compose(
            (
                c = convolved(
                    Gamma(2.0, 1.0),
                    LogNormal(0.5, 0.4); method = NumericSolver()
                ),
            )
        )
    )

    for (name, tree) in fixtures
        @test update(tree, composed_to_table(tree)) == tree
    end
end

@testitem "composed_to_table: node-level attribute rows carry what :param rows cannot" begin
    using ComposedDistributions: Uncertain, Pool
    using ComposedDistributions: pool
    using ComposedDistributions: Pool, update
    using Distributions, ConvolvedDistributions
    using ConvolvedDistributions: convolved, Convolved, AnalyticalSolver,
        NumericSolver

    attr(tbl, edge, param) = tbl.value[
        findfirst(
            i -> tbl.role[i] == :attribute && tbl.edge[i] == edge &&
                tbl.param[i] == param, eachindex(tbl.edge)
        ),
    ]

    # A composite's solver is fixed structure that no other row records: two
    # trees differing only in it must differ in the table.
    analytic = compose((c = convolved(Gamma(2.0, 1.0), LogNormal(0.5, 0.4)),))
    numeric = compose(
        (
            c = convolved(
                Gamma(2.0, 1.0), LogNormal(0.5, 0.4);
                method = NumericSolver()
            ),
        )
    )
    atbl, ntbl = composed_to_table(analytic), composed_to_table(numeric)
    @test attr(atbl, :c, :method) isa AnalyticalSolver
    @test attr(ntbl, :c, :method) isa NumericSolver
    @test atbl.value != ntbl.value
    @test all(x -> x === Convolved, atbl.node[atbl.role .== :attribute])

    # A non-centred pooled parameter's `:param` row is a `Normal(0, 1)` `z`
    # latent, so the spec and the member's own value ride the `:attribute` row.
    # Two populations of different families with identically-named parameters
    # would otherwise be indistinguishable.
    normal_pop = compose(
        (
            w = uncertain(
                Gamma(2.0, 1.0);
                alpha = pool(
                    :d,
                    uncertain(
                        Normal(0.0, 1.0); mu = Normal(0, 1),
                        sigma = truncated(Normal(0, 1); lower = 0.0)
                    )
                )
            ),
        )
    )
    lognormal_pop = compose(
        (
            w = uncertain(
                Gamma(2.0, 1.0);
                alpha = pool(
                    :d,
                    uncertain(
                        LogNormal(0.0, 1.0); mu = Normal(0, 1),
                        sigma = truncated(Normal(0, 1); lower = 0.0)
                    )
                )
            ),
        )
    )
    ntbl2 = composed_to_table(normal_pop)
    ltbl2 = composed_to_table(lognormal_pop)
    @test attr(ntbl2, :w, :alpha).spec.population isa Uncertain{
        <:Any, <:Normal,
    }
    @test attr(ltbl2, :w, :alpha).spec.population isa Uncertain{
        <:Any, <:LogNormal,
    }
    # The member's own template value, which the `z` row (always `0.0`) drops.
    @test attr(ntbl2, :w, :alpha).template == 2.0
    # A fully FIXED population contributes no hyperparameter rows at all, so
    # the spec on the attribute row is the table's only record of it.
    fixed_pop = compose(
        (
            w = uncertain(Gamma(2.0, 1.0); alpha = pool(:d, Normal(0.0, 1.0))),
        )
    )
    ftbl = composed_to_table(fixed_pop)
    @test !any(==(:d), ftbl.edge)
    @test attr(ftbl, :w, :alpha).spec.population == Normal(0.0, 1.0)

    # An uncertain `Resolve`'s simplex prior rides its own attribute row; a
    # fixed one has none (its per-outcome probabilities are `:param` rows).
    fixed = resolve(
        :mild => Gamma(2.0, 1.0), :severe => LogNormal(0.5, 0.4);
        share = (mild = 0.7, severe = 0.3)
    )
    utbl = composed_to_table(
        update(
            fixed,
            (share = Dirichlet([1.0, 1.0]),)
        )
    )
    @test utbl.value[
        findfirst(
            i -> utbl.param[i] == :share_prior, eachindex(utbl.edge)
        ),
    ] isa
        Dirichlet
    ftbl2 = composed_to_table(fixed)
    @test !any(==(:share_prior), ftbl2.param)
end

@testitem "update infers a concrete tree from concrete values" begin
    using ComposedDistributions: Parallel, Shared
    using ComposedDistributions, Distributions
    using ComposedDistributions: unflatten, update

    # Whether an update merges (a distribution value) or sets values is read
    # from the type of `params`, and the rebuilt tree keeps its names, so the
    # result type is concrete.
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    tree = compose((a = shared(:g, u), b = shared(:g, u)))
    p = unflatten(tree, [2.0])
    @test isconcretetype(
        Base.infer_return_type(update, (typeof(tree), typeof(p)))
    )
    @test update(tree, p) isa Parallel{(:a, :b), <:Tuple{Shared, Shared}}

    chain = compose(
        (onset = truncated(u; upper = 10.0), admit = Gamma(2.0, 1.0))
    )
    q = unflatten(chain, [2.0])
    @test isconcretetype(
        Base.infer_return_type(update, (typeof(chain), typeof(q)))
    )

    # A value whose field type does not fix the mode is decided from the value.
    abstract_field = NamedTuple{(:a,), Tuple{Any}}
    @test ComposedDistributions._merge_mode(abstract_field((Normal(),))) == Val(
        true
    )
    @test ComposedDistributions._merge_mode(abstract_field((1.0,))) == Val(
        false
    )
    @test ComposedDistributions._merge_mode((a = 1.0, b = (c = 2.0,))) == Val(
        false
    )
end
