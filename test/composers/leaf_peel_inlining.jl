# The generic leaf peel (`free_leaf`, `extra_leaf_params`, `rebuild_leaf` and
# the other hooks built on `inner_dist`) decides whether a layer was peeled
# from the types alone, so it compiles to field reads. A runtime
# `inner === leaf` test does not constant-fold for a plain leaf and leaves a
# self-recursive call in every peel, which Mooncake traces as a rule of its
# own on every unprepared gradient. These tests check the typed IR so that
# regression is caught.

@testsnippet LeafPeelInliningFixture begin
    using Distributions
    import ComposedDistributions as CD

    # Calls the optimised IR of `f(args...)` still makes to
    # ComposedDistributions methods, ignoring error helpers, plus any
    # remaining `===` test.
    function residual_peel_calls(f, args...)
        ci = first(code_typed(f, map(typeof, args); optimize = true))[1]
        out = String[]
        for st in ci.code
            if Meta.isexpr(st, :invoke)
                mi = st.args[1]
                mi isa Core.CodeInstance && (mi = mi.def)
                m = mi.def
                m isa Method || continue
                parentmodule(m) === ComposedDistributions || continue
                occursin("throw", string(m.name)) && continue
                push!(out, string(m.name))
            elseif Meta.isexpr(st, :call) && string(st.args[1]) == "===" ||
                    Meta.isexpr(st, :call) &&
                    endswith(string(st.args[1]), ".:(===)")
                push!(out, "===")
            end
        end
        return out
    end

    peel_leaves = (
        Gamma(2.0, 1.0),
        truncated(LogNormal(0.5, 0.4); upper = 8.0),
        censored(Gamma(2.0, 1.0), 0.0, 8.0),
        shared(:g, uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.2))),
        uncertain(
            truncated(LogNormal(0.5, 0.4); upper = 8.0); mu = Normal(0.5, 0.2)
        ),
    )
end

@testitem "leaf peel: wrapped and plain layers decided by type" setup = [
    LeafPeelInliningFixture,
] begin
    g = Gamma(2.0, 1.0)
    @test CD._peeled(g, CD.inner_dist(g)) === false
    t = truncated(g; upper = 8.0)
    @test CD._peeled(t, CD.inner_dist(t)) === true
    s = shared(:g, g)
    @test CD._peeled(s, CD.inner_dist(s)) === true
end

@testitem "leaf peel: read-through hooks compile to field reads" setup = [
    LeafPeelInliningFixture,
] begin
    hooks = (
        CD.free_leaf, CD.extra_leaf_params, CD.uncertain_specs,
        CD.shared_tag, CD.leaf_param_names,
    )
    for leaf in peel_leaves, f in hooks
        @test residual_peel_calls(f, leaf) == String[]
    end
end

@testitem "leaf peel: rebuild compiles without a residual peel" setup = [
    LeafPeelInliningFixture,
] begin
    for leaf in peel_leaves
        vals = Tuple(CD._leaf_param_values(leaf))
        @test residual_peel_calls(CD.rebuild_leaf, leaf, vals) == String[]
        @test residual_peel_calls(CD.leaf_ctor, leaf) == String[]
    end
end
