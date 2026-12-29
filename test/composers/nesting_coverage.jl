# Root-level behaviour of the nesting layer (src/composers/nesting.jl) that the
# built-in nodes do not reach: the generic multivariate-node fallbacks, the
# leaf-gate defaults, a nested `Choose` on the flat value-vector path, and the
# names a matrix `compose` threads through.

@testsnippet CustomConcatNode begin
    using ComposedDistributions
    using Distributions
    using Random
    using ComposedDistributions: AbstractComposedDistribution
    import ComposedDistributions: component_names, node_children, node_rebuild

    # A minimal concatenating node with no `rand`/`logpdf`/`eltype` of its own,
    # so the generic `AbstractComposedDistribution{Multivariate}` methods serve.
    struct Pair2{names, C <: Tuple} <:
        AbstractComposedDistribution{Multivariate, Continuous}
        children::C
    end
    Pair2(children::C, names) where {C <: Tuple} = Pair2{names, C}(children)
    node_children(d::Pair2) = d.children
    node_rebuild(d::Pair2, children::Tuple) = Pair2(
        children, component_names(d)
    )
    component_names(::Pair2{names}) where {names} = names
end

@testitem "nesting: a custom multivariate node samples and scores at the root" setup = [
    CustomConcatNode,
] begin
    node = Pair2((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (:first, :second))
    @test length(node) == 2
    @test eltype(typeof(node)) == Float64
    x = rand(Xoshiro(3), node)
    @test x isa Vector{Float64}
    @test length(x) == 2
    @test length(rand(node)) == 2
    @test logpdf(node, x) ≈
        logpdf(Gamma(2.0, 1.0), x[1]) + logpdf(LogNormal(0.5, 0.4), x[2])
    @test_throws DimensionMismatch logpdf(node, [1.0, 2.0, 3.0])
    # Nested in a built-in, its width is the sum of its children's.
    tree = parallel(:pair => node, :tail => Gamma(1.0, 1.0))
    @test length(tree) == 3
end

@testitem "nesting: leaf gates for duck-typed leaves" begin
    using ComposedDistributions
    using ComposedDistributions: is_composable, value_support
    using Distributions

    struct CountLeaf end
    Base.eltype(::Type{CountLeaf}) = Int
    struct TimeLeaf end
    Base.eltype(::Type{TimeLeaf}) = Float64
    @test value_support(CountLeaf) === Discrete
    @test value_support(TimeLeaf) === Continuous
    @test value_support(Gamma{Float64}) === Continuous
    @test is_composable(CountLeaf())
    @test is_composable(Gamma(2.0, 1.0))
    @test !is_composable(1.0)
    @test !is_composable(:a)
end

@testitem "nesting: a nested Choose needs an alternative picked" begin
    using ComposedDistributions
    using Distributions
    using Random

    pick = choose(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    tree = parallel(:x => pick, :y => Gamma(1.0, 1.0))
    @test length(tree) == 2
    @test_throws "kind = :a" logpdf(tree, [1.5, 0.5])
    @test_throws "none picked" rand(Xoshiro(4), tree)
    for (kind, delay) in (:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
        picked = instantiate(tree; kind)
        @test length(rand(Xoshiro(4), picked)) == 2
        @test logpdf(picked, [1.5, 0.5]) ≈
            logpdf(delay, 1.5) + logpdf(Gamma(1.0, 1.0), 0.5)
    end
    # The events have their names before an alternative is picked.
    chain = sequential(:a_b => Gamma(1.0, 1.0), :b_c => pick)
    @test event_names(chain) == event_names(instantiate(chain; kind = :b))
    ruled = choose(
        :a => (Gamma(2.0, 1.0), x -> x.age > 60), :b => Gamma(1.0, 1.0)
    )
    tree = parallel(:x => ruled, :y => Gamma(1.0, 1.0))
    @test_throws "covariates its rules use" logpdf(tree, [1.5, 0.5])
    @test logpdf(instantiate(tree; age = 70), [1.5, 0.5]) ≈
        logpdf(Gamma(2.0, 1.0), 1.5) + logpdf(Gamma(1.0, 1.0), 0.5)
    # Alternatives of different widths cannot share one flat slot.
    uneven = choose(
        :a => Gamma(2.0, 1.0),
        :b => sequential(:p_q => Gamma(1.0, 1.0), :q_r => Gamma(1.0, 1.0))
    )
    @test_throws ArgumentError length(
        parallel(:x => uneven, :y => Gamma(1.0, 1.0))
    )
end

@testitem "nesting: a matrix compose threads its names" begin
    using ComposedDistributions: event
    using ComposedDistributions
    using ComposedDistributions: component_names
    using Distributions

    m = [Gamma(2.0, 1.0) LogNormal(0.5, 0.4); Gamma(1.0, 1.0) Gamma(3.0, 1.0)]
    tree = compose(m; names = [:north, :south], step_names = (:onset, :admit))
    @test component_names(tree) == (:north, :south)
    @test component_names(event(tree, :north)) == (:onset, :admit)
    @test_throws ArgumentError compose(m; names = [:only])
    @test_throws ArgumentError compose(m; step_names = (:one, :two, :three))
end

@testitem "nesting: a one_of outcome that is a subtree widens the event layout" begin
    using ComposedDistributions
    using Distributions

    node = resolve(
        :death => sequential(:a_b => Gamma(1.0, 1.0), :b_c => Gamma(2.0, 1.0)),
        :discharge => Gamma(3.0, 1.0); share = (death = 0.3, discharge = 0.7)
    )
    chain = sequential(:onset_admit => Gamma(1.5, 1.0), :outcome => node)
    names = event_names(chain)
    # The origin, the admission, the death subtree's two events and discharge.
    @test length(names) == 5
end
