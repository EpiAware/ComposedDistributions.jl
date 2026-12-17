# An outcome node whose branch probabilities depend on a covariate: `varying`
# around the node, instantiated at each record's covariates.

@testitem "covariate outcomes: branch probabilities follow the covariate" begin
    using ComposedDistributions, Distributions

    cfr(age) = 1 / (1 + exp(-(age - 60) / 10))
    death, recover = Gamma(2.0, 3.0), Gamma(4.0, 2.0)
    node = varying(
        age -> resolve(:death => (death, cfr(age)), :recover => recover);
        covariate = :age
    )
    tree = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => node)
    @test event_names(tree) == (:onset, :admit, :death, :recover)

    at80 = instantiate(tree, Context(age = 80.0))
    @test event_names(at80) == event_names(tree)
    @test probs(at80.components[2]).death ≈ cfr(80.0)

    rec = (onset = 0.0, admit = 2.0, death = 9.0, recover = missing)
    ref = logpdf(Gamma(2.0, 1.0), 2.0) + log(cfr(80.0)) + logpdf(death, 7.0)
    @test logpdf(at80, rec) ≈ ref
    at40 = instantiate(tree, Context(age = 40.0))
    @test logpdf(at40, rec) < logpdf(at80, rec)
end

@testitem "covariate outcomes: an unresolved node is not scored" begin
    using ComposedDistributions, Distributions

    node = varying(
        age -> resolve(
            :death => (Gamma(2.0, 3.0), age / 100), :recover => Gamma(4.0, 2.0)
        );
        covariate = :age
    )
    chain = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => node)
    rec = (onset = 0.0, admit = 2.0, death = 9.0, recover = missing)
    @test_throws ArgumentError logpdf(chain, rec)

    branch = compose((onset_admit = Gamma(2.0, 1.0), outcome = node))
    rec = (onset = 0.0, admit = 2.0, death = 9.0, recover = missing)
    @test_throws ArgumentError logpdf(branch, rec)
end

@testitem "covariate outcomes: callable branch probabilities" begin
    using ComposedDistributions, Distributions, Random

    cfr(age) = 1 / (1 + exp(-(age - 60) / 10))
    death, recover = Gamma(2.0, 3.0), Gamma(4.0, 2.0)
    node = resolve(
        :death => (death, cfr), :recover => recover; covariate = :age
    )
    @test event_names(node) == (:event_1, :death, :recover)
    @test has_varying(node)

    at80 = instantiate(node, Context(age = 80.0))
    @test probs(at80).death ≈ cfr(80.0)
    @test probs(at80).recover ≈ 1 - cfr(80.0)

    # Until instantiated the probabilities are unknown, but draws work.
    @test_throws ArgumentError probs(node)
    @test_throws ArgumentError mean(node)
    @test_throws ArgumentError logpdf(node, 3.0)
    @test_throws ArgumentError outcome_time(node, :death)
    @test haskey(rand(Xoshiro(1), node), :death)

    # Probabilities that do not sum to one are renormalised.
    split = resolve(
        :a => (death, x -> 2.0), :b => (recover, x -> 6.0); covariate = :x
    )
    @test collect(probs(instantiate(split, Context(x = 1.0)))) ≈ [0.25, 0.75]
    @test_throws ArgumentError resolve(
        :a => (death, x -> 1.5), :b => recover; covariate = :x
    )
end

@testitem "covariate outcomes: a saturated probability differentiates" begin
    using ComposedDistributions, Distributions, ForwardDiff

    rec = (event_1 = 0.0, death = 5.0, recover = missing)
    function score(b)
        node = resolve(
            :death => (Gamma(2.0, 3.0), age -> 1 / (1 + exp(-b * age))),
            :recover => NoEvent(); covariate = :age
        )
        return logpdf(instantiate(node, Context(age = 40.0)), rec)
    end
    @test isfinite(ForwardDiff.derivative(score, 1.0))
end

@testitem "covariate outcomes: delays are fitted through the table" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: reconstruct, flat_dimension

    cfr(age) = 1 / (1 + exp(-(age - 60) / 10))
    death = uncertain(Gamma(2.0, 3.0); alpha = LogNormal(0.7, 0.3))
    tree = compose(
        (
            outcome = resolve(
                :death => (death, cfr), :recover => NoEvent();
                covariate = :age
            ),
        )
    )
    @test compose(composed_to_table(tree)) == tree
    @test flat_dimension(tree) == 1

    # The fitted delay reaches the node instantiated at a record's age.
    fitted = instantiate(reconstruct(tree, [2.5]), Context(age = 80.0))
    rec = (event_1 = 0.0, death = 5.0, recover = missing)
    ref = log(cfr(80.0)) + logpdf(Gamma(2.5, 3.0), 5.0)
    @test logpdf(fitted.components[1], rec) ≈ ref
end
