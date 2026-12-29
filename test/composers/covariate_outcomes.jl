# An outcome node whose branch probabilities depend on a covariate: `varying`
# around the node, instantiated at each record's covariates.

@testitem "covariate outcomes: branch probabilities follow the covariate" begin
    using ComposedDistributions, Distributions

    cfr(age) = 1 / (1 + exp(-(age - 60) / 10))
    death, recover = Gamma(2.0, 3.0), Gamma(4.0, 2.0)
    node = varying(
        age -> resolve(
            :death => death, :recover => recover; share = (; death = cfr(age))
        );
        covariate = :age
    )
    tree = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => node)
    @test event_names(tree) == (:onset, :admit, :death, :recover)

    at80 = instantiate(tree; age = 80.0)
    @test event_names(at80) == event_names(tree)
    @test probs(at80.components[2]).death ≈ cfr(80.0)

    rec = (onset = 0.0, admit = 2.0, death = 9.0, recover = missing)
    ref = logpdf(Gamma(2.0, 1.0), 2.0) + log(cfr(80.0)) + logpdf(death, 7.0)
    @test logpdf(at80, rec) ≈ ref
    at40 = instantiate(tree; age = 40.0)
    @test logpdf(at40, rec) < logpdf(at80, rec)
end

@testitem "covariate outcomes: an unresolved node is not scored" begin
    using ComposedDistributions, Distributions

    node = varying(
        age -> resolve(
            :death => Gamma(2.0, 3.0), :recover => Gamma(4.0, 2.0);
            share = (; death = age / 100)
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
        :death => death, :recover => recover;
        share = (; death = cfr), covariate = :age
    )
    @test event_names(node) == (:origin, :death, :recover)
    @test has_varying(node)

    at80 = instantiate(node; age = 80.0)
    @test probs(at80).death ≈ cfr(80.0)
    @test probs(at80).recover ≈ 1 - cfr(80.0)

    # Until instantiated the probabilities are unknown.
    @test_throws ArgumentError probs(node)
    @test_throws ArgumentError mean(node)
    @test_throws ArgumentError logpdf(node, 3.0)
    @test_throws ArgumentError outcome_time(node, :death)
    @test_throws "instantiate it first" rand(Xoshiro(1), node)
    @test_throws "instantiate it first" rand(
        Xoshiro(1), sequential(:onset_admit => Gamma(2.0, 1.0), :out => node)
    )
    @test haskey(rand(Xoshiro(1), at80), :death)

    # Probabilities that do not sum to one are renormalised.
    split = resolve(
        :a => death, :b => recover;
        share = (a = x -> 2.0, b = x -> 6.0), covariate = :x
    )
    @test collect(probs(instantiate(split; x = 1.0))) ≈ [0.25, 0.75]
    over = resolve(
        :a => death, :b => recover; share = (; a = x -> 1.5), covariate = :x
    )
    @test_throws "cannot be renormalised" instantiate(over; x = 1.0)
    @test_throws "but one needs its share" resolve(
        :a => death, :b => recover, :c => recover;
        share = (; a = x -> 0.5), covariate = :x
    )
end

@testitem "covariate outcomes: a covariate can be a label" begin
    using ComposedDistributions, Distributions

    risk = Dict(:young => 0.01, :old => 0.2)
    node = resolve(
        :death => Gamma(2.0, 3.0), :recover => Gamma(4.0, 2.0);
        share = (; death = age -> risk[age]), covariate = :age
    )
    tree = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => node)
    @test probs(instantiate(tree; age = :old).components[2]).death == 0.2
    @test probs(instantiate(node; age = :young)).death == 0.01
end

@testitem "covariate outcomes: a saturated probability differentiates" begin
    using ComposedDistributions, Distributions, ForwardDiff

    rec = (origin = 0.0, death = 5.0, recover = missing)
    function score(b)
        node = resolve(
            :death => Gamma(2.0, 3.0), :recover => no_event();
            share = (; death = age -> 1 / (1 + exp(-b * age))), covariate = :age
        )
        return logpdf(instantiate(node; age = 40.0), rec)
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
                :death => death, :recover => no_event();
                share = (; death = cfr), covariate = :age
            ),
        )
    )
    @test compose(composed_to_table(tree)) == tree
    @test flat_dimension(tree) == 1

    # The fitted delay reaches the node instantiated at a record's age.
    fitted = instantiate(reconstruct(tree, [2.5]); age = 80.0)
    rec = (origin = 0.0, death = 5.0, recover = missing)
    ref = log(cfr(80.0)) + logpdf(Gamma(2.5, 3.0), 5.0)
    @test logpdf(fitted.components[1], rec) ≈ ref
end
