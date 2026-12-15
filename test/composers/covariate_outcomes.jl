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
