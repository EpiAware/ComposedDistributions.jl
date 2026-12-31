@testitem "the number type of a tree is found and inferred" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using ComposedDistributions: EpiAwareADTools, observed_distribution
    using ConvolvedDistributions: convolved
    using ModifiedDistributions: affine, thin
    using EpiAwareADTools: safe_partype

    # Laws that hold others, a few deep, by the scale of one delay in them.
    function nested(x)
        delay = LogNormal(0.4, 0.5)
        race = compete(:death => Gamma(2.0, x), :recover => Gamma(3.0, 2.0))
        chain = sequential(:onset => delay, :out => race)
        first_steps = compete(:worse => chain, :better => delay)
        maybe = resolve(
            :yes => Gamma(2.0, x), :no => no_event(); share = (; yes = 0.4)
        )
        by_race = outcome_time(race, :death)
        by_chain = outcome_time(chain, :death)
        return (
            race, chain, first_steps, maybe, by_race, by_chain,
            outcome_time(first_steps, :death), observed_distribution(chain),
            observed_distribution(sequential(:a => delay, :b => maybe)),
            truncated(by_race; upper = 9.0), thin(by_race, 0.5),
            affine(by_race; shift = 1.0), convolved(delay, by_race),
            convolved(delay, by_race, by_race),
        )
    end
    dual = ForwardDiff.Dual(3.0, 1.0)
    for law in nested(3.0)
        @test (@inferred safe_partype(law)) === Float64
        # A node whose outcomes are chains has no one time to score.
        law isa ComposedDistributions.AbstractComposedDistribution && continue
        @inferred logpdf(law, 2.0)
    end
    for law in nested(dual)
        @test safe_partype(law) === typeof(dual)
    end

    # A chance carries its type too.
    split = resolve(
        :a => Gamma(2.0), :b => Gamma(3.0); share = (; a = dual / 9)
    )
    @test safe_partype(split) === typeof(dual)
end
