# Named options are checked where they enter: a mistyped name fails at once,
# naming the bad value and every valid one.

@testitem "option validation: covariates, choices, events, outcomes" begin
    using ComposedDistributions, Distributions
    using EpiAwarePackageTools: test_option_validation

    function resolve_at(k)
        leaf = varying(t -> Gamma(2.0, 1.0 + t); covariate = k)
        return instantiate(compose((a = leaf,)), Context(time = 1.0))
    end
    test_option_validation(resolve_at, (:time,); n = 10)

    pick = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
    pick_at(k) = logpdf(pick, 3.0; kind = k)
    test_option_validation(pick_at, (:short, :long); n = 10)

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
    )
    test_option_validation(
        k -> truncated(chain; on = k), Base.tail(event_names(chain)); n = 10
    )

    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 1.0))
    outcome_at(k) = outcome_time(race, k)
    test_option_validation(outcome_at, (:death, :recover); n = 10)
end
