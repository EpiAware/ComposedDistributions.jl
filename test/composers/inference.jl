# The names of a concrete tree are read from its type, so scoring and drawing
# infer a concrete result.

@testitem "inference: record scoring and draws are concrete" begin
    using ComposedDistributions, Distributions, Random, Test
    using ComposedDistributions: reconstruct

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
    )
    par = compose(
        (onset_admit = Gamma(2.0, 1.0), onset_report = LogNormal(0.5, 0.4))
    )
    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(4.0, 2.0))
    tail = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => race)
    prior = LogNormal(0.7, 0.2)
    u = compose(
        (
            onset_admit = uncertain(Gamma(2.0, 1.0); alpha = prior),
            onset_report = LogNormal(0.5, 0.4),
        )
    )

    @inferred logpdf(chain, (onset_admit = 1.0, admit_death = 2.0))
    @inferred logpdf(chain, (onset = 0.0, admit = 1.0, death = 3.0))
    windowed = (onset = 0.0, admit = missing, death = 3.0, interval = 1.0)
    @inferred logpdf(chain, windowed)
    @inferred logpdf(par, (onset_admit = 1.0, onset_report = 2.0))
    @inferred logpdf(par, (onset = 0.0, admit = 1.0, report = 2.0))
    outcome = (onset = 0.0, admit = 1.0, death = 4.0, recover = missing)
    @inferred logpdf(tail, outcome)
    fitted = reconstruct(u, [2.5])
    @inferred logpdf(fitted, (onset_admit = 1.0, onset_report = 2.0))

    @inferred rand(Xoshiro(1), chain)
    @inferred rand(Xoshiro(1), par)
    @inferred rand(Xoshiro(1), race)
    @test only(
        Base.return_types(
            (r, d) -> rand(r, d; outcome = true), (Xoshiro, typeof(race))
        )
    ) == Tuple{Symbol, Union{Missing, Float64}}
    @test event_names(chain) == (:onset, :admit, :death)
end
