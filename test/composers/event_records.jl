# Event-time records for a chain: events exact, missing or windowed, an
# `interval` width for daily data, and a follow-up time `obs_time`. Each case is
# checked against direct quadrature of the same likelihood.

@testsnippet EventRecordFixture begin
    using ComposedDistributions, Distributions, QuadGK

    g1 = Gamma(2.0, 1.0)
    g2 = LogNormal(0.5, 0.4)
    chain = sequential(:onset_admit => g1, :admit_death => g2)
end

@testitem "event records: event_record converts a draw" setup = [
    EventRecordFixture,
] begin
    @test event_names(chain) == (:onset, :admit, :death)
    r = event_record(chain, (onset_admit = 2.5, admit_death = 1.0))
    @test r == (onset = 0.0, admit = 2.5, death = 3.5)
    shifted = event_record(chain, (onset_admit = 2.5, admit_death = 1.0); origin = 4.0)
    @test shifted == (onset = 4.0, admit = 6.5, death = 7.5)
end

@testitem "event records: exact times match the step record" setup = [
    EventRecordFixture,
] begin
    draw = (onset_admit = 2.5, admit_death = 1.0)
    @test logpdf(chain, event_record(chain, draw)) ≈ logpdf(chain, draw)
    @test logpdf(chain, event_record(chain, draw; origin = 3.0)) ≈
        logpdf(chain, draw)
end

@testitem "event records: a missing intermediate convolves its steps" setup = [
    EventRecordFixture,
] begin
    rec = (onset = 0.0, admit = missing, death = 3.5)
    ref = quadgk(u -> pdf(g1, u) * pdf(g2, 3.5 - u), 0.0, 3.5)[1]
    @test logpdf(chain, rec) ≈ log(ref) rtol = 1.0e-8
end

@testitem "event records: double interval censoring on event times" setup = [
    EventRecordFixture,
] begin
    rec = (
        onset_lower = 0.0, onset_upper = 1.0,
        admit_lower = 2.0, admit_upper = 3.0, death = missing,
    )
    ref = quadgk(s -> cdf(g1, 3.0 - s) - cdf(g1, 2.0 - s), 0.0, 1.0)[1]
    @test logpdf(chain, rec) ≈ log(ref) rtol = 1.0e-8

    # A windowed origin and an exact end.
    rec2 = (onset_lower = 0.0, onset_upper = 1.0, admit = 2.5, death = missing)
    ref2 = quadgk(s -> pdf(g1, 2.5 - s), 0.0, 1.0)[1]
    @test logpdf(chain, rec2) ≈ log(ref2) rtol = 1.0e-8
end

@testitem "event records: interval windows every event of the chain" setup = [
    EventRecordFixture,
] begin
    rec = (onset = 0.0, admit = 2.0, death = 3.0, interval = 1.0)
    inner(a) = cdf(g2, 4.0 - a) - cdf(g2, 3.0 - a)
    ref = quadgk(s -> quadgk(a -> pdf(g1, a - s) * inner(a), 2.0, 3.0)[1], 0.0, 1.0)[1]
    @test logpdf(chain, rec) ≈ log(ref) rtol = 1.0e-6
end

@testitem "event records: obs_time leaves the next event at risk" setup = [
    EventRecordFixture,
] begin
    rec = (onset = 0.0, admit = 2.0, death = missing, obs_time = 4.0)
    @test logpdf(chain, rec) ≈ logpdf(g1, 2.0) + logccdf(g2, 2.0)
    # Only the next step's survival enters: later events cannot precede it.
    rec0 = (onset = 0.0, admit = missing, death = missing, obs_time = 4.0)
    @test logpdf(chain, rec0) ≈ logccdf(g1, 4.0)
    # A windowed last anchor integrates the survival over its window.
    recw = (
        onset = 0.0, admit_lower = 2.0, admit_upper = 3.0, death = missing,
        obs_time = 5.0,
    )
    ref = quadgk(a -> pdf(g1, a) * ccdf(g2, 5.0 - a), 2.0, 3.0)[1]
    @test logpdf(chain, recw) ≈ log(ref) rtol = 1.0e-8
end

@testitem "event records: invalid records error" setup = [
    EventRecordFixture,
] begin
    half = (onset = 0.0, admit_lower = 2.0, death = missing)
    @test_throws ArgumentError logpdf(chain, half)
    empty = (onset = 0.0, admit_lower = 3.0, admit_upper = 2.0, death = missing)
    @test_throws ArgumentError logpdf(chain, empty)
    outside = (onset = 0.0, admit = 5.0, admit_lower = 2.0, admit_upper = 3.0)
    @test_throws ArgumentError logpdf(chain, (outside..., death = missing))
    late = (onset = 0.0, admit = 5.0, death = missing, obs_time = 4.0)
    @test_throws ArgumentError logpdf(chain, late)
    bad_width = (onset = 0.0, admit = 2.0, death = missing, interval = 0.0)
    @test_throws ArgumentError logpdf(chain, bad_width)
    nested = sequential(:a_b => g1, :b_c => parallel(:x => g1, :y => g2))
    rec = NamedTuple{event_names(nested)}(ntuple(_ -> 1.0, length(event_names(nested))))
    @test_throws ArgumentError logpdf(nested, (rec..., interval = 1.0))
end

@testitem "event records: gradients agree with finite differences" setup = [
    EventRecordFixture,
] begin
    using ForwardDiff
    rec = (onset = 0.0, admit = 2.0, death = 3.0, interval = 1.0)
    f(θ) = logpdf(
        sequential(
            :onset_admit => Gamma(θ[1], 1.0), :admit_death => LogNormal(θ[2], 0.4)
        ),
        rec
    )
    θ0 = [2.0, 0.5]
    h = 1.0e-6
    fd = [
        (f(θ0 .+ h .* (1:2 .== i)) - f(θ0 .- h .* (1:2 .== i))) / (2h)
            for i in 1:2
    ]
    @test ForwardDiff.gradient(f, θ0) ≈ fd rtol = 1.0e-6
end
