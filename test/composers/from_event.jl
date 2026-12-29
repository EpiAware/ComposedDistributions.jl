# A leaf timed from a named earlier event: scored from the anchor's exact time
# in an event-keyed record, and drawn after its anchor.

@testitem "from_event: a race between clocks scores from the anchor" begin
    using ComposedDistributions, Distributions, QuadGK

    onset, self, traced = LogNormal(1.5, 0.5), Exponential(2.0), Gamma(4.0, 2.0)
    case = compose(
        (
            infection_onset = onset,
            isolation = compete(
                :self => from_event(:onset, self), :traced => traced
            ),
        )
    )
    @test event_names(case) == (:infection, :onset, :self, :traced)

    # Self-isolation 1 day after an onset at day 4: tracing had not happened.
    won = (infection = 0.0, onset = 4.0, self = 5.0, traced = missing)
    ref = logpdf(onset, 4.0) + logpdf(self, 1.0) + logccdf(traced, 5.0)
    @test logpdf(case, won) ≈ ref

    # Traced at day 3, before self-isolation could start from onset at day 4.
    lost = (infection = 0.0, onset = 4.0, self = missing, traced = 3.0)
    @test logpdf(case, lost) ≈ logpdf(onset, 4.0) + logpdf(traced, 3.0)

    # Traced within [6, 7): the onset at day 3 shifts self by 3 days.
    windowed = (
        infection = 0.0, onset = 3.0, self = missing,
        traced_lower = 6.0, traced_upper = 7.0,
    )
    mass = quadgk(t -> pdf(traced, t) * ccdf(self, t - 3.0), 6.0, 7.0)[1]
    @test logpdf(case, windowed) ≈ logpdf(onset, 3.0) + log(mass) rtol = 1.0e-6

    # Neither by day 8: both survive, self from the onset at day 2.
    open = (
        infection = 0.0, onset = 2.0, self = missing, traced = missing,
        obs_time = 8.0,
    )
    ref = logpdf(onset, 2.0) + logccdf(self, 6.0) + logccdf(traced, 8.0)
    @test logpdf(case, open) ≈ ref
end

@testitem "from_event: anchored branches, chain steps and outcomes" begin
    using ComposedDistributions, Distributions

    onset = LogNormal(1.5, 0.5)
    peak = compose(
        (
            infection_onset = onset,
            peak = from_event(:onset, Normal(0.0, 1.0)),
        )
    )
    rec = (infection = 0.0, onset = 4.0, peak = 3.5)
    @test logpdf(peak, rec) ≈ logpdf(onset, 4.0) + logpdf(Normal(), -0.5)

    chain = sequential(
        :infection_onset => onset,
        :onset_report => Gamma(2.0, 1.0),
        :report_isolation => from_event(:infection, Gamma(9.0, 1.0)),
    )
    rec = (infection = 0.0, onset = 3.0, report = 5.0, isolation = 9.5)
    ref = logpdf(onset, 3.0) + logpdf(Gamma(2.0, 1.0), 2.0) +
        logpdf(Gamma(9.0, 1.0), 9.5)
    @test logpdf(chain, rec) ≈ ref

    split = compose(
        (
            infection_onset = onset,
            outcome = resolve(
                :death => from_event(:onset, Gamma(2.0, 3.0)),
                :recover => Gamma(3.0, 2.0);
                share = (death = 0.3, recover = 0.7)
            ),
        )
    )
    rec = (infection = 0.0, onset = 4.0, death = 9.0, recover = missing)
    ref = logpdf(onset, 4.0) + log(0.3) + logpdf(Gamma(2.0, 3.0), 5.0)
    @test logpdf(split, rec) ≈ ref
end

@testitem "from_event: rand draws the anchor first" begin
    using ComposedDistributions, Distributions, Random

    # Self-isolation lands at day 4 from onset, after tracing at day 3.5, so
    # tracing always wins; on its own clock self would win at day 1.
    case = compose(
        (
            infection_onset = Dirac(3.0),
            isolation = compete(
                :self => from_event(:onset, Dirac(1.0)),
                :traced => Dirac(3.5),
            ),
        )
    )
    draw = rand(Xoshiro(1), case)
    @test draw.infection_onset == 3.0
    @test ismissing(draw.isolation.self)
    @test draw.isolation.traced == 3.5

    # An anchored step's value is its delay from its own origin.
    chain = sequential(
        :infection_onset => Dirac(3.0),
        :onset_report => Dirac(2.0),
        :report_isolation => from_event(:infection, Dirac(9.0)),
    )
    @test rand(Xoshiro(2), chain).report_isolation == 4.0

    peak = compose(
        (infection_onset = Dirac(3.0), peak = from_event(:onset, Dirac(-1.0)))
    )
    @test rand(Xoshiro(3), peak).peak == 2.0
end

@testitem "from_event: unsupported uses throw" begin
    using ComposedDistributions, Distributions, Random

    leaf = from_event(:onset, Gamma(2.0, 1.0))
    @test_throws ArgumentError logpdf(leaf, 1.0)
    @test_throws ArgumentError rand(leaf)

    peak = compose(
        (
            infection_onset = LogNormal(1.5, 0.5),
            peak = from_event(:onset, Normal(0.0, 1.0)),
        )
    )
    windowed = (infection = 0.0, onset_lower = 3.0, onset_upper = 4.0)
    @test_throws ArgumentError logpdf(peak, (; windowed..., origin = 3.5))
    @test_throws ArgumentError logpdf(peak, (infection_onset = 4.0, peak = 0.5))

    unknown = compose(
        (
            infection_onset = LogNormal(1.5, 0.5),
            peak = from_event(:symptoms, Normal(0.0, 1.0)),
        )
    )
    rec = (infection = 0.0, onset = 4.0, peak = 3.5)
    @test_throws ArgumentError logpdf(unknown, rec)

    # The anchor comes after the leaf, so it is not drawn yet.
    early = compose(
        (
            peak = from_event(:onset, Normal(0.0, 1.0)),
            infection_onset = LogNormal(1.5, 0.5),
        )
    )
    @test_throws ArgumentError rand(Xoshiro(1), early)
end

@testitem "from_event: uncertain delays, tables and reconstruction" begin
    using ComposedDistributions: Uncertain
    using ComposedDistributions, Distributions
    using ComposedDistributions: FromEvent, reconstruct, flat_dimension

    prior = truncated(Normal(2.0, 0.5); lower = 0)
    self = from_event(:onset, uncertain(Exponential(2.0); theta = prior))
    @test self isa Uncertain
    @test self.template isa FromEvent{:onset}

    case = compose(
        (
            infection_onset = LogNormal(1.5, 0.5),
            isolation = compete(:self => self, :traced => Gamma(4.0, 2.0)),
        )
    )
    @test compose(composed_to_table(case)) == case
    @test flat_dimension(case) == 1

    fitted = reconstruct(case, [2.5])
    rec = (infection = 0.0, onset = 4.0, self = 5.0, traced = missing)
    ref = logpdf(LogNormal(1.5, 0.5), 4.0) + logpdf(Exponential(2.5), 1.0) +
        logccdf(Gamma(4.0, 2.0), 5.0)
    @test logpdf(fitted, rec) ≈ ref
    @test sprint(show, from_event(:onset, Gamma(2.0, 1.0))) ==
        "from_event(:onset, Gamma(2.0, 1.0))"
end
