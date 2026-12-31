# A record's follow-up time `obs_time`: a one_of record with no outcome by then
# is right censored and scores the probability that no outcome has occurred.

@testsnippet FollowUpFixture begin
    using ComposedDistributions, Distributions

    cfr_node = resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
    race = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    record(node, vals, extra...) = NamedTuple{(event_names(node)..., extra...)}(
        vals
    )
end

@testitem "obs_time: an outcome-free Resolve record is at risk" setup = [
    FollowUpFixture,
] begin
    rec = record(cfr_node, (0.0, missing, missing, 5.0), :obs_time)
    @test logpdf(cfr_node, rec) ≈ log1p(-0.3 * cdf(Gamma(2.0, 3.0), 5.0))
    # The origin shifts the horizon.
    shifted = record(cfr_node, (2.0, missing, missing, 7.0), :obs_time)
    @test logpdf(cfr_node, shifted) ≈ logpdf(cfr_node, rec)
    # With no follow-up time the record carries no information.
    @test logpdf(cfr_node, record(cfr_node, (0.0, missing, missing))) == 0.0
    # With no origin the record carries no information either.
    no_origin = record(cfr_node, (missing, missing, missing, 5.0), :obs_time)
    @test logpdf(cfr_node, no_origin) == 0.0
end

@testitem "obs_time: an observed outcome is not conditioned on follow-up" setup = [
    FollowUpFixture,
] begin
    with_d = record(cfr_node, (0.0, 4.0, missing, 5.0), :obs_time)
    without = record(cfr_node, (0.0, 4.0, missing))
    @test logpdf(cfr_node, with_d) == logpdf(cfr_node, without)
    @test logpdf(cfr_node, with_d) ≈ log(0.3) + logpdf(Gamma(2.0, 3.0), 4.0)
end

@testitem "obs_time: an outcome-free Compete record is at risk" setup = [
    FollowUpFixture,
] begin
    rec = record(race, (1.0, missing, missing, 3.0), :obs_time)
    expected = logccdf(Gamma(2.0, 1.0), 2.0) + logccdf(LogNormal(0.5, 0.4), 2.0)
    @test logpdf(race, rec) ≈ expected
end

@testitem "obs_time: a defective cause keeps its never-firing mass" setup = [
    FollowUpFixture,
] begin
    using ModifiedDistributions
    cause = gate(Weibull(1.5, 2.0), 1.0, 3.0)
    p = occurrence_probability(cause)
    @test p < 1
    defective_race = compete(:a => cause, :b => LogNormal(0.5, 0.4))
    # Long after every cause could have fired, the at-risk mass is the chance
    # the defective cause never fires times the other cause's survival.
    late = record(defective_race, (0.0, missing, missing, 1.0e3), :obs_time)
    @test exp(logpdf(defective_race, late)) ≈
        (1 - p) * ccdf(LogNormal(0.5, 0.4), 1.0e3) atol = 1.0e-12
end

@testitem "obs_time: records that contradict the follow-up time error" setup = [
    FollowUpFixture,
] begin
    late = record(cfr_node, (0.0, 7.0, missing, 5.0), :obs_time)
    @test_throws ArgumentError logpdf(cfr_node, late)
    early = record(cfr_node, (6.0, missing, missing, 5.0), :obs_time)
    @test_throws ArgumentError logpdf(cfr_node, early)
    late_cause = record(race, (0.0, 4.0, missing, 3.0), :obs_time)
    @test_throws ArgumentError logpdf(race, late_cause)
end

@testitem "obs_time: a step-keyed parallel record is right censored" begin
    using ComposedDistributions, Distributions, ModifiedDistributions

    onset = Gamma(2.0, 1.5)
    death = Gamma(3.0, 2.0)
    node = parallel(:onset => onset, :death => thin(death, 0.2))
    never = (onset = 2.0, death = missing, obs_time = Inf)
    @test logpdf(node, never) ≈ log(0.8) + logpdf(onset, 2.0)
    by_six = (onset = 2.0, death = missing, obs_time = 6.0)
    @test logpdf(node, by_six) ≈
        log1p(-0.2 * cdf(death, 6.0)) + logpdf(onset, 2.0)
    seen = (onset = 2.0, death = 4.0, obs_time = 6.0)
    @test logpdf(node, seen) ≈ log(0.2) + logpdf(death, 4.0) +
        logpdf(onset, 2.0)
    late = (onset = 7.0, death = missing, obs_time = 6.0)
    @test_throws ArgumentError logpdf(node, late)
end

@testitem "obs_time: a step-keyed sequential record is right censored" begin
    using ComposedDistributions, Distributions

    first_step = Gamma(2.0, 1.5)
    second_step = LogNormal(0.5, 0.4)
    node = sequential(:onset_admit => first_step, :admit_death => second_step)
    rec = (onset_admit = 2.0, admit_death = missing, obs_time = 5.0)
    @test logpdf(node, rec) ≈
        logpdf(first_step, 2.0) + logccdf(second_step, 3.0)
    none = (onset_admit = missing, admit_death = missing, obs_time = 5.0)
    @test logpdf(node, none) ≈ logccdf(first_step, 5.0)
    gap = (onset_admit = missing, admit_death = 1.0, obs_time = 5.0)
    @test_throws ArgumentError logpdf(node, gap)
    late = (onset_admit = 6.0, admit_death = missing, obs_time = 5.0)
    @test_throws ArgumentError logpdf(node, late)
end

@testitem "obs_time: a step-keyed record with a nested outcome" begin
    using ComposedDistributions, Distributions

    onset, die, recover = Gamma(2.0, 1.5), Gamma(3.0, 2.0), Gamma(2.0, 3.0)
    race = compete(:death => die, :recover => recover)
    split = resolve(:death => die, :none => no_event(); share = (; death = 0.3))
    for node in (race, split)
        other = node === race ? :recover : :none
        seen = NamedTuple{(:death, other)}((2.5, missing))
        open = map(_ -> missing, seen)
        chain = sequential(:onset => onset, :out => node)
        # The same record by event time.
        event(o, d, D) = NamedTuple{(event_names(chain)..., :obs_time)}(
            (0.0, o, d, missing, D)
        )
        rec = (onset = 2.0, out = seen, obs_time = 6.0)
        @test logpdf(chain, rec) ≈ logpdf(chain, event(2.0, 4.5, 6.0))
        rec = (onset = 2.0, out = open, obs_time = 6.0)
        @test logpdf(chain, rec) ≈ logpdf(chain, event(2.0, missing, 6.0)) ≈
            logpdf(onset, 2.0) + logccdf(node, 4.0)
        rec = (onset = missing, out = open, obs_time = 6.0)
        @test logpdf(chain, rec) ≈ logccdf(onset, 6.0)
        @test_throws "between observed ones" logpdf(
            chain, (onset = missing, out = seen, obs_time = 6.0)
        )
        @test_throws "after the record's obs_time" logpdf(
            chain, (onset = 4.0, out = seen, obs_time = 6.0)
        )

        both = parallel(:onset => onset, :out => node)
        rec = (onset = 2.0, out = open, obs_time = 6.0)
        @test logpdf(both, rec) ≈ logpdf(onset, 2.0) + logccdf(node, 6.0)
        rec = (onset = missing, out = seen, obs_time = 6.0)
        @test logpdf(both, rec) ≈ logccdf(onset, 6.0) +
            logpdf(both, (onset = missing, out = seen))
    end
    # Followed for ever, an outcome that is not seen never happens.
    chain = sequential(:onset => onset, :out => split)
    rec = (
        onset = 2.0, out = (death = missing, none = missing), obs_time = Inf,
    )
    @test logpdf(chain, rec) ≈ logpdf(onset, 2.0) + log(0.7)
end
