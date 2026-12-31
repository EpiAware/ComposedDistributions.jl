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
    shifted = event_record(
        chain, (onset_admit = 2.5, admit_death = 1.0); origin = 4.0
    )
    @test shifted == (onset = 4.0, admit = 6.5, death = 7.5)
end

@testitem "event records: event_record for a node or a delay alone" begin
    using ComposedDistributions, Distributions
    race = compete(:home => Gamma(2.0, 1.0), :died => Gamma(3.0, 1.0))
    draw = (origin = 0.0, home = 2.0, died = missing)
    @test isequal(
        event_record(race, draw; origin = 3.0),
        (origin = 3.0, home = 5.0, died = missing)
    )
    @test event_record(Gamma(2.0, 1.0), 1.5; origin = 3) == 4.5
    @test event_record(Gamma(2.0, 1.0), missing; origin = 3) === missing
    chain = sequential(:a_b => Gamma(2.0, 1.0), :b_c => Gamma(2.0, 1.0))
    @test_throws MethodError event_record(chain, 2.5)
end

@testitem "event records: event_record converts a chain ending in a race" setup = [
    EventRecordFixture,
] begin
    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 1.0))
    t = sequential(:onset_admit => g1, :admit_out => race)
    draw = (onset_admit = 2.0, admit_out = (death = missing, recover = 1.5))
    r = event_record(t, draw; origin = 1.0)
    @test isequal(r, (onset = 1.0, admit = 3.0, death = missing, recover = 4.5))
    @test logpdf(t, r) ≈ logpdf(t, draw)
    nested = sequential(:x => choose(:a => g1, :b => g2), :y => g2)
    @test_throws ArgumentError event_record(nested, (x = 1.0, y = 2.0))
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
    at(s) = quadgk(a -> pdf(g1, a - s) * inner(a), 2.0, 3.0)[1]
    ref = quadgk(at, 0.0, 1.0)[1]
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
    nested = sequential(:a_b => g1, :path => sequential(:x => g1, :y => g2))
    rec = NamedTuple{event_names(nested)}(
        ntuple(_ -> 1.0, length(event_names(nested)))
    )
    @test_throws ArgumentError logpdf(nested, (rec..., interval = 1.0))
end

@testitem "event records: windowed Resolve outcomes" setup = [
    EventRecordFixture,
] begin
    g = Gamma(2.0, 3.0)
    r = resolve(:death => g, :recover => no_event(); share = (; death = 0.3))
    @test event_names(r) == (:origin, :death, :recover)
    ref = 0.3 * quadgk(s -> cdf(g, 6.0 - s) - cdf(g, 5.0 - s), 0.0, 1.0)[1]
    windows = (
        origin_lower = 0.0, origin_upper = 1.0,
        death_lower = 5.0, death_upper = 6.0, recover = missing,
    )
    @test logpdf(r, windows) ≈ log(ref) rtol = 1.0e-8
    daily = (origin = 0.0, death = 5.0, recover = missing, interval = 1.0)
    @test logpdf(r, daily) ≈ log(ref) rtol = 1.0e-8
    # An observed non-occurrence scores its probability alone.
    recovered = (origin = 0.0, death = missing, recover = 3.0, interval = 1.0)
    @test logpdf(r, recovered) ≈ log(0.7)
    # No outcome by the follow-up time, with a windowed origin.
    at_risk = (
        origin_lower = 0.0, origin_upper = 1.0, death = missing,
        recover = missing, obs_time = 8.0,
    )
    ref3 = quadgk(s -> 1 - 0.3 * cdf(g, 8.0 - s), 0.0, 1.0)[1]
    @test logpdf(r, at_risk) ≈ log(ref3) rtol = 1.0e-8
end

@testitem "event records: windowed Compete causes" setup = [
    EventRecordFixture,
] begin
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    sub(t) = pdf(Gamma(2.0, 1.0), t) * ccdf(LogNormal(0.5, 0.4), t)
    ref = quadgk(s -> quadgk(t -> sub(t - s), 2.0, 3.0)[1], 0.0, 1.0)[1]
    rec = (origin = 0.0, a = 2.0, b = missing, interval = 1.0)
    @test logpdf(c, rec) ≈ log(ref) rtol = 1.0e-8
    two = (origin = 0.0, a = 2.0, b = 2.5, interval = 1.0)
    @test_throws ArgumentError logpdf(c, two)
end

@testitem "event records: a chain ending in a Resolve" setup = [
    EventRecordFixture,
] begin
    gd = Gamma(2.0, 3.0)
    r = resolve(:death => gd, :recover => no_event(); share = (; death = 0.3))
    t = sequential(:onset_admit => g1, :admit_outcome => r)
    @test event_names(t) == (:onset, :admit, :death, :recover)

    daily = (
        onset = 0.0, admit = 2.0, death = 7.0, recover = missing,
        interval = 1.0,
    )
    inner(a) = 0.3 * (cdf(gd, 8.0 - a) - cdf(gd, 7.0 - a))
    at(s) = quadgk(a -> pdf(g1, a - s) * inner(a), 2.0, 3.0)[1]
    ref = quadgk(at, 0.0, 1.0)[1]
    @test logpdf(t, daily) ≈ log(ref) rtol = 1.0e-6

    at_risk = (
        onset = 0.0, admit = 2.0, death = missing, recover = missing,
        obs_time = 10.0,
    )
    @test logpdf(t, at_risk) ≈ logpdf(g1, 2.0) + log1p(-0.3 * cdf(gd, 8.0))

    recovered = (onset = 0.0, admit = 2.0, death = missing, recover = 9.0)
    @test logpdf(t, recovered) ≈ logpdf(g1, 2.0) + log(0.7)

    no_admit = (onset = 0.0, admit = missing, death = 7.0, recover = missing)
    ref4 = 0.3 * quadgk(a -> pdf(g1, a) * pdf(gd, 7.0 - a), 0.0, 7.0)[1]
    @test logpdf(t, no_admit) ≈ log(ref4) rtol = 1.0e-6

    # A missing event after the last observed one had not happened by obs_time,
    # so only the next step's survival enters.
    none = (
        onset = 0.0, admit = missing, death = missing, recover = missing,
        obs_time = 6.0,
    )
    @test logpdf(t, none) ≈ logccdf(g1, 6.0)
end

@testitem "event records: a chain ending in a Compete" setup = [
    EventRecordFixture,
] begin
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    t = sequential(:onset_admit => g1, :admit_end => c)
    sub(x) = pdf(Gamma(2.0, 1.0), x) * ccdf(LogNormal(0.5, 0.4), x)
    rec = (onset = 0.0, admit = missing, a = 4.0, b = missing)
    ref = quadgk(u -> pdf(g1, u) * sub(4.0 - u), 0.0, 4.0)[1]
    @test logpdf(t, rec) ≈ log(ref) rtol = 1.0e-6
end

@testitem "event records: daily windows before a race outcome" setup = [
    EventRecordFixture,
] begin
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    t = sequential(:onset_admit => g1, :admit_end => c)
    sub(x) = pdf(Gamma(2.0, 1.0), x) * ccdf(LogNormal(0.5, 0.4), x)
    # Onset uniform on [0, 1), admission missing, outcome `a` in [4, 5).
    mass(s) = quadgk(
        y -> sub(y) * (cdf(g1, 5.0 - s - y) - cdf(g1, max(4.0 - s - y, 0.0))),
        0.0, 4.0 - s, 5.0 - s; rtol = 1.0e-12
    )[1]
    ref = quadgk(mass, 0.0, 1.0; rtol = 1.0e-12)[1]
    rec = (onset = 0.0, admit = missing, a = 4.0, b = missing, interval = 1.0)
    @test logpdf(t, rec) ≈ log(ref) rtol = 1.0e-8
    # A wide window on the outcome with an exact onset.
    wide = (
        onset = 0.0, admit = missing, a = missing, a_lower = 2.0, a_upper = 9.0,
        b = missing,
    )
    ref2 = quadgk(
        y -> sub(y) * (cdf(g1, 9.0 - y) - cdf(g1, max(2.0 - y, 0.0))),
        0.0, 2.0, 9.0; rtol = 1.0e-12
    )[1]
    @test logpdf(t, wide) ≈ log(ref2) rtol = 1.0e-8
end

@testitem "event records: a Parallel tree from a windowed origin" setup = [
    EventRecordFixture,
] begin
    g3 = LogNormal(1.0, 0.5)
    p = parallel(:onset_admit => g1, :onset_report => g3)
    @test event_names(p) == (:onset, :admit, :report)
    rec = (
        onset_lower = 0.0, onset_upper = 1.0, admit = 3.0, report = missing,
        interval = 1.0, obs_time = 5.0,
    )
    branch(s) = (cdf(g1, 4.0 - s) - cdf(g1, 3.0 - s)) * ccdf(g3, 5.0 - s)
    @test logpdf(p, rec) ≈ log(quadgk(branch, 0.0, 1.0)[1]) rtol = 1.0e-8
    exact = (onset = 1.0, admit = 3.0, report = 2.5)
    @test logpdf(p, exact) ≈ logpdf(g1, 2.0) + logpdf(g3, 1.5)
end

@testitem "event records: a Parallel branch that is a chain" setup = [
    EventRecordFixture,
] begin
    g3 = LogNormal(1.0, 0.5)
    p = parallel(
        :path => sequential(
            :onset_admit => g1, :admit_death => Gamma(1.0, 1.0)
        ),
        :onset_report => g3
    )
    @test event_names(p) == (:onset, :admit, :death, :report)
    rec = (onset = 0.0, admit = missing, death = 3.5, report = 2.0)
    conv = quadgk(u -> pdf(g1, u) * pdf(Gamma(1.0, 1.0), 3.5 - u), 0.0, 3.5)[1]
    @test logpdf(p, rec) ≈ log(conv) + logpdf(g3, 2.0) rtol = 1.0e-8
end

@testitem "event records: a Parallel branch that ends in outcomes" begin
    using ComposedDistributions, Distributions, Random

    report = LogNormal(1.0, 0.5)
    path = sequential(
        :onset_admit => LogNormal(1.2, 0.6),
        :admit_out => resolve(
            :death => LogNormal(1.8, 0.5), :discharge => LogNormal(2.2, 0.4);
            share = (; death = 0.3)
        )
    )
    tree = parallel(:onset_report => report, :path => path)
    function daily(report, admit, death, discharge, obs_time)
        return (;
            onset = 0.0, report, admit, death, discharge, interval = 1.0,
            obs_time,
        )
    end
    # By midpoint sums: the onset is uniform on its day and shared by both
    # branches, and the admission is summed over its day, or over all the times
    # it could have been. The sums are even in the cube root, for events that
    # share a day.
    admission, (to_death, to_discharge) = path.components[1],
        path.components[2].delays
    day(d, t, start) = cdf(d, t + 1 - start) - cdf(d, t - start)
    function direct_sum(f, a, b, n)
        return (b - a) / n * sum((i - 0.5) / n for i in 1:n) do z
            3 * z^2 * f(a + (b - a) * z^3)
        end
    end
    function after_admission(r, a)
        r.death === missing || return 0.3 * day(to_death, r.death, a)
        r.discharge === missing ||
            return 0.7 * day(to_discharge, r.discharge, a)
        return 1 - 0.3 * cdf(to_death, r.obs_time - a) -
            0.7 * cdf(to_discharge, r.obs_time - a)
    end
    function given_onset(r, u)
        reported = r.report === missing ? ccdf(report, r.obs_time - u) :
            day(report, r.report, u)
        out = coalesce(r.death, r.discharge, missing)
        r.admit === missing && out === missing &&
            return reported * ccdf(admission, r.obs_time - u)
        from = r.admit === missing ? u : max(u, r.admit)
        to = r.admit === missing ? out + 1 : r.admit + 1
        return reported * direct_sum(from, to, 1000) do a
            pdf(admission, a - u) * after_admission(r, a)
        end
    end
    direct(r) = log(direct_sum(u -> given_onset(r, u), 0, 1, 1000))
    for record in (
            daily(3.0, 4.0, 9.0, missing, 20.0),
            daily(3.0, 4.0, missing, 12.0, 20.0),
            daily(3.0, 4.0, missing, missing, 10.0),
            daily(missing, 4.0, 9.0, missing, 20.0),
            daily(3.0, missing, 9.0, missing, 20.0),
            daily(3.0, missing, missing, missing, 6.0),
            daily(missing, missing, missing, missing, 5.0),
        )
        @test logpdf(tree, record) ≈ direct(record) atol = 2.0e-6
        @inferred logpdf(tree, record)
    end
    # Every date on one day is far from what these delays give: about -39.6.
    record = daily(0.0, 0.0, missing, 0.0, 5.0)
    @test logpdf(tree, record) ≈ direct(record) atol = 2.0e-5

    # From an exact onset the branches are independent.
    for node in (
            path.components[2],
            compete(:death => Gamma(2.0, 3.0), :discharge => Gamma(3.0, 2.0)),
            resolve(
                :death => Gamma(2.0, 3.0), :discharge => no_event();
                share = (; death = 0.4)
            ),
        )
        branch = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => node)
        whole = parallel(:onset_report => report, :path => branch)
        for seed in 1:4
            draw = rand(Xoshiro(seed), whole)
            row = event_record(whole, draw)
            own = (; row.onset, row.admit, row.death, row.discharge)
            @test logpdf(whole, row) ≈
                logpdf(branch, own) + logpdf(report, row.report)
            @test logpdf(whole, row) ≈ logpdf(whole, draw)
        end
    end

    # Selection on an event of the branch.
    seen = daily(3.0, 4.0, 9.0, missing, 20.0)
    @test logpdf(truncated(tree; on = :admit), seen) ≈ logpdf(tree, seen) -
        logpdf(
        sequential(:onset_admit => LogNormal(1.2, 0.6)),
        (
            onset_lower = 0.0, onset_upper = 1.0,
            admit_lower = 0.0, admit_upper = 20.0,
        )
    )
end

@testitem "event records: events on one day" begin
    using ComposedDistributions, Distributions
    using ConvolvedDistributions: GaussLegendre, integrate

    # The chance that admission follows onset on one day, and the outcome falls
    # on day `out`, by a fine rule on each side of the shared day. The nodes for
    # the admission crowd towards the onset.
    rule = GaussLegendre(; n = 48)
    split_days(f) = sum(k -> integrate(rule, f, (k - 1) / 8, k / 8), 1:8)
    outcome = LogNormal(2.2, 0.4)
    report = LogNormal(1.0, 0.5)
    window(d, lo) = cdf(d, lo + 1) - cdf(d, lo)
    for admit in (
                LogNormal(1.2, 0.6), Exponential(3.0), Gamma(0.7, 3.0),
                LogNormal(0.0, 0.3),
            ), out in (2.0, 5.0)
        after(u) = split_days() do s
            gap = (1 - u) * s^6
            6 * (1 - u) * s^5 * pdf(admit, gap) * window(outcome, out - u - gap)
        end
        exact = log(split_days(u -> window(report, 3.0 - u) * after(u)))
        tree = parallel(
            :onset_report => report,
            :path => sequential(:onset_admit => admit, :admit_death => outcome)
        )
        row = (onset = 0.0, report = 3.0, admit = 0.0, death = out)
        @test logpdf(tree, (; row..., interval = 1.0)) ≈ exact atol = 1.0e-6
    end
end

@testitem "event records: Parallel records that cannot be scored error" setup = [
    EventRecordFixture,
] begin
    p = parallel(:onset_admit => g1, :onset_report => LogNormal(1.0, 0.5))
    @test_throws ArgumentError logpdf(
        p, (onset = missing, admit = 3.0, report = 2.0)
    )
    dag = compose(
        (onset_admit = g1, admit_death = Gamma(1.0, 1.0), onset_report = g2)
    )
    rec = (onset = 0.0, admit = 1.0, death = 2.0, report = 1.0, interval = 1.0)
    @test_throws ArgumentError logpdf(dag, rec)
    # A branch that is another node, not a leaf or a chain of leaves.
    pick = choose(:a => g1, :b => g2)
    nested = compose((onset_admit = g1, onset_x = pick))
    rec = (onset = 0.0, admit = 1.0, x = 2.0)
    @test_throws ArgumentError logpdf(nested, rec)
end

@testitem "event records: a step record with a choose node" setup = [
    EventRecordFixture,
] begin
    pick = choose(:a => g1, :b => g2)
    for d in (compose((x = pick, y = g2)), sequential(:x => pick, :y => g2))
        @test_throws "none picked" logpdf(d, (x = 1.0, y = 2.0))
        @test logpdf(instantiate(d; kind = :b), (x = 1.0, y = 2.0)) ≈
            logpdf(g2, 1.0) + logpdf(g2, 2.0)
    end
end

@testitem "event records: same-day windows have a finite gradient" begin
    using ComposedDistributions, Distributions, ForwardDiff

    # Admission on the onset day: both windows share their nodes, so a gap is
    # exactly zero, where a Gamma density's derivative would be NaN.
    rec = (onset = 0.0, admit = 0.0, death = 1.0, interval = 1.0)
    score(a) = logpdf(
        sequential(
            :onset_admit => Gamma(a, 1.0), :admit_death => LogNormal(0.5, 0.4)
        ),
        rec
    )
    grad = ForwardDiff.derivative(score, 2.0)
    h = 1.0e-6
    @test isfinite(grad)
    @test grad ≈ (score(2.0 + h) - score(2.0 - h)) / (2h) rtol = 1.0e-5
end

@testitem "event records: measured from the first event" setup = [
    EventRecordFixture,
] begin
    using ComposedDistributions: since_first_event

    exact = (onset = 103.0, admit = 105.0, death = missing, obs_time = 110.0)
    @test isequal(
        since_first_event(chain, exact),
        (onset = 0.0, admit = 2.0, death = missing, obs_time = 7.0)
    )
    daily = (
        onset = 10, admit = 12, death = 13, interval = 1, count = 3,
        obs_time = 20,
    )
    @test since_first_event(chain, daily) === (
        onset = 0, admit = 2, death = 3, interval = 1, count = 3,
        obs_time = 10,
    )
    windowed = (
        onset_lower = 5.0, onset_upper = 6.0,
        admit = 8.25, death_lower = 9.0, death_upper = 10.0,
    )
    @test since_first_event(chain, windowed) === (
        onset_lower = 0.0, onset_upper = 1.0,
        admit = 3.25, death_lower = 4.0, death_upper = 5.0,
    )

    open_ended = (onset = 5.0, admit_lower = 8.0, admit_upper = Inf)
    @test since_first_event(chain, open_ended) ===
        (onset = 0.0, admit_lower = 3.0, admit_upper = Inf)

    # The score is the same, for every kind of tree and record.
    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 1.0))
    split = resolve(:death => g1, :recover => g2; share = (; death = 0.3))
    fork = parallel(:onset_admit => g1, :onset_report => g2)
    nested = sequential(:onset_admit => g1, :admit_out => race)
    seen = (origin = 7.3, death = missing, recover = 9.1)
    waiting = (
        origin = 7.3, death = missing, recover = missing, obs_time = 11.3,
    )
    at_risk = (onset = 1.7, admit = missing, death = missing, obs_time = 6.0)
    cases = (
        (chain, exact), (chain, daily), (chain, windowed),
        (chain, (onset = 1.7, admit = missing, death = 4.9)),
        (chain, at_risk),
        (truncated(chain; on = :admit), exact),
        (truncated(chain; on = :admit), (; exact..., obs_window = 6.0)),
        (fork, (onset = 40.0, admit = 41.6, report = missing)),
        (fork, (onset = 40, admit = 42, report = 41, interval = 1)),
        (nested, (onset = 3.0, admit = 4.5, death = missing, recover = 6.1)),
        (race, seen), (split, seen), (race, waiting), (split, waiting),
        (race, (origin = 2, death = 5, recover = missing, interval = 1)),
    )
    for (tree, record) in cases
        shifted = since_first_event(tree, record)
        @test !isequal(shifted, record)
        @test logpdf(tree, shifted) ≈ logpdf(tree, record)
        @test isequal(since_first_event(tree, shifted), shifted)
    end

    # The same delays from another date give an equal record.
    later = map(v -> v isa Real ? v + 21.0 : v, exact)
    @test isequal(
        since_first_event(chain, later), since_first_event(chain, exact)
    )

    # A field that may be missing keeps its type.
    R = @NamedTuple{
        onset::Float64, admit::Union{Missing, Float64}, death::Float64,
    }
    @test since_first_event(chain, R((2.0, missing, 5.0))) isa R
end

@testitem "event records: left alone where a shift is not safe" setup = [
    EventRecordFixture,
] begin
    using ComposedDistributions: since_first_event
    unchanged(tree, record) = since_first_event(tree, record) === record

    @test unchanged(chain, (onset_admit = 2.5, admit_death = 1.0))
    @test unchanged(
        chain, (onset_admit = 2.5, admit_death = 1.0, obs_time = 9.0)
    )
    @test unchanged(chain, (onset = missing, admit = 3.0, death = 4.0))
    @test unchanged(chain, (onset = 1.0, admit = 3.0, death = 4.0, age = 30))
    race = compete(:death => g1, :recover => g2)
    @test unchanged(race, (origin = missing, death = 3.0, recover = missing))

    by_time = sequential(
        :onset_admit => varying(t -> Gamma(2.0 + t, 1.0)),
        :admit_death => g2
    )
    @test unchanged(by_time, (onset = 1.0, admit = 3.0, death = 4.0))
    either = choose(:short => chain, :long => chain)
    @test unchanged(either, (onset = 1.0, admit = 3.0, death = 4.0))
    @test unchanged(g1, (onset = 1.0, admit = 3.0))
    @test unchanged(g1, 3.0)
end

@testitem "event records: a table is shifted row by row" setup = [
    EventRecordFixture,
] begin
    using ComposedDistributions: since_first_event
    using Tables

    # The second row has no first event, and the third has no event at all.
    exact = (
        onset = [103.0, missing, missing], admit = [105.0, 51.0, missing],
        death = [106.0, 54.0, missing],
    )
    @test isequal(
        since_first_event(chain, exact), (
            onset = [0.0, missing, missing], admit = [2.0, 51.0, missing],
            death = [3.0, 54.0, missing],
        )
    )
    windowed = (
        onset_lower = [5, missing], onset_upper = [6, missing],
        admit = [8, 20], death = [missing, 23], interval = [1, 1],
        obs_time = [12, 30],
    )
    followed = (
        onset = [10.0, 30.0], admit = [12.0, missing], death = [missing, 35.0],
        obs_time = [20.0, 40.0], count = [2.0, 1.0],
    )
    for tree in (chain, truncated(chain; on = :admit)),
            table in (exact, windowed, followed)

        # The selection needs its origin, its event and a follow-up time.
        tree === chain || table === followed || continue
        shifted = since_first_event(tree, table)
        rows = Tables.namedtupleiterator(table)
        @test isequal(
            collect(Tables.namedtupleiterator(shifted)),
            [since_first_event(tree, row) for row in rows]
        )
        tree === chain || continue
        scored = filter(r -> !all(ismissing, (r.admit, r.death)), collect(rows))
        @test logpdf(tree, Tables.columntable(scored)) ≈
            sum(r -> logpdf(tree, since_first_event(tree, r)), scored)
        rest = Tables.columntable(scored)
        @test logpdf(tree, since_first_event(tree, rest)) ≈ logpdf(tree, rest)
    end
    empty = (onset = Float64[], admit = Float64[], death = Float64[])
    @test since_first_event(chain, empty) == empty
    # No row has its first event, so nothing is shifted.
    late = (
        onset = Union{Missing, Float64}[missing, missing],
        admit = [51.0, 60.0], death = [54.0, 61.0],
    )
    @test since_first_event(chain, late) === late
    one = map(column -> column[1:1], late)
    @test since_first_event(chain, one) === one
end

@testitem "event records: a record far from the model keeps its score" begin
    using ComposedDistributions, Distributions

    step = Exponential(1.0)
    chain = sequential(:onset_admit => step, :admit_death => step)
    score(; row...) = logpdf(chain, (; onset = 0.0, row...))
    # The densities multiply to less than the smallest number there is.
    @test score(admit = 800.0, death = 801.0) ≈ -801.0
    @test score(admit = 800.0, death = missing, obs_time = 1700.0) ≈ -1700.0
    @test score(admit = 800.0, death_lower = 801.0, death_upper = 803.0) ≈
        -800.0 + log(exp(-1.0) - exp(-3.0))
    # Both cdfs of a daily window round to one. The onset is uniform on its day.
    day(k) = log((exp(1.0) - 1.0) * (1.0 - exp(-1.0))) - k
    first_step = sequential(:onset_admit => step)
    @test logpdf(first_step, (onset = 0.0, admit = 50.0, interval = 1.0)) ≈
        day(50) rtol = 1.0e-10

    both = parallel(:onset_admit => step, :onset_report => step)
    @test logpdf(
        both, (
            onset_lower = 0.0, onset_upper = 1.0, admit = 500.0, report = 500.0,
        )
    ) ≈ -1000.0 + log((exp(2.0) - 1.0) / 2)
    split = sequential(
        :onset_admit => step,
        :admit_end => resolve(
            :death => step, :none => no_event(); share = (; death = 0.3)
        )
    )
    @test logpdf(
        split, (onset = 0.0, admit = 800.0, death = 900.0, none = missing)
    ) ≈ -900.0 + log(0.3)
end
