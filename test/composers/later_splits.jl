@testitem "a tree that splits later matches a direct integral" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: group_records

    tree = parallel(
        :onset_report => LogNormal(1.3, 0.5),
        :path => sequential(
            :onset_admit => LogNormal(1.5, 0.5),
            :after => parallel(
                :test => LogNormal(0.2, 0.6), :death => LogNormal(2.0, 0.45)
            )
        )
    )
    # Scores from a separate program: Gauss-Legendre over onset and admission.
    m = missing
    scores = [
        (10, 13, 15, 16, 22) => -6.069000878344,
        (10, m, 15, 16, 22) => -20.76435925,
        (10, 13, m, 16, 22) => -5.419689492909,
        (10, 13, m, 20, m) => -14.183886449,
        (10, m, m, m, 22) => -39.151448718,
        (10, 13, 15, m, 22) => -26.07543051,
        (55, 57, 58, m, m) => -4.3317230833,
        (54, 57, m, m, m) => -2.510442290521,
        (58, m, m, m, m) => -0.063614694566,
        (10, 10, 10, 10, 10) => -41.760658982266,
    ]
    keys = (:onset, :report, :admit, :test, :death)
    row(days) = (; NamedTuple{keys}(days)..., interval = 1.0, obs_time = 60.0)
    rows = [row(days) for (days, _) in scores]
    for (r, (_, score)) in zip(rows, scores)
        # The last has the tails of four delays in one day.
        atol = score < -40 ? 1.0e-3 : 1.0e-6
        @test @inferred(logpdf(tree, r)) ≈ score atol = atol
    end
    total = sum(last, scores)
    @test logpdf(tree, rows) ≈ total atol = 1.0e-3
    # As grouped records are, with others beside them, from a plan.
    later = [
        (; row((10 + k, m, 13 + k, 15 + j, 20 + j + k))..., obs_time = 60.0 + k)
            for j in 1:5 for k in 1:4
    ]
    groups = group_records(tree, [rows; later])
    @test groups.days !== nothing
    @test logpdf(tree, groups) ≈ total + logpdf(tree, later) atol = 1.0e-5
end

@testitem "narrow and cut delays around a later split" begin
    using ComposedDistributions, Distributions, Test

    # A mean of 4.5 with a standard deviation of `s`.
    delay(s) = LogNormal(
        log(4.5^2 / sqrt(4.5^2 + s^2)), sqrt(log(1 + s^2 / 4.5^2))
    )
    tree(first, test) = sequential(
        :onset_admit => first,
        :after => parallel(:test => test, :death => LogNormal(1.5, 0.45))
    )
    m, wide = missing, LogNormal(0.2, 0.6)
    cut = truncated(delay(2.0); upper = 6.3)
    # Scores from a separate program, which cuts its integrals at the quantiles
    # of every delay.
    scores = [
        (delay(0.3), wide, (4, 5, 9), -3.109836656),
        (delay(0.3), wide, (m, 6, 9), -2.521855662),
        (delay(0.3), wide, (4, m, m), -11.91952735),
        (delay(0.3), delay(0.03), (4, 8, 9), -3.96737483),
        (delay(0.3), delay(0.03), (m, 9, 9), -1.911296846),
        (delay(0.03), wide, (4, 5, 9), -3.090506443),
        (delay(0.03), wide, (m, 6, 9), -2.486707222),
        (delay(0.03), wide, (4, m, m), -11.848278071),
        (delay(0.03), delay(0.03), (4, 8, 9), -5.840202281),
        (delay(0.03), delay(0.03), (m, 9, 9), -1.671025135),
        (cut, wide, (4, 5, 9), -3.754685466),
        (cut, wide, (m, 6, 9), -3.219867107),
        (cut, wide, (4, m, m), -12.714545724),
        (cut, delay(0.03), (4, 8, 9), -3.788762582),
        (cut, delay(0.03), (m, 9, 9), -3.068515684),
        (1.0 + Gamma(2.0, 1.5), wide, (4, 5, 9), -4.169944484),
        (1.0 + Gamma(2.0, 1.5), wide, (m, 6, 9), -3.646712147),
        (1.0 + Gamma(2.0, 1.5), wide, (4, m, m), -13.138691926),
        (1.0 + Gamma(2.0, 1.5), delay(0.03), (4, 8, 9), -4.170843344),
        (1.0 + Gamma(2.0, 1.5), delay(0.03), (m, 9, 9), -3.530336303),
    ]
    for (first, test, (admit, tested, death), score) in scores
        row = (;
            onset = 0.0, admit, test = tested, death, interval = 1.0,
            obs_time = 14.3,
        )
        @test logpdf(tree(first, test), row) ≈ score atol = 1.0e-6
    end
end

@testitem "exact times and outcomes after a later split" begin
    using ComposedDistributions, Distributions, Random, Test

    first, test, icu = Gamma(2.0), LogNormal(0.2, 0.6), Gamma(1.5)
    death, discharge = Gamma(2.0), Gamma(3.0)
    tree = sequential(
        :onset_admit => first,
        :after => parallel(
            :test => test,
            :path => sequential(
                :icu => icu,
                :out => resolve(
                    :death => death, :discharge => discharge;
                    share = (; death = 0.3)
                )
            )
        )
    )
    seen = (onset = 0.5, admit = 3.0, test = 4.0, icu = 5.0)
    shared_part = logpdf(first, 2.5) + logpdf(test, 1.0) + logpdf(icu, 2.0)
    left = (; seen..., death = missing, discharge = 9.0)
    @test logpdf(tree, left) ≈
        shared_part + log(0.7) + logpdf(discharge, 4.0)
    open = (; seen..., death = missing, discharge = missing, obs_time = 8.0)
    @test logpdf(tree, open) ≈
        shared_part + log(0.3 * ccdf(death, 3.0) + 0.7 * ccdf(discharge, 3.0))
    # Not admitted by the end, so nothing is known of what follows.
    none = map(_ -> missing, Base.tail(open))
    waiting = (; onset = 0.5, none..., obs_time = 8.0)
    @test logpdf(tree, waiting) ≈ logccdf(first, 7.5)

    # An admission not seen is integrated over.
    hidden = (; left..., admit = missing)
    step = 1.0e-4
    middles = (0.5 + step / 2):step:4.0
    direct = sum(middles) do t
        pdf(first, t - 0.5) * pdf(test, 4.0 - t) * pdf(icu, 5.0 - t) * step
    end
    @test logpdf(tree, hidden) ≈
        log(direct) + log(0.7) + logpdf(discharge, 4.0) atol = 1.0e-6

    # The selection under truncation takes in the first step and the test.
    row = (; left..., obs_time = 12.0)
    path = sequential(:onset_admit => first, :admit_test => test)
    alone = (onset = 0.5, admit = 3.0, test = 4.0, obs_time = 12.0)
    @test logpdf(truncated(tree; on = :test), row) - logpdf(tree, row) ≈
        logpdf(truncated(path; on = :test), alone) - logpdf(path, alone)

    # A step timed from an event other than its own.
    timed = sequential(
        :onset_admit => first,
        :after => parallel(:test => test, :death => from_event(:onset, icu))
    )
    row = (onset = 0.5, admit = 3.0, test = 4.0, death = 5.0)
    @test logpdf(timed, row) ≈
        logpdf(first, 2.5) + logpdf(test, 1.0) + logpdf(icu, 4.5)

    # A draw becomes a record of the same score.
    draw = rand(Xoshiro(1), tree)
    @test logpdf(tree, event_record(tree, draw; origin = 2.0)) ≈
        logpdf(tree, draw)
end

@testitem "what a later split cannot score is an error" begin
    using ComposedDistributions, Distributions, Test

    tree(branches...) = sequential(
        :onset_admit => Gamma(2.0), :after => parallel(branches...)
    )
    row = (onset = 0.0, admit = 2.0, test = 3.0, death = 5.0)
    elsewhere = tree(:test => Gamma(1.0), :test_death => Gamma(2.0))
    @test_throws "starts at another event" logpdf(elsewhere, row)
    good = tree(:test => Gamma(1.0), :death => Gamma(2.0))
    unseen = (; row..., onset = missing, admit = missing)
    @test_throws "origin observed" logpdf(good, unseen)
    points = tree(:test => Poisson(1.0), :death => Gamma(2.0))
    hidden = (; row..., admit = missing, interval = 1.0)
    @test_throws "whole-valued" logpdf(points, hidden)
end
