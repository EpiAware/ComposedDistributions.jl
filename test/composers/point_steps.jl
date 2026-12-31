@testitem "a record sums over a step on whole days or of a fixed time" begin
    using ComposedDistributions, Distributions, Test

    P, G = Poisson(2.0), Gamma(2.0, 1.5)
    step(d) = sequential(:a_b => d)
    # A window holds its lower end and not its upper one.
    window = (a = 0.0, b = missing, b_lower = 2.0, b_upper = 4.0)
    @test logpdf(step(P), window) ≈ log(pdf(P, 2) + pdf(P, 3))
    @test logpdf(step(shared(:s, P)), window) ≈ logpdf(step(P), window)
    @test logpdf(step(truncated(P; upper = 2)), window) ≈
        log(pdf(P, 2) / cdf(P, 2))
    @test logpdf(step(Dirac(2.0)), window) == 0
    @test logpdf(step(Dirac(4.0)), window) == -Inf
    # What happened at the follow-up time had happened by then.
    open = (a = 0.0, b = missing, b_lower = 2.0, b_upper = Inf, obs_time = 4.0)
    @test logpdf(step(P), open) ≈ log(sum(k -> pdf(P, k), 2:4))
    seen = (a = 0.0, b = 2.0, obs_time = 4.0)
    @test logpdf(truncated(step(P); on = :b), seen) ≈
        logpdf(P, 2) - logcdf(P, 4)

    # From a start spread over its day, a fixed time ends on two days.
    day(b) = (a = 0.0, b = float(b), interval = 1.0)
    @test [exp(logpdf(step(Dirac(1.25)), day(b))) for b in 0:3] ≈
        [0, 0.75, 0.25, 0]
    @test [exp(logpdf(step(P), day(b))) for b in 0:5] ≈ pdf.(P, 0:5)
    race = compete(:x => G, :y => Dirac(2.5))
    fired(b) = (origin = 0.0, x = missing, y = float(b), interval = 1.0)
    @test [exp(logpdf(race, fired(b))) for b in 1:4] ≈
        ccdf(G, 2.5) .* [0, 0.5, 0.5, 0]

    # In the middle of a chain the later step starts from each value in turn.
    # The references are midpoint sums over the time of `b`.
    out = Exponential(4.0)
    record = (a = 0.0, b = 2.0, c = 4.0, d = 7.0, interval = 1.0)
    for (middle, values) in (
            P => [(k, pdf(P, k)) for k in 0:4], Dirac(1.5) => [(1.5, 1.0)],
        )
        chain = sequential(:a_b => G, :b_c => middle, :c_d => out)
        after(t) = cdf(out, 8 - t) - cdf(out, 7 - t)
        total = sum(1:20_000) do i
            b = 2 + (i - 0.5) / 20_000
            ends = [p * after(b + x) for (x, p) in values if 4 <= b + x < 5]
            (cdf(G, b) - cdf(G, b - 1)) * sum(ends; init = 0.0) / 20_000
        end
        @test logpdf(chain, record) ≈ log(total) rtol = 1.0e-7
    end
    late = (
        a = 0.0, b = missing, b_lower = 2.0, b_upper = 3.0, c = 5.0,
    )
    @test_throws "exact time after a step on whole days" logpdf(
        sequential(:a_b => G, :b_c => P), late
    )
end

@testitem "a fitted fixed time keeps its gradient on the edge of a day" begin
    using ComposedDistributions, Distributions, ForwardDiff, Test

    G = Gamma(2.0, 1.5)
    chain(c) = logpdf(
        sequential(:a_b => Dirac(c), :b_c => G),
        (a = 0.0, b = 1.0, c = 4.0, interval = 1.0)
    )
    race(c) = logpdf(
        compete(:x => G, :y => Dirac(c)),
        (origin = 0.0, x = missing, y = 3.0, interval = 1.0)
    )
    for (f, c) in (chain => 1.4, chain => 1.9, race => 3.0, race => 3.3)
        slope = (f(c + 1.0e-6) - f(c)) / 1.0e-6
        @test ForwardDiff.derivative(f, c) ≈ slope rtol = 1.0e-4
    end
end

@testitem "a primary censored step refuses a start known to a window" begin
    using ComposedDistributions, CensoredDistributions, Distributions, Test
    using ComposedDistributions: group_records

    G, U = Gamma(2.0, 1.5), Uniform(0.0, 1.0)
    daily = (a = 0.0, b = 2.0, interval = 1.0)
    for d in (
            primary_censored(G, U),
            double_interval_censored(G, U; interval = 1.0),
            truncated(primary_censored(G, U); upper = 9.0),
        )
        tree = sequential(:a_b => d)
        @test logpdf(tree, (a = 0.0, b = 2.0)) ≈ logpdf(d, 2.0)
        @test_throws "censor that event a second time" logpdf(tree, daily)
        @test_throws "censor that event a second time" logpdf(
            tree, group_records(tree, [daily])
        )
    end
    # Two whole-day steps from an exact start, with the first in a window.
    law = double_interval_censored(G, U; interval = 1.0)
    window = (a = 0.0, b = missing, b_lower = 2.0, b_upper = 4.0)
    @test logpdf(sequential(:a_b => law), window) ≈
        log(pdf(law, 2.0) + pdf(law, 3.0))
end

@testitem "a race with a cause on whole days sums over its days" begin
    using ComposedDistributions, Distributions, Test
    using CensoredDistributions, ComposableRecurrences, LoweredDistributions
    using LoweredDistributions: lower, Expectation

    P, G = Poisson(3.0), Gamma(2.0, 2.0)
    race = compete(:a => P, :b => G)
    wins = [pdf(P, k) * ccdf(G, k) for k in 0:30]
    score(; fields...) =
        exp(logpdf(race, (; origin = 0.0, a = missing, b = missing, fields...)))
    @test score(a_lower = 2.0, a_upper = 4.0) ≈ sum(wins[3:4])
    @test score(a_lower = 2.0, a_upper = Inf) ≈ sum(wins[3:end])
    @test score(a = 3.0, interval = 1.0) ≈ wins[4]

    # The other cause waits for the days before its own time, so its density
    # drops at each whole day. The reference is a midpoint sum.
    n = 200_000
    from(lo, hi) = map(i -> lo + (hi - lo) * (i - 0.5) / n, 1:n)
    direct = sum(t -> pdf(G, t) * ccdf(P, t), from(1.3, 2.6)) * 1.3 / n
    @test score(b_lower = 1.3, b_upper = 2.6) ≈ direct rtol = 1.0e-5

    ops = lower(race, Expectation; max_delay = 30, cutoff = nothing)
    @test ops.a.kernel ≈ wins
    @test sum(ops.b.kernel) ≈ 1 - sum(wins) rtol = 1.0e-6
    @test score(b = 3.0, interval = 1.0) ≈ ops.b.kernel[4]
end

@testitem "a window that ends at an event a fixed step can reach" begin
    using ComposedDistributions, Distributions

    # `b` can be at 3, which is where `c` is too.
    last_step, side = Exponential(2.0), Gamma(2.0, 1.0)
    record = (a = 0.0, b_lower = 1.0, b_upper = 5.0, c = 3.0)
    for (step, days) in ((Dirac(3.0), 3:3), (Poisson(3.0), 1:3))
        tree = sequential(:a_b => step, :b_c => last_step)
        score = log(sum(k -> pdf(step, k) * pdf(last_step, 3.0 - k), days))
        @test logpdf(tree, record) ≈ score atol = 5.0e-6
        # The same where the window starts at that time.
        @test logpdf(tree, (; record..., b_lower = 3.0, b_upper = 4.0)) ≈
            logpdf(step, 3) + logpdf(last_step, 0.0) atol = 5.0e-6
        @test logpdf(
            parallel(:p => tree, :a_d => side), (; record..., d = 1.0)
        ) ≈ score + logpdf(side, 1.0) atol = 5.0e-6
        split = sequential(
            :a_b => step, :s => parallel(:c => last_step, :d => side)
        )
        @test logpdf(split, (; record..., d = 5.0)) ≈ log(
            sum(days) do k
                pdf(step, k) * pdf(last_step, 3.0 - k) * pdf(side, 5.0 - k)
            end
        ) atol = 5.0e-6
    end
end

@testitem "a window on whole days is wider than the next delay allows" begin
    using ComposedDistributions, Distributions

    # Only a few of the days in the window leave the next delay a chance.
    function check(step, delay, lo, hi, c; atol = 1.0e-6)
        tree = sequential(:a_b => step, :b_c => delay)
        record = (a = 0.0, b_lower = lo, b_upper = hi, c = c)
        days = Int(lo):Int(hi - 1)
        total = sum(k -> pdf(step, k) * pdf(delay, c - k), days)
        @test logpdf(tree, record) ≈ log(total) atol = atol
    end
    for delay in (Gamma(100.0, 0.05), LogNormal(1.0, 0.1), Normal(4.0, 0.1))
        check(Poisson(20.0), delay, 1.0, 40.0, 25.3)
    end
    # A day at either end of the range that the delay can take.
    check(Poisson(3.0), Exponential(2.0), 1.0, 5.0, 3.0; atol = 5.0e-6)
    check(
        Poisson(3.0), truncated(Exponential(2.0); upper = 2.0), 0.0, 9.0, 5.0;
        atol = 5.0e-6
    )

    # A window that stays open holds the day that the record was followed to.
    open_until(a, D) = logpdf(
        sequential(:a_b => Poisson(3.0)),
        (a = a, b_lower = a + 1, b_upper = Inf, obs_time = D)
    )
    @test open_until(0.0, 3.0) ≈ log(sum(pdf.(Poisson(3.0), 1:3)))
    @test open_until(10.0, 13.0) ≈ open_until(0.0, 3.0)
end
