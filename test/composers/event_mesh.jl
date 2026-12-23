# A hidden or windowed event, against direct sums over its time that use none of
# the scorer's code.
@testsnippet DirectSum begin
    using ComposedDistributions, Distributions, Test

    # `∫ f` over `[a, b]` by the midpoint rule.
    function direct(f, a, b; n = 200_000)
        h = (b - a) / n
        return h * sum(f(a + (i - 0.5) * h) for i in 1:n)
    end
    logdirect(f, a, b; n = 200_000) = log(direct(f, a, b; n))
end

@testitem "a hidden event before a race" setup = [DirectSum] begin
    # Two exponential causes: the density of dying at `t` after the start.
    race = compete(:death => Exponential(2.0), :recover => Exponential(2.0))
    dies(t) = t < 0 ? 0.0 : exp(-t) / 2
    first_steps = (
        (Normal(50.0, 0.1), 49.0, 52.0, 52.0),
        (Normal(-3.0, 1.0), -13.0, 1.0, 1.0),
        (Gamma(2.0, 1.0), 0.0, 6.0, 6.0),
        (LogNormal(0.0, 0.2), 0.0, 40.0, 40.0),
    )
    for (step, lo, hi, death) in first_steps
        tree = sequential(:infect_onset => step, :onset_end => race)
        record = (infect = 0.0, onset = missing, death, recover = missing)
        exact = logdirect(u -> pdf(step, u) * dies(death - u), lo, hi)
        @test logpdf(tree, record) ≈ exact atol = 1.0e-6
    end
end

@testitem "a wide window beside a short delay" setup = [DirectSum] begin
    delays = (
        LogNormal(1.6, 0.4), LogNormal(0.0, 0.2), Gamma(2.0, 1.0),
        Exponential(3.0), Normal(1.0, 0.3),
    )
    for first_step in delays, next_step in delays, width in (6.0, 14.0, 60.0)
        tree = sequential(:onset_admit => first_step, :admit_death => next_step)
        record = (
            onset = 0.0, admit = missing, admit_lower = 0.0,
            admit_upper = width, death = 5.5,
        )
        f(u) = pdf(first_step, u) * pdf(next_step, 5.5 - u)
        exact = logdirect(f, 0.0, min(width, 12.0))
        exact < -30 && continue
        @test logpdf(tree, record) ≈ exact atol = 1.0e-4
    end

    # The admission cannot come after the death, so a wider window says no more.
    chain = sequential(
        :onset_admit => LogNormal(1.6, 0.4), :admit_death => LogNormal(0.0, 0.2)
    )
    record(w) = (
        onset = 0.0, admit = missing, admit_lower = 0.0, admit_upper = w,
        death = 6.0,
    )
    scores = [logpdf(chain, record(w)) for w in (6.0, 14.0, 30.0, 300.0, Inf)]
    @test all(≈(scores[1]), scores)
    @test scores[1] ≈ -1.6119 atol = 1.0e-4

    # Two uniform steps on `[1, 3]` sum to 2.3 with density `(2.3 - 2) / 4`.
    flat = Uniform(1.0, 3.0)
    @test logpdf(
        sequential(:onset_admit => flat, :admit_death => flat),
        merge(record(30.0), (death = 2.3,))
    ) ≈ log(0.3 / 4)
end

@testitem "a wide window on the first event, and in a parallel tree" setup = [
    DirectSum,
] begin
    short, long = LogNormal(0.0, 0.2), Gamma(3.0, 2.0)
    origin = (onset = missing, onset_lower = -30.0, onset_upper = 10.0)
    chain = sequential(:onset_admit => short, :admit_death => long)
    exact = logdirect(-30.0, 10.0) do o
        pdf(short, 5.0 - o) * pdf(long, 2.5) / 40
    end
    @test logpdf(chain, merge(origin, (admit = 5.0, death = 7.5))) ≈
        exact atol = 1.0e-4

    tree = parallel(:onset_admit => short, :onset_death => long)
    exact = logdirect(-30.0, 10.0) do o
        pdf(short, 5.0 - o) * pdf(long, 7.5 - o) / 40
    end
    @test logpdf(tree, merge(origin, (admit = 5.0, death = 7.5))) ≈
        exact atol = 1.0e-4
end

@testitem "a window with no upper end" begin
    using ComposedDistributions, Distributions, Test

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(1.0, 0.5)
    )
    function window(hi)
        return (
            onset = 0.0, admit = missing, admit_lower = 1.0, admit_upper = hi,
        )
    end
    # Nothing after it: the chance of an admission after its lower end.
    @test logpdf(chain, merge(window(Inf), (death = missing,))) ≈
        logccdf(Gamma(2.0, 1.0), 1.0)
    # The next event, or the follow-up time, closes it.
    for rest in ((death = 6.0,), (death = missing, obs_time = 6.0))
        @test logpdf(chain, merge(window(Inf), rest)) ≈
            logpdf(chain, merge(window(6.0), rest))
    end
    # The first event is uniform on its window, which has to be finite.
    open_start = (onset = missing, onset_lower = 0.0, onset_upper = Inf)
    @test_throws "two finite ends" logpdf(
        chain, merge(open_start, (admit = 3.0, death = 5.0))
    )
end
