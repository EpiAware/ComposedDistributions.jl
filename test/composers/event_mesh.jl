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

@testitem "a hidden event between two delays" setup = [DirectSum] begin
    # The start is exact and the end is on day `d`, with `x^6` for the hidden
    # time so that a density that is infinite at zero sums well.
    function exact(first_step, second, d)
        window(u) = cdf(second, d + 1 - u) - cdf(second, d - u)
        # A second delay that can be negative lets the hidden time be later.
        last = minimum(second) < 0 ? d + 20 : d + 1
        return logdirect(0.0, last^(1 / 6)) do x
            6 * x^5 * pdf(first_step, x^6) * window(x^6)
        end
    end
    delays = (
        LogNormal(1.2, 0.6), Gamma(1.3, 2.0), Gamma(0.7, 3.0),
        Exponential(3.0), Normal(4.0, 1.0),
    )
    for first_step in delays[1:4], second in delays, d in (2.0, 9.0)
        tree = sequential(:onset_admit => first_step, :admit_death => second)
        record = (
            onset = 0.0, admit = missing, death_lower = d, death_upper = d + 1,
        )
        @test logpdf(tree, record) ≈
            exact(first_step, second, d) atol = 5.0e-6
    end

    # A delay of whole days beside the hidden event.
    whole, rest = Poisson(2.0), Gamma(2.0, 1.0)
    counted = sequential(:onset_admit => whole, :admit_death => rest)
    by_day = log(sum(k -> pdf(whole, k) * pdf(rest, 5.0 - k), 0:4))
    unseen = (onset = 0.0, admit = missing, death = 5.0)
    @test logpdf(counted, unseen) ≈ by_day
    # One with some of its chance at its bound cannot be integrated over.
    held = sequential(
        :onset_admit => censored(Gamma(2.0, 1.0); upper = 3.0),
        :admit_death => Gamma(2.0, 1.0)
    )
    @test_throws "beside a censored step" logpdf(held, unseen)
end

@testitem "a hidden event with little or no time to happen in" setup = [
    DirectSum,
] begin
    step = Gamma(2.0, 1.0)
    outcome, other = Gamma(2.0, 3.0), Gamma(3.0, 1.0)
    race = compete(:death => outcome, :recover => other)
    dies(t) = pdf(outcome, t) * ccdf(other, t)
    for (last_step, density) in ((outcome, t -> pdf(outcome, t)), (race, dies))
        tree = sequential(:onset_admit => step, :admit_out => last_step)
        function score(onset, death; row...)
            ends = last_step === race ? (; death, recover = missing) :
                (; out = death)
            return logpdf(tree, (; onset, admit = missing, ends..., row...))
        end
        # Everything on one day: a sum over the admission, then its onset and
        # its outcome.
        together = logdirect(0.0, 1.0; n = 1000) do v
            direct(u -> pdf(step, v - u), 0.0, v; n = 400) *
                direct(y -> density(y - v), v, 1.0; n = 400)
        end
        @test score(0.0, 0.0; interval = 1.0) ≈ together atol = 1.0e-4
        # No time between them, or less than none.
        @test score(4.0, 4.0) == -Inf
        @test score(5.0, 3.0) == -Inf
        @test score(5.0, 3.0; interval = 1.0) == -Inf
        # A window on the admission that one day allows.
        within(hi) = score(
            0.0, 2.0; interval = 1.0, admit_lower = 2.0, admit_upper = hi
        )
        @test within(9.0) ≈ within(3.0)
    end
end

@testitem "a hidden event before a race with hard edges" setup = [
    DirectSum,
] begin
    using ForwardDiff

    # The density jumps where any delay of the race starts or stops.
    step = Gamma(2.0, 1.0)
    from(d, t) = t < minimum(d) ? 1.0 : ccdf(d, t)
    exact(cause, other, t) = logdirect(0.0, t; n = 400_000) do u
        pdf(step, u) * pdf(cause, t - u) * from(other, t - u)
    end
    causes = (
        1.5 + Exponential(0.5), Uniform(1.0, 2.0), Pareto(3.0, 1.5),
        truncated(Gamma(2.0, 1.0); lower = 1.5),
        truncated(Exponential(2.0); upper = 1.5),
    )
    smooth = Exponential(3.0)
    pairs = (map(d -> (d, smooth), causes)..., (smooth, Uniform(1.0, 3.0)))
    for (cause, other) in pairs
        tree = sequential(
            :infect_onset => step,
            :onset_end => compete(:death => cause, :recover => other)
        )
        record = (infect = 0.0, onset = missing, death = 6.0, recover = missing)
        windowed = merge(record, (onset_lower = 0.0, onset_upper = 6.0))
        truth = exact(cause, other, 6.0)
        @test logpdf(tree, record) ≈ truth atol = 1.0e-4
        @test logpdf(tree, windowed) ≈ logpdf(tree, record) rtol = 1.0e-10
    end

    # Moving an edge that only the race knows of.
    moved(θ) = logpdf(
        sequential(
            :infect_onset => step, :onset_end => compete(
                :death => Uniform(1.0, 1.0 + 2θ), :recover => Exponential(4.0)
            )
        ),
        (infect = 0.0, onset = missing, death = 6.0, recover = missing)
    )
    # `∫ f(u) S(6 - u) du / 2θ` over `6 - (1 + 2θ) < u < 5`.
    θ, h = 0.97, 1.0e-6
    inside(v) = pdf(step, 6.0 - v) * exp(-v / 4)
    slope = 2 * inside(1.0 + 2θ) / direct(inside, 1.0, 1.0 + 2θ) - 1 / θ
    @test ForwardDiff.derivative(moved, θ) ≈ slope rtol = 1.0e-7
    @test (moved(θ + h) - moved(θ - h)) / 2h ≈ slope rtol = 1.0e-5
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

@testitem "an open window before a step that can be negative" setup = [
    DirectSum,
] begin
    first_step, second = Gamma(2.0, 1.0), Normal(1.0, 1.0)
    tree = sequential(:onset_admit => first_step, :admit_test => second)
    record = (onset = 0.0, admit_lower = 2.0, admit_upper = Inf, test = 5.0)
    exact = logdirect(u -> pdf(first_step, u) * pdf(second, 5.0 - u), 2.0, 30.0)
    @test logpdf(tree, record) ≈ exact atol = 1.0e-7
    closed = merge(record, (admit_upper = 40.0,))
    @test logpdf(tree, closed) ≈ exact atol = 1.0e-7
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

@testitem "a very narrow delay has a score" begin
    using ComposedDistributions, Distributions, Test

    record = (onset = 0.0, report = 3.0, interval = 1.0, obs_time = 10.0)
    later = (onset = 0.0, report = 3.0, seen = 5.0, interval = 1.0)
    for sigma in (1.0e-8, 1.0e-16, 1.0e-20)
        # The report is `e` after an onset spread evenly over its day.
        step = LogNormal(1.0, sigma)
        tree = sequential(:onset_report => step)
        @test logpdf(tree, record) ≈ log(exp(1) - 2)
        cut = truncated(tree; on = :report)
        @test logpdf(cut, record) ≈ logpdf(tree, record)
        next = Gamma(2.0, 1.0)
        chain = sequential(:onset_report => step, :report_seen => next)
        @test isfinite(logpdf(chain, later))
    end
end

@testitem "a windowed event with nothing after it" begin
    using ComposedDistributions, Distributions, Test

    step = Gamma(2.0, 1.0)
    next = LogNormal(0.5, 0.4)
    chain = sequential(:onset_admit => step, :admit_death => next)
    window = (onset = 0.0, admit_lower = 1.0, admit_upper = 3.0)
    mass = log(cdf(step, 3.0) - cdf(step, 1.0))
    @test logpdf(sequential(:onset_admit => step), window) ≈ mass
    @test logpdf(chain, merge(window, (death = missing,))) ≈ mass
    @test logpdf(
        sequential(:onset_admit => step), merge(window, (obs_time = 9.0,))
    ) ≈ mass
end

@testitem "which windows are integrated over by nodes" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: _needing_nodes, _Exact, _Unseen, _Window

    w, x, u = _Window(0.0, 1.0), _Exact(0.0), _Unseen()
    # Between two events seen, but not the first or the last of them.
    @test _needing_nodes((w, w, w), nothing) == (nothing, w, nothing)
    @test _needing_nodes((x, w, x), 9.0) == (nothing, w, nothing)
    @test _needing_nodes((u, w, w, w, u), nothing) ==
        (nothing, nothing, w, nothing, nothing)
    # The last one too, when the next step is at risk.
    @test _needing_nodes((w, w, u), 9.0) == (nothing, w, nothing)
    @test _needing_nodes((w, u), 9.0) == (w, nothing)
    @test _needing_nodes((w, u), nothing) == (nothing, nothing)
end

@testitem "an event that nothing bounds is an error" begin
    using ComposedDistributions, Distributions, Test

    # A delay with no ends, and no quantile to find where it starts.
    struct Endless <: ContinuousUnivariateDistribution end
    Distributions.logpdf(::Endless, x::Real) = logpdf(Normal(), x)
    Distributions.pdf(::Endless, x::Real) = pdf(Normal(), x)
    Distributions.cdf(::Endless, x::Real) = cdf(Normal(), x)
    Distributions.var(::Endless) = 1.0
    Base.minimum(::Endless) = -Inf
    Base.maximum(::Endless) = Inf

    chain = sequential(:a_b => Endless(), :b_c => Endless())
    @test_throws "bounds the time of an event" logpdf(
        chain, (a = 0.0, b = missing, c = 1.0)
    )
    @test isfinite(
        logpdf(chain, (a = 0.0, b_lower = -5.0, b_upper = 5.0, c = 1.0))
    )
end

@testitem "a delay whose density jumps is scored across the jumps" begin
    using ComposedDistributions, Distributions, ModifiedDistributions
    using ModifiedDistributions: LogLink
    using QuadGK, Test

    isolate, recover = gate(Exponential(2.0), 0.5, 3.0), Gamma(3.0, 2.0)
    # A hazard that changes every day, for more jumps than a type could hold.
    daily = modify(
        Exponential(4.0), piecewise_effect(;
            breaks = collect(1.0:20.0), multipliers = 1 .+ 0.5 .* (0:20) .% 2
        ); link = LogLink
    )
    for (delay, jumps) in ((isolate, [0.5, 3.0]), (daily, 1.0:20.0))
        race = compete(:isolate => delay, :recover => recover)
        wins(t) = t < 0 ? 0.0 : pdf(delay, t) * ccdf(recover, t)
        for day in 0:4
            # A day's start and a day's end, a triangle of width two.
            inside = filter(j -> day - 1 < j < day + 1, jumps)
            points = sort(unique([day - 1.0; day; day + 1.0; inside]))
            mass = quadgk(t -> wins(t) * (1 - abs(t - day)), points...)[1]
            record = (
                origin = 0.0, isolate = Float64(day), recover = missing,
                interval = 1.0,
            )
            @test @inferred(logpdf(race, record)) ≈ log(mass) atol = 1.0e-6
        end

        # A missing date before it.
        chain = sequential(:onset_admit => recover, :admit_out => delay)
        inside = filter(u -> 0 < u < 4, 4.0 .- jumps)
        points = sort([0.0; inside; 4.0])
        total = quadgk(
            u -> pdf(recover, u) * pdf(delay, 4.0 - u), points...
        )[1]
        @test logpdf(chain, (onset = 0.0, admit = missing, out = 4.0)) ≈
            log(total) atol = 1.0e-6
    end
end

@testitem "a hidden event beside a mixture with a narrow part" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, Test

    # One date in ten is five days after the onset, to within a few hours.
    first = MixtureModel(
        [LogNormal(1.5, 0.5), LogNormal(log(5.0), 0.02)], [0.9, 0.1]
    )
    death = LogNormal(2.0, 0.45)
    mass(d, a, b) = cdf(d, b) - cdf(d, a)
    # Over the time `w` of the admission, by the midpoints of short steps.
    function direct(law)
        step = 1.0e-3
        return log(
            sum((step / 2):step:15) do w
                mass(law, w - 1, w) * mass(death, 14 - w, 15 - w) * step
            end
        )
    end
    row = (onset = 0.0, admit = missing, death = 14.0, interval = 1.0)
    laws = (
        first, truncated(first; upper = 30.0), thin(first, 0.5),
        affine(first; scale = 1.5), shared(:tie, first),
    )
    for law in laws
        tree = sequential(:onset_admit => law, :admit_death => death)
        @test logpdf(tree, row) ≈ direct(law) atol = 1.0e-6
    end
end
