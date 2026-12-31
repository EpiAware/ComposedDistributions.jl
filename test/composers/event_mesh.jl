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

# Scores from a separate program, which cuts the integral over the hidden event
# at quantiles of every part of every delay, and takes the time left where a
# delay ends as its variable.
@testsnippet HiddenAdmission begin
    using ComposedDistributions, Distributions, Test

    # A mean of `m` and a standard deviation of `s`.
    delay(m, s) =
        LogNormal(log(m^2 / sqrt(m^2 + s^2)), sqrt(log(1 + s^2 / m^2)))
    death, test = LogNormal(2.0, 0.45), LogNormal(0.2, 0.6)
    split(first, test = test) = sequential(
        :onset_admit => first,
        :after => parallel(:test => test, :death => death)
    )
    chain(first, last = death) =
        sequential(:onset_admit => first, :admit_death => last)
    tested = (onset = 0.0, admit = missing, test = 5.2, death = 11.0)
    waiting = (; tested..., test = missing, obs_time = 12.0)
    exact = (onset = 0.0, admit = missing, death = 11.0)
    daily = (; exact..., interval = 1.0)
end

@testitem "a hidden event beside a narrow delay" setup = [
    HiddenAdmission,
] begin
    scores = [
        0.0003 => (-2.514649329, -8.722372269, -2.03281248, -2.041621063),
        0.005 => (-2.51472864, -8.722365173, -2.032813788, -2.041622389),
        0.03 => (-2.517513661, -8.722115904, -2.032859738, -2.041668968),
        0.1 => (-2.546200493, -8.719523712, -2.033338534, -2.042154241),
    ]
    for (s, values) in scores
        first = delay(4.5, s)
        # The delay before the hidden event or, in a chain, after it.
        found = (
            logpdf(split(first), tested), logpdf(split(first), waiting),
            logpdf(chain(first), exact), logpdf(chain(first), daily),
        )
        @test all(isapprox.(found, values; atol = 1.0e-6))
        turned = chain(death, first)
        @test logpdf(turned, exact) ≈ values[3] atol = 1.0e-6
        @test logpdf(turned, daily) ≈ values[4] atol = 1.0e-6
    end
end

@testitem "a hidden event beside a mixture with a narrow part" setup = [
    HiddenAdmission,
] begin
    using ModifiedDistributions

    scores = [
        0.005 => (-3.217904284, -2.18402193, -2.403241871, -2.173577578),
        0.1 => (-3.236859218, -2.18420502, -2.403976935, -2.173760671),
    ]
    for (s, values) in scores
        first = MixtureModel([delay(4.5, s), Gamma(4.0, 1.0)], [0.3, 0.7])
        found = (
            logpdf(split(first), tested), logpdf(chain(first), exact),
            logpdf(chain(affine(first; scale = 1.5)), exact),
            logpdf(chain(truncated(first; upper = 9.5)), exact),
        )
        @test all(isapprox.(found, values; atol = 1.0e-6))
        @test logpdf(chain(thin(first, 0.5)), exact) ≈ values[2] + log(0.5)
        @test logpdf(chain(1.5 * first), exact) ≈ values[3] atol = 1.0e-6
    end
end

@testitem "a hidden event beside a truncated delay" setup = [
    HiddenAdmission,
] begin
    # Distributions has no mean for these. The bounds leave nothing out.
    weibull(s) = Weibull(5.76 / s, 4.5)
    gamma(s) = Gamma((4.5 / s)^2, s^2 / 4.5)
    for s in (0.1, 0.01), law in (delay(4.5, s), gamma(s), weibull(s)),
            upper in (50.0, 6.0), row in (exact, daily)
        cut = truncated(law; upper)
        @test logpdf(chain(cut), row) ≈ logpdf(chain(law), row) atol = 1.0e-6
    end
    wide = truncated(LogNormal(1.5, 0.5); upper = 365.0)
    far = (; exact..., death = 300.0)
    slow = chain(wide, Gamma(3.0, 60.0))
    @test logpdf(slow, far) ≈ -6.517847399 atol = 1.0e-6
    window = (; far..., interval = 1.0)
    @test logpdf(slow, window) ≈ -6.517841177 atol = 1.0e-6
end

# A law of a user's own with no mean, quantile or standard deviation.
@testmodule BareLaw begin
    using Distributions
    struct Bare{D} <: ContinuousUnivariateDistribution
        dist::D
    end
    for f in (:minimum, :maximum)
        @eval Distributions.$f(d::Bare) = $f(d.dist)
    end
    for f in (:pdf, :logpdf, :cdf, :ccdf, :logcdf, :logccdf)
        @eval Distributions.$f(d::Bare, x::Real) = $f(d.dist, x)
    end
    Distributions.params(d::Bare) = params(d.dist)
end

@testitem "a hidden event beside a law with no moments" setup = [
    HiddenAdmission, BareLaw,
] begin
    law = LogNormal(1.5, 0.5)
    bare = BareLaw.Bare(law)
    for row in (exact, daily)
        @test logpdf(chain(bare), row) ≈ logpdf(chain(law), row) atol = 1.0e-6
        both = logpdf(chain(law, law), row)
        @test logpdf(chain(law, bare), row) ≈ both atol = 1.0e-6
    end
end

@testitem "a hidden event before a density that starts as a power" setup = [
    HiddenAdmission,
] begin
    using ForwardDiff

    first = Gamma(4.0, 1.0)
    row = (onset = 0.0, admit = missing, death = 5.2)
    scores = [
        Gamma(0.2, 2.0) => (-1.948653163, -3.993882137),
        Gamma(0.5, 8.0) => (-2.144038971, -4.269114838),
        Gamma(0.9, 2.0) => (-1.844548817, -3.968867224),
        Weibull(0.6, 2.0) => (-2.028919007, -4.136307728),
        Gamma(1.1, 2.0) => (-1.864802605, NaN),
        Gamma(1.7, 2.0) => (-2.023725773, NaN),
        Weibull(1.5, 2.0) => (-1.716753144, NaN),
    ]
    for (last, (alone, both)) in scores
        @test logpdf(chain(first, last), row) ≈ alone atol = 1.0e-6
        isnan(both) && continue
        @test logpdf(split(first, last), tested) ≈ both atol = 1.0e-6
        # A start after zero moves the end with it.
        later = (; row..., death = 6.2)
        @test logpdf(chain(first, 1.0 + last), later) ≈ alone atol = 1.0e-6
    end

    # The derivative in a shape has a logarithm in it, also at a whole number.
    for law in (Gamma, Weibull), shape in (1.0, 2.0)
        score(k) = logpdf(chain(first, law(k, 2.0)), row)
        h = 1.0e-2
        rise(h) = score(shape + h) - score(shape - h)
        slope = (8rise(h) - rise(2h)) / 12h
        @test ForwardDiff.derivative(score, shape) ≈ slope atol = 1.0e-5
    end
end

@testitem "two hidden events with a narrow delay beside them" setup = [
    HiddenAdmission,
] begin
    row = (onset = 0.0, admit = missing, ward = missing, death = 11.0)
    wide = delay(2.0, 0.7)
    scores = [
        (delay(3.0, 0.01), wide, death) => -2.055038611,
        (delay(3.0, 1.0), delay(2.0, 0.01), death) => -2.089554234,
        (delay(3.0, 1.0), wide, delay(6.0, 0.01)) => -1.108073985,
        (delay(3.0, 1.0), wide, death) => -2.120478273,
    ]
    for ((first, second, third), score) in scores
        tree = sequential(
            :onset_admit => first, :admit_ward => second, :ward_death => third
        )
        @test logpdf(tree, row) ≈ score atol = 1.0e-6
    end
end

@testitem "records far from where their delays put them" begin
    using ComposedDistributions, Distributions

    # Where one delay rises as steeply as the chance of what follows falls, the
    # score is far below the largest value of either. The scores are from
    # adaptive quadrature over the missing dates.
    branches(first, second, other) = parallel(
        :path => sequential(:onset_admit => first, :admit_death => second),
        :onset_test => other
    )
    chain(delays...) = sequential(
        map((name, d) -> name => d, (:a_b, :b_c, :c_d), delays)...
    )
    days = (; onset = 0.0, admit = missing, interval = 1.0)
    scores = [
        (
            branches(
                LogNormal(5.0, 0.3), LogNormal(2.7, 0.1), LogNormal(3.7, 0.5)
            ), (; days..., death = 10.0, test = 21.0),
        ) => -111.448648,
        (
            branches(LogNormal(1.5, 0.5), LogNormal(5.4, 0.1), Gamma(2.0, 2.0)),
            (; days..., death = 14.0, test = 2.0),
        ) => -390.60642,
        (
            chain(
                LogNormal(2.25, 0.3), LogNormal(1.15, 0.35),
                LogNormal(1.9, 0.7)
            ), (a = 0.0, b = missing, c = 0.2, d = 12.0),
        ) => -163.200132,
        (
            chain(
                LogNormal(1.5, 0.6), LogNormal(2.1, 0.55), LogNormal(1.9, 0.8)
            ), (a = 0.0, b = missing, c = missing, d = 0.05),
        ) => -131.962073,
        (
            # The admission can be at the very time the last delay starts.
            branches(LogNormal(1.7, 0.3), Gamma(0.6, 2.0), Gamma(2.0, 2.0)),
            (; days..., death = 0.0, test = 0.0),
        ) => -26.546064,
    ]
    for ((tree, row), score) in scores
        @test logpdf(tree, row) ≈ score atol = 5.0e-3
    end
end

@testitem "delays with most of their mass at zero" begin
    using ComposedDistributions, Distributions, ForwardDiff

    # One delay ends, or starts, at a missing date. The scores are sums in the
    # log of the time from each end, with the cdf for what is closer.
    score(first, second) = logpdf(
        sequential(:onset_admit => first, :admit_death => second),
        (onset = 0.0, admit = missing, death = 4.0)
    )
    scores = [
        (Gamma(0.03, 3.0), LogNormal(1.5, 0.5)) => -1.648709946,
        (LogNormal(1.2, 0.5), Gamma(0.03, 3.0)) => -1.6729908,
        (LogNormal(1.2, 2.5), LogNormal(1.5, 0.5)) => -2.487738308,
        (LogNormal(1.2, 0.5), LogNormal(1.5, 2.5)) => -2.351492179,
        (Gamma(0.1, 3.0), Gamma(0.05, 2.0)) => -4.666591361,
    ]
    for ((first, second), right) in scores
        @test score(first, second) ≈ right atol = 1.0e-7
    end

    # Where a delay starts to need more points, the score and its derivative
    # stay as they were.
    joins = [
        (s -> score(Gamma(s, 3.0), LogNormal(1.5, 0.5)), 1.0),
        (s -> score(LogNormal(1.2, 0.5), Gamma(s, 3.0)), 1.0),
        (s -> score(LogNormal(1.2, s), LogNormal(1.5, 0.5)), 1.2),
        (s -> score(LogNormal(1.2, 0.5), LogNormal(1.5, s)), 1.2),
    ]
    for (f, s) in joins
        @test f(s - 1.0e-9) ≈ f(s + 1.0e-9) atol = 2.0e-5
        @test ForwardDiff.derivative(f, s - 1.0e-9) ≈
            ForwardDiff.derivative(f, s + 1.0e-9) atol = 5.0e-4
    end
end

@testitem "windows that reach past those of the events around them" begin
    using ComposedDistributions, Distributions

    log_sum(v) = maximum(v) + log(sum(exp.(v .- maximum(v))))
    # A record with a window for each event, given as its start and its width,
    # and the same as the sum of its days, with the first uniform on its own.
    # `after` has the event that each one after the first follows.
    function windowed(tree, lo, width)
        bounds = [
            (Symbol(e, :_lower) => float(l), Symbol(e, :_upper) => float(l + w))
                for (e, l, w) in zip(event_names(tree), lo, width)
        ]
        return logpdf(tree, (; Iterators.flatten(bounds)...))
    end
    function by_day(tree, lo, width, after)
        days = Iterators.product(
            (float.(l:(l + w - 1)) for (l, w) in zip(lo, width))...
        )
        ordered(t) = all(t[i + 1] >= t[k] for (i, k) in enumerate(after))
        names = (event_names(tree)..., :interval)
        each = [
            logpdf(tree, NamedTuple{names}((t..., 1.0)))
                for t in days if ordered(t)
        ]
        return log_sum(each) - log(width[1])
    end

    ab, bc, cd = LogNormal(1.5, 0.5), Gamma(2.0, 1.5), Gamma(2.0, 1.2)
    chain = sequential(:a_b => ab, :b_c => bc, :c_d => cd)
    for (lo, width) in (
            ((0, -8, -7, 0), (3, 22, 29, 1)),
            ((0, -17, -18, 2), (10, 21, 26, 1)),
            ((-4, 5, -17, 6), (7, 6, 31, 1)),
        )
        @test windowed(chain, lo, width) ≈
            by_day(chain, lo, width, (1, 2, 3)) atol = 2.0e-5
    end

    # In a branch, for the event that branches start at, and in one of those.
    ae = LogNormal(1.0, 0.6)
    branch = parallel(:p => chain, :a_e => ae)
    split = sequential(
        :a_b => ab, :b_c => bc, :s => parallel(:d => cd, :e => ae)
    )
    inside = sequential(
        :a_b => ab,
        :s => parallel(:p => sequential(:b_c => bc, :c_d => cd), :e => ae)
    )
    for (tree, after) in (
                (branch, (1, 2, 3, 1)), (split, (1, 2, 3, 3)),
                (inside, (1, 2, 3, 2)),
            ), (lo, width) in (
                ((0, -5, -2, 8, 0), (3, 12, 6, 1, 1)),
                ((0, -9, -9, 0, 1), (3, 19, 19, 1, 1)),
                ((0, -16, -15, 1, 7), (3, 23, 18, 1, 1)),
            )
        @test windowed(tree, lo, width) ≈
            by_day(tree, lo, width, after) atol = 2.0e-5
    end
end
