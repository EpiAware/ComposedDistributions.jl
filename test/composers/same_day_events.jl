# Records with two events in one window and a later event observed, against
# adaptive integration split where a gap reaches zero. The same-day step's
# density jumps there, or is infinite.

@testitem "event records: two events in one window" begin
    using ComposedDistributions, Distributions, QuadGK, Test

    last_step = Gamma(2.0, 1.5)
    first_step = Gamma(2.0, 1.0)
    mass(d, a, b) = b <= 0 ? 0.0 : cdf(d, b) - cdf(d, max(a, 0.0))
    # The last event falls in the day starting at `day`, given one at `v`.
    ends(v, day) = mass(last_step, day - v, day + 1 - v)

    for step in (
            Exponential(1.0), Gamma(0.3, 2.0), Gamma(0.7, 2.0),
            Gamma(2.0, 1.0), LogNormal(0.0, 1.0),
        )
        # Onset and admission on day 0, death on day 0 or 3.
        chain = sequential(:onset_admit => step, :admit_death => last_step)
        for day in (0.0, 3.0)
            exact, _ = quadgk(v -> cdf(step, v) * ends(v, day), 0, 1)
            rec = (onset = 0.0, admit = 0.0, death = day, interval = 1.0)
            @test exp(logpdf(chain, rec)) ≈ exact rtol = 1.0e-3
        end

        # An exact onset, and admission later the same day.
        exact, _ = quadgk(v -> pdf(step, v) * ends(v, 3.0), 0, 1)
        rec = (
            onset = 0.0, admit_lower = 0.0, admit_upper = 1.0,
            death_lower = 3.0, death_upper = 4.0,
        )
        @test exp(logpdf(chain, rec)) ≈ exact rtol = 1.0e-3

        # Admission and intensive care both on day 3, after onset on day 0.
        long = sequential(
            :onset_admit => first_step, :admit_icu => step,
            :icu_death => last_step
        )
        after(u) = quadgk(v -> pdf(step, v - u) * ends(v, 8.0), u, 4)[1]
        exact, _ = quadgk(
            u -> mass(first_step, u - 1, u) * after(u), 3, 4; rtol = 1.0e-6
        )
        rec = (onset = 0.0, admit = 3.0, icu = 3.0, death = 8.0, interval = 1.0)
        @test exp(logpdf(long, rec)) ≈ exact rtol = 1.0e-3

        # The same chain beside a branch that shares its onset.
        tree = compose((path = chain, onset_report = first_step))
        within(u) = quadgk(v -> pdf(step, v - u) * ends(v, 3.0), u, 1)[1]
        exact, _ = quadgk(
            u -> within(u) * mass(first_step, 2 - u, 3 - u), 0, 1;
            rtol = 1.0e-6
        )
        rec = (
            onset = 0.0, admit = 0.0, death = 3.0, report = 2.0, interval = 1.0,
        )
        @test exp(logpdf(tree, rec)) ≈ exact rtol = 1.0e-3
    end
end
