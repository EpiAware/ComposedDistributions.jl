@testitem "an average over an event not seen by a time" begin
    using ComposedDistributions, Distributions, ForwardDiff
    C = ComposedDistributions

    INC = LogNormal(1.5, 0.5)
    average(f, law, h, cuts = ()) =
        exp(C._log_average(f, C._event_times_after(law, h), cuts))

    # The density past `h` is not divided by the survival, so the average of
    # one is the chance of no event by `h`, and its slope in `h` is minus the
    # density there.
    @test average(_ -> 0.0, INC, 3.0) ≈ ccdf(INC, 3.0) rtol = 1.0e-7
    slope = ForwardDiff.derivative(h -> average(_ -> 0.0, INC, h), 3.0)
    @test slope ≈ -pdf(INC, 3.0) rtol = 1.0e-7

    # Infection timed from an onset not seen by day 3, with the child born on
    # day 2: by hand it is -4.56977 with the offspring and child terms. The
    # child's law starts at the onset less 3, so a birth on day 2 needs an
    # onset before day 5, where the panels are cut.
    G4 = Gamma(4.0, 1.0)
    born(o) = logpdf(truncated(G4 + (o - 3.0); lower = 0.0), 2.0)
    score = log(
        pdf(Poisson(1.0), 1) * average(born, INC, 3.0, (5.0,)) *
            ccdf(INC, 1.0)
    )
    @test score ≈ -4.569773903987274 rtol = 1.0e-9

    # An onset that 30% never have, and who infect half as many: the average
    # adds those that never have one and those whose onset is after day 3.
    onset = C._OutcomeLaw(INC, 0.7)
    half(o) = log(isinf(o) ? 0.5 : 1.0)
    @test average(half, onset, 3.0) ≈ 0.3 * 0.5 + 0.7 * ccdf(INC, 3.0) rtol =
        1.0e-7

    # A record that every time rules out has no chance at all, not `NaN`.
    @test average(_ -> -Inf, INC, 3.0) == 0
    # Far into a tail the points still cover what is left, and with nothing
    # left there is only the chance that the event never happens.
    far = C._log_average(_ -> 0.0, C._event_times_after(INC, 300.0), ())
    @test far ≈ logccdf(INC, 300.0) rtol = 1.0e-8
    @test average(_ -> 0.0, onset, 1.0e6) ≈ 0.3 rtol = 1.0e-8
    # A density that is infinite at its start is steep just past it too.
    for (law, h) in ((Gamma(0.4, 2.0), 1.0e-6), (Gamma(0.1, 2.0), 1.0e-3))
        steep = C._log_average(_ -> 0.0, C._event_times_after(law, h), ())
        @test steep ≈ logccdf(law, h) atol = 1.0e-6
    end

    # An event at a fixed time is one point, or none once it is past.
    at(t) = t == 5.0 ? log(0.3) : -Inf
    @test average(at, Dirac(5.0), 3.0) ≈ 0.3
    @test average(_ -> 0.0, Dirac(5.0), 6.0) == 0
end
