# Truncation on a selection event: a record's likelihood divided by the
# probability that the selection event happened by its obs_time.

@testsnippet TruncatedFixture begin
    using ComposedDistributions, Distributions, QuadGK
    g1 = Gamma(2.0, 1.0)
    g2 = LogNormal(0.5, 0.4)
    chain = sequential(:onset_admit => g1, :admit_death => g2)
    by_admit = truncated(chain; on = :admit)
end

@testitem "truncated(tree; on): exact times" setup = [TruncatedFixture] begin
    @test by_admit isa ComposedDistributions.TruncatedTree
    rec = (onset = 1.0, admit = 3.0, death = missing, obs_time = 5.0)
    @test logpdf(by_admit, rec) ≈ logpdf(chain, rec) - logcdf(g1, 4.0)
end

@testitem "truncated(tree; on): an obs_window selects a window" setup = [
    TruncatedFixture,
] begin
    rec = (
        onset = 1.0, admit = 3.0, death = missing, obs_time = 5.0,
        obs_window = 2.0,
    )
    plain = (onset = 1.0, admit = 3.0, death = missing, obs_time = 5.0)
    selection = cdf(g1, 4.0) - cdf(g1, 2.0)
    @test logpdf(by_admit, rec) ≈ logpdf(chain, plain) - log(selection)
end

@testitem "truncated(tree; on): a windowed origin" setup = [TruncatedFixture] begin
    rec = (
        onset = 1.0, admit = 3.0, death = missing, interval = 1.0,
        obs_time = 5.0,
    )
    selection = quadgk(s -> cdf(g1, 5.0 - s), 1.0, 2.0)[1]
    @test logpdf(by_admit, rec) ≈ logpdf(chain, rec) - log(
        selection
    ) rtol = 1.0e-8
end

@testitem "truncated(tree; on): a Resolve outcome" setup = [TruncatedFixture] begin
    gd = Gamma(2.0, 3.0)
    r = resolve(:death => gd, :recover => no_event(); share = (; death = 0.3))
    rec = (origin = 0.0, death = 4.0, recover = missing, obs_time = 6.0)
    expected = log(0.3) + logpdf(gd, 4.0) - log(0.3 * cdf(gd, 6.0))
    @test logpdf(truncated(r; on = :death), rec) ≈ expected
end

@testitem "truncated(tree; on): invalid uses error" setup = [TruncatedFixture] begin
    @test_throws ArgumentError truncated(chain; on = :nope)
    @test_throws ArgumentError truncated(chain; on = :onset)
    @test_throws ArgumentError truncated(chain; on = :admit, upper = 3.0)
    no_follow_up = (onset = 1.0, admit = 3.0, death = missing)
    @test_throws ArgumentError logpdf(by_admit, no_follow_up)
    unselected = (onset = 1.0, admit = missing, death = missing, obs_time = 5.0)
    @test_throws ArgumentError logpdf(by_admit, unselected)
    # A bare truncation of a tree with several endpoints refuses.
    fork = compose((onset_admit = g1, onset_test = g2))
    @test_throws ArgumentError truncated(fork; upper = 3.0)
end
