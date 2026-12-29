@testitem "a step names the event it ends in" begin
    using ComposedDistributions, Distributions, Test

    g = Gamma(2.0, 1.0)
    ends = resolve(:death => g, :discharge => g; share = (; death = 0.3))
    path = sequential(:admit => g, :outcome => ends)
    for (tree, names) in (
            parallel(:report => g, :path => path) =>
                (:origin, :report, :admit, :death, :discharge),
            ends => (:origin, :death, :discharge),
            compete(:death => g, :discharge => g) =>
                (:origin, :death, :discharge),
            sequential(:incubation => g, :admit_death => g) =>
                (:origin, :incubation, :death),
            sequential(:onset_admit => g, :admit_death => g) =>
                (:onset, :admit, :death),
            sequential(g, g) => (:origin, :event_1, :event_2),
            parallel(:first_seen_at => g) => (:origin, :first_seen_at),
            # Any branch can name the event that they all start from.
            parallel(:report => g, :onset_admit => g) =>
                (:onset, :report, :admit),
        )
        @test @inferred(event_names(tree)) == names
    end
end

@testitem "a record of dates and a record of durations are told apart" begin
    using ComposedDistributions, Distributions, Test

    g = Gamma(2.0, 1.0)
    tree = sequential(:admit => g, :death => g)
    durations = (admit = 1.0, death = 3.0)
    dates = (origin = 0.0, admit = 1.0, death = 4.0)
    @test event_record(tree, durations) == dates
    @test logpdf(tree, durations) ≈ logpdf(g, 1.0) + logpdf(g, 3.0)
    @test logpdf(tree, dates) ≈ logpdf(tree, durations)
    # Without the first event these are durations.
    @test logpdf(tree, Base.tail(dates)) ≈ logpdf(g, 1.0) + logpdf(g, 4.0)

    mixed = sequential(:onset_admit => g, :death => g)
    @test_throws ["event :onset", "step :onset_admit"] logpdf(
        mixed, (onset = 0.0, onset_admit = 1.0, death = 3.0)
    )
end

@testitem "two steps that end in one event are an error for dates" begin
    using ComposedDistributions, Distributions, Test

    g = Gamma(2.0, 1.0)
    tree = parallel(
        :north => sequential(:onset_admit => g),
        :south => sequential(:onset_admit => g)
    )
    @test_throws "ends in :admit" event_names(tree)
    @test_throws "ends in :admit" logpdf(tree, (onset = 0.0, admit = 1.0))
    # Durations have a name for each branch.
    durations = (north_onset_admit = 1.0, south_onset_admit = 2.0)
    @test logpdf(tree, durations) ≈ logpdf(g, 1.0) + logpdf(g, 2.0)
end
