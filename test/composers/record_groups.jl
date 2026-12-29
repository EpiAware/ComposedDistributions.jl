@testitem "grouped records score as the records do" begin
    using ComposedDistributions, Distributions, Random, Test
    using ComposedDistributions: group_records

    split = resolve(
        :death => LogNormal(1.8, 0.5), :leave => LogNormal(2.2, 0.4);
        share = (; death = 0.3)
    )
    chain = sequential(:onset_admit => LogNormal(1.2, 0.6), :admit_out => split)
    tree = parallel(:onset_report => LogNormal(1.0, 0.5), :path => chain)
    seen(onset, report, admit, death, leave) =
        (; onset, report, admit, death, leave)
    rows = [
        seen(3.0, 5.0, 6.0, 9.0, missing), seen(1.0, 3.0, 4.0, 7.0, missing),
        seen(0.0, 2.0, missing, missing, 7.0),
        seen(0.0, missing, 1.0, 4.0, missing),
    ]
    groups = group_records(tree, rows)
    # The first two are the same delays on different dates.
    @test map(g -> g.counts, groups.groups) == ([2], [1], [1])
    @test sprint(show, groups) == "RecordGroups(4 records, 3 distinct, " *
        "3 patterns of missing dates)"
    score = logpdf(tree, rows)
    @test @inferred(logpdf(tree, groups)) ≈ score

    # A column table, and rows of one type whose fields may be missing.
    cols = NamedTuple{keys(first(rows))}(
        Tuple([r[k] for r in rows] for k in keys(first(rows)))
    )
    @test logpdf(tree, group_records(tree, cols)) ≈ score
    M = Union{Missing, Float64}
    same_type = NamedTuple{keys(first(rows)), NTuple{5, M}}.(values.(rows))
    @test logpdf(tree, group_records(tree, same_type)) ≈ score

    # Truncated trees, single splits and records keyed by step.
    selected = [merge(r, (obs_time = r.onset + 20.0,)) for r in rows[1:2]]
    cut = truncated(tree; on = :admit)
    @test logpdf(cut, group_records(cut, selected)) ≈ logpdf(cut, selected)
    draws = [rand(Xoshiro(i), split) for i in 1:20]
    @test logpdf(split, group_records(split, draws)) ≈ logpdf(split, draws)
    steps = [rand(Xoshiro(i), chain) for i in 1:20]
    @test logpdf(chain, group_records(chain, steps)) ≈ logpdf(chain, steps)

    @test logpdf(tree, group_records(tree, rows[1:0])) == 0.0
end

@testitem "daily records that share their days score as they do apart" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, Test
    using ComposedDistributions: group_records

    day(o, d; more...) =
        (; onset = o, report = o + d, obs_time = 30.0, interval = 1.0, more...)
    days = [day(o, d) for o in 0.0:3.0:21.0 for d in 0.0:8.0]
    exact = [(onset = 0.0, report = d, obs_time = 30.0) for d in 0.5:1.0:5.0]
    windows = [
        (
            onset_lower = 0.0, onset_upper = w, report_lower = 2.0,
            report_upper = 2.0 + w, obs_time = 30.0,
        ) for w in (1.0, 2.0)
    ]
    chosen = [day(o, 2.0; obs_window = 20.0) for o in 0.0:5.0]
    # Each is scored in the way the last member says: `true` when shared.
    lists = (
        days => true, days[1:1] => true, exact => false, windows => false,
        chosen => true, windows[1:1] => true,
    )
    steps = (
        LogNormal(1.0, 0.5), Gamma(2.0, 1.5), shared(:tie, Gamma(0.5, 3.0)),
        # So narrow that most days have next to no mass.
        LogNormal(1.0, 0.01), Normal(3.0, 0.2),
        gate(Exponential(2.0), 0.5, 7.0),
    )
    for step in steps, (list, is_shared) in lists
        chain = sequential(:onset_report => step)
        for tree in (chain, truncated(chain; on = :report))
            groups = group_records(tree, list)
            @test (only(groups.groups).windows !== nothing) == is_shared
            total = sum(r -> logpdf(tree, r), list)
            @test @inferred(logpdf(tree, groups)) ≈ total rtol = 1.0e-9
        end
    end

    # The days are planned from a tree still to be fitted.
    waiting = sequential(
        :onset_report => uncertain(
            LogNormal(1.0, 0.5); mu = Normal(1.0, 1.0)
        )
    )
    fitted = sequential(:onset_report => LogNormal(0.7, 0.5))
    @test logpdf(fitted, group_records(waiting, days)) ≈
        sum(r -> logpdf(fitted, r), days)
end

@testitem "records of a truncated chain share their selections" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: group_records

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.5), :admit_death => LogNormal(1.0, 0.5)
    )
    rows = [
        (; onset = o, admit = o + d, death, obs_time = 20.0, interval = 1.0)
            for o in 0.0:5.0 for d in 0.0:3.0 for death in (missing, o + 9.0)
    ]
    for on in (:admit, :death)
        tree = truncated(chain; on)
        seen = on === :admit ? rows : filter(r -> r.death !== missing, rows)
        groups = group_records(tree, seen)
        for group in groups.groups
            @test length(group.selected.rows) == 6
            @test sum(group.selected.counts) == sum(group.counts)
        end
        @test @inferred(logpdf(tree, groups)) ≈
            sum(r -> logpdf(tree, r), seen)
    end
end
