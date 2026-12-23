@testitem "grouped records score as the records do" begin
    using ComposedDistributions, Distributions, Random, Test
    using ComposedDistributions: group_records

    split = resolve(
        :death => (LogNormal(1.8, 0.5), 0.3), :leave => LogNormal(2.2, 0.4)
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
