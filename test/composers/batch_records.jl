# `rand(d, n)` draws a Tables.jl column table of value-name records that scores
# straight back through `logpdf(d, table)`, closing the simulate/score round
# trip for the multi-child composers. The batch `logpdf` dispatch must not
# shadow the flat single-record method for scalar-valued trees.

@testitem "rand(d, n): column table round-trips through logpdf" begin
    using ComposedDistributions: compose, sequential
    using Distributions, Random
    import Tables

    trees = (
        compose(
            (
                onset_fever = Gamma(2.0, 1.0),
                onset_rash = LogNormal(0.5, 0.4),
            )
        ),
        sequential(:a => Gamma(2.0, 1.0), :b => Gamma(1.5, 1.0)),
        compose(
            (
                path = sequential(
                    :s1 => LogNormal(0.5, 0.4),
                    :s2 => Gamma(2.0, 1.0)
                ),
                side = Gamma(1.5, 1.0),
            )
        ),
    )
    for tree in trees
        tbl = rand(Xoshiro(1), tree, 6)
        @test Tables.istable(tbl)
        @test length(Tables.getcolumn(tbl, 1)) == 6
        rows = collect(Tables.namedtupleiterator(tbl))
        # the round trip: scoring the table equals summing per-row scores
        @test logpdf(tree, tbl) ≈ sum(logpdf(tree, r) for r in rows)
        # a plain Vector of records scores identically
        @test logpdf(tree, rows) ≈ logpdf(tree, tbl)
    end
end

@testitem "rand(d, n): value-name columns, rng reproducible" begin
    using ComposedDistributions: compose, sequential, _value_names
    using Distributions, Random
    import Tables

    tree = compose(
        (
            path = sequential(
                :s1 => LogNormal(0.5, 0.4),
                :s2 => Gamma(2.0, 1.0)
            ),
            side = Gamma(1.5, 1.0),
        )
    )
    tbl = rand(Xoshiro(7), tree, 4)
    @test Tuple(Tables.columnnames(tbl)) == _value_names(tree)
    @test Tables.getcolumn(tbl, :side) ==
        rand(Xoshiro(7), tree, 4).side          # same seed, same draws
end

@testitem "rand(d, n): the rng-less form threads the default RNG" begin
    using ComposedDistributions: compose, sequential, _value_names
    using Distributions, Random
    import Tables

    # `rand(d, n)` without an explicit rng must build the same column table as
    # the seeded form — same layout, same width, same round trip — differing
    # only in which RNG feeds it. Both the Parallel (`compose`) and Sequential
    # arms of the method's Union take this path.
    trees = (
        compose((onset = Gamma(2.0, 1.0), rash = LogNormal(0.5, 0.4))),
        sequential(:a => Gamma(2.0, 1.0), :b => Gamma(1.5, 1.0)),
    )
    for tree in trees
        tbl = rand(tree, 5)
        @test Tables.istable(tbl)
        @test Tuple(Tables.columnnames(tbl)) == _value_names(tree)
        @test length(Tables.getcolumn(tbl, 1)) == 5
        rows = collect(Tables.namedtupleiterator(tbl))
        @test logpdf(tree, tbl) ≈ sum(logpdf(tree, r) for r in rows)
    end

    # Threading the default RNG (rather than a fresh one per call) makes the
    # rng-less form reproducible under `Random.seed!`.
    tree = compose((onset = Gamma(2.0, 1.0), rash = LogNormal(0.5, 0.4)))
    Random.seed!(20260726)
    a = rand(tree, 4)
    Random.seed!(20260726)
    b = rand(tree, 4)
    @test Tables.getcolumn(a, :onset) == Tables.getcolumn(b, :onset)
    @test Tables.getcolumn(a, :rash) == Tables.getcolumn(b, :rash)
end

@testitem "rand(d, n): a nested resolve scores back too" begin
    using ComposedDistributions: compose, sequential, resolve
    using Distributions, Random
    import Tables

    tree = compose(
        (
            path = sequential(
                :step_a => LogNormal(0.5, 0.4),
                :split => resolve(
                    :left => Gamma(1.5, 1.0), :right => Gamma(2.0, 1.5);
                    share = (; left = 0.3)
                )
            ),
            side = Gamma(1.5, 1.0),
        )
    )
    tbl = rand(Xoshiro(2), tree, 5)
    rows = collect(Tables.namedtupleiterator(tbl))
    @test isfinite(logpdf(tree, tbl))
    @test logpdf(tree, tbl) ≈ sum(logpdf(tree, r) for r in rows)
end

@testitem "rand(d, n): Choose batches from kind, or tags kind-less draws" begin
    using ComposedDistributions: choose
    using Distributions, Random

    d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))

    # With `kind`, the batch draws directly from that alternative — the
    # alternative's own `rand(rng, dist, n)` — mirroring the single-draw
    # committed-selection path (no selector tag needed).
    xs = rand(Xoshiro(1), d, 5; kind = :short)
    @test xs isa Vector{Float64}
    @test length(xs) == 5
    @test all(isfinite, logpdf(d, x; kind = :short) for x in xs)

    # Without `kind`, each draw is its own self-describing tagged record
    # (mirroring the single-draw forward-simulation path), and each
    # round-trips through `logpdf` with no extra argument.
    records = rand(Xoshiro(2), d, 6)
    @test records isa Vector
    @test length(records) == 6
    @test all(r -> r.kind in (:short, :long), records)
    @test all(r -> isfinite(logpdf(d, r)), records)

    # The rng-less form threads the default RNG, both with and without `kind`.
    Random.seed!(20260803)
    a = rand(d, 4; kind = :long)
    Random.seed!(20260803)
    b = rand(d, 4; kind = :long)
    @test a == b

    Random.seed!(20260803)
    c = rand(d, 4)
    Random.seed!(20260803)
    e = rand(d, 4)
    @test c == e
end

@testitem "rand(d, n): Choose batches round-trip through logpdf" begin
    using ComposedDistributions: choose, sequential
    using Distributions, Random

    s = sequential(:a => Gamma(2.0, 1.0), :b => Gamma(3.0, 1.0))
    d = choose(:leaf => Gamma(2.0, 1.0), :nested => s)

    # Kind-less: a Vector of self-describing records scores as one batch,
    # equal to summing the per-record scores.
    records = rand(Xoshiro(8), d, 4)
    @test logpdf(d, records) isa Real
    @test logpdf(d, records) ≈ sum(logpdf(d, r) for r in records)

    # Kind = leaf alternative: a Vector of scalars is the batch, so the score
    # is the summed scalar, not the element-wise vector the flat single-record
    # method would give.
    xs = rand(Xoshiro(1), d, 5; kind = :leaf)
    @test xs isa Vector{Float64}
    @test logpdf(d, xs; kind = :leaf) isa Real
    @test logpdf(d, xs; kind = :leaf) ≈
        sum(logpdf(Gamma(2.0, 1.0), x) for x in xs)

    # Kind = composer alternative: the column table scores through that
    # alternative's own batch logpdf.
    tbl = rand(Xoshiro(7), d, 3; kind = :nested)
    @test logpdf(d, tbl; kind = :nested) ≈ logpdf(s, tbl)
    # a Vector of that alternative's records takes the same route
    rows = [(a = 1.0, b = 2.0), (a = 1.5, b = 2.5)]
    @test logpdf(d, rows; kind = :nested) ≈ logpdf(s, rows)

    # A flat vector under a composer alternative is still ONE record, not a
    # batch — the batch reading applies only to univariate alternatives.
    @test logpdf(d, [1.0, 2.0]; kind = :nested) ≈ logpdf(s, [1.0, 2.0])
    @test logpdf(d, (a = 1.0, b = 2.0); kind = :nested) ≈
        logpdf(s, [1.0, 2.0])

    # A bare value still needs a kind.
    @test_throws ArgumentError logpdf(d, [1.0, 2.0])
end

@testitem "rand(p, n): Pool batches from the population" begin
    using ComposedDistributions: pool
    using ComposedDistributions: pool
    using Distributions, Random

    p = pool(:district)
    xs = rand(Xoshiro(3), p, 5)
    @test xs isa Vector{Float64}
    @test length(xs) == 5
    @test all(x -> insupport(p.population, x), xs)

    # A fixed (non-uncertain) population batches too.
    q = pool(:g, LogNormal(0.5, 0.3))
    ys = rand(Xoshiro(4), q, 4)
    @test length(ys) == 4
    @test all(y -> isfinite(logpdf(q.population, y)), ys)

    # Reproducible under a seeded rng.
    @test rand(Xoshiro(5), p, 3) == rand(Xoshiro(5), p, 3)

    # The rng-less form threads the default RNG (mirrors Choose/Sequential/
    # Parallel/Varying, all of which define both forms).
    Random.seed!(20260803)
    a = rand(p, 4)
    Random.seed!(20260803)
    b = rand(p, 4)
    @test a == b
end

@testitem "batch logpdf does not shadow the flat single-record method" begin
    using ComposedDistributions: sequential
    using Distributions

    tree = sequential(:a => Gamma(2.0, 1.0), :b => Gamma(1.5, 1.0))
    # Direction 1: a flat single record (Vector of Reals) stays on the flat
    # path — NOT read as a 2-row batch.
    @test logpdf(tree, [1.0, 2.0]) ≈ logpdf(tree, (a = 1.0, b = 2.0))
    # Direction 2: a Vector of records is a batch — NOT the flat method.
    batch = [(a = 1.0, b = 2.0), (a = 1.5, b = 2.5)]
    @test logpdf(tree, batch) ≈
        logpdf(tree, (a = 1.0, b = 2.0)) + logpdf(tree, (a = 1.5, b = 2.5))
    # a one-row batch equals the single record
    @test logpdf(tree, [(a = 1.0, b = 2.0)]) ≈ logpdf(tree, (a = 1.0, b = 2.0))
end

@testitem "one_of batches score as the sum of their records" begin
    using ComposedDistributions, Distributions, Random

    res = resolve(
        :death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0);
        share = (; death = 0.3)
    )
    cmp = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    rng = Xoshiro(3)
    drawn = [rand(rng, res) for _ in 1:20]
    followed = [
        (origin = 0.0, death = 4.0, recover = missing, obs_time = 10.0),
        (origin = 1.0, death = missing, recover = missing, obs_time = 6.0),
    ]
    windowed = [
        (origin = 0.0, death = 5.0, recover = missing, interval = 1.0),
        (origin = 2.0, death = missing, recover = 4.0, interval = 1.0),
    ]
    for node in (res, cmp), rows in (drawn, followed, windowed)
        by_row = sum(r -> logpdf(node, r), rows)
        @test logpdf(node, rows) ≈ by_row
        cols = NamedTuple{keys(rows[1])}(
            Tuple([r[k] for r in rows] for k in keys(rows[1]))
        )
        @test logpdf(node, cols) ≈ by_row
    end
end

@testitem "records that differ in what is missing add up" begin
    using ComposedDistributions, Distributions, Test

    tree = sequential(
        :onset_admit => LogNormal(1.2, 0.6),
        :admit_out => resolve(
            :death => LogNormal(1.8, 0.5), :leave => LogNormal(2.2, 0.4);
            share = (; death = 0.3)
        )
    )
    rows = [
        (onset = 0.0, admit = 4.0, death = 9.0, leave = missing),
        (onset = 0.0, admit = 2.0, death = missing, leave = 7.0),
        (onset = 0.0, admit = missing, death = 6.0, leave = missing),
    ]
    by_row = sum(r -> logpdf(tree, r), Tuple(rows))
    @test logpdf(tree, rows) ≈ by_row
    @test logpdf(parallel(:path => tree), rows) ≈ by_row
    total(t, r) = @inferred logpdf(t, r)
    @test total(tree, rows) ≈ by_row
end

@testitem "no outcome records score zero" begin
    using ComposedDistributions, Distributions

    seen = Union{Missing, Float64}
    Record = NamedTuple{(:origin, :death, :recover), NTuple{3, seen}}
    delays = (death = Gamma(2.0, 3.0), recover = Gamma(3.0, 2.0))
    race = compete(:death => delays.death, :recover => delays.recover)
    split = resolve(
        :death => delays.death, :recover => delays.recover;
        share = (; death = 0.3)
    )
    columns = (origin = seen[], death = seen[], recover = seen[])
    for node in (race, split)
        @test logpdf(node, Record[]) === 0.0
        @test logpdf(node, columns) === 0.0
    end
end
