# The reserved per-record field registry (`reserved_record_fields`) is public,
# and a row that misspells a reserved field raises a helpful error naming the
# reserved field rather than a bare "not an event". Valid records (including
# reserved fields) score as usual.

@testitem "reserved_record_fields: publishes the reserved row fields" begin
    using ComposedDistributions: reserved_record_fields

    r = reserved_record_fields()
    @test r isa Tuple
    @test :count in r
    @test :obs_time in r && :obs_window in r
end

@testitem "reserved_record_fields: a valid record still scores unchanged" begin
    using ComposedDistributions: resolve
    using Distributions, Random

    c = resolve(
        :left => Gamma(1.5, 1.0), :right => Gamma(2.0, 1.5);
        share = (; left = 0.3)
    )
    rec = rand(Xoshiro(1), c)
    base = logpdf(c, rec)
    # a reserved field rides the record without being treated as an event
    @test logpdf(c, merge(rec, (obs_time = 20.0,))) isa Real
    @test logpdf(c, rec) == base            # unchanged behaviour
end

@testitem "reserved_record_fields: a misspelled reserved field is loud" begin
    using ComposedDistributions: resolve
    using Distributions, Random

    c = resolve(
        :left => Gamma(1.5, 1.0), :right => Gamma(2.0, 1.5);
        share = (; left = 0.3)
    )
    rec = rand(Xoshiro(1), c)
    # `obs_tim` is a near-miss of the reserved `obs_time`
    err = try
        logpdf(c, merge(rec, (obs_tim = 5.0,)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("obs_time", msg)
    @test occursin("Reserved fields", msg)
    # a genuine unknown (not near a reserved field) gets no reserved hint
    err2 = try
        logpdf(c, merge(rec, (zzzzzz = 5.0,)))
        nothing
    catch e
        e
    end
    @test !occursin("Did you mean", sprint(showerror, err2))
end

@testitem "reserved_record_fields: near-miss detection" begin
    using ComposedDistributions: _reserved_near_miss, _edit_distance

    @test _edit_distance("obs_time", "obs_tim") == 1
    @test _edit_distance("count", "cuont") == 2       # transposition -> 2
    @test _reserved_near_miss(:obs_tim) === :obs_time
    @test _reserved_near_miss(:zzzzzz) === nothing
    @test _reserved_near_miss(:onset) === nothing       # a plausible event name
end

@testitem "a record's count multiplies its score" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: group_records

    step = LogNormal(1.0, 0.5)
    chain = sequential(:onset_report => step, :report_seen => Gamma(2.0, 1.0))
    split = resolve(
        :death => step, :leave => Gamma(2.0, 1.0); share = (; death = 0.3)
    )
    race = compete(:death => step, :leave => Gamma(2.0, 1.0))
    seen = (
        onset = 4.0, report = 7.0, seen = 8.0, interval = 1.0, obs_time = 13.0,
    )
    left = (origin = 0.0, death = missing, leave = 2.0)
    for (d, record) in (
            chain => seen, chain => (onset_report = 3.0, report_seen = 1.0),
            parallel(:onset_report => step) => (onset_report = 3.0,),
            split => left, race => left,
            truncated(chain; on = :report) => seen,
            choose(:a => step, :b => split) => (kind = :a, value = 3.0),
        )
        score = logpdf(d, record)
        counted(n) = merge(record, (count = n,))
        @test @inferred(logpdf(d, counted(3))) ≈ 3 * score
        @test logpdf(d, counted(2.0)) ≈ 2 * score
        @test logpdf(d, counted(0)) == 0
        # In a vector, in a table and grouped.
        rows = [counted(3), counted(1)]
        names = keys(first(rows))
        cols = NamedTuple{names}(map(k -> [r[k] for r in rows], names))
        @test logpdf(d, rows) ≈ 4 * score
        @test logpdf(d, cols) ≈ 4 * score
        @test logpdf(d, group_records(d, [rows; record])) ≈ 5 * score
        for bad in (-1, 1.5, NaN, missing)
            @test_throws "whole number of people" logpdf(d, counted(bad))
        end
    end
    # A record that cannot happen, had by nobody, is not evidence.
    @test logpdf(chain, (onset = 3.0, report = 1.0, seen = 2.0, count = 0)) == 0
end

@testitem "a field that no scorer reads is an error" begin
    using ComposedDistributions, Distributions, Test

    split = resolve(
        :death => Gamma(), :leave => Gamma(2.0, 1.0); share = (; death = 0.3)
    )
    chain = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => split)
    seen = (onset = 0.0, admit = 1.0, death = 3.0, leave = missing)
    left = (origin = 0.0, death = missing, leave = 2.0)
    for (d, record) in (chain => seen, split => left),
            field in ((weight = 2.0,), (share = (0.9, 0.1),))
        @test_throws ArgumentError logpdf(d, merge(record, field))
    end
    either = choose(:a => Gamma(), :b => split)
    @test_throws "from its `value` alone" logpdf(
        either, (kind = :a, value = 1.0, obs_time = 3.0)
    )
end
