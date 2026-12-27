@testitem "dates of a tree that splits later match a direct integral" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: group_records

    tree = parallel(
        :onset_report => LogNormal(1.3, 0.5),
        :path => sequential(
            :onset_admit => LogNormal(1.5, 0.5),
            :after => parallel(
                :test => LogNormal(0.2, 0.6), :death => LogNormal(2.0, 0.45)
            )
        )
    )
    # Scores from a separate program: Gauss-Legendre over onset and admission.
    m = missing
    scores = [
        (10, 13, 15, 16, 22) => -6.069000878344,
        (10, m, 15, 16, 22) => -20.76435925,
        (10, 13, m, 16, 22) => -5.419689492909,
        (10, 13, m, 20, m) => -14.183886449,
        (10, m, m, m, 22) => -39.151448718,
        (10, 13, 15, m, 22) => -26.07543051,
        (55, 57, 58, m, m) => -4.3317230833,
        (54, 57, m, m, m) => -2.510442290521,
        (58, m, m, m, m) => -0.063614694566,
        (10, 10, 10, 10, 10) => -41.760658982266,
    ]
    keys = (:onset, :report, :admit, :test, :death)
    row(days) = (; NamedTuple{keys}(days)..., interval = 1.0, obs_time = 60.0)
    rows = [row(days) for (days, _) in scores]
    for (r, (_, score)) in zip(rows, scores)
        groups = group_records(tree, [r])
        @test @inferred(logpdf(tree, groups)) ≈ score atol = 1.0e-6
    end
    total = sum(last, scores)
    @test logpdf(tree, group_records(tree, rows)) ≈ total atol = 1.0e-6

    # Repeats, counts, other dates and other widths of a day.
    twice = [rows; rows]
    @test logpdf(tree, group_records(tree, twice)) ≈ 2total atol = 1.0e-5
    counted = [(; r..., count = 2) for r in rows]
    groups = group_records(tree, counted)
    @test logpdf(tree, groups) ≈ 2total atol = 1.0e-5
    @test sprint(show, groups) == "RecordGroups(20 records, 10 distinct, " *
        "9 patterns of missing dates)"
    later = [
        map(x -> x === m ? m : x + 100, NamedTuple{keys}(r)) for r in rows
    ]
    later = [(; r..., interval = 1.0, obs_time = 160.0) for r in later]
    @test logpdf(tree, group_records(tree, later)) ≈ total atol = 1.0e-6

    # A column table, and rows whose type allows any of them to be missing.
    names = Base.keys(first(rows))
    table = NamedTuple{names}(Tuple([r[k] for r in rows] for k in names))
    @test logpdf(tree, group_records(tree, table)) ≈ total atol = 1.0e-6

    # Laws of another number type.
    single = parallel(
        :onset_report => LogNormal(1.3f0, 0.5f0),
        :path => sequential(
            :onset_admit => LogNormal(1.5f0, 0.5f0),
            :after => parallel(
                :test => LogNormal(0.2f0, 0.6f0),
                :death => LogNormal(2.0f0, 0.45f0)
            )
        )
    )
    @test logpdf(single, group_records(single, rows)) ≈ total rtol = 1.0e-4
end

@testitem "dates of steps with other densities match a direct integral" begin
    using ComposedDistributions, Distributions, ModifiedDistributions, Test
    using ComposedDistributions: group_records

    # The five-point Gauss rule on `[0, 1]`, on pieces that shrink towards both
    # ends of each interval between two `cuts`.
    zs = [0.0, 0.5384693101056831, 0.906179845938664]
    gs = [0.5688888888888889, 0.47862867049936647, 0.23692688505618908]
    nodes = [(1 .- zs) ./ 2; (1 .+ zs[2:3]) ./ 2]
    weights = [gs; gs[2:3]] ./ 2
    half = [0.0; 0.5 .* 0.5 .^ (36:-1:0)]
    parts = unique([half; 1 .- reverse(half)])
    function over(f, cuts)
        total = 0.0
        for (a, b) in zip(cuts[1:(end - 1)], cuts[2:end]),
                (p, q) in zip(parts[1:(end - 1)], parts[2:end]),
                (x, w) in zip(nodes, weights)
            t = a + (b - a) * (p + (q - p) * x)
            total += w * (q - p) * (b - a) * f(t)
        end
        return total
    end
    # Onset on day 0 and an admission `first` after it, with a test and a death
    # after that. `jumps` are where the density of `first` does.
    function direct(first, test, death, (admit, tested, died), jumps)
        after(d, day, v) = day === missing ? ccdf(d, 60 - v) :
            cdf(d, day + 1 - v) - cdf(d, day - v)
        stop = min(coalesce(tested, 59), coalesce(died, 59))
        days = admit === missing ? (0:stop) : (admit:admit)
        return log(
            over([0.0; filter(<(1), sort(mod.(jumps, 1))); 1.0]) do u
                sum(days) do day
                    # Over the time since onset, which can be close to zero.
                    lo, hi = max(day - u, 0.0), day + 1 - u
                    over([lo; filter(z -> lo < z < hi, jumps); hi]) do t
                        pdf(first, t) * after(test, tested, u + t) *
                            after(death, died, u + t)
                    end
                end
            end
        )
    end
    tree(steps) = sequential(
        :onset_admit => steps[1],
        :after => parallel(:test => steps[2], :death => steps[3])
    )
    m = missing
    plain = LogNormal(0.2, 0.6), LogNormal(2.0, 0.45)
    peaks = MixtureModel([Gamma(9.0, 0.2), Gamma(60.0, 0.2)], [0.6, 0.4])
    wide = MixtureModel([LogNormal(1.5, 0.5), Uniform(0.0, 7.0)], [0.7, 0.3])
    steps = [
        # A shape below one, for a step and for the one after.
        (Gamma(0.5, 4.0), plain...) => Float64[],
        (Gamma(2.0, 2.0), Gamma(0.7, 3.0), plain[2]) => Float64[],
        (peaks, plain...) => Float64[],
        # A date that may go unrecorded, and one that may be wrong.
        (thin(LogNormal(1.5, 0.5), 0.4), plain...) => Float64[],
        (wide, plain...) => [7.0],
        (truncated(LogNormal(1.5, 0.5); upper = 8.0), plain...) => [8.0],
        (shared(:tie, Exponential(4.0)), plain...) => Float64[],
    ]
    # Dates apart, with one or two missing, on one day, and beside a jump.
    lists = [
        (m, 7, 9), (4, m, 12), (0, 0, 1), (2, 2, 2), (6, 7, 9), (7, 9, 9),
    ]
    for (laws, jumps) in steps, days in lists
        row = (
            onset = 0.0, admit = days[1], test = days[2], death = days[3],
            interval = 1.0, obs_time = 60.0,
        )
        plan = group_records(tree(laws), [row])
        @test logpdf(tree(laws), plan) ≈ direct(laws..., days, jumps) atol =
            2.0e-6
    end
end

@testitem "both ways of scoring a chain's dates agree" begin
    using ComposedDistributions, Distributions, ForwardDiff, Random, Test
    using ComposedDistributions: RecordGroups, group_records

    chain(x) = sequential(
        :onset_admit => LogNormal(x[1], x[2]), :admit_test => Gamma(x[3], 1.5),
        :test_death => LogNormal(1.0, x[4])
    )
    x = [1.5, 0.5, 2.0, 0.4]
    rng = Xoshiro(3)
    rows = map(1:60) do i
        days = floor.(rand(rng) .+ [0.0; cumsum(collect(rand(rng, chain(x))))])
        gone = i % 3 == 0 ? 2 : i % 5 == 0 ? 3 : 0
        at(k) = k == gone ? missing : days[k]
        (
            onset = 0.0, admit = at(2), test = at(3), death = days[4],
            interval = 1.0, obs_time = 80.0,
        )
    end
    alone(rows) = y -> sum(r -> logpdf(chain(y), r), rows)
    # A plan is used from some number of distinct records on.
    few, many = unique(rows)[1:10], unique(rows)
    @test group_records(chain(x), few).days === nothing
    @test group_records(chain(x), many).days !== nothing
    for list in (few, many), y in (x, 1.4 .* x, [0.5, 1.2, 0.8, 0.9])
        groups = group_records(chain(x), list)
        score(z) = logpdf(chain(z), groups)
        @test @inferred(logpdf(chain(y), groups)) ≈ alone(list)(y) atol =
            1.0e-6 * length(list)
        @test ForwardDiff.gradient(score, y) ≈
            ForwardDiff.gradient(alone(list), y) rtol = 1.0e-4
    end

    # A law that a plan is not right for is scored the other way.
    shifted = sequential(
        :onset_admit => truncated(LogNormal(1.5, 0.5); upper = 40.5),
        :admit_test => Gamma(2.0, 1.5), :test_death => LogNormal(1.0, 0.4)
    )
    @test logpdf(shifted, group_records(shifted, many)) ≈
        sum(r -> logpdf(shifted, r), many)

    # Records not known to the same width of day are scored beside the plan.
    exact = [(onset = 0.0, admit = 2.5, test = 4.0, death = 7.5)]
    wide = [(; r..., interval = 2.0) for r in many[1:2]]
    mixed = [many; exact; wide]
    groups = group_records(chain(x), mixed)
    @test sum(g -> sum(g.counts), groups.groups) == 3
    @test logpdf(chain(x), groups) ≈ alone(mixed)(x) atol = 1.0e-4
end

@testitem "the ways of scoring grouped dates agree where one takes over" begin
    using ComposedDistributions, Distributions, ForwardDiff, Random, Test
    using ComposedDistributions: group_records, _day_records, _planned_records,
        _score_plan, _step_laws

    a(x) = LogNormal(x[1], x[2])
    b(x) = Gamma(x[3], x[4])
    trees = (
        x -> sequential(:start_a => a(x)),
        x -> sequential(:start_a => a(x), :a_b => b(x)),
        x -> sequential(
            :start_a => a(x), :a_b => b(x), :b_c => LogNormal(0.7, 0.5)
        ),
        x -> parallel(
            :path => sequential(:start_a => a(x), :a_b => b(x)),
            :start_c => LogNormal(0.7, 0.5)
        ),
    )
    x = [1.5, 0.5, 2.0, 1.5]
    # Records of different days, a third with a date missing.
    function distinct_rows(tree, n)
        names = event_names(tree)
        rng = Xoshiro(5)
        rows = map(1:400) do i
            steps = 1 .+ rand(rng, 0:9, length(names) - 1)
            days = [0.0; cumsum(steps)]
            gone = i % 3 == 0 && length(names) > 2 ?
                rand(rng, 2:length(names)) : 0
            dates = ntuple(k -> k == gone ? missing : days[k], length(names))
            (; NamedTuple{names}(dates)..., interval = 1.0, obs_time = 60.0)
        end
        return unique(rows)[1:n]
    end
    for tree in trees
        steps = length(event_names(tree(x))) - 1
        for n in (steps == 1 ? (9, 10) : (19, 20, 21))
            rows = distinct_rows(tree(x), n)
            groups = group_records(tree(x), rows)
            # Windows for one step, and a plan for more from 20 records.
            @test (groups.days === nothing) == (steps == 1 || n < 20)
            steps == 1 && @test only(groups.groups).windows !== nothing
            found = _day_records(tree(x), rows, ones(Int, n))
            @test all(isnothing, found.gaps)
            plan = _planned_records(tree(x), found, ()).plan
            chosen(y) = logpdf(tree(y), groups)
            planned(y) = _score_plan(_step_laws(tree(y)), plan)
            alone(y) = sum(r -> logpdf(tree(y), r), rows)
            slope = ForwardDiff.gradient(alone, x)
            for score in (chosen, planned)
                @test score(x) ≈ alone(x) atol = 5.0e-7 * n
                @test ForwardDiff.gradient(score, x) ≈ slope rtol = 1.0e-5
            end
        end
    end
end

@testitem "the step laws of a longer tree are inferred" begin
    using ComposedDistributions, Distributions, Test

    after = parallel(
        :b => LogNormal(1.0, 0.5), :c => LogNormal(1.1, 0.5),
        :d => shared(:tie, Gamma(2.0)), :e => LogNormal(1.3, 0.5)
    )
    tree = sequential(:a => LogNormal(0.9, 0.5), :after => after)
    laws = @inferred ComposedDistributions._step_laws(tree)
    @test laws == (
        LogNormal(0.9, 0.5), LogNormal(1.0, 0.5), LogNormal(1.1, 0.5),
        Gamma(2.0), LogNormal(1.3, 0.5),
    )
end

@testitem "what a tree that splits later cannot score is an error" begin
    using ComposedDistributions, Distributions, ForwardDiff, Test
    using ComposedDistributions: group_records

    tree(first) = sequential(
        :onset_admit => first,
        :after => parallel(:test => LogNormal(0.2, 0.6), :death => Gamma(2.0))
    )
    row = (onset = 0.0, admit = 3.0, test = 4.0, death = 9.0, interval = 1.0)
    good = tree(Gamma(2.0, 2.0))
    # One record alone.
    @test_throws "group_records" logpdf(good, row)
    # Each record that cannot be scored is named, with why.
    exact = Base.structdiff(row, (; interval = 1.0))
    others = [
        exact => "record 2 cannot be, as its dates are not all windows",
        (; row..., admit = 3.5) => "a whole number of them apart",
        (; row..., onset = missing) => "its first date is missing",
        (; row..., death = missing, obs_time = Inf) => "is infinite",
        (; row..., death = missing, obs_time = 4.5) => "the window of :test",
        (; row..., interval = 0.5) => "known to 0.5, and others to 1.0",
    ]
    for (other, why) in others
        @test_throws why group_records(good, [row, other, row])
    end
    # The commonest width is the one the others are held to.
    weekly = (; map(x -> 7x, row)..., interval = 7.0)
    @test_throws "record 1 cannot be, as its dates are known to 7.0" begin
        group_records(good, [weekly, row, row])
    end
    # A step that the points in a day do not see.
    unset = uncertain(Gamma(2.0, 2.0); alpha = LogNormal(0.7, 0.2))
    steps = [
        Poisson(3.0) => "takes whole values", Normal(3.0, 1.0) => "negative",
        unset => "still to be set", LogNormal(1.0, 0.03) => "too narrow",
        MixtureModel([Gamma(2.0), LogNormal(1.0, 0.01)]) => "too narrow",
        Gamma(0.03, 9.0) => "too narrow",
        truncated(Gamma(2.0); upper = 8.3) => "through a window",
        1.0 + Gamma(0.2, 2.0) => "infinite at a time other than zero",
    ]
    for (first, why) in steps
        groups = group_records(tree(first), [row])
        @test_throws why logpdf(tree(first), groups)
        # Records can be grouped by a tree still to be fitted.
        @test logpdf(good, groups) == logpdf(good, group_records(good, [row]))
    end
    @test logpdf(good, group_records(good, [row][1:0])) == 0
    # A date that is being fitted.
    fitted(day) = logpdf(good, group_records(good, [(; row..., admit = day)]))
    @test_throws "windows of one width" ForwardDiff.derivative(fitted, 3.0)
    # An event before the one it follows cannot happen.
    early = (; row..., test = 1.0)
    @test logpdf(good, group_records(good, [early])) == -Inf
    @test_throws "obs_time" group_records(good, [(; row..., obs_time = 5.0)])
end

@testitem "a chain is scored from a plan only where its points see" begin
    using ComposedDistributions, Distributions, Random, Test
    using ComposedDistributions: _plan_gap, group_records

    # Distinct records of dates known to `width`, with the admission `day` days
    # after onset or one more.
    function dated(width, day)
        rng = Xoshiro(2)
        rows = map(1:200) do i
            admit = day + rand(rng, 0:1)
            death = i % 3 == 0 ? missing : width * (admit + rand(rng, 0:5))
            follow_up = width * (admit + rand(rng, 6:12))
            (
                onset = 0.0, admit = width * admit, death,
                interval = width, obs_time = follow_up,
            )
        end
        return unique(rows)[1:24]
    end
    # A mean of `m` and a standard deviation of `s`.
    delay(m, s) = Gamma((m / s)^2, s^2 / m)
    chain(first, width) = sequential(
        :onset_admit => first, :admit_death => LogNormal(log(2width), 0.5)
    )
    for width in (0.1, 1.0, 3.0, 7.0), sd in (0.01, 0.05, 0.3, 1.0, 5.0)
        s, mean, cut = sd * width, 2.4width, 6width
        laws = [
            delay(mean, s) => 0.15, truncated(delay(mean, s); upper = cut) =>
                0.15, truncated(delay(mean, s); upper = 1.07cut) => Inf,
        ]
        rows = dated(width, 2)
        for (law, least) in laws
            tree = chain(law, width)
            groups = group_records(tree, rows)
            @test groups.days !== nothing
            @test (_plan_gap(law, width) === nothing) == (sd > least)
            alone = sum(r -> logpdf(tree, r), rows)
            @test logpdf(tree, groups) ≈ alone atol = 1.0e-6 * length(rows)
        end
    end

    # A shift of a whole week and a cut after two, in weekly dates.
    for (law, day) in (
            7.0 + Gamma(2.0, 4.0) => 1,
            truncated(LogNormal(2.0, 0.5); upper = 14.0) => 1,
        )
        rows, tree = dated(7.0, day), chain(law, 7.0)
        @test _plan_gap(law, 7.0) === nothing
        @test logpdf(tree, group_records(tree, rows)) ≈
            sum(r -> logpdf(tree, r), rows) atol = 1.0e-6 * length(rows)
    end

    # A follow-up that ends within the day of the last event is scored beside
    # the plan.
    rows = dated(1.0, 2)
    ends = (onset = 0.0, admit = 2.0, death = missing, interval = 1.0)
    rows = [rows; (; ends..., obs_time = 2.3)]
    tree = chain(delay(2.4, 1.0), 1.0)
    groups = group_records(tree, rows)
    @test sum(g -> sum(g.counts), groups.groups) == 1
    @test logpdf(tree, groups) ≈ sum(r -> logpdf(tree, r), rows) atol = 1.0e-5
end
