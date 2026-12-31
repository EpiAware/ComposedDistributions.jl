@testitem "dates scored from a plan match a direct integral" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: RecordGroups, _day_records, _planned_records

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
    # Onset on day 0, an admission `first` after it with a death `death` after
    # that, and a test `test` after the onset. `jumps` are where the density of
    # `first` does.
    function direct((first, death, test), (admit, died, tested), jumps)
        after(d, day, v) = day === missing ? ccdf(d, 60 - v) :
            cdf(d, day + 1 - v) - cdf(d, day - v)
        days = admit === missing ? (0:died) : (admit:admit)
        return log(
            over([0.0; 1.0]) do u
                after(test, tested, u) * sum(days) do day
                    # Over the time since onset, which can be close to zero.
                    lo, hi = max(day - u, 0.0), day + 1 - u
                    over([lo; filter(z -> lo < z < hi, jumps); hi]) do t
                        pdf(first, t) * after(death, died, u + t)
                    end
                end
            end
        )
    end
    tree(laws) = parallel(
        :path => sequential(:onset_admit => laws[1], :admit_death => laws[2]),
        :onset_test => laws[3]
    )
    m = missing
    plain = LogNormal(2.0, 0.45), LogNormal(1.3, 0.5)
    peaks = MixtureModel([Gamma(9.0, 0.2), Gamma(60.0, 0.2)], [0.6, 0.4])
    wide = MixtureModel([LogNormal(1.5, 0.5), Uniform(0.0, 7.0)], [0.7, 0.3])
    steps = [
        (LogNormal(1.5, 0.5), plain...) => Float64[],
        # A shape below one, for a step and for the one after.
        (Gamma(0.5, 4.0), plain...) => Float64[],
        (Gamma(2.0, 2.0), Gamma(0.7, 3.0), plain[2]) => Float64[],
        (peaks, plain...) => Float64[],
        # A date that may be wrong.
        (wide, plain...) => [7.0],
        (truncated(LogNormal(1.5, 0.5); upper = 8.0), plain...) => [8.0],
        (2.0 + Gamma(1.3, 2.0), plain...) => [2.0],
        (shared(:tie, Exponential(4.0)), plain...) => Float64[],
    ]
    # Dates apart, with one or two missing, on one day, and beside a jump.
    lists = [(m, 7, 9), (4, m, m), (0, 0, 1), (2, 2, 2), (6, 7, 9), (7, 9, m)]
    for (laws, jumps) in steps, days in lists
        row = (
            onset = 0.0, admit = days[1], death = days[2], test = days[3],
            interval = 1.0, obs_time = 60.0,
        )
        found = _day_records(tree(laws), [row], [1])
        groups = RecordGroups((), _planned_records(found, ()))
        score = logpdf(tree(laws), groups)
        exact = direct(laws, days, jumps)
        # A shift of two days makes some impossible, and dates on one day are
        # very unlikely.
        atol = days == (0, 0, 1) ? 1.0e-5 : 1.0e-6
        @test score == exact || isapprox(score, exact; atol)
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

    # A record with an exact time is scored beside the plan, and one whose dates
    # are ranges of days in it.
    exact = [(onset = 0.0, admit = 2.5, test = 4.0, death = 7.5)]
    wide = [(; r..., interval = 2.0) for r in many[1:2]]
    mixed = [many; exact; wide]
    groups = group_records(chain(x), mixed)
    @test sum(g -> sum(g.counts), groups.groups) == 1
    @test logpdf(chain(x), groups) ≈ alone(mixed)(x) atol = 1.0e-4
end

@testitem "dates that are ranges of days are scored from a plan" begin
    using ComposedDistributions, Distributions, ForwardDiff, Random, Test
    using ComposedDistributions: group_records

    chain(x) = sequential(
        :onset_admit => LogNormal(x[1], x[2]), :admit_death => Gamma(x[3], 1.5)
    )
    split(x) = sequential(
        :onset_admit => LogNormal(x[1], x[2]), :after => parallel(
            :test => Gamma(x[3], 0.7), :death => LogNormal(1.5, 0.5)
        )
    )
    x = [1.5, 0.5, 2.0]
    # A window of 1 to 7 days around each date, with some dates missing, one
    # with no upper end and one that starts before that of the event before.
    function ranges(tree, unit)
        rng, names = Xoshiro(4), event_names(tree)
        return map(1:40) do i
            days = [0; cumsum(rand(rng, 0:6, length(names) - 1))]
            fields = Pair{Symbol, Any}[]
            for (k, e) in enumerate(names)
                from = days[k] - rand(rng, 0:2)
                gone = k > 1 && (i + k) % 6 == 0
                open = k == length(names) && i % 7 == 0
                to = open ? Inf : unit * (from + rand(rng, 1:7))
                push!(
                    fields, Symbol(e, :_lower) => gone ? missing : unit * from,
                    Symbol(e, :_upper) => gone ? missing : to
                )
            end
            return (; fields..., obs_time = unit * 28.0)
        end
    end
    for tree in (chain, split), unit in (1.0, 0.1)
        rows = ranges(tree(x), unit)
        scaled = [x[1] + log(unit), x[2], x[3]]
        groups = group_records(tree(scaled), rows)
        @test isempty(groups.groups)
        together(y) = logpdf(tree(y), groups)
        alone(y) = sum(r -> logpdf(tree(y), r), rows)
        @test together(scaled) ≈ alone(scaled) atol = 1.0e-6 * length(rows)
        @test ForwardDiff.gradient(together, scaled) ≈
            ForwardDiff.gradient(alone, scaled) rtol = 1.0e-5
    end

    # A range that cannot be, as the admission is over before the onset starts.
    wrong = (
        onset_lower = 5.0, onset_upper = 7.0, admit_lower = 1.0,
        admit_upper = 4.0, death_lower = 9.0, death_upper = 10.0,
        obs_time = 28.0,
    )
    rows = [ranges(chain(x), 1.0); wrong]
    @test logpdf(chain(x), group_records(chain(x), rows)) == -Inf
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
            @test all(found.held)
            plan = _planned_records(found, ()).plan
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

    tree = parallel(
        :path => sequential(
            :start_a => LogNormal(0.9, 0.5), :a_b => LogNormal(1.0, 0.5)
        ),
        :start_c => LogNormal(1.1, 0.5), :start_d => shared(:tie, Gamma(2.0)),
        :start_e => LogNormal(1.3, 0.5)
    )
    laws = @inferred ComposedDistributions._step_laws(tree)
    @test laws == (
        LogNormal(0.9, 0.5), LogNormal(1.0, 0.5), LogNormal(1.1, 0.5),
        Gamma(2.0), LogNormal(1.3, 0.5),
    )
end

@testitem "a plan agrees for a tree that splits after a later event" begin
    using ComposedDistributions, Distributions, ForwardDiff, Test

    tree(x) = sequential(
        :onset_admit => LogNormal(x[1], x[2]),
        :after => parallel(
            :test => LogNormal(0.2, 0.6),
            :path => sequential(:icu => Gamma(x[3]), :death => Gamma(3.0))
        )
    )
    rows = [
        (;
            onset = 0.0, admit = a % 3 == 0 ? missing : a, test = a + 1,
            icu = d == 1 ? missing : a + 1, death = d == 2 ? missing : a + d,
            interval = 1.0, obs_time = 20.0,
        ) for a in 1:8 for d in 1:4
    ]
    x = [1.5, 0.5, 2.0]
    groups = ComposedDistributions.group_records(tree(x), rows)
    @test groups.days !== nothing
    grouped(x) = logpdf(tree(x), groups)
    alone(x) = sum(row -> logpdf(tree(x), row), rows)
    # The last is too narrow for the plan.
    for x in (x, [1.2, 0.8, 0.7], [1.5, 0.03, 2.0])
        @test grouped(x) ≈ alone(x) atol = 1.0e-5
        @test ForwardDiff.gradient(grouped, x) ≈
            ForwardDiff.gradient(alone, x) rtol = 1.0e-4
    end
end

@testitem "a branch from another event is an error in a plan too" begin
    using ComposedDistributions, Distributions, Test

    tree = parallel(:onset_admit => Gamma(2.0), :admit_death => Gamma(3.0))
    rows = [
        (onset = 0.0, admit = a, death = a + d, interval = 1.0)
            for a in 1.0:5.0 for d in 0.0:4.0
    ]
    groups = ComposedDistributions.group_records(tree, rows)
    @test_throws "starts at another event" logpdf(tree, groups)
end

@testitem "a chain is scored from a plan only where its points see" begin
    using ComposedDistributions, Distributions, ModifiedDistributions
    using Random, Test
    using ComposedDistributions: _is_resolved, group_records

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
            @test _is_resolved(law, width) == (sd > least)
            alone = sum(r -> logpdf(tree, r), rows)
            @test logpdf(tree, groups) ≈ alone atol = 1.0e-6 * length(rows)
        end
    end

    # Laws that are whole-valued, can be negative, are still to be set, have a
    # narrow part, have most of their mass at once, or are infinite after zero.
    narrow = MixtureModel([LogNormal(1.0, 0.5), LogNormal(1.0, 0.01)])
    others = (
        Poisson(3.0), Normal(3.0, 1.0),
        uncertain(Gamma(2.0, 2.0); alpha = LogNormal(0.7, 0.2)),
        narrow, truncated(narrow; upper = 30.0), affine(narrow; scale = 2.0),
        thin(narrow, 0.5), Gamma(0.03, 9.0), 1.0 + Gamma(0.2, 2.0),
        10 * Beta(2.0, 0.3), truncated(Laplace(4.5, 0.3); lower = 0.0),
    )
    laws = map(ComposedDistributions._as_numbers, others)
    @test !any(law -> _is_resolved(law, 1.0), laws)
    # They score as they do one at a time, with no `NaN`.
    daily = dated(1.0, 2)
    for law in others[4:end]
        tree = chain(law, 1.0)
        @test logpdf(tree, group_records(tree, daily)) ≈
            sum(r -> logpdf(tree, r), daily) rtol = 1.0e-12
    end
    # A user's own law can be one that a plan takes.
    beta = 10 * Beta(2.0, 3.0)
    @test !_is_resolved(beta, 1.0)
    ComposedDistributions.density_scale(d::typeof(beta)) = std(d)
    @test _is_resolved(beta, 1.0)

    # A shift of a whole week and a cut after two, in weekly dates.
    for (law, day) in (
            7.0 + Gamma(2.0, 4.0) => 1,
            truncated(LogNormal(2.0, 0.5); upper = 14.0) => 1,
        )
        rows, tree = dated(7.0, day), chain(law, 7.0)
        @test _is_resolved(law, 7.0)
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
