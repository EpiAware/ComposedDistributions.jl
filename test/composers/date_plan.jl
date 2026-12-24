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
    half = [0.0; 0.5 .* 0.5 .^ (14:-1:0)]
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
                    lo = max(day, u)
                    cuts = [lo; filter(z -> lo < z < day + 1, u .+ jumps)]
                    over([cuts; day + 1.0]) do v
                        pdf(first, v - u) * after(test, tested, v) *
                            after(death, died, v)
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
        (5, 6, 12), (m, 7, 9), (4, m, 12), (m, m, 9), (0, 0, 1), (2, 2, 2),
        (6, 7, 9), (7, 9, 9),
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
    # A jump part of the way through a day is right to about 0.001.
    laws = (truncated(LogNormal(1.5, 0.5); upper = 8.3), plain...)
    row = (onset = 0.0, admit = 8, test = 9, death = 12, interval = 1.0)
    plan = group_records(tree(laws), [(; row..., obs_time = 60.0)])
    @test logpdf(tree(laws), plan) ≈ direct(laws..., (8, 9, 12), [8.3]) atol =
        1.0e-3
end
