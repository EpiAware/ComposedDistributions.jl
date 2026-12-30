@testsnippet ClosedGroupSetup begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: closed_group, component_names
    using Statistics: mean, std

    # A law whose hazard is `k` times the density of `g`: a pair rate of
    # R g(u) / N, as for a branching process with mean R and generation time
    # g in a group of N.
    struct ScaledHazard{D} <: ContinuousUnivariateDistribution
        g::D
        k::Float64
    end
    Distributions.logccdf(d::ScaledHazard, u::Real) = -d.k * cdf(d.g, u)
    Distributions.logpdf(d::ScaledHazard, u::Real) =
        log(d.k * pdf(d.g, u)) + logccdf(d, u)

    # An independent score, event by event: between events nothing changes,
    # so each rate is integrated by its cumulative hazard, and each event adds
    # the log of its rate.
    function walk(d, x)
        names = (:susceptible, :birth, component_names(d.course)...)
        laws = d.course.components
        outs, ways = keys(d.exits), values(d.exits)
        n, T = length(x.start), x.obs_time
        code(s) = s in outs ? -findfirst(==(s), outs) :
            findfirst(==(s), names) - 1
        st = [code(s.state) for s in x.start]
        # The factor on the pair rate from each person, by their type.
        pt = d.by_type === nothing ? ones(n) :
            [d.by_type.passes_on[s.type] for s in x.start]
        gr = [s.group for s in x.start]
        began = zeros(n)
        H(u, law = d.pair) = u > 0 ? -logccdf(law, u) : 0.0
        h(u, law = d.pair) = exp(logpdf(law, u) - logccdf(law, u))
        # The date factor, and the stretches from `a` to `b` between breaks.
        cuts = d.by_date === nothing ? Float64[] : d.by_date.breaks
        f(t) = d.by_date === nothing ? 1.0 :
            d.by_date.multipliers[count(<=(t), cuts) + 1]
        function stretches(a, b)
            inside = filter(c -> a < c < b, cuts)
            return zip([a; inside], [inside; b])
        end
        function quiet(a, b)
            r = 0.0
            for i in 1:n
                r -= d.moves[gr[i], gr[i]] * (b - a)
                st[i] == 0 || continue
                for e in ways
                    r += H(b - began[i], e) - H(a - began[i], e)
                end
                for j in 1:n
                    g = d.groups[gr[i], gr[j]] * pt[j]
                    (j != i && st[j] == d.passing && g > 0) || continue
                    for (z, y) in stretches(a, b)
                        f(z) > 0 || continue
                        r += g * f(z) * (H(y - began[j]) - H(z - began[j]))
                    end
                end
            end
            return r
        end
        L, now = 0.0, 0.0
        for e in sort(x.events; by = e -> e.time)
            L -= quiet(now, e.time)
            now, i = e.time, e.id
            if e.event == :moved
                L += log(d.moves[e.group, gr[i]])
                gr[i] = e.group
                continue
            end
            if e.event in outs
                k = findfirst(==(e.event), outs)
                L += log(h(now - began[i], ways[k]))
                st[i] = -k
                continue
            end
            if st[i] == 0
                L += log(
                    sum(
                        d.groups[gr[i], gr[j]] * pt[j] * f(now) *
                            h(now - began[j])
                            for j in 1:n if j != i && st[j] == d.passing;
                        init = 0.0
                    )
                )
            else
                L += logpdf(laws[st[i]], now - began[i])
            end
            st[i] = st[i] == length(laws) && d.returns ? 0 : st[i] + 1
            began[i] = now
        end
        L -= quiet(now, T)
        for i in 1:n
            1 <= st[i] <= length(laws) &&
                (L += logccdf(laws[st[i]], T - began[i]))
        end
        return L
    end

    # Waning immunity, a contact interval that depends on time since a
    # person became infectious, two groups that meet a little, and moves.
    course = sequential(
        :infectious => Gamma(2.0, 1.0), :recovered => Gamma(2.0, 1.5),
        :waned => Gamma(2.0, 0.8)
    )
    law(
        a = 2.0, θ = 2.0, mv = 0.2;
        by_date = nothing, exits = (), by_type = nothing
    ) = closed_group(
        Gamma(a, θ), course, during(:infectious); returns = true,
        groups = [1.0 0.3; 0.2 0.8], moves = [-mv 0.1; mv -0.1], by_date,
        exits, by_type
    )
    # Two ways out of susceptible: vaccination at a constant rate, and leaving
    # the group after a while.
    exits = (:vaccinated => Exponential(8.0), :left => Gamma(3.0, 2.0))
    # Contact falls to 0.4 of usual from day 2 to day 4, and to none after 5.
    by_date = (breaks = [2.0, 4.0, 5.0], multipliers = [1.0, 0.4, 1.5, 0.0])
    start = [
        (state = i <= 2 ? :infectious : :susceptible, group = isodd(i) ? 1 : 2)
            for i in 1:8
    ]
    # The same people with a type each: every third person passes it on at
    # three times the rate of the others.
    by_type = (; passes_on = [1.0, 3.0])
    typed = [(; s..., type = i % 3 == 0 ? 2 : 1) for (i, s) in enumerate(start)]
end

@testitem "closed_group: a group by hand" setup = [ClosedGroupSetup] begin
    # Five people, one infectious at 0 and nobody recovers. Pair rate
    # R g(u) / N with R = 2 and a Gamma(2, 2) generation time; people are
    # caught at 2.1, 3.0 and 6.5, and the group is followed to day 9. The
    # score for "one of the others" is -5.824315757095839; for the people
    # named, take off log(4 * 3 * 2).
    d = closed_group(
        ScaledHazard(Gamma(2.0, 2.0), 2 / 5),
        sequential(:recovered => Dirac(Inf)), during(:birth);
        returns = false
    )
    start = [(state = i == 1 ? :birth : :susceptible, group = 1) for i in 1:5]
    events = [
        (time = t, id = i, event = :birth, group = 1)
            for (t, i) in ((2.1, 2), (3.0, 3), (6.5, 4))
    ]
    x = (; start, events, obs_time = 9.0)
    @test logpdf(d, x) ≈ -5.824315757095839 - log(24) atol = 1.0e-12
end

@testitem "closed_group: the pair score is the event by event score" setup = [
    ClosedGroupSetup,
] begin
    d = law()
    for k in 1:200
        x = rand(Xoshiro(k), d; start, obs_time = 6.0)
        @test logpdf(d, x) ≈ walk(d, x) atol = 1.0e-10
    end
    # People who come back and are caught again, and moves, both occur.
    xs = [rand(Xoshiro(k), d; start, obs_time = 6.0) for k in 1:200]
    @test any(x -> any(e -> e.event == :waned, x.events), xs)
    @test any(x -> any(e -> e.event == :moved, x.events), xs)
end

@testitem "closed_group: draws and scores agree" setup = [
    ClosedGroupSetup,
] begin
    # Draws from one law, weighted by the ratio of two laws' scores, average
    # to one.
    d0, d1 = law(), law(2.2, 1.9, 0.25)
    w = map(1:4000) do k
        x = rand(Xoshiro(k), d0; start, obs_time = 6.0)
        exp(logpdf(d1, x) - logpdf(d0, x))
    end
    @test abs(mean(w) - 1) < 4 * std(w) / sqrt(length(w))
end

@testitem "closed_group: a course that ends" setup = [ClosedGroupSetup] begin
    d = closed_group(
        Exponential(3.0), sequential(
            :infectious => Gamma(2.0, 1.0),
            :recovered => Gamma(2.0, 2.0)
        ), during(:infectious);
        returns = false
    )
    s = [(state = i == 1 ? :infectious : :susceptible, group = 1) for i in 1:5]
    for k in 1:50
        x = rand(Xoshiro(k), d; start = s, obs_time = 12.0)
        @test logpdf(d, x) ≈ walk(d, x) atol = 1.0e-10
        # Nobody is caught twice.
        caught = [e.id for e in x.events if e.event == :birth]
        @test allunique(caught)
    end
end

@testitem "closed_group: gradients" setup = [ClosedGroupSetup] begin
    using ForwardDiff
    x = rand(Xoshiro(3), law(); start, obs_time = 6.0)
    f(θ) = logpdf(law(θ[1], θ[2], θ[3]), x)
    θ = [2.0, 2.0, 0.2]
    g = ForwardDiff.gradient(f, θ)
    fd = map(1:3) do k
        e = zeros(3)
        e[k] = 1.0e-6
        (f(θ + e) - f(θ - e)) / 2.0e-6
    end
    @test g ≈ fd rtol = 1.0e-5
end

@testitem "closed_group: clear errors" setup = [ClosedGroupSetup] begin
    d = law()
    x = rand(Xoshiro(1), d; start, obs_time = 6.0)
    # A `sequential` tree of delays, with a stay given by `during`.
    @test_throws ArgumentError closed_group(
        Gamma(), Gamma(), during(:a); returns = true
    )
    @test_throws ArgumentError closed_group(
        Gamma(), course, during(:typo); returns = true
    )
    # The error lists the events of the course in order.
    msg = try
        closed_group(Gamma(), course, during(:typo))
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin(
        "The events in order are :birth, :infectious, :recovered, :waned", msg
    )
    # The stay is one stay of the course, and one comes after its start.
    @test_throws "runs over 2 stays" closed_group(
        Gamma(), course, during(:birth; until = :recovered)
    )
    @test_throws ArgumentError closed_group(Gamma(), course, during(:waned))
    @test closed_group(
        Gamma(), course, during(:infectious; until = :recovered)
    ).passing == 2
    # The stay is given as `during(from)`.
    @test_throws "during(:infectious)" closed_group(Gamma(), course)
    @test_throws "during(:infectious)" closed_group(Gamma(), course, :birth)
    # `:birth` is the stay that starts when a person is caught.
    @test closed_group(Gamma(), course, during(:birth)).passing == 1
    @test !closed_group(Gamma(), course, during(:infectious)).returns
    @test_throws ArgumentError closed_group(
        Gamma(), course, during(:susceptible); returns = true
    )
    @test_throws ArgumentError closed_group(
        Gamma(), course, during(:infectious); returns = true,
        groups = [1.0 0.0], moves = nothing
    )
    @test_throws ArgumentError closed_group(
        Gamma(), course, during(:infectious); returns = true,
        groups = [1.0 0.0; 0.0 1.0], moves = [0.1 0.1; 0.1 0.1]
    )
    # An event that is not seen.
    unseen = [(; e..., time = missing) for e in x.events]
    missing_time = (; x..., events = unseen)
    isempty(x.events) || @test_throws ArgumentError logpdf(d, missing_time)
    # Someone caught with nobody passing it on.
    lone = [(state = :susceptible, group = 1) for _ in 1:3]
    outside = (;
        start = lone, obs_time = 5.0,
        events = [(time = 1.0, id = 1, event = :birth, group = 1)],
    )
    @test_throws ArgumentError logpdf(d, outside)
    # An event out of order.
    wrong = (;
        start, obs_time = 5.0,
        events = [(time = 1.0, id = 3, event = :recovered, group = 1)],
    )
    @test_throws ArgumentError logpdf(d, wrong)
end

@testitem "closed_group: a large group is a branching process" setup = [
    ClosedGroupSetup,
] begin
    # With a pair rate of R g(u) / N, a few cases in a large group are the
    # branching process with Poisson(R) offspring and generation time g, seen
    # by its births, summed over who caught whom. The closed group names who
    # is caught, so add the log of how many could have been at each catch.
    R, g, T = 1.5, Gamma(2.0, 2.0), 9.0
    times = [0.0, 2.1, 3.0, 6.5]
    function branching_score()
        b = branching(Poisson(R), g)
        scores = Float64[]
        for p3 in 1:2, p4 in 1:3
            parent = [0, 1, p3, p4]
            generation = zeros(Int, 4)
            for i in 2:4
                generation[i] = generation[parent[i]] + 1
            end
            individuals = [
                (
                    id = i, parent = i == 1 ? missing : parent[i],
                    generation = generation[i], birth_time = times[i],
                    n_children = count(==(i), parent), open = true,
                    course = nothing,
                ) for i in 1:4
            ]
            children = [
                (
                    parent = parent[i], child = i, outcome = :birth,
                    time = times[i] - times[parent[i]],
                ) for i in 2:4
            ]
            tree = (; individuals, children, obs_time = T, observed = :births)
            push!(scores, logpdf(b, tree))
        end
        top = maximum(scores)
        return top + log(sum(exp.(scores .- top)))
    end
    function closed_score(N)
        d = closed_group(
            ScaledHazard(g, R / N), sequential(:recovered => Dirac(Inf)),
            during(:birth); returns = false
        )
        start = [
            (state = i == 1 ? :birth : :susceptible, group = 1) for i in 1:N
        ]
        events = [
            (time = times[i], id = i, event = :birth, group = 1)
                for i in 2:4
        ]
        x = (; start, events, obs_time = T)
        # Who was caught among those who could have been.
        return logpdf(d, x) + sum(log(N - k) for k in 1:3)
    end
    target = branching_score()
    gaps = [abs(closed_score(N) - target) for N in (1_000, 10_000, 100_000)]
    @test gaps[3] < 1.0e-3
    # The gap shrinks as one over the size of the group.
    @test 8 < gaps[1] / gaps[2] < 12
    @test 8 < gaps[2] / gaps[3] < 12
end

@testitem "closed_group: a catch the parameters make impossible" setup = [
    ClosedGroupSetup,
] begin
    forever = sequential(:recovered => Dirac(Inf))
    # Person 1 passes it on from time 0 in group 1, and person 2, in group 2,
    # is caught at 1.
    start = [(state = :birth, group = 1), (state = :susceptible, group = 2)]
    caught = (;
        start, obs_time = 4.0,
        events = [(time = 1.0, id = 2, event = :birth, group = 2)],
    )
    # The groups do not meet, by a fitted entry at zero: impossible, not an
    # error.
    apart = closed_group(
        Exponential(2.0), forever, during(:birth);
        groups = [1.0 0.0; 0.0 1.0]
    )
    @test logpdf(apart, caught) == -Inf
    # A contact law that starts later.
    late = closed_group(
        2.0 + Exponential(1.0), forever, during(:birth);
        groups = [1.0 1.0; 1.0 1.0]
    )
    @test logpdf(late, caught) == -Inf
    # Someone caught with nobody passing it on at that time is still an error.
    nobody = (;
        start = [(state = :susceptible, group = 1) for _ in 1:2],
        obs_time = 4.0,
        events = [(time = 1.0, id = 2, event = :birth, group = 1)],
    )
    @test_throws ArgumentError logpdf(late, nobody)
end

@testitem "closed_group: a contact law with an end" setup = [
    ClosedGroupSetup,
] begin
    # Every contact happens within 5 of the start of the stay that passes it
    # on, so someone who can be caught throughout is caught by then.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(Uniform(0.0, 5.0), forever, during(:birth))
    start = [(state = :birth, group = 1), (state = :susceptible, group = 1)]
    missed = (; start, obs_time = 6.0, events = [])
    @test logpdf(d, missed) == -Inf
    @test logpdf(d, (; start, obs_time = 4.0, events = [])) ≈ log(1 / 5)
    caught = (;
        start, obs_time = 6.0,
        events = [(time = 3.0, id = 2, event = :birth, group = 1)],
    )
    # Caught at 3: the contact interval's density there.
    @test logpdf(d, caught) ≈ logpdf(Uniform(0.0, 5.0), 3.0)
    # Someone who can be caught only after the end meets no contact.
    course = sequential(:waned => Dirac(5.5))
    back = closed_group(
        Uniform(0.0, 5.0), course, during(:birth);
        returns = true
    )
    both = [(state = :birth, group = 1), (state = :birth, group = 1)]
    late = (;
        start = both, obs_time = 8.0,
        events = [
            (time = 5.5, id = 1, event = :waned, group = 1),
            (time = 5.5, id = 2, event = :waned, group = 1),
        ],
    )
    @test isfinite(logpdf(back, late))
    # Draws: nobody is left uncaught past the end, and every score is finite.
    many = [(state = i == 1 ? :birth : :susceptible, group = 1) for i in 1:6]
    for k in 1:50
        x = rand(Xoshiro(k), d; start = many, obs_time = 12.0)
        @test count(e -> e.event == :birth, x.events) == 5
        @test isfinite(logpdf(d, x))
    end
end

@testitem "closed_group: map_params reaches groups and moves" setup = [
    ClosedGroupSetup,
] begin
    d = law()
    twice = ComposedDistributions.map_params(x -> 2x, d)
    @test twice.groups == 2 .* d.groups
    @test twice.moves == 2 .* d.moves
    @test twice.pair == Gamma(4.0, 4.0)
end

@testitem "closed_group: a factor by date, by hand" setup = [
    ClosedGroupSetup,
] begin
    # One person passing it on from time 0 at a constant rate of 1 / 2, and
    # one who can be caught. The factor is 1 to day 2 and 0.5 after.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(
        Exponential(2.0), forever, during(:birth);
        by_date = (breaks = [2.0], multipliers = [1.0, 0.5])
    )
    start = [(state = :birth, group = 1), (state = :susceptible, group = 1)]
    caught = (;
        start, obs_time = 4.0,
        events = [(time = 3.0, id = 2, event = :birth, group = 1)],
    )
    @test logpdf(d, caught) ≈ -(2 * 0.5 + 0.5 * 0.5) + log(0.5 * 0.5)
    @test logpdf(d, (; start, obs_time = 4.0, events = [])) ≈
        -(2 * 0.5 + 0.5 * 2 * 0.5)
    # A factor of one throughout is no factor, and a constant factor is a
    # pair rate that many times as high.
    plain = closed_group(Exponential(2.0), forever, during(:birth))
    flat = closed_group(
        Exponential(2.0), forever, during(:birth);
        by_date = (breaks = [1.0, 2.5], multipliers = [1.0, 1.0, 1.0])
    )
    @test logpdf(flat, caught) ≈ logpdf(plain, caught)
    twice = closed_group(
        Exponential(2.0), forever, during(:birth);
        by_date = (breaks = Float64[], multipliers = [2.0])
    )
    @test logpdf(twice, caught) ≈
        logpdf(closed_group(Exponential(1.0), forever, during(:birth)), caught)
end

@testitem "closed_group: a factor by date is the event by event score" setup = [
    ClosedGroupSetup,
] begin
    d = law(; by_date)
    for k in 1:200
        x = rand(Xoshiro(k), d; start, obs_time = 6.0)
        @test logpdf(d, x) ≈ walk(d, x) atol = 1.0e-10
        # Nobody is caught while the factor is zero.
        @test all(e -> e.event != :birth || e.time < 5.0, x.events)
    end
    # Draws from one law, weighted by the ratio of the scores of a law with
    # other factors, average to one.
    other = (breaks = [2.0, 4.0, 5.0], multipliers = [1.2, 0.6, 1.0, 0.0])
    d1 = law(; by_date = other)
    w = map(1:4000) do k
        x = rand(Xoshiro(k), d; start, obs_time = 6.0)
        exp(logpdf(d1, x) - logpdf(d, x))
    end
    @test abs(mean(w) - 1) < 4 * std(w) / sqrt(length(w))
end

@testitem "closed_group: a factor by date and a contact law that ends" setup = [
    ClosedGroupSetup,
] begin
    # No contact up to day 6 spends none of a contact law that ends at 5, so
    # someone not caught by then is no surprise.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(
        Uniform(0.0, 5.0), forever, during(:birth);
        by_date = (breaks = [6.0], multipliers = [0.0, 1.0])
    )
    start = [(state = :birth, group = 1), (state = :susceptible, group = 1)]
    @test logpdf(d, (; start, obs_time = 6.0, events = [])) == 0
    caught = (;
        start, obs_time = 6.0,
        events = [(time = 3.0, id = 2, event = :birth, group = 1)],
    )
    @test logpdf(d, caught) == -Inf
    draws = [rand(Xoshiro(k), d; start, obs_time = 6.0) for k in 1:20]
    @test all(x -> isempty(x.events), draws)
end

@testitem "closed_group: gradients through a factor by date" setup = [
    ClosedGroupSetup,
] begin
    using ForwardDiff
    x = rand(Xoshiro(3), law(; by_date); start, obs_time = 6.0)
    f(m) = logpdf(
        law(; by_date = (breaks = by_date.breaks, multipliers = m)), x
    )
    m = [1.0, 0.4, 1.5, 0.5]
    g = ForwardDiff.gradient(f, m)
    fd = map(1:4) do k
        e = zeros(4)
        e[k] = 1.0e-6
        (f(m + e) - f(m - e)) / 2.0e-6
    end
    @test g ≈ fd rtol = 1.0e-5
    # map_params reaches the multipliers and not the breaks.
    twice = ComposedDistributions.map_params(x -> 2x, law(; by_date))
    @test twice.by_date.multipliers == 2 .* by_date.multipliers
    @test twice.by_date.breaks == by_date.breaks
end

@testitem "closed_group: a factor by date, clear errors" setup = [
    ClosedGroupSetup,
] begin
    bad(by_date) = closed_group(Gamma(), course, during(:infectious); by_date)
    @test_throws "one more multiplier than break" bad(
        (breaks = [1.0], multipliers = [1.0])
    )
    @test_throws "increasing order" bad(
        (breaks = [2.0, 1.0], multipliers = [1.0, 1.0, 1.0])
    )
    @test_throws "not negative" bad(
        (breaks = [1.0], multipliers = [1.0, -1.0])
    )
    @test_throws "(; breaks, multipliers)" bad([1.0, 2.0])
end

@testitem "closed_group: an exit, by hand" setup = [ClosedGroupSetup] begin
    # One person passing it on from time 0 at a constant rate of 1 / 2, and
    # one who can be caught, or vaccinated at a constant rate of 1 / 4.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(
        Exponential(2.0), forever, during(:birth);
        exits = :vaccinated => Exponential(4.0)
    )
    start = [(state = :birth, group = 1), (state = :susceptible, group = 1)]
    row(event) = [(time = 3.0, id = 2, event, group = 1)]
    @test logpdf(d, (; start, obs_time = 4.0, events = row(:vaccinated))) ≈
        -3 * (0.5 + 0.25) + log(0.25)
    @test logpdf(d, (; start, obs_time = 4.0, events = row(:birth))) ≈
        -3 * (0.5 + 0.25) + log(0.5)
    @test logpdf(d, (; start, obs_time = 4.0, events = [])) ≈
        -4 * (0.5 + 0.25)
    # Someone who has left by the start adds nothing.
    gone = [(state = :birth, group = 1), (state = :vaccinated, group = 1)]
    @test logpdf(d, (; start = gone, obs_time = 4.0, events = [])) == 0
    # With no exits nothing changes.
    plain = closed_group(Exponential(2.0), forever, during(:birth))
    @test plain.exits == NamedTuple()
end

@testitem "closed_group: exits are the event by event score" setup = [
    ClosedGroupSetup,
] begin
    d = law(; by_date, exits)
    xs = [rand(Xoshiro(k), d; start, obs_time = 12.0) for k in 1:200]
    for x in xs
        @test logpdf(d, x) ≈ walk(d, x) atol = 1.0e-10
        # Leaving is final: after it a person only moves.
        for e in x.events
            e.event in (:vaccinated, :left) || continue
            later = filter(l -> l.id == e.id && l.time > e.time, x.events)
            @test all(l -> l.event == :moved, later)
        end
    end
    @test any(x -> any(e -> e.event == :vaccinated, x.events), xs)
    @test any(x -> any(e -> e.event == :left, x.events), xs)
    # Someone whose immunity waned and who then left, on a clock from when
    # it waned.
    waned_then_left(x) = any(x.events) do e
        e.event in (:vaccinated, :left) &&
            any(w -> w.id == e.id && w.event == :waned, x.events)
    end
    @test any(waned_then_left, xs)
    # Draws from one law, weighted by the ratio of the scores of a law with
    # other exits, average to one.
    other = (:vaccinated => Exponential(6.0), :left => Gamma(2.5, 2.5))
    d1 = law(; by_date, exits = other)
    w = map(1:4000) do k
        x = rand(Xoshiro(k), d; start, obs_time = 12.0)
        exp(logpdf(d1, x) - logpdf(d, x))
    end
    @test abs(mean(w) - 1) < 4 * std(w) / sqrt(length(w))
end

@testitem "closed_group: an exit law with an end" setup = [
    ClosedGroupSetup,
] begin
    # Everyone susceptible has left by 3, unless caught first.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(
        Exponential(2.0), forever, during(:birth);
        exits = :vaccinated => Uniform(0.0, 3.0)
    )
    start = [(state = :birth, group = 1), (state = :susceptible, group = 1)]
    @test logpdf(d, (; start, obs_time = 4.0, events = [])) == -Inf
    @test logpdf(d, (; start, obs_time = 2.0, events = [])) ≈
        -2 * 0.5 + log(1 / 3)
    for k in 1:20
        x = rand(Xoshiro(k), d; start, obs_time = 4.0)
        @test length(x.events) == 1 && x.events[1].time <= 3.0
        @test isfinite(logpdf(d, x))
    end
end

@testitem "closed_group: gradients through exits" setup = [
    ClosedGroupSetup,
] begin
    using ForwardDiff
    x = rand(Xoshiro(3), law(; exits); start, obs_time = 12.0)
    @test any(e -> e.event in (:vaccinated, :left), x.events)
    f(θ) = logpdf(
        law(;
            exits = (
                :vaccinated => Exponential(θ[1]), :left => Gamma(θ[2], θ[3]),
            )
        ), x
    )
    θ = [8.0, 3.0, 2.0]
    g = ForwardDiff.gradient(f, θ)
    fd = map(1:3) do k
        e = zeros(3)
        e[k] = 1.0e-6
        (f(θ + e) - f(θ - e)) / 2.0e-6
    end
    @test g ≈ fd rtol = 1.0e-5
    @test all(!iszero, g)
    # map_params reaches the exits.
    twice = ComposedDistributions.map_params(x -> 2x, law(; exits))
    @test twice.exits.vaccinated == Exponential(16.0)
    @test twice.exits.left == Gamma(6.0, 4.0)
end

@testitem "closed_group: the names of exits are in the law's type" setup = [
    ClosedGroupSetup,
] begin
    # Built as in a fit, with the laws' numbers given, so that the type of the
    # law, and so the score, are known in advance.
    one(θ, c) = closed_group(
        Gamma(2.0, θ), c, during(:infectious);
        exits = :vaccinated => Exponential(θ)
    )
    two(θ, c) = closed_group(
        Gamma(2.0, θ), c, during(:infectious);
        exits = (:vaccinated => Exponential(θ), :left => Gamma(3.0, θ))
    )
    named(θ, c) = closed_group(
        Gamma(2.0, θ), c, during(:infectious);
        exits = (; vaccinated = Exponential(θ), left = Gamma(3.0, θ))
    )
    none(θ, c) = closed_group(Gamma(2.0, θ), c, during(:infectious))
    for build in (one, two, named, none)
        @inferred build(2.0, course)
    end
    # A named tuple keeps its names when passed on through another function's
    # keywords.
    forward(θ, c; kwargs...) = closed_group(
        Gamma(2.0, θ), c, during(:infectious); kwargs...
    )
    outer(θ, c) = forward(
        θ, c; exits = (; vaccinated = Exponential(θ), left = Gamma(3.0, θ))
    )
    @inferred forward(
        2.0, course; exits = (; vaccinated = Exponential(2.0))
    )
    @inferred outer(2.0, course)
    @test outer(2.0, course).exits == named(2.0, course).exits
    @test keys(two(2.0, course).exits) == (:vaccinated, :left)
    @test named(2.0, course).exits == two(2.0, course).exits
    one_group = [(; s..., group = 1) for s in start]
    x = rand(
        Xoshiro(3), two(8.0, course); start = one_group, obs_time = 12.0
    )
    @test any(e -> e.event in (:vaccinated, :left), x.events)
    score(θ, c, x) = logpdf(two(θ, c), x)
    @inferred score(8.0, course, x)
    # A vector of pairs is the same law, though its names are only known when
    # it runs.
    listed = closed_group(
        Gamma(2.0, 8.0), course, during(:infectious);
        exits = [:vaccinated => Exponential(8.0), :left => Gamma(3.0, 8.0)]
    )
    @test listed.exits == two(8.0, course).exits
    @test logpdf(listed, x) == score(8.0, course, x)
end

@testitem "closed_group: exits, clear errors" setup = [ClosedGroupSetup] begin
    bad(exits) = closed_group(Gamma(), course, during(:infectious); exits)
    for name in (:birth, :infectious, :waned, :moved, :susceptible)
        @test_throws "already the name" bad((name => Exponential(),))
    end
    @test_throws "its own name" bad(
        (:vaccinated => Exponential(), :vaccinated => Gamma())
    )
    @test_throws "`event => law` pairs" bad((:vaccinated,))
    @test_throws "`event => law` pairs" bad(:vaccinated => 2.0)
    d = closed_group(
        Gamma(), course, during(:infectious);
        exits = :vaccinated => Exponential()
    )
    s = [(state = :infectious, group = 1), (state = :susceptible, group = 1)]
    row(t, id, event) = (time = t, id, event, group = 1)
    @test_throws "is not susceptible" logpdf(
        d, (; start = s, obs_time = 4.0, events = [row(1.0, 1, :vaccinated)])
    )
    @test_throws "which is final" logpdf(
        d, (;
            start = s, obs_time = 4.0,
            events = [row(1.0, 2, :vaccinated), row(2.0, 2, :birth)],
        )
    )
end

@testitem "closed_group: a factor by type, by hand" setup = [
    ClosedGroupSetup,
] begin
    # Two people passing it on from time 0 at a constant rate of 1 / 2, the
    # second of a type that passes it on four times as much, and one who can
    # be caught.
    forever = sequential(:recovered => Dirac(Inf))
    d = closed_group(
        Exponential(2.0), forever, during(:birth);
        by_type = (; passes_on = [1.0, 4.0])
    )
    start = [
        (state = :birth, group = 1, type = 1),
        (state = :birth, group = 1, type = 2),
        (state = :susceptible, group = 1, type = 1),
    ]
    caught = (;
        start, obs_time = 4.0,
        events = [(time = 3.0, id = 3, event = :birth, group = 1)],
    )
    @test logpdf(d, caught) ≈ -3 * (0.5 + 2.0) + log(2.5)
    @test logpdf(d, (; start, obs_time = 4.0, events = [])) ≈ -4 * 2.5
    # A factor of one for every type is no factor, and without `by_type` a
    # type is not read.
    plain = closed_group(Exponential(2.0), forever, during(:birth))
    flat = closed_group(
        Exponential(2.0), forever, during(:birth);
        by_type = (; passes_on = [1.0, 1.0])
    )
    @test logpdf(flat, caught) ≈ logpdf(plain, caught)
    untyped = [(; state = s.state, group = s.group) for s in start]
    @test logpdf(plain, caught) ≈
        logpdf(plain, (; caught..., start = untyped))
end

@testitem "closed_group: a factor by type is the event by event score" setup = [
    ClosedGroupSetup,
] begin
    d = law(; by_date, exits, by_type)
    xs = [rand(Xoshiro(k), d; start = typed, obs_time = 8.0) for k in 1:200]
    for x in xs
        @test logpdf(d, x) ≈ walk(d, x) atol = 1.0e-10
    end
    # Draws from one law, weighted by the ratio of the scores of a law with
    # other factors by type, average to one.
    d1 = law(; by_date, exits, by_type = (; passes_on = [1.2, 2.0]))
    w = map(1:4000) do k
        x = rand(Xoshiro(k), d; start = typed, obs_time = 8.0)
        exp(logpdf(d1, x) - logpdf(d, x))
    end
    @test abs(mean(w) - 1) < 4 * std(w) / sqrt(length(w))
    # People of a type that passes it on more catch more people.
    many = law(; by_type = (; passes_on = [1.0, 6.0]))
    count_caught(d) = sum(1:500) do k
        x = rand(Xoshiro(k), d; start = typed, obs_time = 3.0)
        count(e -> e.event == :birth, x.events)
    end
    @test count_caught(many) > count_caught(law(; by_type))
end

@testitem "closed_group: gradients through a factor by type" setup = [
    ClosedGroupSetup,
] begin
    using ForwardDiff
    x = rand(Xoshiro(3), law(; by_type); start = typed, obs_time = 6.0)
    f(m) = logpdf(law(; by_type = (; passes_on = m)), x)
    m = [1.0, 3.0]
    g = ForwardDiff.gradient(f, m)
    fd = map(1:2) do k
        e = zeros(2)
        e[k] = 1.0e-6
        (f(m + e) - f(m - e)) / 2.0e-6
    end
    @test g ≈ fd rtol = 1.0e-5
    twice = ComposedDistributions.map_params(x -> 2x, law(; by_type))
    @test twice.by_type.passes_on == 2 .* by_type.passes_on
end

@testitem "closed_group: a factor by type, clear errors" setup = [
    ClosedGroupSetup,
] begin
    bad(by_type) = closed_group(Gamma(), course, during(:infectious); by_type)
    @test_throws "(; passes_on)" bad([1.0, 2.0])
    @test_throws "(; passes_on)" bad((; passes_on = [1.0], caught = [1.0]))
    @test_throws "not negative" bad((; passes_on = [1.0, -1.0]))
    @test_throws "a factor for each type" bad((; passes_on = Float64[]))
    d = law(; by_type)
    @test_throws "has a `type`" rand(Xoshiro(1), d; start, obs_time = 1.0)
    x = rand(Xoshiro(1), d; start = typed, obs_time = 4.0)
    @test_throws "has a `type`" logpdf(d, (; x..., start))
    three = [(; s..., type = 3) for s in start]
    @test_throws "from 1 to 2" logpdf(d, (; x..., start = three))
end
