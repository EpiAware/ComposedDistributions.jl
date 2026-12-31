# Interoperation of tree shapes, leaf modifiers and leaf censoring: every
# combination draws, scores its own draws, and draws its terminal event as
# often as its occurrence probability says.

@testsnippet InteropMatrix begin
    using ComposedDistributions, Distributions, CensoredDistributions,
        ModifiedDistributions, Random
    using ComposedDistributions: Sequential

    base = Gamma(2.0, 1.0)
    other = LogNormal(0.5, 0.4)
    modifiers = (
        none = identity,
        affine = d -> affine(d; shift = 0.5),
        weight = d -> weight(d, 2.0),
        thin = d -> thin(d, 0.6),
        gate = d -> gate(d, 0.0, 3.0),
    )
    censorings = (
        none = identity,
        primary = d -> primary_censored(d, Uniform(0.0, 1.0)),
        daily = d -> interval_censored(d, 1.0),
        lattice = d -> interval_censored(d, [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]),
    )
    trees(leaf) = (
        chain = sequential(:onset_admit => leaf, :admit_death => other),
        fork = compose((onset_admit = leaf, onset_test = other)),
        resolve = resolve(
            :death => leaf, :disch => other; share = (death = 0.3, disch = 0.7)
        ),
        race = compete(:death => leaf, :disch => other),
        no_event = resolve(
            :death => leaf, :rec => no_event(); share = (; death = 0.3)
        ),
    )

    # Whether a draw's terminal event happened: a chain's last event, or any
    # outcome of a Resolve or Compete.
    terminal_seen(::Sequential, x) = !ismissing(last(values(x)))
    terminal_seen(::ComposedDistributions.AbstractOneOf, x) =
        any(!ismissing, Base.tail(values(x)))

    # The event-time record of a draw, followed up to `D`.
    followed_up(t::Sequential, x, D) = merge(
        event_record(t, x), (obs_time = D,)
    )
    followed_up(::ComposedDistributions.AbstractOneOf, x, D) =
        merge(x, (obs_time = D,))
end

@testitem "interop matrix: every combination draws and scores its draws" setup = [
    InteropMatrix,
] begin
    rng = Xoshiro(20261214)
    for (mn, m) in pairs(modifiers), (cn, c) in pairs(censorings)
        leaf = c(m(base))
        for (tn, t) in pairs(trees(leaf))
            @testset "$mn/$cn/$tn" begin
                draws = [rand(rng, t) for _ in 1:20]
                @test all(x -> x isa NamedTuple, draws)
                @test all(x -> isfinite(logpdf(t, x)), draws)
            end
        end
    end
end

@testitem "interop matrix: terminal events occur at the occurrence probability" setup = [
    InteropMatrix,
] begin
    rng = Xoshiro(1)
    n = 20_000
    for (mn, m) in pairs(modifiers), (cn, c) in pairs(censorings)
        leaf = c(m(base))
        for (tn, t) in pairs(trees(leaf))
            tn === :fork && continue
            @testset "$mn/$cn/$tn" begin
                p = occurrence_probability(t)
                seen = count(_ -> terminal_seen(t, rand(rng, t)), 1:n) / n
                se = sqrt(max(p * (1 - p), 1.0e-4) / n)
                @test abs(seen - p) < 5 * se
            end
        end
    end
end

@testitem "interop matrix: followed-up records score and censor the unseen" setup = [
    InteropMatrix,
] begin
    rng = Xoshiro(2)
    D = 6.0
    for (mn, m) in pairs(modifiers)
        leaf = m(base)
        for (tn, t) in pairs(trees(leaf))
            tn === :fork && continue
            @testset "$mn/$tn" begin
                for _ in 1:10
                    x = rand(rng, t)
                    rec = followed_up(t, x, 50.0)
                    @test isfinite(logpdf(t, rec))
                end
                # A record with nothing seen by `D` is the at-risk term.
                names = event_names(t)
                blank = (0.0, ntuple(_ -> missing, length(names) - 1)...)
                unseen = tn === :chain ?
                    (
                        onset = 0.0, admit = missing, death = missing,
                        obs_time = D,
                    ) :
                    merge(
                        NamedTuple{names}(blank),
                        (obs_time = D,)
                    )
                @test isfinite(logpdf(t, unseen))
            end
        end
    end
end

@testitem "interop matrix: whole-tree censoring of a single observed time" setup = [
    InteropMatrix,
] begin
    for (mn, m) in pairs(modifiers)
        leaf = m(base)
        for (tn, t) in pairs(trees(leaf))
            if tn === :fork
                @test_throws ArgumentError interval_censored(t, 1.0)
                continue
            end
            # A weight belongs to an observation, and one on a step of a chain
            # would be lost in the time to its end.
            if mn === :weight && tn === :chain
                @test_throws "weight outside" interval_censored(t, 1.0)
                continue
            end
            # The daily masses sum to the tree's occurrence probability.
            ic = interval_censored(t, 1.0)
            @test sum(pdf(ic, k) for k in 0:200) ≈ occurrence_probability(
                t
            ) atol = 1.0e-4
            pc = primary_censored(t, Uniform(0.0, 1.0))
            @test isfinite(logpdf(pc, 3.0))
        end
    end
end
