# The names of a concrete tree are read from its type, so scoring and drawing
# infer a concrete result.

@testitem "inference: record scoring and draws are concrete" begin
    using ComposedDistributions, Distributions, Random, Test
    using ComposedDistributions: reconstruct

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
    )
    par = compose(
        (onset_admit = Gamma(2.0, 1.0), onset_report = LogNormal(0.5, 0.4))
    )
    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(4.0, 2.0))
    tail = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => race)
    prior = LogNormal(0.7, 0.2)
    u = compose(
        (
            onset_admit = uncertain(Gamma(2.0, 1.0); alpha = prior),
            onset_report = LogNormal(0.5, 0.4),
        )
    )

    @inferred logpdf(chain, (onset_admit = 1.0, admit_death = 2.0))
    @inferred logpdf(chain, (onset = 0.0, admit = 1.0, death = 3.0))
    windowed = (onset = 0.0, admit = missing, death = 3.0, interval = 1.0)
    @inferred logpdf(chain, windowed)
    @inferred logpdf(par, (onset_admit = 1.0, onset_report = 2.0))
    @inferred logpdf(par, (onset = 0.0, admit = 1.0, report = 2.0))
    outcome = (onset = 0.0, admit = 1.0, death = 4.0, recover = missing)
    @inferred logpdf(tail, outcome)
    fitted = reconstruct(u, [2.5])
    @inferred logpdf(fitted, (onset_admit = 1.0, onset_report = 2.0))

    @inferred rand(Xoshiro(1), chain)
    @inferred rand(Xoshiro(1), par)
    @inferred rand(Xoshiro(1), race)
    @test only(
        Base.return_types(
            (r, d) -> rand(r, d; outcome = true), (Xoshiro, typeof(race))
        )
    ) == Tuple{Symbol, Union{Missing, Float64}}
    @test event_names(chain) == (:onset, :admit, :death)
end

@testitem "inference: builders keep literal names in the type" begin
    using ComposedDistributions, Distributions, Test

    # Each builder is called with literal names inside a function of the
    # parameters, as an objective does, so the names must stay in the type.
    split(θ) = resolve(
        :death => Gamma(θ[1], 3.0), :recover => no_event();
        share = (; death = θ[2])
    )
    anchored(θ) = from_event(:onset, Exponential(θ[1]))
    chain(θ) = sequential(
        :onset_admit => Gamma(θ[1], 1.0), :admit_death => LogNormal(θ[2], 0.4)
    )
    cut(θ) = truncated(chain(θ); on = :admit)
    # A race keeps literal names in its type, from pairs or a NamedTuple.
    race(θ) = compete(:a => Exponential(θ[1]), :b => Gamma(2.0, θ[2]))
    race3(θ) = compete(
        :a => Exponential(θ[1]), :b => Gamma(2.0, θ[2]),
        :c => LogNormal(0.5, 0.4)
    )
    race_nt(θ) = compete((a = Exponential(θ[1]), b = Gamma(2.0, θ[2])))
    # Three or more outcomes build without the compiler stalling on them.
    split3(θ) = resolve(
        :a => Gamma(θ[1], 1.0), :b => Gamma(5.0, 1.0), :none => no_event();
        share = (a = 0.3, b = θ[2])
    )
    θ = [2.0, 0.3]
    @inferred split(θ)
    @inferred split3(θ)
    @inferred race(θ)
    @inferred race3(θ)
    @inferred race_nt(θ)
    @inferred anchored(θ)
    @inferred cut(θ)

    # A windowed record scored end to end, from building the tree on.
    rec = (onset = 1.0, admit = 3.0, death = missing, interval = 1.0)
    score(θ, r) = logpdf(chain(θ), r)
    @inferred score(θ, rec)
    trunc_rec = merge(rec, (obs_time = 5.0,))
    @inferred logpdf(cut(θ), trunc_rec)
    follow_up = (
        origin = 2.0, death = missing, recover = missing, interval = 1.0,
        obs_time = 9.0,
    )
    @inferred logpdf(split(θ), follow_up)
end

@testitem "inference: rebuilding a truncated tree or uncertain leaf" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: reconstruct

    leaf = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.7, 0.2))
    chain = sequential(
        :onset_admit => leaf, :admit_death => LogNormal(0.5, 0.4)
    )
    cut = truncated(chain; on = :admit)
    @inferred reconstruct(cut, [2.5])
    rebuilt = reconstruct(cut, [2.5])
    @test rebuilt isa ComposedDistributions.TruncatedTree{:admit}

    @inferred reconstruct(leaf, [2.5])
    @test ComposedDistributions._one_leaf_tree(leaf) == compose((x = leaf,))
end

@testitem "inference: rebuilding a tree from a flat vector" begin
    using ComposedDistributions, ConvolvedDistributions, Distributions, Test
    using ComposedDistributions: flat_dimension, pool, reconstruct, update

    # The compiler can lose the type only once trees nest, so most shapes here
    # put a tree inside a tree.
    G, L = Gamma(2.0, 1.0), LogNormal(0.5, 0.4)
    u = uncertain(G; alpha = LogNormal(0.7, 0.2))
    chain = sequential(:onset_admit => u, :admit_death => L)
    race = compete(:death => u, :recover => chain)
    split = resolve(:death => u, :recover => L; share = (; death = 0.3))
    fitted_split = update(split, (share = Dirichlet([1.0, 1.0]),))
    pooled = uncertain(G; alpha = pool(:g))
    trees = (
        nested = compose((x = chain, y = L)),
        deep = compose((w = compose((x = chain, y = race)), z = u)),
        chosen = choose(:index => u, :sourced => chain),
        nested_choice = compose((x = choose(:a => u, :b => chain), y = L)),
        split = sequential(:onset_admit => u, :admit_out => fitted_split),
        no_event = compose(
            (
                x = resolve(
                    :death => u, :none => no_event(); share = (; death = 0.3)
                ), y = L,
            )
        ),
        by_age = compose(
            (
                x = resolve(
                    :death => u, :recover => L;
                    share = (; death = age -> 0.3), covariate = :age
                ),
                y = L,
            )
        ),
        tied = compose(
            (
                x = sequential(:a_b => shared(:g, u), :b_c => L),
                y = shared(:g, u),
            )
        ),
        pooled = compose(
            (x = sequential(:a_b => pooled, :b_c => L), y = pooled)
        ),
        cut = compose(
            (
                x = sequential(
                    :a_b => truncated(u; upper = 10.0),
                    :b_c => censored(L; upper = 9.0)
                ),
                y = L,
            )
        ),
        summed = compose((x = convolved(u, L), y = difference(u, L))),
    )
    for (name, tree) in pairs(trees)
        x = fill(0.7, flat_dimension(tree))
        @testset "$name" begin
            @inferred reconstruct(tree, x)
        end
    end
end

@testitem "inference: the centred pool prior term is concrete" begin
    using ComposedDistributions, Distributions, Test
    using ComposedDistributions: pool, centred_pool_rows, unflatten,
        pool_centred_logprior

    pop = uncertain(
        Gamma(2.0, 1.0);
        alpha = truncated(Normal(2.0, 1.0); lower = 0),
        theta = truncated(Normal(1.0, 1.0); lower = 0)
    )
    model = compose(
        (
            a = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
            b = uncertain(Gamma(2.0, 1.0); alpha = pool(:g, pop)),
        )
    )
    rows = centred_pool_rows(model)
    nt = unflatten(model, [2.5, 1.2, 3.0, 1.5])
    @inferred pool_centred_logprior(rows, nt)
    @test isconcretetype(typeof(rows))
end

# Julia can stop inferring an objective that builds a tree inside a `sum` over
# records, though each part infers alone, and Enzyme's forward mode can then
# return a wrong gradient without an error.
@testitem "objectives that build a tree inside a sum infer" begin
    using ComposedDistributions, Distributions, Test

    delay(θ) = Gamma(θ[1], 1.0)
    other(θ) = LogNormal(0.5, θ[2])
    chain(θ) = sequential(:onset_admit => delay(θ), :admit_death => other(θ))
    split(θ) = resolve(
        :die => delay(θ), :leave => other(θ); share = (; die = 0.3)
    )
    race(θ) = compete(:die => delay(θ), :leave => other(θ))
    tied(θ) = compose((a = shared(:g, delay(θ)), b = shared(:g, delay(θ))))
    objectives = (
        (θ, r) -> logpdf(chain(θ), (onset = 0.0, admit = r, death = r + 1)),
        (θ, r) -> logpdf(observed_distribution(chain(θ)), r),
        (θ, r) -> logpdf(split(θ), r),
        (θ, r) -> logpdf(race(θ), r) + log(probs(race(θ)).die),
        (θ, r) -> logpdf(outcome_time(race(θ), :leave), r),
        (θ, r) -> logpdf(tied(θ), [r, r]),
    )
    total(f, θ, data) = sum(r -> f(θ, r), data)
    for f in objectives
        @test @inferred(total(f, [2.0, 0.6], (1.0, 1.5))) isa Float64
    end
end

# Rows that saw different outcomes have different types, so the element type of
# their vector says nothing about the score.
@testitem "logpdf of outcome rows of different types infers" begin
    using ComposedDistributions, Distributions, Test

    race = compete(:die => Gamma(2.0, 1.0), :leave => LogNormal(0.5, 0.6))
    split = resolve(
        :die => Gamma(2.0, 1.0), :leave => Exponential(2.0);
        share = (; die = 0.3)
    )
    rows = [
        (origin = 0.0, die = 1.0, leave = missing),
        (origin = 0.0, die = missing, leave = 1.5),
    ]
    for node in (race, split)
        @test @inferred(logpdf(node, rows)) ≈ sum(r -> logpdf(node, r), rows)
    end
end

@testitem "logpdf of a branching tree infers" begin
    using ComposedDistributions, Distributions, Random, Test

    law = branching(
        Poisson(1.5), sequential(:onset => Gamma(2.0, 1.0)), Exponential(5.0);
        seeds = Exponential(4.0)
    )
    tree = rand(Xoshiro(1), law; max_time = 10.0)
    @test @inferred(logpdf(law, tree)) isa Float64
end
