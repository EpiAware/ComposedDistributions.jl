# `update(d, table)`: the bulk Tables.jl route, plus the dispatch safety that
# keeps it from colliding with the flat-vector arm or a
# DistributionsInference-shaped (dotted-`name`) row table.

@testitem "update(tree, table): composed_to_table round-trips and edits" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions, Tables

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # A no-op round trip: every `value` re-applied.
    tbl = composed_to_table(tree)
    @test update(tree, tbl) == tree

    # Editing a `value` and bulk-writing it back is a concrete change.
    rows = Tables.rowtable(tbl)
    edited = map(rows) do row
        row.edge == :onset_admit && row.param == :alpha ?
            merge(row, (; value = 3.5)) : row
    end
    written = update(tree, edited)
    @test event(written, :onset_admit) == Gamma(3.5, 1.0)

    # A hand-built minimal table (no `support`/`prior` columns) still works:
    # only `edge`/`param`/`value` are required for a concrete write.
    minimal = [
        (edge = :onset_admit, param = :alpha, value = 4.0),
        (edge = :onset_admit, param = :theta, value = 1.0),
        (edge = :admit_death, param = :mu, value = 0.5),
        (edge = :admit_death, param = :sigma, value = 0.4),
    ]
    @test event(update(tree, minimal), :onset_admit) == Gamma(4.0, 1.0)
end

@testitem "update(tree, table): a `prior` column promotes to uncertain" begin
    using ComposedDistributions: update
    using Distributions, Tables

    tree = compose(
        (
            onset_admit = Gamma(2.0, 1.0),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    rows = [
        (
            edge = :onset_admit, param = :alpha, value = 2.0,
            prior = LogNormal(log(2.0), 0.2),
        ),
        (edge = :onset_admit, param = :theta, value = 1.0, prior = nothing),
    ]
    promoted = update(tree, rows)
    @test has_uncertain(promoted)
    @test promoted == update(
        tree,
        (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),)
    )
end

@testitem "update(tree, table): round-trips a fixed Resolve past an unrelated \
    uncertain leaf" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    # An uncertain leaf (`onset_admit.alpha`) and an unrelated fixed-probability
    # `Resolve` (`admit_resolve`) in the same tree: the uncertain leaf's row
    # carries a distribution prior, which must not flip the WHOLE update into
    # merge mode and so reject the `Resolve`'s plain-float `branch_probs`
    # (demanding a `Dirichlet`): that `Resolve` has nothing to do with the
    # leaf's prior.
    tree = @uncertain compose(
        (
            clinical = sequential(
                :onset_admit => Gamma(alpha ~ Normal(1.2, 0.2), 3.0),
                :admit_resolve => resolve(
                    :death => (Gamma(2.0, 3.5), 0.3),
                    :discharge => (Gamma(1.0, 8.0), 0.7)
                )
            ),
            community = Gamma(2.0, 4.0),
        )
    )

    # The round trip the `update` docstring shows first must not throw and must
    # reproduce the tree exactly: the uncertain leaf keeps its prior, the fixed
    # `Resolve` keeps its concrete probabilities.
    @test update(tree, composed_to_table(tree)) == tree
    @test has_uncertain(update(tree, composed_to_table(tree)))
    @test probs(
        event(
            update(tree, composed_to_table(tree)),
            :clinical, :admit_resolve
        )
    ) == (death = 0.3, discharge = 0.7)
end

@testitem "update: a pinned branch_probs must sum to one; readback still passes" begin
    using ComposedDistributions: event
    using ComposedDistributions: update, flat_dimension
    using Distributions

    tree = compose(
        (
            resolution = resolve(
                :death => (Gamma(1.5, 1.0), 0.3),
                :disch => (Gamma(2.0, 1.5), 0.7)
            ),
        )
    )

    # Pinning fixed branch_probs that do NOT sum to one is rejected. The pin
    # only runs the collapse path (via the merge-mode route a distribution
    # elsewhere flips on), and the inner Resolve constructor deliberately skips
    # the sum-to-one check (a prior-sampled weight set is legitimately
    # unnormalised) — so without this guard `(0.9, 0.9)` would build a node
    # whose `logpdf` silently scored an unnormalised mixture through
    # `_one_of_logmix`.
    @test_throws ArgumentError update(
        tree,
        (
            resolution = (
                death = (alpha = Normal(1.5, 0.2),),
                branch_probs = (death = 0.9, disch = 0.9),
            ),
        )
    )

    # A pin that does sum to one still works and collapses the node to fixed.
    ok = update(
        tree,
        (
            resolution = (
                death = (alpha = Normal(1.5, 0.2),),
                branch_probs = (death = 0.4, disch = 0.6),
            ),
        )
    )
    @test probs(event(ok, :resolution)) == (death = 0.4, disch = 0.6)

    # The guard must NOT break the readback / reconstruction path: a
    # stick-reconstructed simplex always sums to one, so folding a flat draw
    # back through `update` still passes. (This is the path the inner
    # constructor's skip exists for.)
    promoted = uncertain(tree)
    @test has_uncertain(promoted)
    back = update(promoted, fill(0.5, flat_dimension(promoted)))
    @test sum(event(back, :resolution).branch_probs) ≈ 1
end

@testitem "update(tree, table): dispatch safety against Real vectors and DI rows" begin
    using ComposedDistributions: event
    using ComposedDistributions: update
    using Distributions

    tree = compose(
        (
            onset_admit = uncertain(
                Gamma(2.0, 1.0);
                alpha = LogNormal(log(2.0), 0.2)
            ),
            admit_death = LogNormal(0.5, 0.4),
        )
    )

    # The flat-vector arm is restricted to AbstractVector{<:Real}, so it
    # works for a genuine flat vector...
    @test event(update(tree, [3.0]), :onset_admit) == Gamma(3.0, 1.0)

    # ...but a `Vector{<:NamedTuple}` does not match it (`unflatten` expects
    # `Real` elements): it routes to the table arm instead, and errors
    # naming the columns it found rather than the elements' types, because a
    # `Vector{<:NamedTuple}` is `Tables.istable` under both this package's
    # `edge`/`param` convention and DistributionsInference's dotted-`name`
    # `parameter_rows` convention — this checks the shapes are told
    # apart rather than one silently misread as the other.
    di_shaped_rows = [
        (
            name = :onset_admit_alpha, value = 2.0,
            prior = LogNormal(log(2.0), 0.2), support = (0.0, Inf),
        ),
    ]
    @test_throws r"(?=.*edge)(?=.*param)" update(tree, di_shaped_rows)

    # A non-table, non-vector, non-NamedTuple second argument still errors
    # clearly (not a bare, unhelpful MethodError).
    @test_throws ArgumentError update(tree, "not a table")
end

@testitem "update: a pool's own priors" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: update, pool, pool_group

    member() = uncertain(Gamma(2.0, 1.0); alpha = pool(:district))
    tree = compose((north = member(), east = member(), other = Gamma(1.0)))
    # The rows of one number of the pool, `district.sigma`.
    function pooled(tree, name)
        t = composed_to_table(tree)
        i = only(findall(t.edge .=== :district .&& t.param .=== name))
        return t.prior[i], t.value[i]
    end
    narrow = update(tree, (; district = (; sigma = Exponential(0.1))))
    @test pooled(narrow, :sigma)[1] == Exponential(0.1)
    @test pooled(narrow, :mu) == pooled(tree, :mu)
    # Beside the prior of another leaf, and through a tie.
    both = update(
        tree, (
            district = (mu = Normal(1.0, 0.5),),
            other = (alpha = Exponential(2.0),),
        )
    )
    @test pooled(both, :mu)[1] == Normal(1.0, 0.5)
    @test pooled(both, :sigma) == pooled(tree, :sigma)
    @test ComposedDistributions.uncertain_specs(both.components[3]) ==
        (alpha = Exponential(2.0),)
    tied = compose((a = shared(:rate, member()), b = member()))
    @test pooled(
        update(tied, (; district = (; sigma = Exponential(0.1)))), :sigma
    )[1] == Exponential(0.1)
    # A number fixes it.
    fixed = update(
        tree, (; district = (mu = 0.3, sigma = Exponential(0.1)))
    )
    @test :mu ∉ composed_to_table(fixed).param[
        composed_to_table(fixed).edge .=== :district,
    ]
    @test_throws "unexpected parameter :tau" update(
        tree, (; district = (; tau = Exponential(0.1)))
    )
    # The table still gives back the tree it is of.
    @test update(narrow, composed_to_table(narrow)) == narrow
end

@testitem "update: a name that is not in the tree" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: update, pool

    tree = compose(
        (
            a = shared(:rate, Gamma(2.0, 1.0)), b = shared(:rate, Gamma(2.0)),
            c = uncertain(Gamma(1.0); alpha = pool(:district)),
        )
    )
    # A prior and a value both say so, and name what there is.
    for given in ((; alpha = Exponential(1.0)), (; alpha = 1.0))
        @test_throws ":nosuch is not in this tree" update(
            tree, (; nosuch = given)
        )
    end
    @test_throws ":a, :b, :c, :district, :rate" update(
        tree, (; nosuch = (; alpha = Exponential(1.0)))
    )
    priors = (; rate = (; alpha = Exponential(1.0)))
    unknown = @inferred ComposedDistributions._unknown_names(
        typeof(tree), priors
    )
    @test unknown == ()
end

@testitem "update: branch probabilities as numbers" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: update, event, probs, no_prior

    out = resolve(:death => (Gamma(2.0), 0.3), :disch => Gamma(1.0))
    fixed = compose((a = Gamma(1.0), out = out))
    prior = (; a = (; alpha = Exponential(1.0)))
    free = update(fixed, (; out = (; branch_probs = no_prior())))
    given = update(fixed, (; out = (; branch_probs = Dirichlet([2.0, 1.0]))))
    for tree in (fixed, free, given),
            values in ([0.4, 0.6], (0.4, 0.6), (disch = 0.6, death = 0.4))

        new = event(
            update(tree, merge(prior, (; out = (; branch_probs = values)))),
            :out
        )
        @test probs(new) == (death = 0.4, disch = 0.6)
        @test new.branch_prob_prior === nothing
    end
    # A draw of the coordinates still gives the probabilities.
    drawn = merge(prior, (; out = (; branch_probs = (; stick_1 = 0.2))))
    @test probs(event(update(free, drawn), :out)) == (death = 0.2, disch = 0.8)
    wrong(v) = update(fixed, merge(prior, (; out = (; branch_probs = v))))
    @test_throws "3 values, and there are 2 outcomes" wrong([0.2, 0.3, 0.5])
    @test_throws "sum" wrong([0.2, 0.3])
    @test_throws "the probability of each outcome" wrong("0.4")
end
