# `elapsed_between`: the distribution-level elapsed distance between two named
# events of a chain, the counterpart to the sample-level difference of two event
# positions. Components are continuous throughout; discrete-component
# behaviour follows whatever ConvolvedDistributions rules for `convolved`'s
# value support.

@testitem "elapsed_between: elapsed-distance law between two named events" begin
    using ComposedDistributions: update
    using Distributions

    # Events in order: origin, onset, admit, exit.
    chain = sequential(
        :origin_onset => Gamma(2.0, 1.0),
        :onset_admit => LogNormal(0.5, 0.4),
        :admit_exit => Gamma(1.5, 1.0)
    )
    @test event_names(chain) == (:origin, :onset, :admit, :exit)

    # Between two named events: the convolution of the intervening steps — here
    # a single step, so the leaf itself.
    @test elapsed_between(chain, :onset, :admit) == LogNormal(0.5, 0.4)

    # Origin to a named intermediate event: the convolution of the prefix. It is
    # a scoreable univariate law.
    law = elapsed_between(chain, :admit)
    @test mean(law) ≈ mean(Gamma(2.0, 1.0)) + mean(LogNormal(0.5, 0.4))
    @test rand(law) isa Real
    @test isfinite(logpdf(law, 3.2))

    # A multi-step interval convolves only the steps strictly between the two
    # events, not a difference of totals (which would double-count the shared
    # origin prefix and give the wrong law).
    span = elapsed_between(chain, :onset, :exit)
    @test mean(span) ≈ mean(LogNormal(0.5, 0.4)) + mean(Gamma(1.5, 1.0))
end

@testitem "elapsed_between: rejects reversed, unknown, uncertain and non-chain" begin
    using ComposedDistributions: update
    using Distributions

    chain = sequential(
        :origin_onset => Gamma(2.0, 1.0),
        :onset_admit => LogNormal(0.5, 0.4),
        :admit_exit => Gamma(1.5, 1.0)
    )

    # `from` must come strictly before `to`.
    @test_throws ArgumentError elapsed_between(chain, :admit, :onset)
    @test_throws ArgumentError elapsed_between(chain, :onset, :onset)
    # An event name that is not on the chain.
    @test_throws ArgumentError elapsed_between(chain, :nope)

    # An uncertain-leaf chain must be pinned first (the template is not the
    # marginal).
    uncertain_chain = sequential(
        :a_b => (@uncertain Gamma(alpha ~ Normal(2.0, 0.3), 1.0)),
        :b_c => Gamma(1.0, 1.0)
    )
    @test_throws ArgumentError elapsed_between(uncertain_chain, :b, :c)

    @test_throws ArgumentError elapsed_between(Gamma(2.0, 1.0), :x)
end

@testitem "elapsed_between: events on different branches" begin
    using Distributions, Random, Statistics
    using ConvolvedDistributions: convolved, difference

    G, L, E = Gamma(2.0, 1.0), LogNormal(0.5, 0.4), Exponential(3.0)
    tree = compose(
        (
            path = sequential(
                :infect_onset => G,
                :seen => parallel(:onset_report => L, :onset_death => E)
            ),
            infect_test = G,
        )
    )
    @test event_names(tree) == (:infect, :onset, :report, :death, :test)
    # The delay to onset is shared, so it cancels.
    @test elapsed_between(tree, :report, :death) == difference(E, L)
    @test elapsed_between(tree, :death, :report) == difference(L, E)
    # Two equal delays on different branches are different delays.
    @test elapsed_between(tree, :test, :onset) == difference(G, G)
    @test elapsed_between(tree, :test, :death) == difference(convolved(G, E), G)
    @test elapsed_between(tree, :death) == convolved(G, E)
    @test elapsed_between(tree, :onset, :death) == E

    # The result infers when a tree is built inside a `sum` over records.
    function total(θ, data)
        return sum(data) do r
            path = sequential(
                :a_b => Gamma(θ, 1.0), :b_c => LogNormal(0.5, 0.4)
            )
            tree = compose((path = path, a_d = Gamma(θ, 2.0)))
            logpdf(elapsed_between(tree, :b, :c), r) +
                logpdf(elapsed_between(tree, :d, :c), r)
        end
    end
    @test @inferred(total(2.0, (1.0, 1.5))) isa Float64

    # The spread is that of the simulated gap.
    rng = Xoshiro(1)
    gaps = map(1:20_000) do _
        onset = rand(rng, G)
        onset + rand(rng, E) - rand(rng, G)
    end
    law = elapsed_between(tree, :test, :death)
    @test cdf(law, 1.0) ≈ mean(<=(1.0), gaps) atol = 0.015
end

@testitem "elapsed_between: a branching node has no single time" begin
    using Distributions

    G, E = Gamma(2.0, 1.0), Exponential(3.0)
    tree = compose(
        (
            path = sequential(
                :onset_admit => G,
                :outcome => resolve(
                    :death => E, :discharge => G; share = (; death = 0.3)
                )
            ),
            onset_report = E,
        )
    )
    @test elapsed_between(tree, :admit) == G
    # The report comes after two outcomes in the order of the events.
    @test elapsed_between(tree, :report) == E
    @test_throws "outcome_time" elapsed_between(tree, :admit, :death)
end
