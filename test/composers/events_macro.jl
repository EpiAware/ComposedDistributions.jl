@testitem "@events: a → chain fills to a Sequential" begin
    using ComposedDistributions: EventSkeleton
    using ComposedDistributions: Sequential
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        a → b → c
    end
    @test skel isa EventSkeleton

    da, db, dc = Gamma(2.0, 1.0), LogNormal(0.5, 0.4), Gamma(1.0, 1.5)
    tree = fill_events(skel; a = da, b = db, c = dc)

    # Equal to the direct sequential build, same event names.
    @test tree == sequential(:a => da, :b => db, :c => dc)
    @test tree isa Sequential
    @test event_names(tree) == event_names(
        sequential(
            :a => da, :b => db,
            :c => dc
        )
    )
    # A nested → chain flattens into ONE sequential of all three operands.
    @test length(tree.components) == 3
end

@testitem "@events: a bare expression (no begin block) works" begin
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events a → b
    tree = fill_events(skel; a = Gamma(2.0, 1.0), b = LogNormal(0.5, 0.4))
    @test tree == sequential(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
end

@testitem "@events: a | node fills to Resolve on (dist, prob) tuples" begin
    using ComposedDistributions: Sequential, Resolve
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        onset → admission → (death | discharge)
    end
    tree = fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        admission = LogNormal(0.5, 0.4),
        death = (Gamma(1.5, 1.0), 0.3),
        discharge = (Gamma(2.0, 1.5), 0.7)
    )

    @test tree isa Sequential
    last_step = tree.components[end]
    @test last_step isa Resolve
    @test probs(last_step) == (death = 0.3, discharge = 0.7)
    # The nested one_of step is auto-named from its branches.
    @test ComposedDistributions.component_names(tree) ==
        (:onset, :admission, :death_or_discharge)
end

@testitem "@events: the residual last branch is a Resolve" begin
    using ComposedDistributions: Resolve
    using ComposedDistributions: fill_events
    using Distributions

    # The headline form: death carries a probability, discharge omits it and
    # takes the residual (1 - 0.3), so the node is a fixed-probability Resolve.
    skel = @events begin
        onset → admission → (death | discharge)
    end
    tree = fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        admission = LogNormal(0.5, 0.4),
        death = (Gamma(1.5, 1.0), 0.3),
        discharge = Gamma(2.0, 1.5)
    )

    node = tree.components[end]
    @test node isa Resolve
    @test probs(node).death == 0.3
    @test probs(node).discharge ≈ 0.7
end

@testitem "@events: a | node fills to Compete on bare distributions" begin
    using ComposedDistributions: Compete
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        onset → (death | discharge)
    end
    tree = fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        death = Gamma(1.5, 1.0),
        discharge = Gamma(2.0, 1.5)
    )

    node = tree.components[end]
    @test node isa Compete
    @test Set(keys(probs(node))) == Set((:death, :discharge))
end

@testitem "@events: a mixed | fill throws" begin
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        onset → (a | b | c)
    end
    # A bare-then-prob mix is not the residual shape and is rejected.
    @test_throws ArgumentError fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        a = Gamma(1.5, 1.0),
        b = (Gamma(2.0, 1.5), 0.4),
        c = Gamma(2.0, 1.5)
    )
end

@testitem "@events: a & node fills to Parallel" begin
    using ComposedDistributions: Parallel
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        onset → (admission & notification)
    end
    tree = fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        admission = LogNormal(0.5, 0.4),
        notification = Gamma(1.0, 1.0)
    )

    node = tree.components[end]
    @test node isa Parallel
    @test ComposedDistributions.component_names(node) ==
        (:admission, :notification)
end

@testitem "@events: an unfilled hole throws naming it" begin
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        a → b → c
    end
    @test_throws "c" fill_events(
        skel; a = Gamma(2.0, 1.0), b = LogNormal(0.5, 0.4)
    )
end

@testitem "@events: an unknown fill key throws" begin
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        a → b
    end
    @test_throws ArgumentError fill_events(
        skel;
        a = Gamma(2.0, 1.0), b = LogNormal(0.5, 0.4), z = Gamma(1.0, 1.0)
    )
end

@testitem "@events: a reused event name is rejected" begin
    @test_throws ArgumentError (
        @events begin
            a → a
        end
    )
end

@testitem "@events: an @uncertain leaf fill stays uncertain" begin
    using ComposedDistributions: Uncertain
    using ComposedDistributions: fill_events
    using Distributions

    skel = @events begin
        onset → admission
    end
    tree = fill_events(
        skel;
        onset = (@uncertain Gamma(alpha ~ Normal(0.7, 0.2), 1.0)),
        admission = LogNormal(0.5, 0.4)
    )

    @test has_uncertain(tree)
    @test tree.components[1] isa Uncertain
end

@testitem "@events: the realistic tree builds, rands and scores" begin
    using ComposedDistributions: fill_events
    using Distributions
    using Random

    skel = @events begin
        onset → admission → (death | discharge)
    end
    tree = fill_events(
        skel;
        onset = Gamma(2.0, 1.0),
        admission = LogNormal(0.5, 0.4),
        death = (Gamma(1.5, 1.0), 0.3),
        discharge = Gamma(2.0, 1.5)
    )

    @test event_names(tree) ==
        event_names(
        sequential(
            :onset => Gamma(2.0, 1.0),
            :admission => LogNormal(0.5, 0.4),
            :death_or_discharge => resolve(
                :death => Gamma(1.5, 1.0), :discharge => Gamma(2.0, 1.5);
                share = (; death = 0.3)
            )
        )
    )

    draw = rand(MersenneTwister(1), tree)
    @test draw isa NamedTuple
    @test isfinite(logpdf(tree, draw))
end

@testitem "@events: a line for each delay gives the tree" begin
    using ComposedDistributions, Distributions
    using ComposedDistributions: fill_events

    cfr = 0.3
    tree = @events begin
        onset → admission → (death | discharge)
        onset ~ Gamma(alpha ~ Normal(2.0, 0.2), theta = 1.0)
        admission ~ 2.0
        death ~ (Gamma(1.5, 1.0), cfr)
        discharge ~ Gamma(2.0, 1.5)
    end
    skeleton = @events onset → admission → (death | discharge)
    @test tree == fill_events(
        skeleton;
        onset = uncertain(Gamma, Normal(2.0, 0.2), 1.0), admission = 2.0,
        death = (Gamma(1.5, 1.0), 0.3), discharge = Gamma(2.0, 1.5)
    )
    # The lines can be in any order, and hold trees.
    part = sequential(:x => Gamma(2.0, 1.0), :y => Gamma(1.0, 1.0))
    @test (
        @events begin
            b ~ part
            a → b
            a ~ no_event()
        end
    ) == sequential(:a => no_event(), :b => part)

    @test_throws "`b` was not filled" @events begin
        a → b
        a ~ Gamma(2.0, 1.0)
    end
    @test_throws "unknown fill key `c`" @events begin
        a → b
        a ~ Gamma(2.0, 1.0)
        b ~ Gamma(2.0, 1.0)
        c ~ Gamma(2.0, 1.0)
    end
    expand(ex) = macroexpand(@__MODULE__, ex)
    @test_throws "more than one delay" expand(
        :(
            @events begin
                a → b
                a ~ 1.0
                a ~ 2.0
            end
        )
    )
    @test_throws "write one diagram" expand(
        :(
            @events begin
                a → b
                b → c
            end
        )
    )
    @test_throws "follows the name of an event" expand(
        :(
            @events begin
                a → b
                a → b ~ 1.0
            end
        )
    )
end
