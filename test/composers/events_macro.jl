@testsnippet Pathways begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: Pathway

    a, b, c = Gamma(2.0, 1.0), LogNormal(0.5, 0.4), Gamma(1.5, 1.0)
    d = Gamma(2.0, 1.5)
    const pathway = @events begin
        infection --> onset --> admission --> outcome
        outcome = death | discharge
    end
end

@testitem "@events: the block, the keywords and the functions give one tree" setup = [
    Pathways,
] begin
    by_block = @uncertain pathway begin
        onset = a
        admission = b
        death = c
        death.share = 0.3
        discharge = d
    end
    by_keyword = uncertain(
        pathway; onset = a, admission = b, death = c, discharge = d,
        share = (; death = 0.3)
    )
    by_function = sequential(
        :onset => a, :admission => b,
        :outcome => resolve((death = c, discharge = d); share = (; death = 0.3))
    )
    @test by_block == by_function
    @test by_keyword == by_function
    @test event_names(by_block) ==
        (:origin, :onset, :admission, :death, :discharge)
    draw = rand(Xoshiro(1), by_block)
    @test keys(draw) == (:onset, :admission, :outcome)
    @test logpdf(by_block, draw) == logpdf(by_function, draw)
    # The last outcome can have the share that is left.
    @test uncertain(
        pathway; onset = a, admission = b, death = c, discharge = d,
        share = (death = 0.3, discharge = 0.7)
    ) == by_function
    # The type of a tree filled in a model is known.
    fill_in(x) = uncertain(
        pathway; onset = Gamma(x, 1.0), admission = 2.0,
        death = Gamma(1.5, 1.0), discharge = Exponential(x),
        share = (; death = x / 10)
    )
    @test (@inferred fill_in(3.0)).components[1] == Gamma(3.0, 1.0)
end

@testitem "@events: each sign is its function" setup = [Pathways] begin
    x = (; a, b)
    @test uncertain(@events(s --> a); a) == sequential(:a => a)
    @test uncertain(@events(s --> a --> b); x...) == sequential(x)
    @test uncertain(@events(s --> (a & b)); x...) == parallel(x)
    @test uncertain(@events(s --> compete(a, b)); x...) == compete(x)
    @test uncertain(@events(s --> (a | b)); x..., share = (; a = 0.3)) ==
        resolve(x; share = (; a = 0.3))
    # Chains, splits and forks of three.
    @test uncertain(@events(s --> (a & b & c)); x..., c) ==
        parallel((; a, b, c))
    @test uncertain(@events(s --> compete(a, b, c)); x..., c) ==
        compete((; a, b, c))
    prior = Dirichlet([3.0, 1.0, 6.0])
    three = @events begin
        s --> end_of_stay
        end_of_stay = a | b | c
    end
    @test uncertain(three; x..., c, share = (; end_of_stay = prior)) ==
        resolve((; a, b, c); share = prior)
    # Groups with no name take those of their parts.
    nested = @events s --> ((a | b) & c) --> d
    tree = uncertain(nested; x..., c, d, share = (; a = 0.3))
    @test tree == sequential(
        :a_or_b_and_c => parallel(
            :a_or_b => resolve(x; share = (; a = 0.3)), :c => c
        ), :d => d
    )
end

@testitem "@events: an outcome that is a chain" setup = [Pathways] begin
    chain = sequential(:icu => a, :death => c)
    split = @events s --> ((icu --> death) | discharge)
    tree = @uncertain split begin
        icu = a
        icu.share = 0.2
        death = c
        discharge = d
    end
    @test tree == resolve(
        (death = chain, discharge = d); share = (; death = 0.2)
    )
    x = rand(Xoshiro(2), tree)
    @test isfinite(logpdf(tree, x))
    # With a name, the share goes by it.
    named = @events begin
        s --> (severe | discharge)
        severe = icu --> death
    end
    @test uncertain(
        named; icu = a, death = c, discharge = d, share = (; severe = 0.2)
    ) == resolve((severe = chain, discharge = d); share = (; severe = 0.2))
    race = @events s --> compete(icu --> death, discharge)
    @test uncertain(race; icu = a, death = c, discharge = d) ==
        compete((death = chain, discharge = d))
end

@testitem "@events: what is unknown" setup = [Pathways] begin
    tree = @uncertain pathway begin
        onset = Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
        admission = 2.0
        death = c
        death.share ~ Beta(3, 7)
        discharge = no_event()
    end
    @test tree == sequential(
        :onset => uncertain(Gamma; alpha = LogNormal(0.7, 0.2), theta = 1.0),
        :admission => 2.0, :outcome => resolve(
            (death = c, discharge = no_event()); share = (; death = Beta(3, 7))
        )
    )
    @test has_uncertain(tree)
    # Lines hold any delay, in any order.
    part = sequential(:x => a, :y => b)
    chain = @events s --> first --> last
    @test @uncertain(
        chain, begin
            last = part
            first = shared(:tie, a)
        end
    ) == sequential(:first => shared(:tie, a), :last => part)
end

@testitem "@events: a pathway prints as its drawing" setup = [Pathways] begin
    @test repr(pathway) == "infection --> onset --> admission --> outcome\n" *
        "outcome = death | discharge"
    @test pathway isa Pathway
    drawn = @events s --> compete(a --> b, c) --> ((d | e) & f)
    @test repr(drawn) == "s --> compete((a --> b), c) --> ((d | e) & f)"
end

@testitem "@events: what is missing or wrong is named" setup = [
    Pathways,
] begin
    given = (onset = a, admission = b, death = c, discharge = d)
    share = (; death = 0.3)
    @test_throws "no delay is given for `death`, `discharge`" uncertain(
        pathway; onset = a, admission = b
    )
    @test_throws "`x`: not an event" uncertain(pathway; given..., share, x = a)
    @test_throws "`infection` is at time zero" uncertain(
        pathway; given..., share, infection = a
    )
    @test_throws "`onset`: not an outcome" uncertain(
        pathway; given..., share = (; onset = 0.3)
    )
    @test_throws "compete(death, discharge)" uncertain(pathway; given...)

    expand(ex) = macroexpand(@__MODULE__, ex)
    @test_throws "in the diagram twice" expand(:(@events s --> a --> s))
    @test_throws "`groups` by name" expand(:(@events s --> a --> b --> a))
    @test_throws "arrow is `-->`" expand(:(@events s → a))
    @test_throws "event at time zero" expand(:(@events a | b))
    @test_throws "event at time zero" expand(:(@events (a | b) --> c))
    @test_throws "cannot read `f(a)`" expand(:(@events s --> f(a)))
    @test_throws "cannot be named `share`" expand(:(@events s --> share))
    block(lines...) = expand(:(@events $(Expr(:block, lines...))))
    @test_throws "has no delays" block(:(s --> a), :(a ~ Gamma()))
    @test_throws "one diagram" block(:(s --> a), :(a --> b))
    @test_throws "not in the diagram" block(:(s --> a), :(x = b | c))
    @test_throws "more than one line" block(
        :(s --> x), :(x = b | c), :(x = a | c)
    )
    @test_throws "is at time zero" block(:(s --> a), :(s = b | c))
    filled(lines...) = expand(:(@uncertain p $(Expr(:block, lines...))))
    @test_throws "a delay is given by `=`" filled(:(a ~ Gamma()))
    @test_throws "a line is a delay" filled(:(a + b))
    @test_throws "more than one line" filled(:(a = 1.0), :(a = 2.0))
    @test_throws "more than one line" filled(:(a.share = 1), :(a.share ~ b))
end
