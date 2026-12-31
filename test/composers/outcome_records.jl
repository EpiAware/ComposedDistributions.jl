# A resolve or compete node nested in a step-keyed composer records which
# outcome occurred: its slot holds a nested record keyed by the outcomes.

@testsnippet OutcomeRecordTrees begin
    using ComposedDistributions, Distributions, Random

    race = compete(:transmit => Gamma(2.5, 2.0), :isolate => Gamma(3.0, 1.0))
    onset = LogNormal(1.5, 0.5)
    contacts = compose((contact = race, onset = onset))
    cfr = resolve(
        :death => Gamma(2.0, 3.0), :recover => no_event();
        share = (; death = 0.3)
    )
    admit = Gamma(2.0, 1.0)
    chain = sequential(:onset_admit => admit, :admit_resolve => cfr)
end

@testitem "outcome records: a draw records the winning cause" setup = [
    OutcomeRecordTrees,
] begin
    x = rand(Xoshiro(2), contacts)
    @test keys(x) == (:contact, :onset)
    @test keys(x.contact) == (:transmit, :isolate)
    @test count(!ismissing, values(x.contact)) == 1
    # The cause draw matches the bare node's own event record.
    @test isequal(x.contact, Base.tail(rand(Xoshiro(2), race)))
    draws = rand(Xoshiro(3), contacts, 200)
    @test all(r -> count(!ismissing, values(r)) == 1, draws.contact)
end

@testitem "outcome records: a nested record scores time and cause" setup = [
    OutcomeRecordTrees,
] begin
    x = (contact = (transmit = missing, isolate = 1.29), onset = 3.73)
    joint = logpdf(race, (origin = 0.0, transmit = missing, isolate = 1.29))
    @test logpdf(contacts, x) ≈ joint + logpdf(onset, 3.73)
    # A plain time is scored marginal over the cause.
    marginal = logpdf(contacts, (contact = 1.29, onset = 3.73))
    @test marginal ≈ logpdf(race, 1.29) + logpdf(onset, 3.73)
    # The two causes' joint densities add up to the marginal one.
    other = (contact = (transmit = 1.29, isolate = missing), onset = 3.73)
    @test log(exp(logpdf(contacts, x)) + exp(logpdf(contacts, other))) ≈
        marginal
    # An unobserved cause and time leaves the slot marginalised.
    none = (contact = (transmit = missing, isolate = missing), onset = 3.73)
    @test logpdf(contacts, none) ≈ logpdf(onset, 3.73)
    # The order of the cause fields does not matter.
    swapped = (onset = 3.73, contact = (isolate = 1.29, transmit = missing))
    @test logpdf(contacts, swapped) ≈ logpdf(contacts, x)
end

@testitem "outcome records: a chain ending in a resolution" setup = [
    OutcomeRecordTrees,
] begin
    x = (onset_admit = 1.0, admit_resolve = (death = 2.0, recover = missing))
    @test logpdf(chain, x) ≈
        logpdf(admit, 1.0) + log(0.3) + logpdf(Gamma(2.0, 3.0), 2.0)
    draws = [rand(Xoshiro(i), chain) for i in 1:50]
    @test all(r -> keys(r.admit_resolve) == (:death, :recover), draws)
    @test all(r -> isfinite(logpdf(chain, r)), draws)
end

@testitem "outcome records: a nested tree joins the slot names" setup = [
    OutcomeRecordTrees,
] begin
    tree = compose((x = compose((c = race, o = onset)), y = admit))
    r = rand(Xoshiro(1), tree)
    @test keys(r) == (:x_c, :x_o, :y)
    @test keys(r.x_c) == (:transmit, :isolate)
    @test logpdf(tree, r) ≈
        logpdf(race, merge((origin = 0.0,), r.x_c)) + logpdf(onset, r.x_o) +
        logpdf(admit, r.y)
end

@testitem "outcome records: a nested record outside a one_of slot errors" setup = [
    OutcomeRecordTrees,
] begin
    bad = (contact = 1.0, onset = (transmit = 1.0,))
    @test_throws ArgumentError logpdf(contacts, bad)
end

@testitem "outcome records: a record naming other outcomes errors" setup = [
    OutcomeRecordTrees,
] begin
    both = (contact = (transmit = 1.0, isolate = 1.29), onset = 3.73)
    @test_throws ArgumentError logpdf(contacts, both)
    other = (contact = (transmit = missing, spread = 1.29), onset = 3.73)
    @test_throws ArgumentError logpdf(contacts, other)
end

@testitem "outcome records: a varying slot records the winning cause" setup = [
    OutcomeRecordTrees,
] begin
    vrace = varying(_ -> race; reference = race)
    tree = compose((contact = vrace, onset = onset))
    tree = instantiate(tree; time = 1.0)
    x = rand(Xoshiro(2), tree)
    @test isequal(x, rand(Xoshiro(2), contacts))
    @test logpdf(tree, x) ≈ logpdf(contacts, x)
end

@testitem "outcome records: a chain stops after an unrealised event" setup = [
    OutcomeRecordTrees,
] begin
    long = sequential(:a => chain, :b => admit, :c => race)
    draws = [rand(Xoshiro(i), long) for i in 1:50]
    @test keys(first(draws)) == (:a_onset_admit, :a_admit_resolve, :b, :c)
    # Recovery ends the chain, so every later slot is unrealised.
    stopped = filter(r -> ismissing(r.a_admit_resolve.death), draws)
    @test !isempty(stopped)
    @test all(r -> ismissing(r.b), stopped)
    @test all(r -> keys(r.c) == (:transmit, :isolate), stopped)
    @test all(r -> all(ismissing, values(r.c)), stopped)
end

@testitem "Scoring a step-keyed record of leaf delays does not allocate" begin
    using ComposedDistributions, Distributions

    tree = parallel(
        :path => sequential(
            :onset_admit => LogNormal(1.5, 0.5), :admit_death => Gamma(2.0, 1.5)
        ),
        :report => Gamma(2.0, 1.0)
    )
    record = (path_onset_admit = 2.0, path_admit_death = 3.0, report = 1.0)
    score(d, x) = @allocated logpdf(d, x)
    score(tree, record)
    @test score(tree, record) == 0
end
