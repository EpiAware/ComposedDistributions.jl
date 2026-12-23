# Transmission trees: the likelihood of many small outbreaks, next to the same
# density written out by hand.

SUITE["Transmission trees"] = BenchmarkGroup()

function tree_score_by_hand(offspring, onset, isolation, gap, cases, contacts)
    total = 0.0
    for c in cases
        total += logpdf(offspring, c.contacts) + logpdf(onset, c.onset) +
            logpdf(isolation, c.isolation)
    end
    for c in contacts
        total += c.infected ? logpdf(gap, c.time) : logccdf(gap, c.isolated)
    end
    return total
end
tree_score(law, trees) = sum(tree -> logpdf(law, tree), trees)

let
    reproduction, dispersion = 1.6, 0.5
    onset = LogNormal(1.5, 0.5)
    isolation = Exponential(2.0)
    gap = LogNormal(1.6, 0.5)
    offspring = NegativeBinomial(
        dispersion, dispersion / (dispersion + reproduction)
    )
    law = branching(
        offspring, sequential(:onset => onset, :isolation => isolation),
        compete(
            :birth => gap,
            :isolate => varying(
                t -> Dirac(t); covariate = :parent_isolation,
                reference = Dirac(Inf)
            )
        )
    )
    drawn = [rand(Xoshiro(s), law; max_individuals = 60) for s in 1:60]
    outbreaks = filter(tree -> !isfinite(tree.obs_time), drawn)

    # The same data for the hand version: each case's contacts and two delays,
    # then whether each contact infected, when, and its parent's isolation.
    cases = [
        (; contacts = Int(c.n_children), c.course.onset, c.course.isolation)
            for tree in outbreaks for c in tree.individuals
    ]
    contacts = [
        (;
            infected = c.outcome === :birth, c.time,
            isolated = sum(tree.individuals[c.parent].course),
        ) for tree in outbreaks for c in tree.children
    ]
    parts = (offspring, onset, isolation, gap, cases, contacts)
    tree_score(law, outbreaks) ≈ tree_score_by_hand(parts...) ||
        error("the density written by hand is not that of the trees")

    SUITE["Transmission trees"]["finished outbreaks"] =
        @benchmarkable tree_score($law, $outbreaks)
    SUITE["Transmission trees"]["finished outbreaks by hand"] =
        @benchmarkable tree_score_by_hand($parts...)
end
