# # [Composing distributions](@id composing-distributions)
#
# This tutorial builds a model of a hospital pathway one piece at a time, simulates patients from it, scores a data set and then changes the model.

using ComposedDistributions
using ComposedDistributions: event, prune, splice, tie, update
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Join delays
#
# There are five ways to join delays, and each takes the result of any other.
#
# | Function | The events |
# |---|---|
# | [`sequential`](@ref) | follow one another |
# | [`parallel`](@ref) | start from the same event |
# | [`resolve`](@ref) | are alternatives, with probabilities you set |
# | [`compete`](@ref) | race, and the first one happens |
# | [`choose`](@ref) | are alternatives, picked by a field in the data |
#
# [`compose`](@ref) builds a whole tree from named branches.
# Here patients are admitted after onset and then die or are discharged, and each case is also reported.

tree = compose(
    (
        path = sequential(
            :onset_admit => LogNormal(1.5, 0.4),
            :admit_outcome => resolve(
                :death => Gamma(4.0, 2.0), :discharge => Gamma(3.0, 3.0);
                share = (; death = 0.3)
            ),
        ),
        onset_report = Gamma(2.0, 2.0),
    )
)

# ## Simulate patients
#
# `rand` gives every delay for each patient.

patients = rand(Xoshiro(2), tree, 200)
rand(Xoshiro(2), tree)

# Each row below is one patient, from onset to outcome.

shown = 1:12
admitted = patients.path_onset_admit[shown]
ending = patients.path_admit_outcome[shown]
finished = admitted .+ [coalesce(e.death, e.discharge) for e in ending]
events = (
    t = [admitted; patients.onset_report[shown]; finished],
    patient = repeat(collect(shown), 3),
    event = [
        fill("admitted", 12); fill("reported", 12);
        [ismissing(e.death) ? "discharged" : "died" for e in ending]
    ],
)
stays = (start = zeros(12), stop = finished, patient = collect(shown))
draw(
    data(stays) *
        mapping(:patient, :start, :stop) *
        visual(Rangebars, color = :grey80, direction = :x) +
        data(events) *
        mapping(:t, :patient, color = :event => "", marker = :event => "") *
        visual(Scatter, markersize = 11);
    axis = (xlabel = "Days since onset", ylabel = "Patient", yticks = 1:12)
)

# ## Score a data set
#
# `logpdf` scores all the patients at once.
# [`update`](@ref ComposedDistributions.update) puts a new delay in place of an old one, so the fit of different values can be compared.
# The likelihood is highest near the admission delay that the patients were simulated with, `mu = 1.5`.

mu = collect(1.35:0.005:1.65)
loglik = [
    logpdf(update(tree, (:path, :onset_admit) => LogNormal(m, 0.4)), patients)
        for m in mu
]
draw(
    data((; mu, loglik)) *
        mapping(
        :mu => "mu of the admission delay", :loglik => "Log-likelihood"
    ) *
        visual(Lines, linewidth = 2)
)

# To fit a tree, use [DistributionsInference.jl](https://distributionsinference.epiaware.org/stable/).

# ## Find a part
#
# [`event`](@ref ComposedDistributions.event) takes the names on the way to a part of the tree.

event(tree, :path, :admit_outcome)

# [`composed_to_table`](@ref) lists every part, with its parameters.

composed_to_table(tree)

# ## Change the model
#
# [`splice`](@ref ComposedDistributions.splice) adds a step.
# Here admission is followed by a wait for a bed.

splice(tree, (:path, :onset_admit); after = :bed_wait => Exponential(0.5))

# A plain number is a step of fixed length.
# Here every report comes two days after onset.

update(tree, :onset_report => 2.0)

# [`prune`](@ref ComposedDistributions.prune) removes a branch.

prune(
    compose(
        (
            onset_admit = LogNormal(1.5, 0.4), onset_report = Gamma(2.0, 2.0),
            onset_test = Gamma(1.0, 1.0),
        )
    ), :onset_test
)

# [`tie`](@ref ComposedDistributions.tie) makes two delays share their parameters in a fit.

tie(
    compose((a = Gamma(2.0, 1.0), b = Gamma(2.0, 1.0))), :a, :b;
    name = :same_delay
)

# ## Give parameters priors
#
# [`uncertain`](@ref) gives the parameters you name a prior, and leaves the rest fixed.

uncertain(
    tree;
    onset_report = (
        alpha = LogNormal(0.7, 0.3), theta = LogNormal(0.7, 0.3),
    )
)

# ## Build from a table
#
# `compose` also takes a table with a `name` and a `dist` column.

compose(
    [
        (name = :onset_admit, dist = LogNormal(1.5, 0.4)),
        (name = :onset_report, dist = Gamma(2.0, 2.0)),
    ]
)

# ## Pick a branch from the data
#
# With [`choose`](@ref), a field in the data says which delay applies.

by_route = choose(:hospital => Gamma(2.0, 1.0), :community => Gamma(4.0, 2.0))
logpdf(by_route, 3.0; kind = :community)

# ## Where next
#
# - [Concepts](@ref concepts) lists every function, grouped by what it does.
# - [Delay chains](@ref linear-chain) and [Competing outcomes](@ref competing-outcomes) look closer at two of the ways to join delays.
# - [Records, censoring and follow-up](@ref records-and-censoring) scores events known only to the day.
