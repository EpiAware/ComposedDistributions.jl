# # [Multi-strata trees and parameter uncertainty](@id strata-uncertainty)
#
# Delays differ between regions and change over time, and some are not known exactly.
# A leaf of a tree can say so.
#
# | The delay | Leaf |
# |---|---|
# | depends on something you observe, such as region or date | [`varying`](@ref) |
# | has a parameter you do not know | [`uncertain`](@ref) |
# | is the same in two places | [`shared`](@ref) |
# | is similar, but not the same, across groups | [`pool`](@ref ComposedDistributions.pool) |

using ComposedDistributions
using ComposedDistributions: draw_priors, event, pool, reconstruct, update
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Delays that depend on region and time
#
# Here admission slows as the outbreak grows, and death comes later in the south.

template = sequential(
    :onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.05t)),
    :admit_death => varying(
        r -> r === :north ? LogNormal(1.5, 0.4) : LogNormal(2.0, 0.3);
        covariate = :region, reference = LogNormal(1.5, 0.4)
    )
)

# [`instantiate`](@ref) gives the tree for one region on one day.

instantiate(template; region = :south, time = 5.0)

#-

ts = collect(0.0:0.1:30.0)
onset_to_death(region, day) = pdf.(
    observed_distribution(instantiate(template; region, time = day)), ts
)
settings = [(r, d) for r in (:north, :south) for d in (0.0, 40.0)]
curves = (
    t = repeat(ts, 4),
    density = reduce(vcat, [onset_to_death(r, d) for (r, d) in settings]),
    region = repeat([string(r) for (r, _) in settings]; inner = length(ts)),
    day = repeat(["day $(Int(d))" for (_, d) in settings]; inner = length(ts)),
)
draw(
    data(curves) *
        mapping(
        :t => "Onset to death (days)", :density => "Density",
        color = :region => "", linestyle = :day => ""
    ) *
        visual(Lines, linewidth = 2)
)

# ## A parameter you do not know
#
# An [`uncertain`](@ref) leaf gives a parameter a distribution.
# `rand` draws the parameter first and then the delay, so the draws spread out more.

known = LogNormal(1.5, 0.4)
unknown = uncertain(LogNormal(1.5, 0.4); mu = Normal(1.5, 0.4))

n = 20_000
draws = (
    t = [rand(Xoshiro(1), known, n); [rand(Xoshiro(i), unknown) for i in 1:n]],
    leaf = repeat(["known", "uncertain"]; inner = n),
)
draw(
    data(draws) *
        mapping(:t => "Delay (days)", color = :leaf => "") *
        AlgebraOfGraphics.density(datalimits = (0.0, 25.0));
    axis = (ylabel = "Density",)
)

# In a fit that distribution is the prior.
# A tree with an uncertain leaf cannot be scored until the parameter has a value, which [`update`](@ref ComposedDistributions.update) gives it.

tree = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_death => unknown)
update(tree, :admit_death => LogNormal(1.6, 0.4))

# Each draw of a tree has parameters of its own, so `rand(tree, 100)` is 100 people who each have another `mu`.
# For 100 people with one `mu`, as in one study, draw the parameters first with [`draw_priors`](@ref ComposedDistributions.draw_priors).
# The means of five studies then differ by as much as the prior allows.

study_mean(tree, i) = mean(rand(Xoshiro(i), tree, 1000).admit_death)
(
    each_person = [study_mean(tree, i) for i in 1:5],
    each_study = [study_mean(draw_priors(Xoshiro(i), tree), i) for i in 1:5],
)

# ## Similar, but not the same, across groups
#
# Three districts might have similar delays.
# `pool(:district)` draws each district's parameter from one distribution, whose own parameters are estimated too.
# Districts with few data then borrow from the others.

district() = uncertain(Gamma(2.0, 1.0); alpha = pool(:district))
pooled = compose((north = district(), east = district(), south = district()))

# Without `pool`, each district is on its own.

alone() = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
separate = compose((north = alone(), east = alone(), south = alone()))

# Draws from the two priors show the difference: with pooling, a district with a high shape tends to have neighbours with a high shape.

function prior_shapes(tree, label; n = 400)
    priors = filter(p -> p isa Distribution, composed_to_table(tree).prior)
    trees = [reconstruct(tree, rand.(Xoshiro(i), priors)) for i in 1:n]
    return (
        north = [shape(event(t, :north)) for t in trees],
        east = [shape(event(t, :east)) for t in trees],
        tree = fill(label, n),
    )
end
draw(
    (
        data(prior_shapes(separate, "separate")) +
            data(prior_shapes(pooled, "pooled"))
    ) *
        mapping(
        :north => "Shape in the north", :east => "Shape in the east",
        col = :tree => presorted
    ) *
        visual(Scatter, color = (:steelblue, 0.4), markersize = 6);
    axis = (xscale = log10, yscale = log10)
)

# `pool(:district, population)` takes a population distribution of your own.

# ## The same delay in two places
#
# [`shared`](@ref) with the same tag makes two leaves one parameter in a fit.

compose(
    (
        onset_admit = shared(:delay, Gamma(2.0, 1.0)),
        onset_report = shared(:delay, Gamma(2.0, 1.0)),
    )
)

# ## Where next
#
# - [DistributionsInference.jl](https://distributionsinference.epiaware.org/stable/) fits a tree with uncertain or pooled leaves.
# - [Time- and covariate-varying distributions](@ref varying-distributions) covers `varying` in full.
