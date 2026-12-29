# # [Drawing a tree with `@events`](@id event-skeletons)
#
# [`@events`](@ref) builds a tree from a diagram of its events and a line for each delay.
# The diagram alone can be filled more than once, for several pathogens that share a pathway.

using ComposedDistributions
using ComposedDistributions: fill_events
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Draw the pathway
#
# `→` (typed `\to`) means "then" and `|` means "or".
# Each line with `~` gives the delay to one event.
# An outcome with a probability makes a [`resolve`](@ref) node, and the last outcome takes what is left.

@events begin
    onset → admission → (death | discharge)
    onset ~ Gamma(2.0, 1.0)
    admission ~ LogNormal(1.5, 0.4)
    death ~ (Gamma(4.0, 2.0), 0.12)
    discharge ~ Gamma(3.0, 3.0)
end

# `~` inside a delay gives a parameter a prior, as in [`@uncertain`](@ref).

@events begin
    onset → admission
    onset ~ Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission ~ LogNormal(1.5, 0.4)
end

# ## One pathway for two pathogens
#
# With no delays, `@events` keeps the diagram, and [`fill_events`](@ref ComposedDistributions.fill_events) puts in the delays for each pathogen.

pathway = @events onset → admission → (death | discharge)

pathogen_a = fill_events(
    pathway;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(1.5, 0.4),
    death = (Gamma(4.0, 2.0), 0.12),
    discharge = Gamma(3.0, 3.0)
)

# The second pathogen uses the same diagram.

pathogen_b = fill_events(
    pathway;
    onset = Gamma(4.0, 2.0),
    admission = LogNormal(1.0, 0.4),
    death = (Gamma(3.0, 1.5), 0.4),
    discharge = Gamma(5.0, 3.0)
)

# Patients with the second pathogen fall ill later and die more often.

function patients(tree, label; n = 4000)
    draws = rand(Xoshiro(1), tree, n)
    ending = draws.death_or_discharge
    return (
        t = draws.onset .+ draws.admission .+
            [coalesce(e.death, e.discharge) for e in ending],
        outcome = [ismissing(e.death) ? "discharge" : "death" for e in ending],
        pathogen = fill(label, n),
    )
end
draw(
    (
        data(patients(pathogen_a, "pathogen A")) +
            data(patients(pathogen_b, "pathogen B"))
    ) *
        mapping(
        :t => "Infection to outcome (days)", color = :outcome => "",
        stack = :outcome, col = :pathogen
    ) *
        histogram(; bins = 0:2:60);
    axis = (ylabel = "Patients",)
)

# ## Other pathways
#
# With no probabilities the outcomes race, as in [`compete`](@ref).

fill_events(
    pathway;
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    death = Gamma(4.0, 2.0), discharge = Gamma(3.0, 3.0)
)

# `&` runs two branches from the same event.

fill_events(
    @events(onset → (admission & notification));
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    notification = Gamma(1.0, 1.0)
)

# An outcome can be a path of its own.
# Its outcomes always race, because a path has no single probability.

fill_events(
    @events(onset → admission → ((icu → death) | discharge));
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    icu = Gamma(1.2, 1.0), death = Gamma(4.0, 2.0),
    discharge = Gamma(3.0, 3.0)
)

# A name also takes anything else that works as a delay in a tree: a [`shared`](@ref), [`uncertain`](@ref) or [`varying`](@ref) one, or a whole tree.

# ## Where next
#
# - [Composing distributions](@ref composing-distributions) shows how to change a tree once it is built.
# - [Competing outcomes](@ref competing-outcomes) compares `resolve` and `compete`.
