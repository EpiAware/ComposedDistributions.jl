# # [Drawing a tree with `@events`](@id drawing-trees)
#
# [`@events`](@ref) draws what happens to one person, and [`@uncertain`](@ref) gives each event its delay.
# One drawing can be used more than once, for several pathogens that share a pathway.

using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
# ## Draw the pathway
#
# `-->` means "then" and `|` means "or".
# The first event is at time zero.
# A line with `=` names a part of the drawing.

pathway = @events begin
    infection --> onset --> admission --> outcome
    outcome = death | discharge
end

# ## Give the events their delays
#
# Each line gives the delay from the event before.
# `death.share` is the chance of death, and the last outcome takes what is left.

pathogen_a = @uncertain pathway begin
    onset = Gamma(2.0, 1.0)
    admission = LogNormal(1.5, 0.4)
    death = Gamma(4.0, 2.0)
    death.share = 0.12
    discharge = Gamma(3.0, 3.0)
end

# ## One pathway for two pathogens
#
# The second pathogen uses the same drawing.

pathogen_b = @uncertain pathway begin
    onset = Gamma(4.0, 2.0)
    admission = LogNormal(1.0, 0.4)
    death = Gamma(3.0, 1.5)
    death.share = 0.4
    discharge = Gamma(5.0, 3.0)
end

# Patients with the second pathogen fall ill later and die more often.

function patients(tree, label; n = 4000)
    draws = rand(Xoshiro(1), tree, n)
    return (
        t = draws.onset .+ draws.admission .+
            [coalesce(e.death, e.discharge) for e in draws.outcome],
        outcome = [
            ismissing(e.death) ? "discharge" : "death" for e in draws.outcome
        ],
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

# ## What is not known
#
# `~` says that something is unknown and gives its prior.
# It goes inside a delay for one of its parameters, and after `share` for the chance of an outcome.

unknown = @uncertain pathway begin
    onset = Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission = LogNormal(1.5, 0.4)
    death = Gamma(4.0, 2.0)
    death.share ~ Beta(3, 7)
    discharge = Gamma(3.0, 3.0)
end

# ## Other pathways
#
# With three or more outcomes, a `Dirichlet` prior for the split gives all their shares.

ward = @events begin
    admission --> outcome
    outcome = death | discharge | transfer
end
@uncertain ward begin
    death = Gamma(4.0, 2.0)
    discharge = Gamma(3.0, 3.0)
    transfer = Gamma(2.0, 1.0)
    outcome.share ~ Dirichlet([1, 8, 1])
end

# In `compete` the first event to happen wins, so there are no shares.

race = @events onset --> compete(admission, recovery)
@uncertain race begin
    admission = LogNormal(1.5, 0.4)
    recovery = Gamma(3.0, 3.0)
end

# `&` runs two branches from the same event.

both = @events infection --> onset --> (admission & notification)
@uncertain both begin
    onset = Gamma(2.0, 1.0)
    admission = LogNormal(1.5, 0.4)
    notification = Gamma(1.0, 1.0)
end

# An outcome can be a chain, in brackets.
# Its share goes by its first event, here the chance of going to intensive care.

intensive = @events admission --> ((icu --> death) | discharge)
@uncertain intensive begin
    icu = Gamma(1.2, 1.0)
    icu.share = 0.2
    death = Gamma(4.0, 2.0)
    discharge = Gamma(3.0, 3.0)
end

# An event also takes anything else that works as a delay in a tree: a [`shared`](@ref) or [`varying`](@ref) one, or a whole tree.
#
# [`uncertain`](@ref) does the same as a function, for delays that come from a program.

uncertain(
    race; admission = LogNormal(1.5, 0.4),
    recovery = uncertain(Gamma; alpha = LogNormal(1.0, 0.3), theta = 3.0)
)

# ## Where next
#
# - [Composing distributions](@ref composing-distributions) shows how to change a tree once it is built.
# - [Competing outcomes](@ref competing-outcomes) compares `resolve` and `compete`.
# - [Branching trees](@ref branching-trees) lets each person infect others, or go back to a place they were in.
