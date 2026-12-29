# # [Competing outcomes: resolve versus compete](@id competing-outcomes)
#
# A patient's path often ends in one of several outcomes, such as death or recovery.
# There are two ways to say which one happens.
#
# - [`resolve`](@ref): each outcome has a probability that you set, such as a case-fatality ratio.
# - [`compete`](@ref): the outcomes race, and whichever comes first happens.

using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
death = Gamma(4.0, 3.0)
recovery = Gamma(5.0, 2.0)

fixed = resolve(:death => death, :recovery => recovery; share = (; death = 0.3))

#-

racing = compete(:death => death, :recovery => recovery)

# ## Simulate outcomes
#
# A draw holds the time of the outcome that happened, and `missing` for the other.

rand(Xoshiro(1), fixed)

# In a race, a slow death is overtaken by recovery, so the deaths that happen are the early ones.

function outcomes(node, label; n = 5000)
    draws = [rand(Xoshiro(i), node; outcome = true) for i in 1:n]
    return (
        t = last.(draws), outcome = string.(first.(draws)),
        node = fill(label, n),
    )
end
draw(
    (
        data(outcomes(fixed, "resolve")) + data(outcomes(racing, "compete"))
    ) *
        mapping(
        :t => "Time to outcome (days)", color = :outcome => "", stack = :outcome,
        col = :node => presorted
    ) *
        histogram(; bins = 0:1:35);
    axis = (ylabel = "Patients",)
)

# ## What a treatment changes
#
# Suppose a treatment shortens recovery.
# With `compete` fewer patients die, because more recover first.
# With `resolve` the share who die stays where you set it.

speed = collect(0.4:0.05:1.6)
die_if(node) = probs(node).death
shares = (
    mean_recovery = repeat(5 .* 2 .* speed, 2),
    share = [
        [die_if(compete(:death => death, :recovery => Gamma(5.0, 2s))) for s in speed];
        [
            die_if(
                resolve(
                    :death => death, :recovery => Gamma(5.0, 2s);
                    share = (; death = 0.3)
                )
            ) for s in speed
        ]
    ],
    node = repeat(["compete", "resolve"]; inner = length(speed)),
)
draw(
    data(shares) *
        mapping(
        :mean_recovery => "Mean time to recovery (days)",
        :share => "Share who die", color = :node => ""
    ) *
        visual(Lines, linewidth = 2)
)

# Use `resolve` when you know the split, and `compete` when it should follow from the delays.

# ## A probability to estimate
#
# Give the first outcome a `Beta` prior when the split is not known, and leave the second with its delay alone.

unknown = resolve(
    :death => death, :recovery => recovery; share = (; death = Beta(3, 7))
)
probs(unknown)

# The probabilities shown are the means of the prior, which allows a wide range of fatality ratios.

risk = 0:0.01:1
draw(
    data((; risk, density = pdf.(Beta(3, 7), risk))) *
        mapping(
        :risk => "Share who die", :density => "Prior density"
    ) *
        visual(Lines, linewidth = 2)
)

# With more than two outcomes, give each its delay and pass a `Dirichlet` prior.

resolve(
    :death => death, :recovery => recovery, :transfer => Gamma(2.0, 2.0);
    share = Dirichlet([2, 6, 2])
)

# ## An outcome that may never happen
#
# [`no_event`](@ref) is an outcome with no time, for the patients who never have the event.

with_survivors = resolve(
    :death => death, :survive => no_event(); share = (; death = 0.3)
)
rand(Xoshiro(4), with_survivors)

# ## An outcome with steps of its own
#
# An outcome can be a chain.
# Here one in five patients on a ward goes on to intensive care.

ward = resolve(
    :home => Gamma(2.0, 2.5),
    :worse => sequential(:icu => Gamma(2.0, 1.0), :discharge => Gamma(3.0, 2.0));
    share = (; home = 0.8)
)
rand(Xoshiro(5), ward)

# A record has a time for each step.
# This patient went to intensive care on day 2 and was still there on day 6.

logpdf(ward, (origin = 0.0, home = missing, icu = 2.0, discharge = missing, obs_time = 6.0))

# In `compete` the first steps race: a patient goes to intensive care if that happens before they would have gone home.

race = compete(
    :home => Gamma(2.0, 2.5),
    :worse => sequential(:icu => Gamma(2.0, 4.0), :discharge => Gamma(3.0, 2.0))
)
probs(race)

# `outcome_time` gives the time to an outcome, or to a step of it, for those it happens to.

mean(outcome_time(race, :icu)), mean(outcome_time(race, :discharge))

# ## At the end of a longer path
#
# Either kind can be the last step of a chain.

sequential(:onset_admit => LogNormal(1.5, 0.4), :admit_outcome => fixed)

# ## Where next
#
# - [Estimating a case fatality ratio in real time](@ref real-time-cfr) fits a `resolve` node to a line list.
# - [Composing distributions](@ref composing-distributions) covers the other ways to join delays.
