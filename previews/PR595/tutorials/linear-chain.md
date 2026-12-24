# Delay chains, additive moments, and collapsing

A patient's path is often several steps in a row, each starting where the last one ended. [`sequential`](/lib/public#ComposedDistributions.sequential) joins the steps, and [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution) gives the total.

```julia
using ComposedDistributions
using ComposedDistributions: event
using Distributions
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## A chain of steps

```julia
chain = sequential(
    :infection_onset => LogNormal(1.5, 0.4),
    :onset_admit => Gamma(2.0, 1.5),
    :admit_death => Gamma(3.0, 2.0)
)
```

```ansi
Sequential (3 steps)
├─ infection_onset: LogNormal(1.5, 0.4)
├─ onset_admit: Gamma(2.0, 1.5)
└─ admit_death: Gamma(3.0, 2.0)

```

## The total

The total is one distribution, with the events in between left out. Each step moves it to the right and widens it.

```julia
total = observed_distribution(chain)

ts = collect(0.0:0.1:35.0)
labels = ["infection to onset", "infection to admission", "infection to death"]
stages = [
    event(chain, :infection_onset),
    observed_distribution(
        sequential(event(chain, :infection_onset), event(chain, :onset_admit))
    ),
    total,
]
densities = (
    t = repeat(ts, 3),
    density = reduce(vcat, [pdf.(stage, ts) for stage in stages]),
    stage = repeat(labels; inner = length(ts)),
)
draw(
    data(densities) *
        mapping(
        :t => "Time since infection (days)", :density => "Density",
        color = :stage => presorted => ""
    ) *
        visual(Lines, linewidth = 2)
)
```

![](jhjiddo.png){width=600px height=450px}

The mean of the total is the sum of the means of the steps, and the same is true of the variance.

```julia
mean(chain), var(chain)
```

```ansi
(13.854955811237435, 20.589754629448628)
```

## The chain inside a larger model

A chain is a delay like any other, so it can be one branch of a larger tree.

```julia
compose((to_death = chain, infection_report = Gamma(2.0, 3.0)))
```

```ansi
Parallel (2 branches)
├─ to_death: Sequential (3 steps)
│  ├─ infection_onset: LogNormal(1.5, 0.4)
│  ├─ onset_admit: Gamma(2.0, 1.5)
│  └─ admit_death: Gamma(3.0, 2.0)
└─ infection_report: Gamma(2.0, 3.0)

```

## Where next
- [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) ends a chain in one of several outcomes.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/stable/) turns a chain into compartments for an ODE model.
