# Transmission trees with `branching`

## Introduction

A branching process describes an outbreak case by case: each case has some number of contacts, and each contact may become a new case. [`branching`](/lib/public#ComposedDistributions.branching) makes this a distribution over transmission trees, so simulation is `rand` and the likelihood of an observed tree is `logpdf`. It is built from parts the package already has: an offspring law, a case's own course and a contact's resolution, each an ordinary composed tree.

|                             Modelling concept |                              Composed primitive |
| ---------------------------------------------:| -----------------------------------------------:|
|                   potential contacts per case |       an offspring law, e.g. `NegativeBinomial` |
|        a case's own course (onset, isolation) |                             a `sequential` tree |
|      a contact transmits unless blocked first | `compete(:transmit => gt, :isolate => blocker)` |
| isolation of the infector blocks its contacts |          a `varying` leaf on `parent_isolation` |
|                index cases arriving over time |               `branching(...; seeds = gap_law)` |
|              follow-up ends at a cut-off date |                    the tree record's `obs_time` |
|                  only infected cases are seen |                        `observed = :infections` |

```julia
using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie
```

## The parts of an outbreak

Each case develops symptoms after a log-normal incubation period and isolates a few days later. Each contact of a case would be infected after an exponential generation time, unless the case isolates first. The contact tree reads the infector's isolation time through the covariate `parent_isolation`, so the blocker is a point mass at that time.

```julia
case = sequential(
    :onset => LogNormal(1.5, 0.5), :isolation => Exponential(2.0)
)
isolation_blocker = varying(
    t -> Dirac(t); covariate = :parent_isolation, reference = Dirac(Inf)
)
contact = compete(:transmit => Exponential(5.0), :isolate => isolation_blocker)
offspring = NegativeBinomial(0.5, 0.5 / (0.5 + 3.0))

b = branching(offspring, case, contact)
```

```ansi
Branching distribution
Parameters:
  offspring = NegativeBinomial(0.5, 0.14285714285714285)
  case      = Sequential(LogNormal(1.5, 0.5) -> Exponential(2.0))
  contact   = Compete(transmit~Exponential(5.0) | isolate~varying(parent_isolation -> Dirac(Inf)))
  seeds     = nothing
```

Offspring has mean 3, but isolation cuts transmission short, so fewer contacts become cases.

## Drawing an outbreak

`rand` grows the tree in time order. A budget stops it: here at 200 cases. The tree records where it stopped as its `obs_time`, so the record is right-censored there, just as a line list assembled on that day would be.

```julia
tree = rand(Xoshiro(3), b; max_cases = 200)
(cases = length(tree.cases), obs_time = round(tree.obs_time; digits = 1))
```

```ansi
(cases = 200, obs_time = 15.7)
```

Each case row holds its infector, its generation, its infection time and its course; each contact row holds its outcome and time.

```julia
first(tree.cases, 2)
```

```ansi
2-element Vector{NamedTuple{(:id, :parent, :generation, :infection_time, :n_contacts, :open, :course)}}:
 (id = 1, parent = missing, generation = 0, infection_time = 0.0, n_contacts = 6, open = false, course = (onset = 3.2159352719161802, isolation = 6.772790282150256))
 (id = 2, parent = 1, generation = 1, infection_time = 1.5816485403853584, n_contacts = 1, open = false, course = (onset = 4.430477759673312, isolation = 1.0551519603052197))
```

A case is open when its onward transmission is not fully seen by `obs_time`.

```julia
length(ComposedDistributions.open_cases(tree))
```

```ansi
96
```

`logpdf` scores the whole tree, with survival terms for what had not happened by `obs_time`.

```julia
logpdf(b, tree)
```

```ansi
-1125.205927954179
```

## Introductions over time

Outbreaks often start from several introductions rather than one index case. `seeds` gives the law of the gap between arrivals: here about one introduction every two days. Arrivals do not stop on their own, so the draw needs a budget; `truncated` gives the law of a tree observed to day 30.

```julia
seeded = branching(offspring, case, contact; seeds = Exponential(2.0))
seen = truncated(seeded; on = :infection, upper = 30.0)
outbreak = rand(Xoshiro(7), seen)
length(outbreak.cases)
```

```ansi
906
```

Plotting infections by day separates the introductions (generation 0) from onward transmission.

```julia
infections = (
    day = [c.infection_time for c in outbreak.cases],
    source = [
        c.generation == 0 ? "Introduction" : "Onward transmission"
            for c in outbreak.cases
    ],
)
plt = data(infections) *
    mapping(:day => "Day of infection", color = :source => "") *
    histogram(; bins = 0:2:30)
draw(plt; axis = (ylabel = "Infections",))
```

![](aihctlv.png){width=600px height=450px}

## When only infections are seen

Contact tracing is rarely complete. A record with `observed = :infections` keeps only the contacts that infected someone. Each case then scores the timing of the infections it caused and how many it caused by `obs_time`, through the offspring law thinned by the share of contacts that infect by then.

```julia
infections_only = rand(
    Xoshiro(11), seeded; max_time = 30.0, observed = :infections
)
logpdf(seeded, infections_only)
```

```ansi
-4715.202471047365
```

The likelihood of that record across the mean number of contacts shows how much it says about transmission.

```julia
means = 1.0:0.25:6.0
loglik = map(means) do R
    law = NegativeBinomial(0.5, 0.5 / (0.5 + R))
    logpdf(
        branching(law, case, contact; seeds = Exponential(2.0)),
        infections_only
    )
end
profile = (mean = collect(means), loglik = loglik .- maximum(loglik))
draw(
    data(profile) * mapping(
        :mean => "Mean contacts per case",
        :loglik => "Log-likelihood (relative)"
    ) * visual(Lines)
)
```

![](wsrvxsl.png){width=600px height=450px}

## Forecasting from what is seen

A forecast continues an observed tree. It keeps every case and contact seen by `obs_time`, and draws what each case had not yet shown given that it happens later.

```julia
observed = rand(Xoshiro(13), seeded; max_time = 12.0)
forecasts = [
    length(rand(Xoshiro(k), seeded; given = observed, max_time = 15.0).cases)
        for k in 1:20
]
(seen_by_day_12 = length(observed.cases), by_day_15 = median(forecasts))
```

```ansi
(seen_by_day_12 = 261, by_day_15 = 832.5)
```

## Where next
- [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) for the race behind the contact tree.

- [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring) for how `obs_time` censors a record.

- [Time- and covariate-varying distributions](/how-to/varying-distributions#varying-distributions) for the `parent_isolation` covariate.
