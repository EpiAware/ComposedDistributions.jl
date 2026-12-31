# Composing distributions

This tutorial builds a model of a hospital pathway one piece at a time, simulates patients from it, scores a data set and then changes the model.

```julia
using ComposedDistributions
using ComposedDistributions: event, prune, splice, tie, update
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Join delays

There are five ways to join delays, and each takes the result of any other.

|                                                     Function |                                      The events |
| ------------------------------------------------------------:| -----------------------------------------------:|
| [`sequential`](/lib/public#ComposedDistributions.sequential) |                              follow one another |
|     [`parallel`](/lib/public#ComposedDistributions.parallel) |                       start from the same event |
|       [`resolve`](/lib/public#ComposedDistributions.resolve) |    are alternatives, with probabilities you set |
|       [`compete`](/lib/public#ComposedDistributions.compete) |                 race, and the first one happens |
|         [`choose`](/lib/public#ComposedDistributions.choose) | are alternatives, picked by a field in the data |

[`compose`](/lib/public#ComposedDistributions.compose) builds a whole tree from named branches. Here patients are admitted after onset and then die or are discharged, and each case is also reported.

```julia
tree = compose(
    (
        path = sequential(
            :onset_admit => LogNormal(1.5, 0.4),
            :admit_outcome => resolve(
                :death => (Gamma(4.0, 2.0), 0.3), :discharge => Gamma(3.0, 3.0)
            ),
        ),
        onset_report = Gamma(2.0, 2.0),
    )
)
```

```ansi
Parallel (2 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: LogNormal(1.5, 0.4)
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.3): Gamma(4.0, 2.0)
│     └─ discharge (p = 0.7): Gamma(3.0, 3.0)
└─ onset_report: Gamma(2.0, 2.0)

```

## Simulate patients

`rand` gives every delay for each patient.

```julia
patients = rand(Xoshiro(2), tree, 200)
rand(Xoshiro(2), tree)
```

```ansi
(path_onset_admit = 4.471415844281382, path_admit_outcome = (death = missing, discharge = 3.8800321559896576), onset_report = 2.471874821326618)
```

Each row below is one patient, from onset to outcome.

```julia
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
```

![](edgdyse.png){width=600px height=450px}

## Score a data set

`logpdf` scores all the patients at once. [`update`](/lib/public#ComposedDistributions.update) puts a new delay in place of an old one, so the fit of different values can be compared. The likelihood is highest near the admission delay that the patients were simulated with, `mu = 1.5`.

```julia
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
```

![](zieqtrq.png){width=600px height=450px}

To fit a tree, use [DistributionsInference.jl](https://distributionsinference.epiaware.org/stable/).

## Find a part

[`event`](/lib/public#ComposedDistributions.event) takes the names on the way to a part of the tree.

```julia
event(tree, :path, :admit_outcome)
```

```ansi
Resolve (2 outcomes)
├─ death (p = 0.3): Gamma(4.0, 2.0)
└─ discharge (p = 0.7): Gamma(3.0, 3.0)

```

[`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) lists every part, with its parameters.

```julia
composed_to_table(tree)
```

```ansi
composed table (17 rows)
  edge                             param      node        role   value  support      prior
  ───────────────────────────────  ─────────  ──────────  ─────  ─────  ───────────  ─────
                                              Parallel    node                            
  path                                        Sequential  node                            
  path.onset_admit                            LogNormal   node                            
  path.onset_admit                 mu         LogNormal   param  1.5    (-Inf, Inf)       
  path.onset_admit                 sigma      LogNormal   param  0.4    (0.0, Inf)        
  path.admit_outcome                          Resolve     node                            
  path.admit_outcome.death                    Gamma       node                            
  path.admit_outcome.death         alpha      Gamma       param  4.0    (0.0, Inf)        
  path.admit_outcome.death         theta      Gamma       param  2.0    (0.0, Inf)        
  path.admit_outcome.discharge                Gamma       node                            
  path.admit_outcome.discharge     alpha      Gamma       param  3.0    (0.0, Inf)        
  path.admit_outcome.discharge     theta      Gamma       param  3.0    (0.0, Inf)        
  path.admit_outcome.branch_probs  death      Resolve     param  0.3    (0.0, 1.0)        
  path.admit_outcome.branch_probs  discharge  Resolve     param  0.7    (0.0, 1.0)        
  onset_report                                Gamma       node                            
  onset_report                     alpha      Gamma       param  2.0    (0.0, Inf)        
  onset_report                     theta      Gamma       param  2.0    (0.0, Inf)        
```

## Change the model

[`splice`](/lib/public#ComposedDistributions.splice) adds a step. Here admission is followed by a wait for a bed.

```julia
splice(tree, (:path, :onset_admit); after = :bed_wait => Exponential(0.5))
```

```ansi
Parallel (2 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: Sequential (2 steps)
│  │  ├─ onset_admit: LogNormal(1.5, 0.4)
│  │  └─ bed_wait: Exponential(0.5)
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.3): Gamma(4.0, 2.0)
│     └─ discharge (p = 0.7): Gamma(3.0, 3.0)
└─ onset_report: Gamma(2.0, 2.0)

```

A plain number is a step of fixed length. Here every report comes two days after onset.

```julia
update(tree, :onset_report => 2.0)
```

```ansi
Parallel (2 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: LogNormal(1.5, 0.4)
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.3): Gamma(4.0, 2.0)
│     └─ discharge (p = 0.7): Gamma(3.0, 3.0)
└─ onset_report: Dirac(2.0)

```

[`prune`](/lib/public#ComposedDistributions.prune) removes a branch.

```julia
prune(
    compose(
        (
            onset_admit = LogNormal(1.5, 0.4), onset_report = Gamma(2.0, 2.0),
            onset_test = Gamma(1.0, 1.0),
        )
    ), :onset_test
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: LogNormal(1.5, 0.4)
└─ onset_report: Gamma(2.0, 2.0)

```

[`tie`](/lib/public#ComposedDistributions.tie) makes two delays share their parameters in a fit.

```julia
tie(
    compose((a = Gamma(2.0, 1.0), b = Gamma(2.0, 1.0))), :a, :b;
    name = :same_delay
)
```

```ansi
Parallel (2 branches)
├─ a: shared(:same_delay, Gamma(2.0, 1.0))
└─ b: shared(:same_delay, Gamma(2.0, 1.0))

```

## Give parameters priors

[`uncertain`](/lib/public#ComposedDistributions.uncertain) gives the parameters you name a prior, and leaves the rest fixed.

```julia
uncertain(
    tree;
    onset_report = (
        alpha = LogNormal(0.7, 0.3), theta = LogNormal(0.7, 0.3),
    )
)
```

```ansi
Parallel (2 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: LogNormal(1.5, 0.4)
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.3): Gamma(4.0, 2.0)
│     └─ discharge (p = 0.7): Gamma(3.0, 3.0)
└─ onset_report: Gamma(alpha ~ LogNormal(0.7, 0.3), theta ~ LogNormal(0.7, 0.3))

```

## Build from a table

`compose` also takes a table with a `name` and a `dist` column.

```julia
compose(
    [
        (name = :onset_admit, dist = LogNormal(1.5, 0.4)),
        (name = :onset_report, dist = Gamma(2.0, 2.0)),
    ]
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: LogNormal(1.5, 0.4)
└─ onset_report: Gamma(2.0, 2.0)

```

## Pick a branch from the data

With [`choose`](/lib/public#ComposedDistributions.choose), a field in the data says which delay applies.

```julia
by_route = choose(:hospital => Gamma(2.0, 1.0), :community => Gamma(4.0, 2.0))
logpdf(by_route, 3.0; kind = :community)
```

```ansi
-2.768511325463507
```

## Where next
- [Concepts](/explanation/concepts#concepts) lists every function, grouped by what it does.

- [Delay chains](/tutorials/linear-chain#linear-chain) and [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) look closer at two of the ways to join delays.

- [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring) scores events known only to the day.
