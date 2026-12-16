# Getting started

Welcome to the `ComposedDistributions` documentation. This page is the quickstart. The home page is generated from the README, so it stays short; put the walkthrough a new user needs here and grow it into tutorials as the package develops.

## Installation

```julia
using Pkg
Pkg.add("ComposedDistributions")
```

Load the package:

```julia
using ComposedDistributions
```

This brings the composers and the record tools into scope.

## What ComposedDistributions does

A composed distribution is a multi-state event process: named events linked by delays, wired into a tree. The same object scores an observed record with `logpdf` and simulates a new one with `rand`, so a model is built once and used in both directions. See [Why ComposedDistributions?](../index.md) on the home page for the full motivation, and [Concepts](/explanation/concepts#concepts) for the four layers and the verb that builds each one.

## A first example

A hospital pathway: an admission delay with literature uncertainty on its typical duration, then a death-versus-discharge split where the death probability is the case-fatality ratio, alongside a reporting delay truncated at a 21-day cutoff (reports arriving later are excluded) and a referral delay censored at 14 days (a referral still pending at day 14 is recorded as arriving then). Both are plain Distributions.jl wrappers, used here as ordinary leaves.

```julia
using ComposedDistributions
using ComposedDistributions: update
using Distributions, Random
using ComposedDistributions: event

cfr = 0.12   # case-fatality ratio among admitted cases

admission = @uncertain compose((
    path = sequential(
        :onset_admit => LogNormal(Normal(0.0, 0.2), 0.4),
        :admit_outcome => resolve(:death => (Gamma(1.5, 1.0), cfr),
            :discharge => Gamma(2.0, 1.5))),
    onset_report = truncated(Gamma(1.5, 1.0); upper = 21.0),
    onset_referral = censored(Gamma(1.0, 2.0); upper = 14.0)))
```

```ansi
Parallel (3 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: uncertain(LogNormal(0.0, 0.4); mu = Normal(0.0, 0.2))
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.12): Gamma(1.5, 1.0)
│     └─ discharge (p = 0.88): Gamma(2.0, 1.5)
├─ onset_report: truncated(Gamma(1.5, 1.0), nothing, 21.0)
└─ onset_referral: Censored(Gamma(1.0, 2.0); upper=14.0)

```

`admission` prints as the tree it is: three branches off the onset, the admission branch itself a two-step chain ending in the death/discharge split, and the reporting and referral branches keeping their `truncated()` and `censored()` wrappers visible in the printed tree.

The same object simulates a structured record. Scoring needs every uncertain parameter resolved, so `onset_admit` is pinned to a concrete delay before the record is scored.

```julia
record = rand(Xoshiro(1), admission)
```

```ansi
(path_onset_admit = 1.219540408861313, path_admit_outcome = @NamedTuple{death::Union{Missing, Float64}, discharge::Union{Missing, Float64}}((missing, 3.054755933253062)), onset_report = 0.48257329798973975, onset_referral = 0.5073200149288529)
```

The draw is a named record with one field per step and branch, and the outcome slot names which outcome occurred.

```julia
resolved = update(admission, (:path, :onset_admit) => LogNormal(0.0, 0.4))
logpdf(resolved, record)
```

```ansi
-3.855699061098239
```

Its full structure reads as a flat table, keyed by edge and parameter name; `onset_admit`'s `mu` carries the uncertainty prior attached above (its reported value, `0.0`, is the `LogNormal` family's own default, which here also happens to be the prior's centre), and the death/discharge split shows up as its own `branch_probs` rows.

```julia
composed_to_table(admission)
```

```ansi
composed table (27 rows)
  edge                             param      node        role       value  support     prior           
  ───────────────────────────────  ─────────  ──────────  ─────────  ─────  ──────────  ────────────────
                                              Parallel    node                                          
  path                                        Sequential  node                                          
  path.onset_admit                            Uncertain   node                                          
  path.onset_admit                            LogNormal   node                                          
  path.onset_admit                 mu         LogNormal   param      0.0    (0.0, Inf)  Normal(0.0, 0.2)
  path.onset_admit                 sigma      LogNormal   param      0.4    (0.0, Inf)                  
  path.admit_outcome                          Resolve     node                                          
  path.admit_outcome.death                    Gamma       node                                          
  path.admit_outcome.death         alpha      Gamma       param      1.5    (0.0, Inf)                  
  path.admit_outcome.death         theta      Gamma       param      1.0    (0.0, Inf)                  
  path.admit_outcome.discharge                Gamma       node                                          
  path.admit_outcome.discharge     alpha      Gamma       param      2.0    (0.0, Inf)                  
  path.admit_outcome.discharge     theta      Gamma       param      1.5    (0.0, Inf)                  
  path.admit_outcome.branch_probs  death      Resolve     param      0.12   (0.0, 1.0)                  
  path.admit_outcome.branch_probs  discharge  Resolve     param      0.88   (0.0, 1.0)                  
  onset_report                                Truncated   node                                          
  onset_report                     lower      Truncated   attribute                                     
  onset_report                     upper      Truncated   attribute  21.0                               
  onset_report                                Gamma       node                                          
  onset_report                     alpha      Gamma       param      1.5    (0.0, Inf)                  
  onset_report                     theta      Gamma       param      1.0    (0.0, Inf)                  
  onset_referral                              Censored    node                                          
  onset_referral                   lower      Censored    attribute                                     
  onset_referral                   upper      Censored    attribute  14.0                               
  onset_referral                              Gamma       node                                          
  onset_referral                   alpha      Gamma       param      1.0    (0.0, Inf)                  
  onset_referral                   theta      Gamma       param      2.0    (0.0, Inf)                  
```

[`event`](/lib/public#ComposedDistributions.event) fetches any node by its dotted path, so the death outcome's delay is reachable directly.

```julia
event(admission, :path, :admit_outcome, :death)
```

```ansi
Gamma distribution
Parameters:
  α = 1.5
  θ = 1.0
```

The tree still has an [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf, so it estimates rather than scores at one fixed value until that leaf is pinned or fitted.

```julia
has_uncertain(admission)
```

```ansi
true
```

Pinning `onset_admit` to a concrete delay collapses the admission chain to one convolved total via [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution), integrating the intermediate admission event out.

```julia
pinned = update(admission, (:path, :onset_admit) => LogNormal(1.5, 0.4))
total = observed_distribution(event(pinned, :path))
mean(total)
```

```ansi
7.674955811237434
```

Fitting `admission` itself, by estimating the uncertain leaf from data rather than pinning it by hand, is DistributionsInference.jl's job. See its [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) for the full walkthrough.

## Two spellings for named children

Every composer above names its children two equivalent ways: `name => dist` arrow pairs, or a single positional named tuple `(name = dist, …)`. Both spellings lower to the same pairs and build the identical node.

```julia
using ComposedDistributions, Distributions

arrow = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
equals = sequential((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
arrow == equals
```

```ansi
true
```

Use the equals form for hand-written, fixed names, and the arrow form for data-driven or computed names (a `Symbol` built programmatically). The same pairing holds for `parallel`, `resolve`, `compete` and `choose`.

## Uncertain distributions

A literature-reported delay rarely comes with exact parameters. Write the uncertainty inline with [`@uncertain`](/lib/public#ComposedDistributions.@uncertain) (as `onset_admit` does above): a distribution literal in a parameter slot reads as that parameter's prior, the natural spelling of the positional [`uncertain`](/lib/public#ComposedDistributions.uncertain) family form. The result is still a univariate distribution, so it composes as a leaf everywhere, and `rand` draws the marginal (a fresh parameter draw each call). Scoring refuses until concrete values are pinned with [`update`](/lib/public#ComposedDistributions.update), and quantiles and moments report a fixed placeholder for each uncertain parameter (check for a forgotten collapse with `has_uncertain`).

An [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf is one of two _deferred leaves_, resolved to a concrete distribution later rather than fixed at build time. See [Concepts](/explanation/concepts#concepts) for how it relates to its sibling [`Varying`](/lib/public#ComposedDistributions.Varying).

## Learning more
- Find the right verb by intent on the [Concepts](/explanation/concepts#concepts) page.

- Work through the composers end to end in [Composing distributions](/tutorials/composing-distributions#composing-distributions).

- See mutually exclusive outcomes in [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) and multi-step delays in [Delay chains, additive moments, and collapsing](/tutorials/linear-chain#linear-chain).

- Reuse one topology across pathogens or settings with [`@events`](/lib/public#ComposedDistributions.@events) in [Event skeletons](/tutorials/event-skeletons#event-skeletons).

- Want the full interface? See the [Public API](/lib/public#public-api).

- Want the packages ComposedDistributions works alongside? See [Related packages](../index.md) on the home page.

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org) (the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org), our home for epidemiological modelling questions. Please use [GitHub issues](https://github.com/EpiAware/ComposedDistributions.jl/issues) for bug reports and feature requests only.
