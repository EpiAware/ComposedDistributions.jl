# ComposedDistributions

Join the delays between events, such as symptom onset, admission and death, into one distribution that you can simulate from and fit to data.

## Why ComposedDistributions?
- Describe a patient's history as chains, branches and alternative outcomes, using any delay from Distributions.jl.

- Use the same model to simulate records and to score observed ones.

- Give a parameter a distribution when its value is uncertain.

- Print the model as a tree, read its parameters as a table and change one part without rebuilding the rest.

## Getting started

See [documentation](https://composeddistributions.epiaware.org/stable/) for a worked example.

```julia
using Pkg
Pkg.add("ComposedDistributions")
```

The examples below also use Distributions and Random.

A patient is admitted some time after symptom onset, and dies some time after admission. Each step is a delay from Distributions.jl, and `sequential` joins them into one distribution.

```julia
using ComposedDistributions, Distributions, Random

pathway = sequential(
    :onset_admit => LogNormal(1.5, 0.5),
    :admit_death => Gamma(2.0, 4.0))
```

```ansi
Sequential (2 steps)
├─ onset_admit: LogNormal(1.5, 0.5)
└─ admit_death: Gamma(2.0, 4.0)

```

It simulates a record, and scores one.

```julia
record = rand(Xoshiro(1), pathway)
```

```ansi
(onset_admit = 4.326281644712045, admit_death = 9.805051803941074)
```

```julia
logpdf(pathway, record)
```

```ansi
-4.633944703089955
```

Not every patient dies, and the case is also reported. `resolve` ends a chain in one of several outcomes, each with a probability, and `compose` runs branches from the same onset.

```julia
tree = compose((
    path = sequential(
        :onset_admit => LogNormal(1.5, 0.5),
        :admit_outcome => resolve(
            :death => Gamma(2.0, 4.0), :discharge => Gamma(3.0, 3.0);
            share = (; death = 0.12)
        )),
    onset_report = Gamma(1.5, 1.0)))
```

```ansi
Parallel (2 branches)
├─ path: Sequential (2 steps)
│  ├─ onset_admit: LogNormal(1.5, 0.5)
│  └─ admit_outcome: Resolve (2 outcomes)
│     ├─ death (p = 0.12): Gamma(2.0, 4.0)
│     └─ discharge (p = 0.88): Gamma(3.0, 3.0)
└─ onset_report: Gamma(1.5, 1.0)

```

`rand` and `logpdf` work on it in the same way.

```julia
logpdf(tree, rand(Xoshiro(1), tree))
```

```ansi
-6.557734916567648
```

A parameter that is not known exactly can have a prior, written with `~`. `rand` then draws the parameter before the delays.

```julia
uncertain_pathway = @uncertain sequential(
    :onset_admit => LogNormal(mu ~ Normal(1.5, 0.2), sigma = 0.5),
    :admit_death => Gamma(2.0, 4.0))
rand(Xoshiro(1), uncertain_pathway)
```

```ansi
(onset_admit = 5.7639427693179845, admit_death = 3.3078360744209716)
```

The [getting started guide](https://composeddistributions.epiaware.org/stable/tutorials/) uses a larger tree to read the parameter table, edit a node and collapse a chain to its total.

## Relationship to Distributions.jl

ComposedDistributions builds on Distributions.jl rather than replacing it. A composed object is itself a `Distribution`, so `logpdf`, `rand`, `mean` and `var` work on it. For the `cdf` of a chain's total time, use `observed_distribution(chain)`. A leaf is any type implementing the Distributions.jl univariate methods the package calls, whether or not it subtypes `UnivariateDistribution`.

|        Aspect |      Distributions.jl |                                                   ComposedDistributions |
| -------------:| ---------------------:| -----------------------------------------------------------------------:|
|     **Scope** |      one distribution |                                    many delays wired into an event tree |
|  **Question** | "what is this delay?" |                                           "how do these events relate?" |
| **Builds on** |                     — | any type implementing the Distributions.jl univariate methods as a leaf |
|      **Adds** |                     — |   `compose`, the five composers, a parameter table and structural edits |

`truncated()` and `censored()` delays from Distributions.jl work as leaves inside a tree. They also work on a whole chain, where they act on its total time. A tree with several final events has no single time to act on, so that is an error.

## Related packages
- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/stable/): when you want the total of several delays, or the difference between two, without the steps in between.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/): when event times are only known to the day or to a range.

- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/): when you want to rescale, shift or weight a delay, or change its hazard.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/stable/): when you want to turn a delay into compartments for an ODE model.

- [ComposableRecurrences.jl](https://composablerecurrences.epiaware.org/dev/): when you want to turn infections over time into expected admissions or deaths over time.

- [DistributionsInference.jl](https://distributionsinference.epiaware.org/stable/): when you want to estimate the parameters of a model from data.

## Where to learn more
- To start running code, see the [getting started guide](https://composeddistributions.epiaware.org/stable/tutorials/).

- To find the right verb for a task, see the [Concepts](https://composeddistributions.epiaware.org/stable/explanation/concepts) page.

- For the API, see the [API reference](https://composeddistributions.epiaware.org/stable/lib/public).

- For the code, see the [GitHub repository](https://github.com/EpiAware/ComposedDistributions.jl).

## Getting help

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org) (the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org), our home for epidemiological modelling questions. Please use [GitHub issues](https://github.com/EpiAware/ComposedDistributions.jl/issues) for bug reports and feature requests only.

## Part of the EpiAware ecosystem

ComposedDistributions is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling. See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposedDistributions.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposedDistributions in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposedDistributions.jl).

## Code of conduct

Please note that the ComposedDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
