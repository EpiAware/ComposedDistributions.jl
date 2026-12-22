# ComposedDistributions

A verb grammar for n-ary composition over any `Distributions.jl` distribution.

## Why ComposedDistributions?
- A natural history is usually a hand-rolled convolution or simulation loop per project, whereas ComposedDistributions gives chains, branches, and one_of outcomes one vocabulary so models name their structure.

- The same composed object scores an observed record and simulates a new one, so a model built once serves calibration and forward simulation alike.

- Parameter uncertainty is an ordinary leaf, not a separate PPL-specific layer, so a delay's literature uncertainty is written once and reused whether it is sampled or just drawn from.

- Any type with the Distributions.jl univariate methods (`params`, `logpdf`, `rand`, `minimum`, `maximum`) composes as a leaf without subtyping, and the composed result is itself a Distributions.jl distribution.

- A composed tree is inspectable, editable data — a parameter table, a nested prior, a rendered tree — rather than an opaque function, so its structure and priors can be read and changed without rereading the model code.

- Convolution, quadrature and automatic differentiation across four backends come with the package, so a composed delay is fit-ready with no extra plumbing.

## Getting started

See [documentation](https://composeddistributions.epiaware.org/stable/) for a worked example.

A hospital pathway with an uncertain admission delay, followed by a death-versus-discharge split governed by the case-fatality ratio. Alongside it sit a reporting delay truncated at 21 days (later reports excluded) and a referral delay censored at 14 days (pending referrals recorded at day 14), both using plain `Distributions.jl` wrappers as leaves.

```julia
using ComposedDistributions, Distributions, Random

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

`admission` prints as the tree it is, with three branches off the onset. The admission branch is a two-step chain ending in the death/discharge split, and the reporting and referral branches keep their `truncated()` and `censored()` wrappers visible in the printed tree.

```julia
admission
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

The same object simulates a structured record. Scoring needs every uncertain parameter resolved, so `onset_admit` is pinned to a concrete delay before the record is scored.

```julia
record = rand(Xoshiro(1), admission)
```

```ansi
(path_onset_admit = 1.219540408861313, path_admit_outcome = @NamedTuple{death::Union{Missing, Float64}, discharge::Union{Missing, Float64}}((missing, 3.054755933253062)), onset_report = 0.48257329798973975, onset_referral = 0.5073200149288529)
```

```julia
using ComposedDistributions: update
resolved = update(admission, (:path, :onset_admit) => LogNormal(0.0, 0.4))
logpdf(resolved, record)
```

```ansi
-3.855699061098239
```

The [getting started guide](https://composeddistributions.epiaware.org/stable/tutorials/) carries this same tree further: reading its parameter table, editing a node, collapsing a chain to its observed total, and fitting it.

## Relationship to Distributions.jl

ComposedDistributions builds on Distributions.jl rather than replacing it. A composed object is itself a `Distribution`, so `logpdf`, `rand`, `mean`, `var` and the rest of the interface work unchanged. A leaf is any type implementing the Distributions.jl univariate methods the package calls, whether or not it subtypes `UnivariateDistribution`.

|        Aspect |      Distributions.jl |                                                   ComposedDistributions |
| -------------:| ---------------------:| -----------------------------------------------------------------------:|
|     **Scope** |      one distribution |                                    many delays wired into an event tree |
|  **Question** | "what is this delay?" |                                           "how do these events relate?" |
| **Builds on** |                     — | any type implementing the Distributions.jl univariate methods as a leaf |
|      **Adds** |                     — |   `compose`, the five composers, a parameter table and structural edits |

Standard Distributions.jl wrappers slot in as leaves inside a tree: both `truncated()` and `censored()` work as ordinary leaves, as `onset_report` and `onset_referral` show above. Wrapping a whole composed tree in `truncated()`/`censored()` is a different question. An event tree does not have a single scalar support to truncate or censor, so that path raises a clear error rather than silently doing the wrong thing.

## Related packages
- [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) rescales, shifts, weights and reshapes the hazard of any distribution (`affine`, `weight`, `modify`); its modifiers apply across composed chains as well as plain leaves.

- [LoweredDistributions.jl](https://lowereddistributions.epiaware.org/dev/) turns a distribution into a backend-agnostic dynamical-systems representation (`lower`), the bridge to compartmental models; it lowers a composed tree as well as a single leaf.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/) adds primary-event, interval and double-interval censoring wrappers for delay distributions, for observation processes with imperfect timing data.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/) builds convolutions, differences and products of independent delays; ComposedDistributions depends on it, so a chain collapses to its convolved total with `observed_distribution` (load it with `using ConvolvedDistributions` to use its own verbs).

- [ComposableRecurrences.jl](https://composablerecurrences.epiaware.org/dev/) builds renewal and convolution operators for timeseries; with LoweredDistributions.jl also loaded, `lower(tree, Expectation)` turns a tree into one delay kernel per output event, each delay with its own kernel length.

- [DistributionsInference.jl](https://github.com/EpiAware/DistributionsInference.jl) is the fit-protocol and PPL-integration layer (Turing.jl, DynamicPPL, Bijectors); its extension here reads a composed tree's generated codec directly, so an uncertain leaf (including pooled and shared parameters) is fittable with no extra glue.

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
