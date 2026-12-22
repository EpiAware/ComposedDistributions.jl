# ComposedDistributions <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="ComposedDistributions logo" align="right"></picture>

<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://composeddistributions.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://composeddistributions.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/ComposedDistributions.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposedDistributions.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/ComposedDistributions.jl) [![AD](https://github.com/EpiAware/ComposedDistributions.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/ComposedDistributions.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FComposedDistributions&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/ComposedDistributions) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FComposedDistributions&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/ComposedDistributions) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/ComposedDistributions.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/ComposedDistributions.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

A verb grammar for n-ary composition over any `Distributions.jl` distribution.

## Why ComposedDistributions?

- A natural history is usually a hand-rolled convolution or simulation loop
  per project, whereas ComposedDistributions gives chains, branches, and
  one_of outcomes one vocabulary so models name their structure.
- The same composed object scores an observed record and simulates a new one,
  so a model built once serves calibration and forward simulation alike.
- Parameter uncertainty is an ordinary leaf, not a separate PPL-specific
  layer, so a delay's literature uncertainty is written once and reused
  whether it is sampled or just drawn from.
- Any type with the Distributions.jl univariate methods (`params`, `logpdf`,
  `rand`, `minimum`, `maximum`) composes as a leaf without subtyping, and the
  composed result is itself a Distributions.jl distribution.
- A composed tree is inspectable, editable data — a parameter table, a nested
  prior, a rendered tree — rather than an opaque function, so its structure
  and priors can be read and changed without rereading the model code.
- Convolution, quadrature and automatic differentiation across four backends
  come with the package, so a composed delay is fit-ready with no extra
  plumbing.

## Getting started

See [documentation](https://composeddistributions.epiaware.org/stable/) for a worked example.

A patient is admitted some time after symptom onset, and dies some time after admission.
Each step is a delay from Distributions.jl, and `sequential` joins them into one distribution.

```julia
using ComposedDistributions, Distributions, Random

pathway = sequential(
    :onset_admit => LogNormal(1.5, 0.5),
    :admit_death => Gamma(2.0, 4.0))
```

It simulates a record, and scores one.

```julia
record = rand(Xoshiro(1), pathway)
```

```julia
logpdf(pathway, record)
```

Not every patient dies, and the case is also reported.
`resolve` ends a chain in one of several outcomes, each with a probability, and `compose` runs branches from the same onset.

```julia
tree = compose((
    path = sequential(
        :onset_admit => LogNormal(1.5, 0.5),
        :admit_outcome => resolve(
            :death => (Gamma(2.0, 4.0), 0.12),
            :discharge => Gamma(3.0, 3.0))),
    onset_report = Gamma(1.5, 1.0)))
```

`rand` and `logpdf` work on it in the same way.

```julia
logpdf(tree, rand(Xoshiro(1), tree))
```

A parameter that is not known exactly can be a distribution.
`rand` then draws the parameter before the delays.

```julia
uncertain_pathway = @uncertain sequential(
    :onset_admit => LogNormal(Normal(1.5, 0.2), 0.5),
    :admit_death => Gamma(2.0, 4.0))
rand(Xoshiro(1), uncertain_pathway)
```

The [getting started guide](https://composeddistributions.epiaware.org/stable/tutorials/) uses a larger tree to read the parameter table, edit a node and collapse a chain to its total.

## Relationship to Distributions.jl

ComposedDistributions builds on Distributions.jl rather than replacing it.
A composed object is itself a `Distribution`, so `logpdf`, `rand`, `mean`, `var` and the rest of the interface work unchanged.
A leaf is any type implementing the Distributions.jl univariate methods the package calls, whether or not it subtypes `UnivariateDistribution`.

| Aspect | Distributions.jl | ComposedDistributions |
|--------|------------------|-----------------------|
| **Scope** | one distribution | many delays wired into an event tree |
| **Question** | "what is this delay?" | "how do these events relate?" |
| **Builds on** | — | any type implementing the Distributions.jl univariate methods as a leaf |
| **Adds** | — | `compose`, the five composers, a parameter table and structural edits |

`truncated()` and `censored()` delays from Distributions.jl work as leaves inside a tree.
Wrapping a whole composed tree in `truncated()`/`censored()` is a different question.
An event tree does not have a single scalar support to truncate or censor, so that path raises a clear error rather than silently doing the wrong thing.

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

For usage questions, ask on the [Julia Discourse](https://discourse.julialang.org) (the SciML or usage categories) or the [epinowcast community forum](https://community.epinowcast.org), our home for epidemiological modelling questions.
Please use [GitHub issues](https://github.com/EpiAware/ComposedDistributions.jl/issues) for bug reports and feature requests only.

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Part of the EpiAware ecosystem

ComposedDistributions is part of [EpiAware](https://epiaware.org), a set of composable tools for infectious disease modelling.
See the [other packages](https://github.com/EpiAware) in the ecosystem.

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ComposedDistributions.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ComposedDistributions in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ComposedDistributions.jl).

## Code of conduct

Please note that the ComposedDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
