# Performance over time

How `ComposedDistributions`'s benchmark suites have moved across recent revisions: an overall summary across the package first, then one section per suite.

## Summary

Each benchmark suite's headline timing across recent revisions.

_Not enough comparable revisions to compute ratios yet — the summary populates once a second revision is benchmarked._

_Tables below show the most recent 1 revision, columns labelled by commit date._

## AD gradients

### Time

| Benchmark                                                    | 2fa68e7570a753...  |
|:------------------------------------------------------------ |:------------------:|
| Choose selected-branch logpdf/Enzyme reverse                 |  3.37 ± 0.086 μs   |
| Choose selected-branch logpdf/ForwardDiff                    |  0.743 ± 0.085 μs  |
| Choose selected-branch logpdf/Mooncake reverse               |    27.8 ± 11 μs    |
| Choose selected-branch logpdf/ReverseDiff (tape)             |   14.5 ± 0.43 μs   |
| Compete racing-hazard marginal logpdf/Enzyme reverse         |   9.97 ± 0.09 μs   |
| Compete racing-hazard marginal logpdf/ForwardDiff            |   8.29 ± 1.7 μs    |
| Compete racing-hazard marginal logpdf/Mooncake reverse       | 0.0709 ± 0.015 ms  |
| Compete racing-hazard marginal logpdf/ReverseDiff (tape)     | 0.0527 ± 0.0071 ms |
| Pool non-centred reconstruction logpdf/Enzyme reverse        |  1.95 ± 0.015 μs   |
| Pool non-centred reconstruction logpdf/ForwardDiff           |  1.01 ± 0.031 μs   |
| Pool non-centred reconstruction logpdf/Mooncake reverse      |   31.5 ± 8.9 μs    |
| Pool non-centred reconstruction logpdf/ReverseDiff (tape)    |   28.4 ± 0.67 μs   |
| Resolve mixture marginal logpdf/Enzyme reverse               |   21.9 ± 0.63 μs   |
| Resolve mixture marginal logpdf/ForwardDiff                  |   6.97 ± 0.7 μs    |
| Resolve mixture marginal logpdf/Mooncake reverse             |  0.12 ± 0.017 ms   |
| Resolve mixture marginal logpdf/ReverseDiff (tape)           | 0.0744 ± 0.011 ms  |
| Resolve stick-breaking branch-prob logpdf/Enzyme reverse     |   22.4 ± 0.69 μs   |
| Resolve stick-breaking branch-prob logpdf/ForwardDiff        |   7.03 ± 0.71 μs   |
| Resolve stick-breaking branch-prob logpdf/Mooncake reverse   |  0.122 ± 0.018 ms  |
| Resolve stick-breaking branch-prob logpdf/ReverseDiff (tape) | 0.0622 ± 0.0093 ms |
| Sequential Gamma+LogNormal logpdf/Enzyme reverse             |  0.116 ± 0.02 ms   |
| Sequential Gamma+LogNormal logpdf/ForwardDiff                |   10.7 ± 0.42 μs   |
| Sequential Gamma+LogNormal logpdf/Mooncake reverse           |  0.453 ± 0.06 ms   |
| Sequential Gamma+LogNormal logpdf/ReverseDiff (tape)         |   28.5 ± 0.58 μs   |

### Memory

| Benchmark                                                    |     2fa68e7570a753...     |
|:------------------------------------------------------------ |:-------------------------:|
| Choose selected-branch logpdf/Enzyme reverse                 |     24  allocs: 1 kB      |
| Choose selected-branch logpdf/ForwardDiff                    |    7  allocs: 0.266 kB    |
| Choose selected-branch logpdf/Mooncake reverse               | 0.28 k allocs: 0.0321 MB  |
| Choose selected-branch logpdf/ReverseDiff (tape)             |  0.228 k allocs: 9.92 kB  |
| Compete racing-hazard marginal logpdf/Enzyme reverse         |    24  allocs: 1.3 kB     |
| Compete racing-hazard marginal logpdf/ForwardDiff            |  0.132 k allocs: 6.2 kB   |
| Compete racing-hazard marginal logpdf/Mooncake reverse       | 0.582 k allocs: 0.0475 MB |
| Compete racing-hazard marginal logpdf/ReverseDiff (tape)     |  0.691 k allocs: 30.5 kB  |
| Pool non-centred reconstruction logpdf/Enzyme reverse        |   10  allocs: 0.297 kB    |
| Pool non-centred reconstruction logpdf/ForwardDiff           |    7  allocs: 0.484 kB    |
| Pool non-centred reconstruction logpdf/Mooncake reverse      |  0.337 k allocs: 29.6 kB  |
| Pool non-centred reconstruction logpdf/ReverseDiff (tape)    |  0.446 k allocs: 17.7 kB  |
| Resolve mixture marginal logpdf/Enzyme reverse               |  0.244 k allocs: 12.6 kB  |
| Resolve mixture marginal logpdf/ForwardDiff                  |  0.052 k allocs: 3.64 kB  |
| Resolve mixture marginal logpdf/Mooncake reverse             | 1.14 k allocs: 0.0482 MB  |
| Resolve mixture marginal logpdf/ReverseDiff (tape)           | 0.815 k allocs: 0.0352 MB |
| Resolve stick-breaking branch-prob logpdf/Enzyme reverse     |  0.248 k allocs: 12.8 kB  |
| Resolve stick-breaking branch-prob logpdf/ForwardDiff        |  0.053 k allocs: 3.73 kB  |
| Resolve stick-breaking branch-prob logpdf/Mooncake reverse   | 1.15 k allocs: 0.0489 MB  |
| Resolve stick-breaking branch-prob logpdf/ReverseDiff (tape) | 0.768 k allocs: 0.033 MB  |
| Sequential Gamma+LogNormal logpdf/Enzyme reverse             | 1.18 k allocs: 0.0498 MB  |
| Sequential Gamma+LogNormal logpdf/ForwardDiff                |  0.139 k allocs: 7.02 kB  |
| Sequential Gamma+LogNormal logpdf/Mooncake reverse           |  4.26 k allocs: 0.155 MB  |
| Sequential Gamma+LogNormal logpdf/ReverseDiff (tape)         |  0.405 k allocs: 16.8 kB  |

## Composition

### Time

| Benchmark            | 2fa68e7570a753...  |
|:-------------------- |:------------------:|
| Choose/construct     |  1.55 ± 0.009 ns   |
| Choose/logpdf        |   29.7 ± 0.1 ns    |
| Compete/construct    |   2.47 ± 0.01 ns   |
| Compete/logccdf      | 0.307 ± 0.0018 μs  |
| Compete/rand         |  0.561 ± 0.069 μs  |
| Nested/compose       |  3.12 ± 0.084 μs   |
| Nested/logpdf        |  1.66 ± 0.075 μs   |
| Nested/rand          |   4.91 ± 0.14 μs   |
| Parallel/construct   |  1.76 ± 0.071 μs   |
| Parallel/logpdf      |  0.101 ± 0.021 μs  |
| Parallel/rand        |  1.27 ± 0.028 μs   |
| Resolve/construct    |   3.1 ± 0.01 ns    |
| Resolve/logpdf       | 0.113 ± 0.00079 μs |
| Resolve/rand         |  0.55 ± 0.071 μs   |
| Sequential/construct |  1.49 ± 0.057 μs   |
| Sequential/logpdf    |  0.101 ± 0.021 μs  |
| Sequential/rand      |  1.27 ± 0.027 μs   |

### Memory

| Benchmark            |    2fa68e7570a753...    |
|:-------------------- |:-----------------------:|
| Choose/construct     |     0  allocs: 0 B      |
| Choose/logpdf        |     0  allocs: 0 B      |
| Compete/construct    |     0  allocs: 0 B      |
| Compete/logccdf      |     0  allocs: 0 B      |
| Compete/rand         |   8  allocs: 0.219 kB   |
| Nested/compose       | 0.034 k allocs: 1.5 kB  |
| Nested/logpdf        | 0.043 k allocs: 1.78 kB |
| Nested/rand          | 0.056 k allocs: 2.22 kB |
| Parallel/construct   |  20  allocs: 0.828 kB   |
| Parallel/logpdf      |  2  allocs: 0.0781 kB   |
| Parallel/rand        |  20  allocs: 0.672 kB   |
| Resolve/construct    |     0  allocs: 0 B      |
| Resolve/logpdf       |     0  allocs: 0 B      |
| Resolve/rand         |   8  allocs: 0.219 kB   |
| Sequential/construct |  20  allocs: 0.828 kB   |
| Sequential/logpdf    |  2  allocs: 0.0781 kB   |
| Sequential/rand      |  20  allocs: 0.672 kB   |

## time_to_load

### Time

| Benchmark    | 2fa68e7570a753... |
|:------------ |:-----------------:|
| time_to_load | 0.904 ± 0.0074 s  |

### Memory

| Benchmark    |    2fa68e7570a753...    |
|:------------ |:-----------------------:|
| time_to_load | 0.149 k allocs: 11.2 kB |

## Skipped & broken benchmarks

No benchmark is skipped or known-broken. The performance-history _timeline_ is, however, currently manual rather than automatic: `benchmark-history.yaml` is parked to `workflow_dispatch`-only until [ConvolvedDistributions](https://github.com/EpiAware/ConvolvedDistributions.jl) and [EpiAwareADTools](https://github.com/EpiAware/EpiAwareADTools.jl) register (see the workflow's own comment and [#41](https://github.com/EpiAware/ComposedDistributions.jl/issues/41)) — the kit's benchpkg-side scratch-registry bootstrap does not yet resolve that unregistered, chained dependency, so a push/tag run fails. Until then the timeline only gains a point when someone runs the workflow by hand, so the summary above may show too few revisions to compute a ratio.

## Per-benchmark timelines

&lt;details&gt; &lt;summary&gt;Show 3 plots&lt;/summary&gt;

&lt;/details&gt;

## About these benchmarks

`ComposedDistributions` benchmarks its composition algebra to track performance over time.

## What the suite covers
- **Composition**: construction, `rand`, and scoring (`logpdf`/`logccdf`) for one representative tree per composer — [`Sequential`](/lib/public#ComposedDistributions.Sequential), [`Parallel`](/lib/public#ComposedDistributions.Parallel), [`Resolve`](/lib/public#ComposedDistributions.Resolve), [`Compete`](/lib/public#ComposedDistributions.Compete), and [`Choose`](/lib/public#ComposedDistributions.Choose) — plus the [`compose`](/lib/public#ComposedDistributions.compose) front-end lowering a `NamedTuple` into a small nested (Parallel-of-Sequential/Resolve) tree, the shape of a typical onset → admission → outcome model.

- **AD gradients**: the same scenarios `test/ad/runtests.jl` exercises (a `Sequential` chain, a `Resolve` mixture marginal, and a `Compete` racing-hazard marginal), timed per AD backend (ForwardDiff, ReverseDiff, Mooncake, Enzyme). A (scenario, backend) pair is only benchmarked once its gradient is confirmed finite, so a backend that cannot yet handle a scenario is silently omitted rather than failing the run.

## Running the suite locally

```bash
julia --project=benchmark benchmark/run.jl results.json
```

Or compare the working tree against another revision with [AirspeedVelocity](https://github.com/MilesCranmer/AirspeedVelocity.jl)'s `benchpkg`:

```bash
benchpkg --rev=main,dirty --script=benchmark/benchmarks.jl
```

## Reading the history

The plot and table below are generated by the `benchmark-history` CI job and published to the repo's `benchmarks` branch. Each point is a full run of the suite above at that revision; a rising line in a timing panel is a regression, a falling one an improvement.

The job's normal trigger is a push to `main` or a tagged release, so the timeline usually grows on its own; see `docs/benchmarks_notes.md` for whether that is currently the case.
