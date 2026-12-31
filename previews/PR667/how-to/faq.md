# Frequently asked questions

For a worked example see [Composing distributions](/tutorials/composing-distributions#composing-distributions), and for the verb map see the [Concepts](/explanation/concepts#concepts) page.

## How do I censor or truncate events?

Give the events as windows in the record: see [Censoring every event of a tree](/how-to/censoring-every-event#censoring-every-event). For a delay that is itself censored, such as one with a primary event window, use a [CensoredDistributions.jl](https://github.com/EpiAware/CensoredDistributions.jl) distribution as the leaf. Right-truncation of a plain leaf is available through `truncated()` from Distributions.jl, for a leaf that subtypes `UnivariateDistribution`; a duck-typed leaf that only implements the interface cannot be wrapped this way (see the [extending guide](/developer/extending#extending)).

## What does `rand` of a `Resolve` or `Compete` node return?

A one_of node draws the named event record of the outcome that fired: a `NamedTuple` keyed by [`event_names`](@ref), a positional origin slot then one slot per outcome, with the fired outcome's time present and the others`missing`. The record names which outcome occurred, so it feeds straight back into`logpdf`.

```julia
using ComposedDistributions, Distributions, Random

node = resolve(
    :death => Gamma(1.5, 1.0), :recover => Gamma(2.0, 1.5);
    share = (; death = 0.3)
)
rand(Xoshiro(1), node)
```

```ansi
@NamedTuple{origin::Union{Missing, Float64}, death::Union{Missing, Float64}, recover::Union{Missing, Float64}}((0.0, 1.8400307468613506, missing))
```

For the compact `(outcome, time)` pair pass `rand(node; outcome = true)`; for the marginal time to resolution alone (discarding which outcome fired) sample [`as_mixture`](/lib/public#ComposedDistributions.as_mixture)`(node)`.

```julia
rand(Xoshiro(1), node; outcome = true),
rand(Xoshiro(1), as_mixture(node))
```

```ansi
((:death, 1.8400307468613506), 1.8400307468613506)
```

The first form keeps which outcome fired; the second keeps only the time.

## How do I compose names computed at run time?

[`compose`](/lib/public#ComposedDistributions.compose) takes a `NamedTuple`, so build one from the pairs first: `compose(NamedTuple(pairs))`.

## How do I get the total-delay distribution of a chain?

A [`Sequential`](/lib/internals#ComposedDistributions.Sequential) chain models each step separately; to collapse it to the single distribution of its origin-to-final gap, use [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution), which convolves the steps into one delay. For two standalone delays that are not part of a tree, ConvolvedDistributions.jl's `convolved` gives their sum `X + Y` directly. See [Delay chains, additive moments, and collapsing](/tutorials/linear-chain#linear-chain) for a worked example.

## How do I push a time series through a tree?

Load ComposableRecurrences and LoweredDistributions and call `lower(tree, Expectation)`, from the [LoweredDistributions extension](/extensions/lowered-distributions#extension-lowered-distributions). It returns one `Convolution` operator per output event, keyed by event name, and each applies to a series of origin events:

```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions
using LoweredDistributions: lower, Expectation

tree = sequential(
    :onset_admit => Gamma(2.0, 1.5),
    :outcome => resolve(
        :death => LogNormal(1.0, 0.5), :discharge => Gamma(3.0, 1.0);
        share = (death = 0.2, discharge = 0.8)
    )
)
ops = lower(tree, Expectation; max_delay = 40)
onsets = fill(10.0, 40)
expected = map(op -> op(onsets), ops)   # admit, death and discharge series
```

Each link of a chain is censored on the grid and the links are convolved, so loading CensoredDistributions supplies the default double interval censoring. Each delay's kernel reaches its 0.999 quantile by default (set `cutoff` to change the share left out), and a truncated delay uses its upper bound. `max_delay` gives every kernel the lags from 0 to `max_delay`, whatever the parameters, which a model fitted to counts by day needs. An event that puts more than `cutoff` of its mass past `max_delay` is an error; pass `cutoff = nothing` to leave that mass out on purpose. A `Resolve` outcome is scaled by its probability, and a `Compete` cause uses its cause-resolved (defective) delay. A cause that is a chain races by its first step, and its later steps follow for the share that wins. A tree with a single terminal event is also a delay itself: `ComposableRecurrences.delay_masses(tree, lags)` gives its kernel, so `Convolution(tree; lags)` and `Recurrence(tree; lags)` take it directly. Resolve uncertain or varying leaves first with [`update`](/lib/public#ComposedDistributions.update) or [`instantiate`](/lib/public#ComposedDistributions.instantiate).

## How do I fix a parameter across branches?

Use [`shared`](/lib/public#ComposedDistributions.shared) or [`tie`](/lib/public#ComposedDistributions.tie) to make several leaves one free parameter: `shared` tags a leaf where it is built, `tie` walks an assembled tree to named leaves and ties them. Either way [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) then inventories the tied occurrences once under the shared tag rather than as separate parameters. See [Composing distributions](/tutorials/composing-distributions#composing-distributions) for a worked example.

## Why is my `logpdf` `-Inf`?

A composed `logpdf` is `-Inf` when a value falls outside a leaf's support. The commonest cause is a negative or zero value scored against a positive-support delay, such as a `Gamma` or `LogNormal`. When scoring a whole record, check that every value sits in its own leaf's support and that the record is laid out in the tree's event order (see [`event_names`](/lib/public#ComposedDistributions.event_names)). A value in the wrong slot can land outside the leaf that scores it.

## How do I fit a composed distribution to data?

Mark the parameters to estimate by building a leaf with [`uncertain`](/lib/public#ComposedDistributions.uncertain), or promote a leaf/subtree/whole tree already in place with [`uncertain`](/lib/public#ComposedDistributions.uncertain)`(tree, ...)` / `uncertain(tree)`. Then hand the tree and data to DistributionsInference.jl's `to_logdensity` for a `LogDensityProblems`-conformant posterior, or its `to_turing` to wrap it as a `DynamicPPL` model for direct sampling with Turing.jl. Its [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) covers the full pipeline, including reading a fitted chain back onto the tree.

## Is a composed distribution really a `Distribution`?

Yes. Every composer subtypes `Distributions.Distribution`, so `logpdf`, `rand`, `mean`, `var`, `cdf` (where defined) and the rest of the interface work unchanged, and a composed object drops into any code that expects a distribution.

## Why is my Enzyme forward gradient wrong?

An ordinary global in the model can cause that with no error: see [the EpiAwareADTools FAQ](https://epiawareadtools.epiaware.org/dev/how-to/faq#enzyme-globals).
