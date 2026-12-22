# Competing outcomes: resolve versus compete

## Introduction

A natural history often ends in one of several mutually exclusive outcomes: a case recovers or dies, an infection is detected or missed. ComposedDistributions expresses this as a one_of node and offers two flavours that differ in where the outcome split comes from. [`resolve`](/lib/public#ComposedDistributions.resolve) sets the split as fixed probabilities; [`compete`](/lib/public#ComposedDistributions.compete) derives it from racing hazards, so which outcome occurs is coupled to when.

This tutorial builds both over the same two outcomes and shows when to reach for each. It builds on [Composing distributions](/tutorials/composing-distributions#composing-distributions).

|                              Modelling concept |                                                       Composed primitive |
| ----------------------------------------------:| ------------------------------------------------------------------------:|
|             one outcome by a fixed probability |            a [`resolve`](/lib/public#ComposedDistributions.resolve) node |
|      rival risks, which-and-when hazard-driven |            a [`compete`](/lib/public#ComposedDistributions.compete) node |
|            an event that only sometimes occurs | a no-event [`resolve`](/lib/public#ComposedDistributions.resolve) branch |
| an outcome that continues into a further chain |                                      a resolve outcome holding a subtree |

```julia
using ComposedDistributions
using Distributions
using Random
```

## Fixed-probability resolution

[`resolve`](/lib/public#ComposedDistributions.resolve) sets the outcome split directly. A death-versus-recovery split makes the death probability the case-fatality ratio; the last outcome's probability may be omitted as the residual.

```julia
cfr = 0.3

outcome = resolve(
    :death => (Gamma(1.5, 1.0), cfr),
    :recover => Gamma(2.0, 1.5)
)
```

```ansi
Resolve (2 outcomes)
├─ death (p = 0.3): Gamma(1.5, 1.0)
└─ recover (p = 0.7): Gamma(2.0, 1.5)

```

Its marginal is the time to resolution, whichever outcome occurs.

```julia
mean(outcome)
```

```ansi
2.55
```

A bare [`rand`](/lib/internals#Base.rand) draws the full named event record of the outcome that fired (the fired outcome's time present, the rest `missing`), which feeds straight back into `logpdf`.

```julia
rand(Xoshiro(1), outcome)
```

```ansi
@NamedTuple{event_1::Union{Missing, Float64}, death::Union{Missing, Float64}, recover::Union{Missing, Float64}}((0.0, 1.8400307468613506, missing))
```

[`rand`](/lib/internals#Base.rand)`(node; outcome = true)` is the compact `(outcome, time)` pair view of the same draw, so a standalone draw tells you which outcome won.

```julia
rand(Xoshiro(1), outcome; outcome = true)
```

```ansi
(:death, 1.8400307468613506)
```

Over many draws the outcome frequencies match the fixed split.

```julia
rng = Xoshiro(42)
draws = [first(rand(rng, outcome; outcome = true)) for _ in 1:5000]
count(==(:death), draws) / length(draws)     # ≈ cfr
```

```ansi
0.2862
```

## An outcome that only sometimes occurs

A [`no_event`](/lib/public#ComposedDistributions.no_event) branch carries the mass of cases that never resolve, so its probability is the residual and a draw of that branch has no event time.

```julia
with_survivors = resolve(
    :death => (Gamma(1.5, 1.0), 0.2),
    :recover => (Gamma(2.0, 1.5), 0.5), :survive => no_event()
)
```

```ansi
Resolve (3 outcomes)
├─ death (p = 0.2): Gamma(1.5, 1.0)
├─ recover (p = 0.5): Gamma(2.0, 1.5)
└─ survive (p = 0.30000000000000004): no_event()

```

A no-event draw returns a `missing` time.

```julia
rand(Xoshiro(4), with_survivors; outcome = true)
```

```ansi
(:survive, missing)
```

## Racing hazards

[`compete`](/lib/public#ComposedDistributions.compete) takes bare outcomes with no probabilities: the cause-specific delays race, the first to fire wins, and the split is derived from the hazards.

```julia
racing = compete(:death => Gamma(1.5, 1.0), :recover => Gamma(2.0, 1.5))
```

```ansi
Compete (2 racing outcomes)
├─ death (racing): Gamma(1.5, 1.0)
└─ recover (racing): Gamma(2.0, 1.5)

```

The marginal any-event time is the `min` of the racing delays, so its survival is the product of the per-cause survivals.

```julia
t = 3.0
(
    racing_ccdf = ccdf(racing, t),
    product_ccdf = ccdf(Gamma(1.5, 1.0), t) * ccdf(Gamma(2.0, 1.5), t),
)
```

```ansi
(racing_ccdf = 0.04531440427588506, product_ccdf = 0.045314404275885074)
```

Because the split follows from the delays, the death frequency is a consequence of the hazards rather than a set parameter.

```julia
race_rng = Xoshiro(2024)
races = [
    first(rand(race_rng, racing; outcome = true))
        for _ in 1:5000
]
count(==(:death), races) / length(races)
```

```ansi
0.7416
```

## Which to use

Reach for `resolve` when the outcome split is a fixed probability independent of timing, such as a known case-fatality ratio. Reach for `compete` when rival risks act on a shared clock, so the split follows from the delays.

## Nesting a resolution in a natural history

A one_of node is a valid step in a larger tree, so a chain can end in a resolution: onset, then admission, then a death-versus-recovery outcome.

```julia
history = compose(
    (
        path = sequential(
            :onset_admit => LogNormal(1.5, 0.4),
            :admit_resolve => outcome
        ),
    )
)

event_names(history)
```

```ansi
(:onset, :admit, :death, :recover)
```

A draw gives each step's delay. The resolution's slot records which outcome occurred and when, with `missing` for the outcome that did not.

```julia
rand(Xoshiro(1), history)
```

```ansi
(path_onset_admit = 4.356925919792406, path_admit_resolve = @NamedTuple{death::Union{Missing, Float64}, recover::Union{Missing, Float64}}((missing, 1.2404385279078642)))
```

## Summary
- [`resolve`](/lib/public#ComposedDistributions.resolve) sets the outcome split as fixed probabilities; a [`no_event`](/lib/public#ComposedDistributions.no_event) branch carries cases that never resolve.

- [`compete`](/lib/public#ComposedDistributions.compete) derives the split from racing hazards, coupling which outcome occurs to when.

- [`rand`](/lib/internals#Base.rand)`(node; outcome = true)` reads the sampled outcome and time; the marginal `logpdf` and `mean` treat the node as one time-to-resolution distribution.

- A one_of node nests as a step in a larger composed tree.

## Where next
- [Composing distributions](/tutorials/composing-distributions#composing-distributions) covers all five composers and the structural edits.

- [Delay chains, additive moments, and collapsing](/tutorials/linear-chain#linear-chain) shows the conjunctive `Sequential` chain in depth.
