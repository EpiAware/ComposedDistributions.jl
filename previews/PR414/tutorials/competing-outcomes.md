# Competing outcomes: resolve versus compete

A patient's path often ends in one of several outcomes, such as death or recovery. There are two ways to say which one happens.
- [`resolve`](/lib/public#ComposedDistributions.resolve): each outcome has a probability that you set, such as a case-fatality ratio.

- [`compete`](/lib/public#ComposedDistributions.compete): the outcomes race, and whichever comes first happens.

```julia
using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
death = Gamma(4.0, 3.0)
recovery = Gamma(5.0, 2.0)

fixed = resolve(:death => (death, 0.3), :recovery => recovery)
```

```ansi
Resolve (2 outcomes)
├─ death (p = 0.3): Gamma(4.0, 3.0)
└─ recovery (p = 0.7): Gamma(5.0, 2.0)

```

```julia
racing = compete(:death => death, :recovery => recovery)
```

```ansi
Compete (2 racing outcomes)
├─ death (racing): Gamma(4.0, 3.0)
└─ recovery (racing): Gamma(5.0, 2.0)

```

## Simulate outcomes

A draw holds the time of the outcome that happened, and `missing` for the other.

```julia
rand(Xoshiro(1), fixed)
```

```ansi
@NamedTuple{origin::Union{Missing, Float64}, death::Union{Missing, Float64}, recovery::Union{Missing, Float64}}((0.0, 14.344280179134111, missing))
```

In a race, a slow death is overtaken by recovery, so the deaths that happen are the early ones.

```julia
function outcomes(node, label; n = 5000)
    draws = [rand(Xoshiro(i), node; outcome = true) for i in 1:n]
    return (
        t = last.(draws), outcome = string.(first.(draws)),
        node = fill(label, n),
    )
end
draw(
    (
        data(outcomes(fixed, "resolve")) + data(outcomes(racing, "compete"))
    ) *
        mapping(
        :t => "Time to outcome (days)", color = :outcome => "", stack = :outcome,
        col = :node => presorted
    ) *
        histogram(; bins = 0:1:35);
    axis = (ylabel = "Patients",)
)
```

![](kikcinp.png){width=600px height=450px}

## What a treatment changes

Suppose a treatment shortens recovery. With `compete` fewer patients die, because more recover first. With `resolve` the share who die stays where you set it.

```julia
speed = collect(0.4:0.05:1.6)
die_if(node) = probs(node).death
shares = (
    mean_recovery = repeat(5 .* 2 .* speed, 2),
    share = [
        [die_if(compete(:death => death, :recovery => Gamma(5.0, 2s))) for s in speed];
        [die_if(resolve(:death => (death, 0.3), :recovery => Gamma(5.0, 2s))) for s in speed]
    ],
    node = repeat(["compete", "resolve"]; inner = length(speed)),
)
draw(
    data(shares) *
        mapping(
        :mean_recovery => "Mean time to recovery (days)",
        :share => "Share who die", color = :node => ""
    ) *
        visual(Lines, linewidth = 2)
)
```

![](bnhjdan.png){width=600px height=450px}

Use `resolve` when you know the split, and `compete` when it should follow from the delays.

## A probability to estimate

Give the first outcome a `Beta` prior when the split is not known, and leave the second with its delay alone.

```julia
unknown = resolve(:death => (death, Beta(3, 7)), :recovery => recovery)
probs(unknown)
```

```ansi
(death = 0.3, recovery = 0.7)
```

The probabilities shown are the means of the prior, which allows a wide range of fatality ratios.

```julia
risk = 0:0.01:1
draw(
    data((; risk, density = pdf.(Beta(3, 7), risk))) *
        mapping(
        :risk => "Share who die", :density => "Prior density"
    ) *
        visual(Lines, linewidth = 2)
)
```

![](zkuhlss.png){width=600px height=450px}

With more than two outcomes, give each its delay and pass a `Dirichlet` prior.

```julia
resolve(
    :death => death, :recovery => recovery, :transfer => Gamma(2.0, 2.0);
    branch_probs = Dirichlet([2, 6, 2])
)
```

```ansi
Resolve (3 outcomes)
├─ death (p = 0.2): Gamma(4.0, 3.0)
├─ recovery (p = 0.6): Gamma(5.0, 2.0)
└─ transfer (p = 0.2): Gamma(2.0, 2.0)

```

## An outcome that may never happen

[`no_event`](/lib/public#ComposedDistributions.no_event) is an outcome with no time, for the patients who never have the event.

```julia
with_survivors = resolve(:death => (death, 0.3), :survive => no_event())
rand(Xoshiro(4), with_survivors)
```

```ansi
@NamedTuple{origin::Union{Missing, Float64}, death::Union{Missing, Float64}, survive::Union{Missing, Float64}}((0.0, missing, missing))
```

## At the end of a longer path

Either kind can be the last step of a chain.

```julia
sequential(:onset_admit => LogNormal(1.5, 0.4), :admit_outcome => fixed)
```

```ansi
Sequential (2 steps)
├─ onset_admit: LogNormal(1.5, 0.4)
└─ admit_outcome: Resolve (2 outcomes)
   ├─ death (p = 0.3): Gamma(4.0, 3.0)
   └─ recovery (p = 0.7): Gamma(5.0, 2.0)

```

## Where next
- [Estimating a case fatality ratio in real time](/tutorials/real-time-cfr#real-time-cfr) fits a `resolve` node to a line list.

- [Composing distributions](/tutorials/composing-distributions#composing-distributions) covers the other ways to join delays.
