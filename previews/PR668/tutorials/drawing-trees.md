# Drawing a tree with `@events`

[`@events`](/lib/public#ComposedDistributions.@events) draws what happens to one person, and [`@uncertain`](/lib/public#ComposedDistributions.@uncertain) gives each event its delay. One drawing can be used more than once, for several pathogens that share a pathway.

```julia
using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Draw the pathway

`-->` means "then" and `|` means "or". The first event is at time zero. A line with `=` names a part of the drawing.

```julia
pathway = @events begin
    infection --> onset --> admission --> outcome
    outcome = death | discharge
end
```

```ansi
infection --> onset --> admission --> outcome
outcome = death | discharge
```

## Give the events their delays

Each line gives the delay from the event before. `death.share` is the chance of death, and the last outcome takes what is left.

```julia
pathogen_a = @uncertain pathway begin
    onset = Gamma(2.0, 1.0)
    admission = LogNormal(1.5, 0.4)
    death = Gamma(4.0, 2.0)
    death.share = 0.12
    discharge = Gamma(3.0, 3.0)
end
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(2.0, 1.0)
├─ admission: LogNormal(1.5, 0.4)
└─ outcome: Resolve (2 outcomes)
   ├─ death (p = 0.12): Gamma(4.0, 2.0)
   └─ discharge (p = 0.88): Gamma(3.0, 3.0)

```

## One pathway for two pathogens

The second pathogen uses the same drawing.

```julia
pathogen_b = @uncertain pathway begin
    onset = Gamma(4.0, 2.0)
    admission = LogNormal(1.0, 0.4)
    death = Gamma(3.0, 1.5)
    death.share = 0.4
    discharge = Gamma(5.0, 3.0)
end
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(4.0, 2.0)
├─ admission: LogNormal(1.0, 0.4)
└─ outcome: Resolve (2 outcomes)
   ├─ death (p = 0.4): Gamma(3.0, 1.5)
   └─ discharge (p = 0.6): Gamma(5.0, 3.0)

```

Patients with the second pathogen fall ill later and die more often.

```julia
function patients(tree, label; n = 4000)
    draws = rand(Xoshiro(1), tree, n)
    return (
        t = draws.onset .+ draws.admission .+
            [coalesce(e.death, e.discharge) for e in draws.outcome],
        outcome = [
            ismissing(e.death) ? "discharge" : "death" for e in draws.outcome
        ],
        pathogen = fill(label, n),
    )
end
draw(
    (
        data(patients(pathogen_a, "pathogen A")) +
            data(patients(pathogen_b, "pathogen B"))
    ) *
        mapping(
        :t => "Infection to outcome (days)", color = :outcome => "",
        stack = :outcome, col = :pathogen
    ) *
        histogram(; bins = 0:2:60);
    axis = (ylabel = "Patients",)
)
```

![](zfozeni.png){width=600px height=450px}

## What is not known

`~` says that something is unknown and gives its prior. It goes inside a delay for one of its parameters, and after `share` for the chance of an outcome.

```julia
unknown = @uncertain pathway begin
    onset = Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission = LogNormal(1.5, 0.4)
    death = Gamma(4.0, 2.0)
    death.share ~ Beta(3, 7)
    discharge = Gamma(3.0, 3.0)
end
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
├─ admission: LogNormal(1.5, 0.4)
└─ outcome: Resolve (2 outcomes, p ~ Beta(3.0, 7.0))
   ├─ death (p): Gamma(4.0, 2.0)
   └─ discharge (1 - p): Gamma(3.0, 3.0)

```

## Other pathways

With three or more outcomes, a `Dirichlet` prior for the split gives all their shares.

```julia
ward = @events begin
    admission --> outcome
    outcome = death | discharge | transfer
end
@uncertain ward begin
    death = Gamma(4.0, 2.0)
    discharge = Gamma(3.0, 3.0)
    transfer = Gamma(2.0, 1.0)
    outcome.share ~ Dirichlet([1, 8, 1])
end
```

```ansi
Resolve (3 outcomes, p ~ Dirichlet([1, 8, 1]))
├─ death (p[1]): Gamma(4.0, 2.0)
├─ discharge (p[2]): Gamma(3.0, 3.0)
└─ transfer (p[3]): Gamma(2.0, 1.0)

```

In `compete` the first event to happen wins, so there are no shares.

```julia
race = @events onset --> compete(admission, recovery)
@uncertain race begin
    admission = LogNormal(1.5, 0.4)
    recovery = Gamma(3.0, 3.0)
end
```

```ansi
Compete (2 racing outcomes)
├─ admission (racing): LogNormal(1.5, 0.4)
└─ recovery (racing): Gamma(3.0, 3.0)

```

`&` runs two branches from the same event.

```julia
both = @events infection --> onset --> (admission & notification)
@uncertain both begin
    onset = Gamma(2.0, 1.0)
    admission = LogNormal(1.5, 0.4)
    notification = Gamma(1.0, 1.0)
end
```

```ansi
Sequential (2 steps)
├─ onset: Gamma(2.0, 1.0)
└─ admission_and_notification: Parallel (2 branches)
   ├─ admission: LogNormal(1.5, 0.4)
   └─ notification: Gamma(1.0, 1.0)

```

An outcome can be a chain, in brackets. Its share goes by its first event, here the chance of going to intensive care.

```julia
intensive = @events admission --> ((icu --> death) | discharge)
@uncertain intensive begin
    icu = Gamma(1.2, 1.0)
    icu.share = 0.2
    death = Gamma(4.0, 2.0)
    discharge = Gamma(3.0, 3.0)
end
```

```ansi
Resolve (2 outcomes)
├─ death (p = 0.2): Sequential (2 steps)
│  ├─ icu: Gamma(1.2, 1.0)
│  └─ death: Gamma(4.0, 2.0)
└─ discharge (p = 0.8): Gamma(3.0, 3.0)

```

An event also takes anything else that works as a delay in a tree: a [`shared`](/lib/public#ComposedDistributions.shared) or [`varying`](/lib/public#ComposedDistributions.varying) one, or a whole tree.

[`uncertain`](/lib/public#ComposedDistributions.uncertain) does the same as a function, for delays that come from a program.

```julia
uncertain(
    race; admission = LogNormal(1.5, 0.4),
    recovery = uncertain(Gamma; alpha = LogNormal(1.0, 0.3), theta = 3.0)
)
```

```ansi
Compete (2 racing outcomes)
├─ admission (racing): LogNormal(1.5, 0.4)
└─ recovery (racing): Gamma(alpha ~ LogNormal(1.0, 0.3), theta = 3.0)

```

## Where next
- [Composing distributions](/tutorials/composing-distributions#composing-distributions) shows how to change a tree once it is built.

- [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) compares `resolve` and `compete`.

- [Branching trees](/tutorials/branching-trees#branching-trees) lets each person infect others, or go back to a place they were in.
