# Event skeletons: reusable topologies with `@events`

Several pathogens can share one pathway and differ only in their delays. [`@events`](/lib/public#ComposedDistributions.@events) draws the pathway once, and [`fill_events`](/lib/public#ComposedDistributions.fill_events) puts in the delays for each pathogen.

```julia
using ComposedDistributions
using ComposedDistributions: fill_events
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Draw the pathway

`→` (typed `\to`) means "then" and `|` means "or".

```julia
pathway = @events begin
    onset → admission → (death | discharge)
end
```

```ansi
EventSkeleton(onset → admission → (death | discharge))
```

## Fill in the delays

Each name in the diagram takes a delay. An outcome with a probability makes a [`resolve`](/lib/public#ComposedDistributions.resolve) node, and the last outcome takes what is left.

```julia
pathogen_a = fill_events(
    pathway;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(1.5, 0.4),
    death = (Gamma(4.0, 2.0), 0.12),
    discharge = Gamma(3.0, 3.0)
)
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(2.0, 1.0)
├─ admission: LogNormal(1.5, 0.4)
└─ death_or_discharge: Resolve (2 outcomes)
   ├─ death (p = 0.12): Gamma(4.0, 2.0)
   └─ discharge (p = 0.88): Gamma(3.0, 3.0)

```

The second pathogen uses the same diagram.

```julia
pathogen_b = fill_events(
    pathway;
    onset = Gamma(4.0, 2.0),
    admission = LogNormal(1.0, 0.4),
    death = (Gamma(3.0, 1.5), 0.4),
    discharge = Gamma(5.0, 3.0)
)
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(4.0, 2.0)
├─ admission: LogNormal(1.0, 0.4)
└─ death_or_discharge: Resolve (2 outcomes)
   ├─ death (p = 0.4): Gamma(3.0, 1.5)
   └─ discharge (p = 0.6): Gamma(5.0, 3.0)

```

Patients with the second pathogen fall ill later and die more often.

```julia
function patients(tree, label; n = 4000)
    draws = rand(Xoshiro(1), tree, n)
    ending = draws.death_or_discharge
    return (
        t = draws.onset .+ draws.admission .+
            [coalesce(e.death, e.discharge) for e in ending],
        outcome = [ismissing(e.death) ? "discharge" : "death" for e in ending],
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

![](vongwkm.png){width=600px height=450px}

## Other pathways

With no probabilities the outcomes race, as in [`compete`](/lib/public#ComposedDistributions.compete).

```julia
fill_events(
    pathway;
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    death = Gamma(4.0, 2.0), discharge = Gamma(3.0, 3.0)
)
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(2.0, 1.0)
├─ admission: LogNormal(1.5, 0.4)
└─ death_or_discharge: Compete (2 racing outcomes)
   ├─ death (racing): Gamma(4.0, 2.0)
   └─ discharge (racing): Gamma(3.0, 3.0)

```

`&` runs two branches from the same event.

```julia
fill_events(
    @events(onset → (admission & notification));
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    notification = Gamma(1.0, 1.0)
)
```

```ansi
Sequential (2 steps)
├─ onset: Gamma(2.0, 1.0)
└─ admission_and_notification: Parallel (2 branches)
   ├─ admission: LogNormal(1.5, 0.4)
   └─ notification: Gamma(1.0, 1.0)

```

An outcome can be a path of its own. Its outcomes always race, because a path has no single probability.

```julia
fill_events(
    @events(onset → admission → ((icu → death) | discharge));
    onset = Gamma(2.0, 1.0), admission = LogNormal(1.5, 0.4),
    icu = Gamma(1.2, 1.0), death = Gamma(4.0, 2.0),
    discharge = Gamma(3.0, 3.0)
)
```

```ansi
Sequential (3 steps)
├─ onset: Gamma(2.0, 1.0)
├─ admission: LogNormal(1.5, 0.4)
└─ death_or_discharge: Compete (2 racing outcomes)
   ├─ death (racing): Sequential (2 steps)
   │  ├─ icu: Gamma(1.2, 1.0)
   │  └─ death: Gamma(4.0, 2.0)
   └─ discharge (racing): Gamma(3.0, 3.0)

```

A name also takes anything else that works as a delay in a tree: a [`shared`](/lib/public#ComposedDistributions.shared), [`uncertain`](/lib/public#ComposedDistributions.uncertain) or [`varying`](/lib/public#ComposedDistributions.varying) one, or a whole tree.

## Where next
- [Composing distributions](/tutorials/composing-distributions#composing-distributions) shows how to change a tree once it is built.

- [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) compares `resolve` and `compete`.
