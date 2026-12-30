# Multi-strata trees and parameter uncertainty

Delays differ between regions and change over time, and some are not known exactly. A leaf of a tree can say so.

|                                                The delay |                                                       Leaf |
| --------------------------------------------------------:| ----------------------------------------------------------:|
| depends on something you observe, such as region or date |     [`varying`](/lib/public#ComposedDistributions.varying) |
|                          has a parameter you do not know | [`uncertain`](/lib/public#ComposedDistributions.uncertain) |
|                                is the same in two places |       [`shared`](/lib/public#ComposedDistributions.shared) |
|              is similar, but not the same, across groups |           [`pool`](/lib/public#ComposedDistributions.pool) |

```julia
using ComposedDistributions
using ComposedDistributions: draw_priors, event, pool, update
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 2)
```

## Delays that depend on region and time

Here admission slows as the outbreak grows, and death comes later in the south.

```julia
template = sequential(
    :onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.05t)),
    :admit_death => varying(
        r -> r === :north ? LogNormal(1.5, 0.4) : LogNormal(2.0, 0.3);
        covariate = :region, reference = LogNormal(1.5, 0.4)
    )
)
```

```ansi
Sequential (2 steps)
├─ onset_admit: varying(time -> Gamma(2.0, 1.0))
└─ admit_death: varying(region -> LogNormal(1.5, 0.4))

```

[`instantiate`](/lib/public#ComposedDistributions.instantiate) gives the tree for one region on one day.

```julia
instantiate(template; region = :south, time = 5.0)
```

```ansi
Sequential (2 steps)
├─ onset_admit: Gamma(2.0, 1.25)
└─ admit_death: LogNormal(2.0, 0.3)

```

```julia
ts = collect(0.0:0.1:30.0)
onset_to_death(region, day) = pdf.(
    observed_distribution(instantiate(template; region, time = day)), ts
)
settings = [(r, d) for r in (:north, :south) for d in (0.0, 40.0)]
curves = (
    t = repeat(ts, 4),
    density = reduce(vcat, [onset_to_death(r, d) for (r, d) in settings]),
    region = repeat([string(r) for (r, _) in settings]; inner = length(ts)),
    day = repeat(["day $(Int(d))" for (_, d) in settings]; inner = length(ts)),
)
draw(
    data(curves) *
        mapping(
        :t => "Onset to death (days)", :density => "Density",
        color = :region => "", linestyle = :day => ""
    ) *
        visual(Lines, linewidth = 2)
)
```

![](awazknw.png){width=600px height=450px}

## A parameter you do not know

An [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf gives a parameter a distribution. `rand` draws the parameter first and then the delay, so the draws spread out more.

```julia
known = LogNormal(1.5, 0.4)
unknown = uncertain(LogNormal(1.5, 0.4); mu = Normal(1.5, 0.4))

n = 20_000
draws = (
    t = [rand(Xoshiro(1), known, n); [rand(Xoshiro(i), unknown) for i in 1:n]],
    leaf = repeat(["known", "uncertain"]; inner = n),
)
draw(
    data(draws) *
        mapping(:t => "Delay (days)", color = :leaf => "") *
        AlgebraOfGraphics.density(datalimits = (0.0, 25.0));
    axis = (ylabel = "Density",)
)
```

![](zwhmqvp.png){width=600px height=450px}

In a fit that distribution is the prior. A tree with an uncertain leaf cannot be scored until the parameter has a value, which [`update`](/lib/public#ComposedDistributions.update) gives it.

```julia
tree = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_death => unknown)
update(tree, :admit_death => LogNormal(1.6, 0.4))
```

```ansi
Sequential (2 steps)
├─ onset_admit: Gamma(2.0, 1.0)
└─ admit_death: LogNormal(1.6, 0.4)

```

Each draw of a tree has parameters of its own, so `rand(tree, 100)` is 100 people who each have another `mu`. For 100 people with one `mu`, as in one study, draw the parameters first with [`draw_priors`](/lib/public#ComposedDistributions.draw_priors). The means of five studies then differ by as much as the prior allows.

```julia
study_mean(tree, i) = mean(rand(Xoshiro(i), tree, 1000).admit_death)
(
    each_person = [study_mean(tree, i) for i in 1:5],
    each_study = [study_mean(draw_priors(Xoshiro(i), tree), i) for i in 1:5],
)
```

```ansi
(each_person = [5.3784756454376685, 5.312742417541805, 5.329153761877029, 5.239128925224541, 5.343687395001486], each_study = [4.753900400084391, 4.981386122220874, 3.7377485678463396, 9.693254554104213, 4.88320693986123])
```

## Similar, but not the same, across groups

Three districts might have similar delays. `pool(:district)` draws each district's parameter from one distribution, whose own parameters are estimated too. Districts with few data then borrow from the others.

```julia
district() = uncertain(Gamma(2.0, 1.0); alpha = pool(:district))
pooled = compose((north = district(), east = district(), south = district()))
```

```ansi
Parallel (3 branches)
├─ north: Gamma(alpha ~ pool(:district, LogNormal(mu ~ Normal(0.0, 1.0), sigma ~ truncated(Normal(0.0, 1.0), 0.0, nothing))), theta = 1.0)
├─ east: Gamma(alpha ~ pool(:district, LogNormal(mu ~ Normal(0.0, 1.0), sigma ~ truncated(Normal(0.0, 1.0), 0.0, nothing))), theta = 1.0)
└─ south: Gamma(alpha ~ pool(:district, LogNormal(mu ~ Normal(0.0, 1.0), sigma ~ truncated(Normal(0.0, 1.0), 0.0, nothing))), theta = 1.0)

```

Without `pool`, each district is on its own.

```julia
alone() = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0))
separate = compose((north = alone(), east = alone(), south = alone()))
```

```ansi
Parallel (3 branches)
├─ north: Gamma(alpha ~ LogNormal(0.0, 1.0), theta = 1.0)
├─ east: Gamma(alpha ~ LogNormal(0.0, 1.0), theta = 1.0)
└─ south: Gamma(alpha ~ LogNormal(0.0, 1.0), theta = 1.0)

```

Draws from the two priors show the difference: with pooling, a district with a high shape tends to have neighbours with a high shape.

```julia
function prior_shapes(tree, label; n = 400)
    trees = [draw_priors(Xoshiro(i), tree) for i in 1:n]
    return (
        north = [shape(event(t, :north)) for t in trees],
        east = [shape(event(t, :east)) for t in trees],
        tree = fill(label, n),
    )
end
draw(
    (
        data(prior_shapes(separate, "separate")) +
            data(prior_shapes(pooled, "pooled"))
    ) *
        mapping(
        :north => "Shape in the north", :east => "Shape in the east",
        col = :tree => presorted
    ) *
        visual(Scatter, color = (:steelblue, 0.4), markersize = 6);
    axis = (xscale = log10, yscale = log10)
)
```

![](gnqdmdf.png){width=600px height=450px}

`pool(:district, population)` takes a population distribution of your own.

## The same delay in two places

[`shared`](/lib/public#ComposedDistributions.shared) with the same tag makes two leaves one parameter in a fit.

```julia
compose(
    (
        onset_admit = shared(:delay, Gamma(2.0, 1.0)),
        onset_report = shared(:delay, Gamma(2.0, 1.0)),
    )
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: shared(:delay, Gamma(2.0, 1.0))
└─ onset_report: shared(:delay, Gamma(2.0, 1.0))

```

## Where next
- [DistributionsInference.jl](https://distributionsinference.epiaware.org/stable/) fits a tree with uncertain or pooled leaves.

- [Time- and covariate-varying distributions](/how-to/varying-distributions#varying-distributions) covers `varying` in full.
