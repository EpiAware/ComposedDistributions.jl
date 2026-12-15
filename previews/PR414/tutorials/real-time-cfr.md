# Estimating a case fatality ratio in real time

## Introduction

During an outbreak, the case fatality ratio (CFR) is often estimated as deaths divided by cases. Early on, many recent cases have not yet died or recovered, so this naive estimate is biased low. This tutorial fits the CFR and the onset-to-death delay together from a line list truncated at a cut-off date. Cases with no outcome by the cut-off are right censored rather than counted as survivors.

It uses three features of record scoring, described in [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring):

|                                Modelling concept |                                       Composed primitive |
| ------------------------------------------------:| --------------------------------------------------------:|
| death with probability `cfr`, otherwise no event | `resolve(:death => (delay, cfr), :recover => NoEvent())` |
|                 onset and death known to the day |                 the reserved record field `interval = 1` |
|               follow-up ends at the cut-off date |                     the reserved record field `obs_time` |

```julia
using ComposedDistributions
using Distributions
using Random
using Optimization, OptimizationOptimJL
using ForwardDiff
using CairoMakie
```

## A simulated line list

Cases arrive over 60 days at a growing rate. Each dies with probability 0.3, a Gamma-distributed number of days after onset (mean 12 days); the rest never die.

```julia
rng = Xoshiro(42)
true_cfr = 0.3
true_delay = Gamma(4.0, 3.0)
n_cases = 800

onset = sort(60 .* sqrt.(rand(rng, n_cases)))
dies = rand(rng, n_cases) .< true_cfr
death = [d ? o + rand(rng, true_delay) : Inf for (o, d) in zip(onset, dies)]
```

```ansi
800-element Vector{Float64}:
 Inf
 Inf
  6.499779968397306
 Inf
 Inf
 13.216909004422018
 Inf
 Inf
 Inf
 Inf
  ⋮
 63.36932565663021
 68.21763221154279
 68.0063203372985
 Inf
 Inf
 73.09733131422841
 Inf
 Inf
 67.98590090343143
```

## Records at a cut-off date

At cut-off day `T` the line list holds every case with onset before `T`. Onset and death are recorded as whole days, so each record carries `interval = 1`: a day `d` means the event happened in `[d, d + 1)`. A death after `T` is not yet seen, so its field is `missing`, and `obs_time = T` marks the end of follow-up. Records with the same onset and death days are identical, so they are counted once and weighted.

The record's fields are the node's [`event_names`](/lib/public#ComposedDistributions.event_names): the origin `event_1` (onset) and one field per outcome.

```julia
model_of(cfr, delay) = resolve(:death => (delay, cfr), :recover => NoEvent())
event_names(model_of(true_cfr, true_delay))

function records_at(T)
    counts = Dict{Tuple{Float64, Union{Missing, Float64}}, Int}()
    for (o, dt) in zip(onset, death)
        o < T || continue
        key = (floor(o), dt < T ? floor(dt) : missing)
        counts[key] = get(counts, key, 0) + 1
    end
    return [
        (
            (
                event_1 = k[1], death = k[2], recover = missing,
                interval = 1.0, obs_time = Float64(T),
            ),
            c,
        ) for (k, c) in counts
    ]
end

records_at(30)[1:3]
```

```ansi
3-element Vector{Tuple{NamedTuple{(:event_1, :death, :recover, :interval, :obs_time)}, Int64}}:
 ((event_1 = 23.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0), 7)
 ((event_1 = 15.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0), 3)
 ((event_1 = 26.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0), 17)
```

## The likelihood

A record whose death is observed scores the probability of dying on that day, given onset on its day: `cfr` times the delay's mass over the two windows. A record with no death by the cut-off scores the probability of not having died by then: `1 - cfr F(T - onset)`, averaged over the onset day. That second term is what the naive estimate gets wrong: it treats every such case as a survivor.

The parameters are the CFR on the logit scale and the delay's log shape and log scale.

```julia
function model(θ)
    cfr = 1 / (1 + exp(-θ[1]))
    return model_of(cfr, Gamma(exp(θ[2]), exp(θ[3])))
end

negloglik(θ, records) = -sum(c * logpdf(model(θ), r) for (r, c) in records)
```

```ansi
negloglik (generic function with 1 method)
```

## Fitting at one cut-off

Maximum likelihood with LBFGS, differentiating with ForwardDiff.

```julia
function fit_at(T)
    records = records_at(T)
    f = OptimizationFunction(negloglik, Optimization.AutoForwardDiff())
    problem = OptimizationProblem(f, [0.0, log(2.0), log(5.0)], records)
    θ = solve(problem, LBFGS()).u
    deaths = sum((c for (r, c) in records if r.death !== missing); init = 0)
    cases = sum(c for (_, c) in records)
    return (
        T = T, naive = deaths / cases, fitted = 1 / (1 + exp(-θ[1])),
        mean_delay = exp(θ[2] + θ[3]),
    )
end

fit_at(30)
```

```ansi
(T = 30, naive = 0.1278538812785388, fitted = 0.26992676958560835, mean_delay = 9.752501782677447)
```

At day 30 the naive estimate is well below the true 0.3, while the fitted CFR is close to it, and the fitted mean delay is near the true 12 days.

## Over several cut-off dates

Refitting as the outbreak unfolds shows the naive estimate climbing towards the truth only as the outcomes of earlier cases come in.

```julia
cutoffs = 15:5:90
fits = [fit_at(T) for T in cutoffs]

fig = Figure(size = (700, 400))
ax = Axis(
    fig[1, 1]; xlabel = "Cut-off day", ylabel = "Case fatality ratio",
    title = "Naive and censoring-aware CFR estimates"
)
lines!(ax, collect(cutoffs), [f.naive for f in fits]; label = "Deaths / cases")
lines!(ax, collect(cutoffs), [f.fitted for f in fits]; label = "Fitted, right censored")
hlines!(ax, [true_cfr]; color = :black, linestyle = :dash, label = "Truth")
axislegend(ax; position = :rb)
fig
```

![](zersoco.png){width=700px height=400px}

The naive estimate is biased low early, when many recent cases are still within the delay to death. The fitted estimate uses each unresolved case's chance of dying later, so it is close to the truth from the first cut-off.

## Summary
- `resolve(:death => (delay, cfr), :recover => NoEvent())` is a death that happens with probability `cfr` after a delay.

- `interval = 1` scores whole-day onset and death times.

- `obs_time` right-censors cases with no outcome by the cut-off, which removes the early downward bias of the naive CFR.
