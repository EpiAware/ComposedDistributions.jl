# Estimating a case fatality ratio in real time

## Introduction

During an outbreak, the case fatality ratio (CFR) is often estimated as deaths divided by cases. Early on, many recent cases have not yet died or recovered, so this naive estimate is biased low. This tutorial fits the CFR and the onset-to-death delay together from a line list truncated at a cut-off date. Cases with no outcome by the cut-off are right censored rather than counted as survivors.

It uses three features of record scoring, described in [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring):

|                                Modelling concept |                                                                   Composed primitive |
| ------------------------------------------------:| ------------------------------------------------------------------------------------:|
| death with probability `cfr`, otherwise no event |          `resolve(:death => delay, :recover => no_event(); share = (; death = cfr))` |
|                 onset and death known to the day |                                             the reserved record field `interval = 1` |
|               follow-up ends at the cut-off date |                                                 the reserved record field `obs_time` |
|                      a CFR that changes with age | `resolve(:death => delay, …; share = (; death = age -> cfr(age)), covariate = :age)` |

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

At cut-off day `T` the line list holds every case with onset before `T`. Onset and death are recorded as whole days, so each record carries `interval = 1`: a day `d` means the event happened in `[d, d + 1)`. A death after `T` is not yet seen, so its field is `missing`, and `obs_time = T` marks the end of follow-up. Cases with the same onset and death days share one record, and `count` says how many there are.

The record's fields are the node's [`event_names`](/lib/public#ComposedDistributions.event_names): the origin `origin` (onset) and one field per outcome.

```julia
model_of(cfr, delay) = resolve(
    :death => delay, :recover => no_event(); share = (; death = cfr)
)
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
            origin = k[1], death = k[2], recover = missing,
            interval = 1.0, obs_time = Float64(T), count = c,
        ) for (k, c) in counts
    ]
end

records_at(30)[1:3]
```

```ansi
3-element Vector{NamedTuple{(:origin, :death, :recover, :interval, :obs_time, :count)}}:
 (origin = 5.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0, count = 3)
 (origin = 1.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0, count = 1)
 (origin = 29.0, death = missing, recover = missing, interval = 1.0, obs_time = 30.0, count = 13)
```

## The likelihood

A record whose death is observed scores the probability of dying on that day, given onset on its day: `cfr` times the delay's mass over the two windows. A record with no death by the cut-off scores the probability of not having died by then: `1 - cfr F(T - onset)`, averaged over the onset day. That second term is what the naive estimate gets wrong: it treats every such case as a survivor.

The parameters are the CFR on the logit scale and the delay's log shape and log scale.

```julia
function model(θ)
    cfr = 1 / (1 + exp(-θ[1]))
    return model_of(cfr, Gamma(exp(θ[2]), exp(θ[3])))
end

negloglik(θ, records) = -logpdf(model(θ), records)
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
    deaths = sum((r.count for r in records if r.death !== missing); init = 0)
    cases = sum(r -> r.count, records)
    return (
        T = T, naive = deaths / cases, fitted = 1 / (1 + exp(-θ[1])),
        mean_delay = exp(θ[2] + θ[3]),
    )
end

fit_at(30)
```

```ansi
(T = 30, naive = 0.1278538812785388, fitted = 0.26992676958808887, mean_delay = 9.752501782804721)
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
fitted = [f.fitted for f in fits]
lines!(ax, collect(cutoffs), fitted; label = "Fitted, right censored")
hlines!(ax, [true_cfr]; color = :black, linestyle = :dash, label = "Truth")
axislegend(ax; position = :rb)
fig
```

![](chvwron.png){width=700px height=400px}

The naive estimate is biased low early, when many recent cases are still within the delay to death. The fitted estimate uses each unresolved case's chance of dying later, so it is close to the truth from the first cut-off.

## A CFR that changes with age

The CFR often rises with age. Here each case has an age, and the probability of death is logistic in age: about 0.12 at age 40, 0.27 at age 60 and 0.5 at age 80.

```julia
ages = 20 .+ 70 .* rand(rng, n_cases)
cfr_at(age, α, β) = 1 / (1 + exp(-(α + β * (age - 60) / 20)))
true_α, true_β = -1.0, 1.0
dies_by_age = rand(rng, n_cases) .< cfr_at.(ages, true_α, true_β)
death_by_age = [
    d ? o + rand(rng, true_delay) : Inf for (o, d) in zip(onset, dies_by_age)
]
```

```ansi
800-element Vector{Float64}:
 Inf
 Inf
 Inf
 Inf
 Inf
 Inf
 Inf
 Inf
 15.997865778535473
 Inf
  ⋮
 Inf
 Inf
 Inf
 Inf
 Inf
 77.9194285004576
 Inf
 Inf
 Inf
```

A share can be a function of a covariate. Instantiating the node at a record's `age` evaluates it there.

```julia
function age_model_of(α, β, delay)
    return resolve(
        :death => delay, :recover => no_event();
        share = (; death = age -> cfr_at(age, α, β)), covariate = :age
    )
end
node = age_model_of(true_α, true_β, true_delay)
probs(instantiate(node; age = 80.0))
```

```ansi
(death = 0.5, recover = 0.5)
```

Each case is its own record, kept with its age.

```julia
function age_records_at(T)
    return [
        (
            (
                origin = floor(o), death = dt < T ? floor(dt) : missing,
                recover = missing, interval = 1.0, obs_time = Float64(T),
            ),
            a,
        ) for (o, dt, a) in zip(onset, death_by_age, ages) if o < T
    ]
end
```

```ansi
age_records_at (generic function with 1 method)
```

The likelihood instantiates the node at each record's age before scoring it. The parameters are the logistic intercept and slope, and the delay's log shape and log scale.

```julia
function age_negloglik(θ, records)
    node = age_model_of(θ[1], θ[2], Gamma(exp(θ[3]), exp(θ[4])))
    score(r, a) = logpdf(instantiate(node; age = a), r)
    return -sum(score(r, a) for (r, a) in records)
end

age_records = age_records_at(60)
f = OptimizationFunction(age_negloglik, Optimization.AutoForwardDiff())
problem = OptimizationProblem(f, [0.0, 0.0, log(2.0), log(5.0)], age_records)
θ_age = solve(problem, LBFGS()).u
(α = θ_age[1], β = θ_age[2], mean_delay = exp(θ_age[3] + θ_age[4]))
```

```ansi
(α = -0.8490692033435878, β = 1.1764990473264958, mean_delay = 12.109807713970348)
```

The fitted curve follows the true one across ages, from records cut off at day 60.

```julia
age_grid = 20:90
fig_age = Figure(size = (700, 400))
ax_age = Axis(
    fig_age[1, 1]; xlabel = "Age", ylabel = "Case fatality ratio",
    title = "CFR by age at cut-off day 60"
)
lines!(
    ax_age, collect(age_grid), cfr_at.(age_grid, true_α, true_β);
    color = :black, linestyle = :dash, label = "Truth"
)
lines!(
    ax_age, collect(age_grid), cfr_at.(age_grid, θ_age[1], θ_age[2]);
    label = "Fitted"
)
axislegend(ax_age; position = :lt)
fig_age
```

![](whculle.png){width=700px height=400px}

## Summary
- `resolve(:death => delay, :recover => no_event(); share = (; death = cfr))` is a death that happens with probability `cfr` after a delay.

- `interval = 1` scores whole-day onset and death times.

- `obs_time` right-censors cases with no outcome by the cut-off, which removes the early downward bias of the naive CFR.

- A share written as a function of a covariate, such as age, gives a CFR that changes with it; `instantiate` evaluates it for each record before the record is scored.
