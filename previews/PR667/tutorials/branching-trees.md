# Branching trees with `branching`

## Introduction

Every other composer describes the events of one individual. [`branching`](/lib/public#ComposedDistributions.branching) repeats them across generations: each individual has a course of its own and a number of potential children, and each child that is born starts an individual of its own. This is the branching process, which describes dividing cells, family trees and outbreaks alike. The result is a distribution over branching trees, so simulation is `rand` and the likelihood of an observed tree is `logpdf`.

|                                              Concept |                              Composed primitive |
| ----------------------------------------------------:| -----------------------------------------------:|
|                    potential children per individual |                an offspring law, e.g. `Poisson` |
|                           an individual's own course |              a composed tree, or a single delay |
|                 a child is born unless blocked first | `compete(:birth => delay, :blocked => blocker)` |
| a child is born only while its parent is in one step |                                 `during(event)` |
|       a child's timing read from its parent's course |            a `varying` leaf on `parent_<event>` |
|                         ancestors arriving over time |               `branching(...; seeds = gap_law)` |
|                     follow-up ends at a cut-off time |                    the tree record's `obs_time` |
|                only children that were born are seen |                            `observed = :births` |

```julia
using ComposedDistributions
using Distributions
using Random
using AlgebraOfGraphics, CairoMakie
```

## Dividing cells

A cell grows for a while and then divides into two daughters. Here a cell divides after a Gamma time with a mean of 10 hours. Its course is that single delay, which `branching` names `course`, so a daughter reads its mother's division time through the covariate `parent_course`. Both daughters are born at that time: each has a point mass at it.

```julia
division = Gamma(4.0, 2.5)
daughter = varying(
    Dirac; covariate = :parent_course, reference = Dirac(Inf)
)
cells = branching(Dirac(2), division, daughter)
```

```ansi
Branching distribution
Parameters:
  offspring     = Dirac(2)
  course        = Gamma(4.0, 2.5)
  child         = varying(parent_course -> Dirac(Inf))
  seeds         = nothing
  parent_events = ComposedDistributions._ParentEvents((course = NamedTuple(), child = (parent_course = :course,)))
```

A draw grows the tree in time order, here to 40 hours. Each row of `individuals` is a cell: its parent, its generation, its birth time and its course.

```julia
culture = rand(Xoshiro(1), cells; max_time = 40.0)
foreach(println, first(culture.individuals, 3))
```

```ansi
@NamedTuple{id::Int64, parent::Union{Missing, Int64}, generation::Int64, birth_time::Float64, n_children::Union{Missing, Int64}, open::Bool, course::Union{Missing, Float64}}((1, missing, 0, 0.0, 2, false, 8.832910259628845))
@NamedTuple{id::Int64, parent::Union{Missing, Int64}, generation::Int64, birth_time::Float64, n_children::Union{Missing, Int64}, open::Bool, course::Union{Missing, Float64}}((2, 1, 1, 8.832910259628845, 2, false, 5.821264763525183))
@NamedTuple{id::Int64, parent::Union{Missing, Int64}, generation::Int64, birth_time::Float64, n_children::Union{Missing, Int64}, open::Bool, course::Union{Missing, Float64}}((3, 1, 1, 8.832910259628845, 2, false, 15.950285476379026))
```

A cell is alive at 40 hours when it was born by then and had not divided.

```julia
function alive(tree, t)
    return count(tree.individuals) do c
        divided = c.course !== missing && c.birth_time + c.course <= t
        c.birth_time <= t && !divided
    end
end
alive(culture, 40.0)
```

```ansi
13
```

The expected number of living cells, `M(t)`, solves the renewal equation `M(t) = 1 - G(t) + 2 ∫ M(t - s) dG(s)` for the division law `G`: the first cell is alive until it divides, and each division starts two new lines. A sum over a fine grid of times solves it closely enough to plot.

```julia
step = 0.05
grid = 0:step:40
G = cdf.(division, grid)
g = pdf.(division, grid)
M = zeros(length(grid))
for i in eachindex(grid)
    births = sum(M[i - j] * g[j + 1] for j in 1:(i - 1); init = 0.0)
    M[i] = 1 - G[i] + 2 * step * births
end
```

Each tree follows its own path around the expected curve.

```julia
times = 0:0.25:40
trees = [rand(Xoshiro(k), cells; max_time = 40.0) for k in 1:6]
paths = (
    hours = repeat(times, length(trees)),
    living = [alive(tree, t) for tree in trees for t in times],
    tree = repeat(string.(eachindex(trees)); inner = length(times)),
)
expected = (hours = collect(grid), living = M)
plt = data(paths) *
    mapping(:hours => "Hours", :living => "Living cells"; group = :tree) *
    visual(Stairs; color = (:grey, 0.6)) +
    data(expected) * mapping(:hours => "Hours", :living => "Living cells") *
    visual(Lines; color = :black, linewidth = 2)
draw(plt)
```

![](rnnmsad.png){width=600px height=450px}

## An outbreak

In an outbreak the same words have these meanings.

|       `branching` |                           An outbreak |
| -----------------:| -------------------------------------:|
|        individual |                                  case |
|             birth |                             infection |
|             child | infectee, the contact who is infected |
|   potential child |                               contact |
|            parent |                              infector |
|          ancestor |           index case, or introduction |
| the child's delay |                       generation time |

Each case develops symptoms after a log-normal incubation period and isolates a few days later. Each contact of a case would be infected after an exponential generation time, unless the case isolates first. The contact tree reads the infector's isolation time through the covariate `parent_isolation`, so the blocker is a point mass at that time.

```julia
case = sequential(
    :onset => LogNormal(1.5, 0.5), :isolation => Exponential(2.0)
)
isolation_blocker = varying(
    Dirac; covariate = :parent_isolation, reference = Dirac(Inf)
)
contact = compete(:birth => Exponential(5.0), :isolate => isolation_blocker)
```

```ansi
Compete (2 racing outcomes)
├─ birth (racing): Exponential(5.0)
└─ isolate (racing): varying(parent_isolation -> Dirac(Inf))

```

The blocker is `Dirac` itself, a cut-off at the isolation time. Before `obs_time` it acts the same whether a case isolates after `obs_time` or never, so a tree with an isolation not yet seen is scored exactly. A contact that reads the isolation time any other way, say a generation time that shortens with it, has its score averaged over when the isolation happens, jointly with the case's other contacts, which takes longer.

```julia
offspring = NegativeBinomial(0.5, 0.5 / (0.5 + 3.0))

b = branching(offspring, case, contact)
```

```ansi
Branching distribution
Parameters:
  offspring     = NegativeBinomial(0.5, 0.14285714285714285)
  course        = Sequential(LogNormal(1.5, 0.5) -> Exponential(2.0))
  child         = Compete(birth~Exponential(5.0) | isolate~varying(parent_isolation -> Dirac(Inf)))
  seeds         = nothing
  parent_events = ComposedDistributions._ParentEvents((course = NamedTuple(), child = (parent_isolation = :isolation,)))
```

Offspring has mean 3, but isolation cuts transmission short, so fewer contacts become cases.

## Drawing an outbreak

`rand` grows the tree in time order. A budget stops it: here at 200 cases. The tree records where it stopped as its `obs_time`, so the record is right-censored there, just as a line list assembled on that day would be.

```julia
tree = rand(Xoshiro(3), b; max_individuals = 200)
(cases = length(tree.individuals), obs_time = round(tree.obs_time; digits = 1))
```

```ansi
(cases = 200, obs_time = 15.7)
```

Each row of `individuals` holds a case's infector, its generation, its infection time and its course; each row of `children` holds a contact's outcome and time.

```julia
foreach(println, first(tree.individuals, 2))
```

```ansi
@NamedTuple{id::Int64, parent::Union{Missing, Int64}, generation::Int64, birth_time::Float64, n_children::Union{Missing, Int64}, open::Bool, course::@NamedTuple{onset::Union{Missing, Float64}, isolation::Union{Missing, Float64}}}((1, missing, 0, 0.0, 6, false, @NamedTuple{onset::Union{Missing, Float64}, isolation::Union{Missing, Float64}}((3.2159352719161802, 6.772790282150256))))
@NamedTuple{id::Int64, parent::Union{Missing, Int64}, generation::Int64, birth_time::Float64, n_children::Union{Missing, Int64}, open::Bool, course::@NamedTuple{onset::Union{Missing, Float64}, isolation::Union{Missing, Float64}}}((2, 1, 1, 1.5816485403853584, 1, false, @NamedTuple{onset::Union{Missing, Float64}, isolation::Union{Missing, Float64}}((4.430477759673312, 1.0551519603052197))))
```

A case is open when its onward transmission is not fully seen by `obs_time`.

```julia
length(ComposedDistributions.open_individuals(tree))
```

```ansi
96
```

`logpdf` scores the whole tree, with survival terms for what had not happened by `obs_time`.

```julia
logpdf(b, tree)
```

```ansi
-1125.2059279541807
```

## Children during one step of a course

In many epidemic models a person infects others at a constant rate while infectious. [`during`](/lib/public#ComposedDistributions.during) says that: it names the event that starts the step, which lasts until the next event.

```julia
person = sequential(
    :infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6)
)
outbreak = branching(Poisson(2.0), person, during(:infectious))
spread = rand(Xoshiro(4), outbreak; max_time = 15.0)
logpdf(outbreak, spread)
```

```ansi
-11.850367184485194
```

Two people are infected on average over an average infectious period, so someone infectious for twice as long infects twice as many on average. With a delay such as `Gamma(2.0, 2.5)` in the place of `during(:infectious)`, the number of infections and their times would not depend on when the person was infectious. Someone still infectious at `obs_time` counts for the days seen so far.

The same law describes a yeast cell, which buds only while it is mature.

```julia
yeast = sequential(:mature => Gamma(4.0, 0.5), :old => Gamma(8.0, 2.0))
budding = branching(Poisson(9.0), yeast, during(:mature))
length(rand(Xoshiro(1), budding; max_time = 6.0).individuals)
```

```ansi
4
```

The cells above that divide in two need no `during`, as both daughters are born at the end of the cycle.

## Introductions over time

Outbreaks often start from several introductions rather than one index case. `seeds` gives the law of the gap between arrivals: here about one introduction every two days. Arrivals do not stop on their own, so the draw needs a budget; `truncated` gives the law of a tree observed to day 30.

```julia
seeded = branching(offspring, case, contact; seeds = Exponential(2.0))
seen = truncated(seeded; on = :birth, upper = 30.0)
outbreak = rand(Xoshiro(7), seen)
length(outbreak.individuals)
```

```ansi
906
```

Plotting infections by day separates the introductions (generation 0) from onward transmission.

```julia
infections = (
    day = [c.birth_time for c in outbreak.individuals],
    source = [
        c.generation == 0 ? "Introduction" : "Onward transmission"
            for c in outbreak.individuals
    ],
)
plt = data(infections) *
    mapping(:day => "Day of infection", color = :source => "") *
    histogram(; bins = 0:2:30)
draw(plt; axis = (ylabel = "Infections",))
```

![](urjrazy.png){width=600px height=450px}

## Expected infections

`lower` gives the expected infections with no simulation, as a recurrence. Its kernel averages over the isolation time that the contacts read.

```julia
using ComposableRecurrences, CensoredDistributions
using LoweredDistributions: lower, Expectation

ops = lower(b, Expectation; width = 0.25)
steps = 4 * 12
new = ops.birth(ones(steps); add = ops.seeds(steps))

days = 1:12
outbreaks = [rand(Xoshiro(k), b; max_time = 12.0) for k in 1:2000]
infected(tree, t) = count(c -> c.birth_time <= t, tree.individuals)
curves = (
    day = repeat(days, 2),
    cases = [
        cumsum(new)[4 .* days];
        [mean(infected(o, t) for o in outbreaks) for t in days]
    ],
    source = repeat(["Recurrence", "Mean of 2000 outbreaks"]; inner = 12),
)
draw(
    data(curves) * mapping(
        :day => "Day", :cases => "Cases so far",
        color = :source => "", linestyle = :source => ""
    ) * visual(Lines)
)
```

![](zalnaxe.png){width=600px height=450px}

## Groups

With `groups` each case is in a group, such as an age band, and a matrix gives the infections in each group (rows) from one case in each (columns). The first argument then turns a mean into the offspring law. Each argument can be a vector with a law for each group, as the incubation period is here.

```julia
mixing = [1.0 0.3; 0.4 0.7]
by_age = branching(
    R -> NegativeBinomial(0.5, 0.5 / (0.5 + R)),
    [Gamma(4.0, 1.0), Gamma(4.0, 1.5)],
    Gamma(2.0, 2.5); groups = mixing, start = 1
)
aged = rand(Xoshiro(20), by_age; max_time = 30.0)
[c.group for c in aged.individuals]
```

```ansi
11-element Vector{Int64}:
 1
 2
 2
 2
 1
 2
 1
 1
 2
 2
 2
```

The group of a case can be `missing`, and the score averages over it.

```julia
partly = merge(
    aged, (
        individuals = [
            merge(c, (group = isodd(c.id) ? c.group : missing,))
                for c in aged.individuals
        ],
    )
)
(all_known = logpdf(by_age, aged), some_known = logpdf(by_age, partly))
```

```ansi
(all_known = -67.76075138557387, some_known = -66.61189544014447)
```

`lower` gives the expected infections of each group.

```julia
grouped = lower(by_age, Expectation)
by_group = grouped.birth(ones(2, 30); add = grouped.seeds(30))
sum(by_group; dims = 2)
```

```ansi
2×1 Matrix{Float64}:
 10.328837270115429
  6.4160238287059785
```

Groups can have names in place of the rows and columns of a matrix. Cases can also move between them, and a case infects as the group it is in at the time does. Here `moves` holds the rate of leaving each place for another.

```julia
travelling = branching(
    Poisson, Gamma(4.0, 1.25), Gamma(2.0, 2.5);
    groups = (
        city = (city = 1.0, village = 0.4),
        village = (city = 0.3, village = 0.7),
    ), moves = (city = (village = 0.1,), village = (city = 0.05,))
)
journeys = rand(
    Xoshiro(8), travelling; max_time = 30.0, observed = :births
)
[c.moves for c in journeys.individuals][1:3]
```

```ansi
3-element Vector{Vector{@NamedTuple{time::Float64, group::Symbol}}}:
 [(time = 0.571043606780486, group = :village), (time = 6.053389200640833, group = :city), (time = 17.522111144457895, group = :village), (time = 23.926055778966386, group = :city)]
 [(time = 14.92293314661168, group = :village)]
 [(time = 24.29985127838658, group = :village)]
```

A case infects more in the city than in the village, so how many it infects depends on where it goes later. A record of the infections alone needs no more than was seen.

```julia
logpdf(travelling, journeys)
```

```ansi
-510.9129157361704
```

The same law holds a loop, such as a patient who can go back to a place. Each stay is a case with one child, the next stay, and nobody comes after `home` or `died`.

```julia
stays = branching(
    Bernoulli, (ward = Gamma(2.0, 3.0), icu = Gamma(3.0, 2.0));
    groups = (
        ward = (icu = 0.2, home = 0.7, died = 0.1),
        icu = (ward = 0.9, died = 0.1),
    ), start = :ward
)
patient = rand(Xoshiro(6), stays)
[(stay.group, stay.birth_time) for stay in patient.individuals]
```

```ansi
6-element Vector{Tuple{Symbol, Float64}}:
 (:ward, 0.0)
 (:icu, 2.3255442000566227)
 (:ward, 5.4777504600043905)
 (:icu, 15.971984972590214)
 (:ward, 24.62892290680935)
 (:home, 39.47402930911307)
```

## Groups that run out

In a household, or a school, a case can only infect those who have not been infected. `sizes` holds how many can be infected in each group, the first cases among them. Here 30 of the 300 in the first group are immune, so 270 can be infected, and one contact in ten with that group is with someone immune.

```julia
closed = branching(
    Poisson, Gamma(4.0, 1.25), Gamma(2.0, 2.5);
    groups = [0.9, 1.0] .* 1.8 .* mixing, sizes = [270, 100],
    seeds = zeros(3)
)
spread = rand(Xoshiro(5), closed)
[count(c -> c.group == g, spread.individuals) for g in 1:2]
```

```ansi
2-element Vector{Int64}:
 209
  94
```

The record holds the infections alone, and its score takes in how many were left at each time.

```julia
logpdf(closed, spread)
```

```ansi
-1867.3771288552045
```

## When only infections are seen

Contact tracing is rarely complete. A record with `observed = :births` keeps only the contacts that infected someone. Each case then scores the timing of the infections it caused and how many it caused by `obs_time`, through the offspring law thinned by the share of contacts that infect by then.

```julia
infections_only = rand(
    Xoshiro(11), seeded; max_time = 30.0, observed = :births
)
logpdf(seeded, infections_only)
```

```ansi
-4715.202471047305
```

The likelihood of that record across the mean number of contacts shows how much it says about transmission.

```julia
means = 1.0:0.25:6.0
loglik = map(means) do R
    law = NegativeBinomial(0.5, 0.5 / (0.5 + R))
    logpdf(
        branching(law, case, contact; seeds = Exponential(2.0)),
        infections_only
    )
end
profile = (mean = collect(means), loglik = loglik .- maximum(loglik))
draw(
    data(profile) * mapping(
        :mean => "Mean contacts per case",
        :loglik => "Log-likelihood (relative)"
    ) * visual(Lines)
)
```

![](vmzckfr.png){width=600px height=450px}

## Forecasting from what is seen

A forecast continues an observed tree. It keeps every case and contact seen by `obs_time`, and draws what each case had not yet shown given that it happens later.

```julia
observed = rand(Xoshiro(13), seeded; max_time = 12.0)
forecasts = [
    length(
        rand(Xoshiro(k), seeded; given = observed, max_time = 15.0).individuals
    ) for k in 1:20
]
(seen_by_day_12 = length(observed.individuals), by_day_15 = median(forecasts))
```

```ansi
(seen_by_day_12 = 261, by_day_15 = 832.5)
```

## Where next
- [Competing outcomes](/tutorials/competing-outcomes#competing-outcomes) for the race behind the contact tree.

- [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring) for how `obs_time` censors a record.

- [Time- and covariate-varying distributions](/how-to/varying-distributions#varying-distributions) for the `parent_isolation` and `parent_course` covariates.
