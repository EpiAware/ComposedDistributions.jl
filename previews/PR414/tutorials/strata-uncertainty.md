# Multi-strata trees and parameter uncertainty

## Introduction

A composed tree is stationary by default: every leaf is a fixed distribution. Real delays are often non-stationary — a delay shortens over a wave, or differs by region — and some parameters are not known but estimated. ComposedDistributions handles both by generalising the leaf: a [`varying`](/lib/public#ComposedDistributions.varying) leaf reads an observed covariate, and an [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf carries distribution-valued parameters.

This tutorial builds a natural-history tree that varies by region and calendar time, resolves it per stratum, ties a delay across strata, and then makes a parameter uncertain so it can be estimated. It builds on [Composing distributions](/tutorials/composing-distributions#composing-distributions) and the [time-, strata-, and covariate-varying reference](/how-to/varying-distributions#varying-distributions).

```julia
using ComposedDistributions
using ComposedDistributions: event, pool
using ComposedDistributions: update
using Distributions
using Random
```

## Varying by region and time

We build an onset-to-admission delay that grows with calendar time and an admission-to-death delay that differs by region. Both are ordinary leaves, so they drop into [`compose`](/lib/public#ComposedDistributions.compose) unchanged: a time-varying leaf reads the default `:time` covariate, and a region-varying leaf names its covariate and gives a `reference` for when none is supplied.

```julia
onset_admit = varying(t -> Gamma(2.0, 1.0 + 0.02t))

admit_death = varying(
    r -> r === :north ? LogNormal(0.5, 0.4) : LogNormal(0.8, 0.3);
    covariate = :region, reference = LogNormal(0.5, 0.4)
)

template = compose((onset_admit = onset_admit, admit_death = admit_death))
```

```ansi
Parallel (2 branches)
├─ onset_admit: varying(time -> Gamma(2.0, 1.0))
└─ admit_death: varying(region -> LogNormal(0.5, 0.4))

```

The template still carries varying leaves, so it is not yet ready to score.

```julia
(template = has_varying(template),)
```

```ansi
(template = true,)
```

## Resolving per stratum

[`instantiate`](/lib/public#ComposedDistributions.instantiate) resolves a whole tree against a [`Context`](/lib/public#ComposedDistributions.Context). We combine an observed time and region with [`with_covariates`](/lib/public#ComposedDistributions.with_covariates) and resolve one concrete tree per stratum.

```julia
north = instantiate(
    template,
    with_covariates(Context(region = :north); time = 5.0)
)

south = instantiate(
    template,
    with_covariates(Context(region = :south); time = 5.0)
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: Gamma(2.0, 1.1)
└─ admit_death: LogNormal(0.8, 0.3)

```

Each resolved tree is concrete and ready to score.

```julia
(north = has_varying(north), south = has_varying(south))
```

```ansi
(north = false, south = false)
```

The region-varying admission delay differs between the two strata.

```julia
(north = event(north, :admit_death), south = event(south, :admit_death))
```

```ansi
(north = LogNormal(0.5, 0.4), south = LogNormal(0.8, 0.3))
```

## Sharing a parameter across strata

Some parameters are common to every stratum, such as a reporting delay recorded the same way everywhere. [`shared`](/lib/public#ComposedDistributions.shared) tags a leaf so its occurrences are one free parameter, and the tag survives [`instantiate`](/lib/public#ComposedDistributions.instantiate), so the leaf is identical in every resolved stratum.

```julia
report = shared(:report, Gamma(1.5, 1.0))

tied_template = compose(
    (
        onset_admit = onset_admit,
        admit_death = admit_death, onset_report = report,
    )
)

north_tied = instantiate(
    tied_template,
    with_covariates(Context(region = :north); time = 5.0)
)

south_tied = instantiate(
    tied_template,
    with_covariates(Context(region = :south); time = 5.0)
)
```

```ansi
Parallel (3 branches)
├─ onset_admit: Gamma(2.0, 1.1)
├─ admit_death: LogNormal(0.8, 0.3)
└─ onset_report: shared(:report, Gamma(1.5, 1.0))

```

The tied reporting delay is the same leaf in both strata, while the admission delay still differs.

```julia
(
    north_report = event(north_tied, :onset_report),
    south_report = event(south_tied, :onset_report),
)
```

```ansi
(north_report = shared(:report, Gamma(1.5, 1.0)), south_report = shared(:report, Gamma(1.5, 1.0)))
```

[`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) inventories the tied leaf once, under its tag, rather than once per stratum; filter its `role` column to `:param` for the free-parameter-only rows.

```julia
tied_tbl = composed_to_table(north_tied);
unique(tied_tbl.edge[tied_tbl.role .== :param])
```

```ansi
3-element Vector{Symbol}:
 :onset_admit
 :admit_death
 :report
```

## Adding parameter uncertainty

A stratum resolves the observed covariates, but some parameters are still unknown and estimated. An [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf declares that directly: a parameter given a distribution is drawn from it rather than fixed, and that distribution is the parameter's prior. Here the admission-to-death location `mu` is uncertain.

```julia
est_template = compose(
    (
        onset_admit = varying(t -> Gamma(2.0, 1.0 + 0.02t)),
        admit_death = uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2)),
    )
)
```

```ansi
Parallel (2 branches)
├─ onset_admit: varying(time -> Gamma(2.0, 1.0))
└─ admit_death: uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2))

```

Resolving the stratum leaves the uncertain leaf in place: `instantiate` fills the observed covariates, and the uncertain parameter is resolved later by a fit.

```julia
resolved = instantiate(est_template, Context(time = 5.0))

(has_varying = has_varying(resolved), has_uncertain = has_uncertain(resolved))
```

```ansi
(has_varying = false, has_uncertain = true)
```

[`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) carries the uncertain parameter's prior on its `prior` column.

```julia
tbl = composed_to_table(resolved)
param_rows = tbl.role .== :param;
(
    edge = tbl.edge[param_rows], param = tbl.param[param_rows],
    prior = tbl.prior[param_rows],
)
```

```ansi
(edge = [:onset_admit, :onset_admit, :admit_death, :admit_death], param = [:alpha, :theta, :mu, :sigma], prior = Any[nothing, nothing, Normal(0.5, 0.2), nothing])
```

Only `rand` reports the marginal: it draws the uncertain parameter from its prior, rebuilds the leaf, then draws the record.

```julia
rand(Xoshiro(1), resolved)
```

```ansi
(onset_admit = 1.7349142774838144, admit_death = 3.7487635604187353)
```

Every other query — `logpdf`, `mean`, and the rest — silently uses the template value while a leaf is still uncertain, so guard a scoring or fitting loop with [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain). [`update`](/lib/public#ComposedDistributions.update) collapses the uncertain leaf to a concrete one, and the guard then passes.

```julia
fitted = update(
    resolved, (
        onset_admit = (alpha = 2.0, theta = 1.1),
        admit_death = (mu = 0.6, sigma = 0.4),
    )
)

(before = has_uncertain(resolved), after = has_uncertain(fitted))
```

```ansi
(before = true, after = false)
```

The collapsed tree is fully concrete, so `logpdf` scores a record.

```julia
logpdf(fitted, rand(Xoshiro(2), fitted))
```

```ansi
-1.9820517919151672
```

## Uncertain-first estimation

The `uncertain` surface is the direct way to say "this parameter is estimated, with this prior": the spec is the prior and the declaration in one, and every parameter without a spec stays fixed. The estimation layer keys off exactly these specs. [`flatten`](/lib/public#ComposedDistributions.flatten) / [`unflatten`](/lib/public#ComposedDistributions.unflatten) / `flat_dimension` and `distribution_to_logdensity` target the spec'd parameters only, so a tree with no uncertain leaves estimates nothing (a pure likelihood at the fixed tree), and the flat table is a derived view.

```julia
flat = ComposedDistributions.flat_dimension(resolved)
(estimated_parameters = flat,)
```

```ansi
(estimated_parameters = 1,)
```

[`uncertain`](/lib/public#ComposedDistributions.uncertain) is the verb that moves the estimation boundary on an already-built tree: `uncertain(tree, params)` promotes just the named parameters (a targeted promotion, built on `update`'s merge mode); bare `uncertain(tree)` marks every free parameter [`no_prior`](/lib/public#ComposedDistributions.no_prior)`()` instead — free, no prior chosen — the explicit estimate-everything path. ComposedDistributions does not guess a prior; attach one afterwards with a targeted `uncertain(tree; param = prior, ...)` call.

```julia
promoted = uncertain(resolved)
(
    before = ComposedDistributions.flat_dimension(resolved),
    after = ComposedDistributions.flat_dimension(promoted),
)
```

```ansi
(before = 1, after = 4)
```

## Partial pooling across strata

Between the extremes above — a parameter estimated independently per stratum (each an [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf, unlinked) or tied across every stratum (one [`shared`](/lib/public#ComposedDistributions.shared) value) — sits partial pooling: each stratum's parameter is drawn from one common _population_ distribution whose own parameters are estimated, so a data-poor stratum shrinks towards the population while a data-rich one moves freely. A [`pool`](/lib/public#ComposedDistributions.pool) spec, placed inside [`uncertain`](/lib/public#ComposedDistributions.uncertain) where a prior would go, declares that. The population is an ordinary distribution — usually an [`uncertain`](/lib/public#ComposedDistributions.uncertain) one, so its free parameters carry their priors like any other uncertain leaf. The strata are the leaves that name the same group.

```julia
pooled = compose(
    (
        north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        east = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
        south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
    )
)
```

```ansi
Parallel (3 branches)
├─ north: uncertain(Gamma(2.0, 1.0); alpha = pool(:district, uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0), sigma = truncated(Normal(0.0, 1.0), 0.0, nothing))))
├─ east: uncertain(Gamma(2.0, 1.0); alpha = pool(:district, uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0), sigma = truncated(Normal(0.0, 1.0), 0.0, nothing))))
└─ south: uncertain(Gamma(2.0, 1.0); alpha = pool(:district, uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0), sigma = truncated(Normal(0.0, 1.0), 0.0, nothing))))

```

`pool(:district)` uses a default estimated-`LogNormal` population. The codec lowers the group to ordinary scalar rows: the population's hyperparameters `district.mu`, `district.sigma` (once), plus one latent per stratum. A `LogNormal` population is reparameterised non-centred, so the latent is `<stratum>.alpha.z ~ Normal(0, 1)` and each stratum's alpha is reconstructed as `exp(mu + sigma*z_k)`. So `K = 3` strata estimate `2 + 3 = 5` parameters.

```julia
pooled_full = composed_to_table(pooled)
pooled_rows = pooled_full.role .== :param;
(edge = pooled_full.edge[pooled_rows], param = pooled_full.param[pooled_rows])
```

```ansi
(edge = [:district, :district, Symbol("north.alpha"), :north, Symbol("east.alpha"), :east, Symbol("south.alpha"), :south], param = [:mu, :sigma, :z, :theta, :z, :theta, :z, :theta])
```

The estimated flat vector is `[mu, sigma, z_north, z_east, z_south]` — the same layout a CensoredDistributions user hand-writes in a Turing `@model` (`mu ~ ...; sigma ~ ...; z ~ filldist(Normal(0, 1), K)`), so a model authored either way is interchangeable.

```julia
(pool_dimension = ComposedDistributions.flat_dimension(pooled),)
```

```ansi
(pool_dimension = 5,)
```

Passing a different population changes how the strata relate. A general (non-location-scale) population takes the centred path, with each stratum's parameter scored directly against the population.

```julia
gamma_pool = compose(
    (
        north = uncertain(
            Gamma(2.0, 1.0);
            alpha = pool(
                :district,
                uncertain(
                    Gamma(2.0, 1.0);
                    alpha = truncated(Normal(2.0, 1.0); lower = 0),
                    theta = truncated(Normal(1.0, 1.0); lower = 0)
                )
            )
        ),
        east = uncertain(
            Gamma(2.0, 1.0);
            alpha = pool(
                :district,
                uncertain(
                    Gamma(2.0, 1.0);
                    alpha = truncated(Normal(2.0, 1.0); lower = 0),
                    theta = truncated(Normal(1.0, 1.0); lower = 0)
                )
            )
        ),
    )
)

(gamma_pool_dimension = ComposedDistributions.flat_dimension(gamma_pool),)
```

```ansi
(gamma_pool_dimension = 4,)
```

One edit to the `alpha` spec moves along the whole pooling spectrum: a [`shared`](/lib/public#ComposedDistributions.shared)/[`tie`](/lib/public#ComposedDistributions.tie) gives one tied value, an independent [`uncertain`](/lib/public#ComposedDistributions.uncertain) gives unlinked per-stratum values, and [`pool`](/lib/public#ComposedDistributions.pool) gives the population hyperparameters plus the linked per-stratum latents.

## Summary
- A [`varying`](/lib/public#ComposedDistributions.varying) leaf reads an observed covariate; [`instantiate`](/lib/public#ComposedDistributions.instantiate) with a [`Context`](/lib/public#ComposedDistributions.Context) resolves a whole tree per stratum.

- [`with_covariates`](/lib/public#ComposedDistributions.with_covariates) threads several covariates (time and region) together; [`has_varying`](/lib/public#ComposedDistributions.has_varying) guards a tree that is not yet resolved.

- [`shared`](/lib/public#ComposedDistributions.shared) ties a parameter across strata, and the tie survives `instantiate`.

- [`pool`](/lib/public#ComposedDistributions.pool) partially pools a parameter across the leaves of a group: each stratum's parameter is drawn from one shared, estimated population distribution, the middle of the pooling spectrum.

- An [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf carries a parameter's prior; [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) rides it on the `prior` column, `rand` draws the marginal, and [`update`](/lib/public#ComposedDistributions.update) collapses it to a concrete leaf, guarded by [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain).

## Where next
- The [time-, strata-, and covariate-varying reference](/how-to/varying-distributions#varying-distributions) covers node-level variation and the renewal-kernel use.

- [Composing distributions](/tutorials/composing-distributions#composing-distributions) is the full verb walkthrough.
