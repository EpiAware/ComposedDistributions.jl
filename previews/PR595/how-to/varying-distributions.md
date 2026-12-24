# Time-, strata-, and covariate-varying distributions

A composed tree is _stationary_ by default: every leaf is a fixed `Distributions.jl` distribution. Real delays are often **non-stationary**: an onset→admission delay shortens over a wave, a case-fatality ratio drifts, a delay differs by region. A leaf can be a map from a _context_ to a distribution, and [`instantiate`](/lib/public#ComposedDistributions.instantiate) resolves a whole tree against a context.

>
> [`Varying`](/lib/internals#ComposedDistributions.Varying) and [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain) are the two _deferred leaves_. See [Concepts](/explanation/concepts#concepts) for how they differ (observed covariate vs latent parameter) and share one resolution walk.
>

## The two pieces
- [`varying`](/lib/public#ComposedDistributions.varying) — builds a leaf holding a map `covariate ↦ Distribution`, the covariate it reads (default `:time`), and a `reference` distribution it behaves as until it is resolved.

- [`instantiate`](/lib/public#ComposedDistributions.instantiate)`(tree; covariates...)` — resolves every varying leaf at the named covariate values (`time = 5.0`, `region = :north`) and returns the same tree made concrete. It is the identity on fixed leaves, so existing stationary trees are untouched.

>
> A [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf behaves as its `reference` distribution (e.g. the `t = 0` delay) until you call [`instantiate`](/lib/public#ComposedDistributions.instantiate). Scoring or sampling a raw tree that still holds a `Varying` leaf, with `logpdf(tree, x)` or `rand(tree)`, does **not** error. It silently uses the reference, which is a wrong answer against real per-record times. Always resolve first (`resolved = instantiate(tree; time = t)`) and score the resolved tree. In a fitting loop, guard the call with [`has_varying`](/lib/public#ComposedDistributions.has_varying): `@assert !has_varying(resolved)`.
>

## A time-varying delay

```julia
using ComposedDistributions, Distributions

# An onset→admission delay whose scale grows with calendar time.
d = varying(t -> Gamma(2.0, 1.0 + 0.02t))

mean(d)                                    # the reference (t = 0)
```

```ansi
2.0
```

Without a context the leaf behaves as its reference, the delay at `t = 0`.

```julia
mean(instantiate(d; time = 10.0)) # the delay at t = 10
```

```ansi
2.4
```

Resolving at `t = 10` gives a longer mean delay, because the scale grows with time.

A `Varying` leaf drops into any composer as an ordinary leaf, because it _is_ a `UnivariateDistribution`:

```julia
chain = sequential(:onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.02t)),
    :admit_death => LogNormal(0.5, 0.4))

instantiate(chain; time = 10.0)   # a concrete, stationary chain
```

```ansi
Sequential (2 steps)
├─ onset_admit: Gamma(2.0, 1.2)
└─ admit_death: LogNormal(0.5, 0.4)

```

Every varying step is now a fixed `Gamma`, so the chain scores and samples as usual.

## Strata (a categorical covariate)

Time is just one covariate; a stratum is another. Name the covariate and pass a `reference` (there is no meaningful `f(0.0)` for a categorical index):

```julia
by_region = varying(r -> r === :north ? Gamma(2.0, 1.0) : Gamma(3.0, 1.5);
    covariate = :region, reference = Gamma(2.0, 1.0))

instantiate(by_region; region = :south)
```

```ansi
Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

The context's region picks the southern delay.

## Node-level variation (a time-varying CFR)

Because a [`Resolve`](/lib/internals#ComposedDistributions.Resolve) is itself univariate, a whole node can vary with no new machinery. Here the case-fatality ratio rises over time:

```julia
cfr(t) = 0.2 + 0.02t
node = varying(t -> resolve(:death => (Gamma(1.5, 1.0), cfr(t)),
    :disch => Gamma(2.0, 1.5)))

instantiate(node; time = 10.0)    # a concrete Resolve, CFR = 0.4
```

```ansi
Resolve (2 outcomes)
├─ death (p = 0.4): Gamma(1.5, 1.0)
└─ disch (p = 0.6): Gamma(2.0, 1.5)

```

The resolved node is an ordinary `Resolve` with the CFR at `t = 10`.

## `Choose` resolves the same way

A [`Choose`](/lib/internals#ComposedDistributions.Choose) already selects an alternative by an observed data field. That is the categorical case of covariate indexing, so it resolves the same way: give the selector in the context and `instantiate` collapses to the chosen branch.

```julia
disj = choose(:index => Gamma(2.0, 1.0), :sourced => Gamma(4.0, 1.5))

instantiate(disj; kind = :index)
```

```ansi
Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

The `kind` covariate selects the `:index` alternative.

An alternative can also carry a predicate over the covariates, so a rule across several of them stays in the model. Predicate alternatives are tried in order, and the last alternative is a bare fallback.

```julia
severity = choose(
    :severe => (Gamma(4.0, 1.5), x -> x.age > 65 && x.region === :north),
    :mild => Gamma(2.0, 1.0); selector = :severity
)

instantiate(severity; age = 72, region = :north)
```

```ansi
Gamma distribution
Parameters:
  α = 4.0
  θ = 1.5
```

A 72-year-old in the north gets the `:severe` delay. `rand(severity, ComposedDistributions.Context(age = 72, region = :north))` draws a record that names the alternative it picked, so `logpdf` scores it as usual.

## Latent parameters (the uncertain-distributions bridge)

An _observed_ covariate (time, region) and a _latent_ parameter (one a sampler draws) use the same covariate channel. Only who fills the slot differs. A latent value is passed alongside the observed covariates, so a leaf keyed on a parameter name resolves the same way:

```julia
latent = varying(θ -> Gamma(θ, 1.0); covariate = :inc_shape,
    reference = Gamma(2.0, 1.0))

instantiate(latent; time = 4.0, inc_shape = 2.5)  # a sampler fills θ
```

```ansi
Gamma distribution
Parameters:
  α = 2.5
  θ = 1.0
```

This is the same generalisation as [`uncertain`](/lib/public#ComposedDistributions.uncertain), along a different index:
- A `Varying` leaf keyed on a sampled parameter is the bare bridge, resolved once the sampler fills the slot.

- [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain) is the richer latent leaf: it also carries each parameter's **prior** (so [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) rides it on the `prior` column), draws the marginal with `rand`, and collapses via [`update`](/lib/public#ComposedDistributions.update).

- Both are deferred leaves resolved by one machinery, so a leaf keyed on an observed covariate whose per-level parameter is itself `uncertain` is both cases at once.

## Feeding a recurrent / renewal operator

A recurrent (renewal) operator sweeps a delay **kernel** across a time series, one step per index. Its "time" is the length of that vector. That operator is a _consumer_ of the composed stack, not a composer itself, and it is not part of this package. It lives in the renewal/time-series layer and calls `kernel_at` (below) once per step. The `instantiate` verb gives it exactly what it needs, a **kernel per time step**:

```julia
# Resolve the chain at each t, then collapse to its convolution kernel.
kernel_at(t) = observed_distribution(instantiate(chain; time = t))

kernels = [kernel_at(t) for t in 0:4]
mean.(kernels)                             # the kernel mean drifts with time
```

```ansi
5-element Vector{Float64}:
 3.7860384307500734
 3.8260384307500734
 3.8660384307500735
 3.9060384307500735
 3.9460384307500735
```

- Each `kernel_at(t)` is an ordinary, stationary `Convolved` distribution: non-stationarity is resolved _before_ convolution.

- A ComposableRecurrences renewal or convolution step uses it exactly as it would a fixed kernel.

- `ComposedDistributions` answers _"what is the kernel at time `t`?"_; the renewal layer answers _"apply it across the time axis."_

## Learning more
- The full interface: [`varying`](/lib/public#ComposedDistributions.varying) and [`instantiate`](/lib/public#ComposedDistributions.instantiate) in the [Public API](/lib/public#public-api).
