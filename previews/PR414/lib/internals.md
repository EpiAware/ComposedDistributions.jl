# Internal Documentation

Documentation for `ComposedDistributions`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`ComposedDistributions.Choose`](#ComposedDistributions.Choose)
- [`ComposedDistributions.Compete`](#ComposedDistributions.Compete)
- [`ComposedDistributions.Context`](#ComposedDistributions.Context)
- [`ComposedDistributions.EventSkeleton`](#ComposedDistributions.EventSkeleton)
- [`ComposedDistributions.NoEvent`](#ComposedDistributions.NoEvent)
- [`ComposedDistributions.Parallel`](#ComposedDistributions.Parallel)
- [`ComposedDistributions.Pool`](#ComposedDistributions.Pool)
- [`ComposedDistributions.Resolve`](#ComposedDistributions.Resolve)
- [`ComposedDistributions.Sequential`](#ComposedDistributions.Sequential)
- [`ComposedDistributions.Shared`](#ComposedDistributions.Shared)
- [`ComposedDistributions.Uncertain`](#ComposedDistributions.Uncertain)
- [`ComposedDistributions.Varying`](#ComposedDistributions.Varying)
- [`ComposedDistributions._AbstractEventSpec`](#ComposedDistributions._AbstractEventSpec)
- [`ComposedDistributions._ComposedTable`](#ComposedDistributions._ComposedTable)
- [`Base.rand`](#Base.rand)
- [`Base.show`](#Base.show)
- [`ComposedDistributions._composed_params`](#ComposedDistributions._composed_params)
- [`ComposedDistributions._composer_rand`](#ComposedDistributions._composer_rand)
- [`ComposedDistributions._edit_at`](#ComposedDistributions._edit_at)
- [`ComposedDistributions._flat_event_names`](#ComposedDistributions._flat_event_names)
- [`ComposedDistributions._hazard_panelled_integrate`](#ComposedDistributions._hazard_panelled_integrate)
- [`ComposedDistributions.rebind_covariates`](#ComposedDistributions.rebind_covariates)
- [`ComposedDistributions.with_covariates`](#ComposedDistributions.with_covariates)
- [`ConvolvedDistributions.difference`](#ConvolvedDistributions.difference-Tuple{ComposedDistributions.Sequential,%20Any})
- [`Distributions.ccdf`](#Distributions.ccdf-Tuple{ComposedDistributions.Compete,%20Real})
- [`Distributions.cdf`](#Distributions.cdf-Tuple{ComposedDistributions.Resolve,%20Real})
- [`Distributions.logpdf`](#Distributions.logpdf)
- [`Distributions.pdf`](#Distributions.pdf-Tuple{ComposedDistributions.Resolve,%20Real})
- [`Distributions.pdf`](#Distributions.pdf-Tuple{ComposedDistributions.Choose,%20Real})
- [`Distributions.pdf`](#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector})
- [`Distributions.pdf`](#Distributions.pdf-Tuple{ComposedDistributions.Parallel,%20AbstractVector})
- [`Distributions.probs`](#Distributions.probs-Tuple{ComposedDistributions.Resolve})
- [`Distributions.probs`](#Distributions.probs-Tuple{ComposedDistributions.Compete})
- [`Distributions.truncated`](#Distributions.truncated-Tuple{Branching})
- [`Statistics.mean`](#Statistics.mean-Tuple{ComposedDistributions.Resolve})
- [`Statistics.mean`](#Statistics.mean-Tuple{ComposedDistributions.Sequential})
- [`Statistics.quantile`](#Statistics.quantile-Tuple{ComposedDistributions.AbstractOneOf,%20Real})
- [`Statistics.std`](#Statistics.std-Tuple{ComposedDistributions.Sequential})
- [`Statistics.var`](#Statistics.var-Tuple{ComposedDistributions.Sequential})
- [`StatsAPI.params`](#StatsAPI.params-Tuple{ComposedDistributions.Parallel})
- [`StatsAPI.params`](#StatsAPI.params-Tuple{ComposedDistributions.Sequential})

## Internal API

ComposedDistributions.Choose

```julia
struct Choose{names, A<:Tuple, R} <: ComposedDistributions.AbstractComposedDistribution{Distributions.Multivariate, Distributions.Continuous}
```

A data-selected disjunction over independent named alternatives.

`Choose` holds $n$ named alternatives $D_1, \dots, D_n$, each an independent sub-distribution, and a `selector` naming the data field that picks which alternative applies to a record. Exactly one alternative is active per record, chosen by the selector value, _not_ by a branch probability and _not_ off a shared origin. This is the disjunctive split that neither [`Parallel`](/lib/internals#ComposedDistributions.Parallel) (shared origin, product over branches) nor [`Resolve`](/lib/internals#ComposedDistributions.Resolve) (shared origin, probabilistic mixture) expresses: the alternatives are genuinely independent sub-models with different origins, and the data says which one generated the record.

Scoring and model dispatch route to the selected alternative: `logpdf(d, x; kind)` takes the chosen name as the `kind` keyword (no default — a `Choose` has no single distribution to score without a selection). Sampling has two forms: `rand(d; kind)` draws the named alternative directly, while a bare `rand(d)` (no `kind`, the forward-simulation path) samples an alternative uniformly and returns a self-describing record tagging which was drawn (the `selector` field set to its name plus the alternative's own draw), so `logpdf(d, rand(d))` round-trips with no `kind` argument. The selection walk is type-stable: the selected alternative is found by a hand-rolled recursion over the name tuple that barriers into the chosen alternative's concrete type, so inference of the hot-path `logpdf` is preserved.

An alternative may itself be any distribution or a nested composer ([`Sequential`](/lib/internals#ComposedDistributions.Sequential), [`Parallel`](/lib/internals#ComposedDistributions.Parallel), [`Resolve`](/lib/internals#ComposedDistributions.Resolve), or another `Choose`), so a composed tree nests inside a data-selected split. A `Choose` may also nest the other way, as a child of a `Sequential` / `Parallel` / [`compose`](/lib/public#ComposedDistributions.compose) composer: the flat, data-free value path (`logpdf`/`rand` without a `kind`) commits to its first alternative, so the node's flat width is that alternative's leaf count; every alternative must share that leaf count for the nested `Choose` to occupy one fixed flat slot, or the parent's width query errors.

For parameter introspection ([`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`update`](/lib/public#ComposedDistributions.update)) the alternatives' parameters are namespaced per alternative: independent per-branch params live under their alternative name (`index.…` / `sourced.…`), so each branch's parameters are inventoried and sampled separately. A parameter tied across alternatives via [`shared`](/lib/public#ComposedDistributions.shared)`(:tag, ...)` is keyed once by its `tag` and is inventoried once and sampled once, so the tied value is shared by every alternative that uses it.

**Fields**
- the alternative names (`Symbol`s) live in the `names` type parameter (read with [`component_names`](/lib/public#ComposedDistributions.component_names)).

- `alternatives`: tuple of the alternative distributions, one per name.

- `selector`: the row field name (`Symbol`) whose value selects an alternative.

- `rules`: `nothing`, or one predicate per alternative (the last `nothing`, the fallback) that picks an alternative from the covariates when no `selector` value is given.

**See also**
- [`choose`](/lib/public#ComposedDistributions.choose): friendly constructor over `name => dist` pairs

- [`Resolve`](/lib/internals#ComposedDistributions.Resolve): exactly one of several shared-origin outcomes (mixture)

- [`Parallel`](/lib/internals#ComposedDistributions.Parallel): independent shared-origin branches (product)

---

**Fields**
- `alternatives::Tuple`: Tuple of the alternative distributions, one per name.

- `selector::Symbol`: The row field name (`Symbol`) whose value selects an alternative.

- `rules::Any`: `nothing`, or one predicate per alternative, the last the fallback.

ComposedDistributions.Compete

```julia
struct Compete{names, D<:Tuple} <: ComposedDistributions.AbstractOneOf
```

Resolve risks by racing hazards: the dual of `convolved` under minimum instead of sum.

Given cause-specific delay distributions `D_1, ..., D_n`, `Compete` represents the first-event time `T = min_k D_k` together with which cause won. The marginal `any-event` survival is `∏_k S_k(t)` and density `∑_j f_j(t) ∏_{k≠j} S_k(t)`, so it nests as a univariate leaf. Observing a resolved `(cause j, time t)` scores `f_j(t) ∏_{k≠j} S_k(t)`. The winning probability of each cause is _derived_ from the hazards (`P(cause = j) = ∫ f_j ∏_{k≠j} S_k`), _not_ a free parameter — this is the key difference from the fixed-probability mixture [`Resolve`](/lib/internals#ComposedDistributions.Resolve).

Build it with the [`compete`](/lib/public#ComposedDistributions.compete) constructor by giving bare delays (no branch probabilities): `compete(:death => D1, :recover => D2)`.

A cause may be a defective law: one that occurs only with probability `p = occurrence_probability(D)` below one. Following the ecosystem convention (owned by ConvolvedDistributions), a defective law's `cdf` and `pdf` are already scaled by `p`, so `cdf(D, ∞) = p`, and its `rand` returns `missing` with probability `1 - p`. The race uses each cause's own survival `1 - cdf(D, t)` and density as they are. The race is then defective too: with probability `∏_k (1 - p_k)` no cause fires, and `occurrence_probability` of the node is one minus that. ModifiedDistributions' `thin` and `gate` are defective laws of this kind, so either is a race cause. A point-mass cause such as `Dirac(c)` is a deterministic cut-off: it wins when every other cause is still waiting at `c`, with probability `∏_k S_k(c)` over the other causes. A custom cause type also defines `EpiAwareADTools.primal_distribution` when its `params` do not match its constructor, because censoring the race on a grid rebuilds each cause from AD-stripped parameters (see the extending guide).

Three views must agree: [`rand`](/lib/internals#Base.rand) draws a latent time per cause (a `missing` draw is a cause that does not fire) and returns the winning cause's named event record, with every time `missing` when no cause fires; [`logpdf`](/lib/internals#Distributions.logpdf) is the one_of-risks likelihood (marginal or cause-resolved); and each outcome's cause-resolved sub-density is sub-stochastic (not renormalised). `Compete` ships against plain `Distributions.ccdf`/`logccdf`, so any stock univariate leaf races without a package-specific interface.

**Fields**
- the one_of outcome names (`Symbol`s) live in the `names` type parameter (read with [`component_names`](@ref)).

- `delays`: tuple of the cause-specific delay distributions.

**See also**
- [`compete`](/lib/public#ComposedDistributions.compete): the constructor (bare delays; no branch probabilities).

- [`Resolve`](/lib/internals#ComposedDistributions.Resolve): the fixed-probability mixture sibling.

- `Distributions.probs`: the derived per-cause winning probabilities.

- [`outcome_time`](/lib/public#ComposedDistributions.outcome_time): the winning time given the cause.

- `convolved`: the sum dual (events in series).

---

**Fields**
- `delays::Tuple`: Tuple of the cause-specific delay distributions.

ComposedDistributions.Context

```julia
struct Context{NT<:NamedTuple} <: ComposedDistributions.AbstractContext
```

The covariate context a [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf is resolved against.

A `Context` is an open bag of covariates (a `NamedTuple`) — calendar `time`, a `region`/`stratum`, or (for the uncertain-distributions work) sampled parameter values. [`instantiate`](/lib/public#ComposedDistributions.instantiate) reads the covariate a leaf names from it. Build one with keyword covariates. It is open (rather than a fixed `time` field) so it can also carry the uncertain-distributions work's sampled parameters.

**Examples**

```julia
using ComposedDistributions
using ComposedDistributions: Context

ctx = Context(time = 4.0)
ctx.covariates.time

# output

4.0
```

**See also**
- [`instantiate`](/lib/public#ComposedDistributions.instantiate): resolve a tree/leaf against a context.

- [`Varying`](/lib/internals#ComposedDistributions.Varying): the context-indexed leaf.

---

**Fields**
- `covariates::NamedTuple`: The covariates keyed by name (`time`, `region`, sampled params, ...).

ComposedDistributions.EventSkeleton

```julia
struct EventSkeleton{S<:ComposedDistributions._AbstractEventSpec}
```

An event-tree topology: named events and their composition structure, with _no_ distributions attached yet.

An `EventSkeleton` is built by [`@events`](/lib/public#ComposedDistributions.@events) from a readable operator diagram: `→` (`\to`) chains events into a [`Sequential`](/lib/internals#ComposedDistributions.Sequential), `|` branches into a one_of outcome, `&` runs branches in [`Parallel`](/lib/internals#ComposedDistributions.Parallel), and parentheses group for precedence. A bare identifier is an event name and becomes a named hole. Fill the holes with [`fill_events`](@ref)`(skeleton; name = dist, ...)`to build the concrete composed tree; whether a`|`node becomes a fixed-probability [`Resolve`](@ref) or a racing-hazard [`Compete`](@ref) is decided there by the fill value type.

A skeleton carries names and structure only, so one delay topology is reused across pathogens or settings by filling it with different distributions. It is independent of Distributions.jl families and of ModifiedDistributions: the fill value at each hole is any valid leaf.

**Arguments**
- `spec`: the root structural spec node (a `_Hole`, a `→`-chain, a `|`-one_of group, or a `&`-parallel group).

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions: fill_events

skeleton = @events begin
    onset → admission → (death | discharge)
end
tree = fill_events(skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), 0.3),
    discharge = Gamma(2.0, 1.5))
event_names(tree)

# output

(:event_1, :event_2, :event_3, :death, :discharge)
```

**See also**
- [`@events`](/lib/public#ComposedDistributions.@events): the macro that builds a skeleton from an operator diagram.

- [`fill_events`](/lib/public#ComposedDistributions.fill_events): fill the holes to build the concrete composed tree.

- [`sequential`](/lib/public#ComposedDistributions.sequential), [`parallel`](/lib/public#ComposedDistributions.parallel), [`resolve`](/lib/public#ComposedDistributions.resolve), [`compete`](/lib/public#ComposedDistributions.compete): the verbs the fill lowers to.

---

**Fields**
- `spec::ComposedDistributions._AbstractEventSpec`

ComposedDistributions.NoEvent

```julia
struct NoEvent <: Distributions.Distribution{Distributions.Univariate, Distributions.Continuous}
```

Marker distribution for a no-event (absorbing) outcome of a [`resolve`](/lib/public#ComposedDistributions.resolve) node: the outcome where _nothing happens_ and no event time is written.

A `none => (no_event(), q)` branch carries no delay; its mass `q` is the probability that no event occurs. On `rand` a no-event win yields `missing` (no time recorded). On `logpdf` an _observed_ non-occurrence (an explicit `no event by the horizon` record) scores the survival term `log q` (mixture) or the racing-hazard survival `∏ S_k`; a _latent_ non-occurrence (a record whose no-event slot is simply missing) contributes no one_of term.

`NoEvent` is a degenerate placeholder, not a sampling distribution: it has no support and errors if asked for a density or a draw. It exists only to mark the absorbing branch so the one_of node carries its mass `q`.

**See also**
- [`resolve`](/lib/public#ComposedDistributions.resolve): the fixed-probability constructor.

- [`Resolve`](/lib/internals#ComposedDistributions.Resolve): the mixture one_of node.

---

**Fields**

ComposedDistributions.Parallel

```julia
struct Parallel{names, C<:Tuple} <: ComposedDistributions.AbstractMultiChild{Distributions.Continuous}
```

Independent branches composed from any univariate distributions.

`Parallel` places $n$ branch distributions $D_1, \dots, D_n$ off one origin, with the realisation the vector of branch values $[v_1, \dots, v_n]$. A branch may itself be a [`Sequential`](/lib/internals#ComposedDistributions.Sequential), [`Parallel`](/lib/internals#ComposedDistributions.Parallel), [`Resolve`](/lib/internals#ComposedDistributions.Resolve), [`Compete`](/lib/internals#ComposedDistributions.Compete) or [`Choose`](/lib/internals#ComposedDistributions.Choose) composer, so trees nest recursively and the nesting is the tree.

`logpdf` is the sum of the per-branch log-densities,

$$\log f(v_1, \dots, v_n) = \sum_{i=1}^{n} \log f_{D_i}(v_i).$$

The branches are independent here: this is the plain generic composition. The shared-origin coupling (where every branch shares one latent primary event) is a censored specialisation layered on top elsewhere, not part of this type.

**Fields**
- `components`: tuple of the branch distributions (each univariate or a nested composer).

- the branch names (`Symbol`s), one per component, live in the `names` type parameter (read with [`component_names`](/lib/public#ComposedDistributions.component_names)); the `compose` front-ends thread the user's names through, positional construction assigns `:branch_1, :branch_2, ...`.

**See also**
- [`Sequential`](/lib/internals#ComposedDistributions.Sequential): a chain of additive steps

- [`Resolve`](/lib/internals#ComposedDistributions.Resolve): exactly one of several outcomes

---

**Fields**
- `components::Tuple`: Tuple of the branch distributions (each univariate or a nested composer).

ComposedDistributions.Pool

```julia
struct Pool{group, noncentred, P}
```

A partial-pooling spec: a parameter drawn, across a group of leaves, from one shared population distribution.

`Pool` marks a parameter (an entry of an [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf's specs) as partially pooled across the leaves that name the same `group`: every member's parameter is drawn from one common `population` distribution whose own free parameters are the estimated hyperparameters. It is the middle of the pooling spectrum — [`shared`](/lib/public#ComposedDistributions.shared)/[`tie`](/lib/public#ComposedDistributions.tie) is complete pooling (one value everywhere) and independent [`uncertain`](/lib/public#ComposedDistributions.uncertain) specs are no pooling (K unlinked values).

The `population` is an ordinary distribution — usually an [`uncertain`](/lib/public#ComposedDistributions.uncertain) one, so its free parameters carry their priors through the same machinery as any uncertain leaf. A location-scale population (`Normal`/`LogNormal`) is reparameterised non-centred (one `Normal(0, 1)` latent per member); a general population is scored centred (each member's parameter directly against the population).

**Fields**
- the pooling-group name (`Symbol`) lives in the `group` type parameter (read with [`pool_group`](/lib/public#ComposedDistributions.pool_group)); leaves naming the same group are one population.

- `population`: the population distribution (its free parameters are the hyperparameters).

- whether the non-centred (location-scale) parameterisation is used (only for a `Normal`/`LogNormal` population) lives in the `noncentred` type parameter (read with [`pool_noncentred`](/lib/public#ComposedDistributions.pool_noncentred)).

**See also**
- [`pool`](/lib/public#ComposedDistributions.pool): the public constructor.

- [`shared`](/lib/public#ComposedDistributions.shared)/[`tie`](/lib/public#ComposedDistributions.tie): complete pooling (the tied extreme).

- [`uncertain`](/lib/public#ComposedDistributions.uncertain): builds a population with hyperparameter priors.

---

**Fields**
- `population::Any`: The population distribution; its free parameters are the hyperparameters.

ComposedDistributions.Resolve

```julia
struct Resolve{names, D<:Tuple, P<:Tuple, S} <: ComposedDistributions.AbstractOneOf
```

Resolve outcomes composed from any univariate distributions: exactly one of several outcomes occurs, governed by branch probabilities summing to one.

`Resolve` names each one_of outcome, its delay distribution, and the branch probability of that outcome. It lowers to a `Distributions.MixtureModel` (see [`as_mixture`](@ref)) over the outcome delays weighted by the branch probabilities, so the realisation is a single time and the type is univariate. A death-versus-recovery competition makes the death branch probability the case-fatality ratio.

Being univariate, a `Resolve` nests as a child of [`Sequential`](/lib/internals#ComposedDistributions.Sequential) or [`Parallel`](/lib/internals#ComposedDistributions.Parallel). This is the plain generic composition; per-record outcome selection and censoring are not part of this type.

The branch probabilities are ordinarily fixed structure. To estimate them, attach a simplex-valued `Distributions.Dirichlet` prior (or the [`no_prior`](/lib/public#ComposedDistributions.no_prior)`()` marker, free with no prior chosen yet) with [`update`](/lib/public#ComposedDistributions.update)`(node, (branch_probs = Dirichlet(α),))`: the `Dirichlet` is what you write, but the codec estimates the node through the `Dirichlet`'s K-1 stick-breaking coordinates (`:stick_1 … :stick_{K-1}`, each a `Beta`, so every draw lands on the simplex and the gradient is well-defined), and the probabilities are recovered from any draw (via [`update`](/lib/public#ComposedDistributions.update) / `Distributions.probs`). See [`update`](/lib/public#ComposedDistributions.update) for the full story.

**Fields**
- the one_of outcome names (`Symbol`s) live in the `names` type parameter (read with [`component_names`](@ref)).

- `delays`: tuple of the one_of outcome delay distributions.

- `branch_probs`: tuple of the branch probabilities, summing to one.

- `branch_prob_prior`: the attached `Dirichlet` prior (or [`no_prior`](/lib/public#ComposedDistributions.no_prior) marker) when the branch probabilities are uncertain, else `nothing` (fixed structure).

**See also**
- [`as_mixture`](/lib/public#ComposedDistributions.as_mixture): the `MixtureModel` lowering

- [`update`](/lib/public#ComposedDistributions.update): attach a `Dirichlet`/`no_prior()` to estimate the branch probabilities

- [`Sequential`](/lib/internals#ComposedDistributions.Sequential): a chain of additive steps

- [`Parallel`](/lib/internals#ComposedDistributions.Parallel): independent branches

---

**Fields**
- `delays::Tuple`: Tuple of the one_of outcome delay distributions.

- `branch_probs::Tuple`: Tuple of the branch probabilities, summing to one.

- `branch_prob_prior::Any`: The attached simplex-valued prior over the branch probabilities (a     `Distributions.Dirichlet`, or the `no_prior()` marker), or `nothing` when     the probabilities are fixed structure. When present the branch     probabilities are estimated through the stick-breaking codec: the user     writes the `Dirichlet` (or marks it `no_prior()`), K-1 stick     coordinates are what the sampler estimates, and the probabilities are     recovered from any draw (see [`update`](/lib/public#ComposedDistributions.update)).

ComposedDistributions.Sequential

```julia
struct Sequential{names, C<:Tuple} <: ComposedDistributions.AbstractMultiChild{Distributions.Continuous}
```

A chain of independent steps composed from any univariate distributions.

`Sequential` links events $E_0 \to E_1 \to \dots \to E_k$ through independent step distributions $D_1, \dots, D_k$. A realisation is the flat vector of step values $[v_1, \dots, v_k]$ (one value per step). A step may itself be a [`Sequential`](/lib/internals#ComposedDistributions.Sequential), [`Parallel`](/lib/internals#ComposedDistributions.Parallel), [`Resolve`](/lib/internals#ComposedDistributions.Resolve), [`Compete`](/lib/internals#ComposedDistributions.Compete) or [`Choose`](/lib/internals#ComposedDistributions.Choose) composer, in which case it contributes its own flat sub-vector, so chains nest recursively and the nesting is the tree.

`logpdf` sums the per-step log-densities over the matching slices of the value vector:

$$\log f(v_1, \dots, v_k) = \sum_{i=1}^{k} \log f_{D_i}(v_i).$$

This is the plain generic composition; censoring and per-record marginalisation are not part of this type. Cumulative event times, if wanted, are the running sum of the step values.

**Fields**
- `components`: tuple of the step distributions (each univariate or a nested composer).

- the step names (`Symbol`s), one per component, live in the `names` type parameter (read with [`component_names`](/lib/public#ComposedDistributions.component_names)); the `compose` front-ends thread the user's names through, positional construction assigns `:step_1, :step_2, ...`.

**See also**
- [`Parallel`](/lib/internals#ComposedDistributions.Parallel): independent branches

- [`Resolve`](/lib/internals#ComposedDistributions.Resolve): exactly one of several outcomes

---

**Fields**
- `components::Tuple`: Tuple of the step distributions $D_1, \dots, D_k$ (each univariate or a     nested composer).

ComposedDistributions.Shared

```julia
struct Shared{tag, D} <: Distributions.UnivariateDistribution{Distributions.ValueSupport}
```

A name-tagged leaf tied across the branches of a composed distribution.

`Shared` wraps a leaf distribution with a `tag` (a `Symbol`) marking it as a shared parameter group. Two `Shared` leaves carrying the same tag are treated as the same free parameter by the prior/params interface: [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) lists the group's parameters once (deduped by tag), a downstream `composed_parameters_model` samples the group once and places the sampled values in every occurrence, and [`update`](/lib/public#ComposedDistributions.update) updates all occurrences from one entry. The wrapper is transparent to scoring and sampling (every distribution method delegates to the wrapped leaf), so it only changes how parameters are inventoried, sampled and reconstructed.

**Fields**
- the shared-parameter group name (`Symbol`) lives in the `tag` type parameter (read with [`shared_tag`](/lib/public#ComposedDistributions.shared_tag)).

- `dist`: the wrapped leaf distribution.

**See also**
- [`shared`](/lib/public#ComposedDistributions.shared): constructor over a name and a distribution.

- [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`update`](/lib/public#ComposedDistributions.update): dedup occurrences by tag.

---

**Fields**
- `dist::Any`: The wrapped leaf distribution.

ComposedDistributions.Uncertain

```julia
struct Uncertain{VS<:Distributions.ValueSupport, L, S<:NamedTuple} <: Distributions.Distribution{Distributions.Univariate, VS<:Distributions.ValueSupport}
```

A leaf distribution whose parameters are themselves distributions.

`Uncertain` pairs a concrete `template` leaf with `specs`, a `NamedTuple` mapping parameter names (as in [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table)'s `param` column) to distributions. A spec entry may itself be an `Uncertain`, so parameter uncertainty nests. Parameters without a spec stay fixed at the template's values, and the template's fixed wrapper structure (truncation, censoring) is carried through every draw via [`free_leaf`](/lib/public#ComposedDistributions.free_leaf)/[`rewrap_leaf`](/lib/public#ComposedDistributions.rewrap_leaf).

The generative model is hierarchical:

$$\theta_j \sim \text{spec}_j, \qquad x \sim D(\theta),$$

with fixed parameters taken from the template. `rand` draws the marginal (parameters drawn internally). The density and distribution functions (`logpdf`, `pdf`, `cdf`, `logcdf`, `ccdf`, `logccdf`) refuse with an error: at the template's values they would not be the marginal, so a score would be silently wrong. `quantile` and the moments report the template's central values. Collapse an uncertain leaf to a concrete distribution by pinning its parameters with [`update`](/lib/public#ComposedDistributions.update)`(tree, params)`.

>
> Scoring a raw `Uncertain` leaf is an error. `quantile` and the moments `mean`/`var`/`std` report the template's central values, not the marginal, so a summary answers "as if" its parameters were fixed at the template. Check a tree with [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain), and collapse to concrete values first with [`update`](/lib/public#ComposedDistributions.update)`(tree, params)`.
>

**Fields**
- `template`: the concrete (possibly wrapped) leaf supplying the family, the fixed parameter values, and the fixed wrapper structure.

- `specs`: `NamedTuple` of the uncertain parameters, each value a distribution (possibly itself an `Uncertain`).

**See also**
- [`uncertain`](/lib/public#ComposedDistributions.uncertain): the public constructor.

- [`update`](/lib/public#ComposedDistributions.update): collapse an uncertain leaf to a concrete distribution.

---

**Fields**
- `template::Any`: The concrete (possibly wrapped) template leaf: family, fixed parameter     values, and fixed wrapper structure (truncation / censoring).

- `specs::NamedTuple`: `NamedTuple` of the uncertain parameters: each key a parameter name of the     template's free delay, each value a distribution (possibly `Uncertain`).

ComposedDistributions.Varying

```julia
struct Varying{F, D} <: Distributions.Distribution{Distributions.Univariate, Distributions.Continuous}
```

A context-indexed leaf: a delay whose distribution varies with a covariate.

`Varying` holds a map `f` from a covariate value to a `UnivariateDistribution` (e.g. `t -> Gamma(alpha(t), theta)`), the `covariate` name it reads from a [`Context`](/lib/internals#ComposedDistributions.Context) (default `:time`), and a `reference` distribution used whenever the leaf is queried _without_ a context. Because `Varying <: UnivariateDistribution` it drops into [`Sequential`](/lib/internals#ComposedDistributions.Sequential) / [`Parallel`](/lib/internals#ComposedDistributions.Parallel) / [`compose`](/lib/public#ComposedDistributions.compose) as an ordinary leaf, and every `Distributions` method (`logpdf`, `cdf`, `mean`, `rand`, `params`, ...) delegates to the `reference`, so a tree with varying leaves still scores and samples at its reference by default.

[`instantiate`](/lib/public#ComposedDistributions.instantiate)`(d, ctx)` is the step that swaps the reference for `f` evaluated at the context's covariate: `instantiate(leaf; time = 4.0)` returns `f(4.0)`. Resolve a whole tree at a context and then score / sample / convolve the concrete result.

>
> Because the leaf delegates to `reference`, scoring or sampling a tree that still holds a `Varying` leaf does _not_ error — it silently uses the reference (a wrong answer against real per-record covariates). Always [`instantiate`](/lib/public#ComposedDistributions.instantiate) first, and guard a fitting loop with [`has_varying`](/lib/public#ComposedDistributions.has_varying).
>

The varying map `f` is fixed structure (like a truncation bound or a censoring window), so the introspection interface ([`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`update`](/lib/public#ComposedDistributions.update)) treats the `reference`'s parameters as the free parameters and peels/rewraps through the wrapper; the coefficients of `f` are not (yet) inventoried (see the design note's open questions).

**Fields**
- `f`: map from a covariate value to a `UnivariateDistribution`.

- `covariate`: the [`Context`](/lib/internals#ComposedDistributions.Context) field name to read (`Symbol`, default `:time`).

- `reference`: the distribution used when no context is supplied.

**See also**
- [`varying`](/lib/public#ComposedDistributions.varying): friendly constructor.

- [`instantiate`](/lib/public#ComposedDistributions.instantiate): resolves the leaf against a context.

- [`Context`](/lib/internals#ComposedDistributions.Context): the covariate bag.

---

**Fields**
- `f::Any`: Map from a covariate value to a `UnivariateDistribution`.

- `covariate::Symbol`: The `Context` field name this leaf reads (default `:time`).

- `reference::Any`: The distribution used when no context is supplied.

ComposedDistributions._AbstractEventSpec

```julia
abstract type _AbstractEventSpec
```

The supertype of the event-skeleton spec nodes.

An [`EventSkeleton`](/lib/internals#ComposedDistributions.EventSkeleton) is a tree of these structural nodes: a named `_Hole` leaf, a `→`-chain, a `|`-one_of group, or a `&`-parallel group. The nodes carry names and composition structure only, no distributions.

**See also**
- [`EventSkeleton`](/lib/internals#ComposedDistributions.EventSkeleton): the skeleton wrapper the nodes sit under.

- [`@events`](/lib/public#ComposedDistributions.@events): the macro that lowers an operator diagram to them.

---

**Fields**

ComposedDistributions._ComposedTable

```julia
struct _ComposedTable{C<:NamedTuple}
```

A Tables.jl column table of a composed distribution's structure.

The value [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) returns: a Tables.jl source (a column table) that prints as a padded `edge | param | node | role | value | support | prior` table. It is a thin wrapper over a `NamedTuple` of equal-length column vectors, forwarding the whole Tables.jl column interface and column access (`tbl.edge`, `tbl.param`, ...), so `Tables.istable`, `Tables.columns`, `Tables.getcolumn` and `DataFrame(tbl)` all consume it unchanged; only its display is customised.

See also: [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`update`](/lib/public#ComposedDistributions.update)`(tree, table)`.

---

**Fields**
- `columns::NamedTuple`

ComposedDistributions._composed_params

```julia
_composed_params(
    d::Union{ComposedDistributions.Parallel, ComposedDistributions.Sequential}
) -> NamedTuple

```

Nested, name-keyed parameters of a composed distribution.

Returns a `NamedTuple` keyed by the node names, each value the `params` of that child (recursing into nested composers; a leaf delegates to its standard/ extended `Distributions.params`). A `Resolve` node contributes a name-keyed NamedTuple of its outcomes plus a `branch_probs` entry. This nested form is for prior introspection via [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table); a composed distribution reconstructs through [`compose`](/lib/public#ComposedDistributions.compose), not through `Distribution(params...)`.

See also: [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`event_names`](/lib/public#ComposedDistributions.event_names), [`event`](/lib/public#ComposedDistributions.event)

ComposedDistributions._composer_rand

```julia
_composer_rand(
    rng::Random.AbstractRNG,
    d::Union{ComposedDistributions.Parallel, ComposedDistributions.Sequential}
) -> Any

```

```julia
_composer_rand(rng, d)
```

The vector-valued realisation of a composer: the generic per-leaf-value draw (one value per leaf, a nested composer contributing its own sub-vector). A `Resolve` child collapses to its marginal time-to-resolution (its univariate `rand`), a `Choose` child to its first alternative. Composed distributions score this flat, vector-valued representation (consumed by `logpdf`/AD); the labelled outputs below (`_named_composer_rand`, `mean`/`var`/`std` of a `Parallel`) wrap it by name for users.

ComposedDistributions._edit_at

```julia
_edit_at(node, path::Tuple, op) -> Any

```

```julia
_edit_at(node, path, op)
```

The path-walk core shared by [`update`](/lib/public#ComposedDistributions.update), [`prune`](/lib/public#ComposedDistributions.prune) and [`splice`](/lib/public#ComposedDistributions.splice): walks `path` from `node`, applying `op(target)` at the addressed node and rebuilding the spine on the way back up. `path` is a tuple of edge names, in the same forms [`event`](/lib/public#ComposedDistributions.event) accepts. An empty path applies `op` to `node` itself; otherwise `_edit_step` dispatches on the composer type to find the named child, recurse, and rebuild with the edited child swapped in.

ComposedDistributions._flat_event_names

```julia
_flat_event_names(
    d::Union{ComposedDistributions.Parallel, ComposedDistributions.Sequential}
) -> Tuple{Vararg{Symbol}}

```

```julia
_flat_event_names(d)
```

The internal worker behind the public [`event_names`](/lib/public#ComposedDistributions.event_names) (flat) accessor: the tuple of event names matching the scored event vector `[E_0, E_1, ..., E_k]`, the root origin event followed by one target event per edge in depth-first order. Built by appending into a `Symbol[]` and freezing to a tuple, mirroring the `composed_to_table` pre-order walk; edge names are read from the parent composer's `names` field (a leaf edge does not store its own name), so each child is visited paired with its edge name.

Event names are derived from the composer's edge names (an edge `:onset_admit` gives origin `:onset` and target `:admit`); an edge with a positional default name (`:step_i` / `:branch_i`) contributes the positional event name `:event_i` instead. These event names key a data row (a linelist column is an event time), distinct from the edge names ([`component_names`](/lib/public#ComposedDistributions.component_names) / the parameter inventory).

ComposedDistributions._hazard_panelled_integrate

```julia
_hazard_panelled_integrate(
    f,
    lo,
    hi,
    c::ComposedDistributions.Compete
) -> Any

```

Integrate `f` over `[lo, hi]`, splitting at each of `c`'s causes' own quantile (or moment) markers so a wide shared window doesn't starve the region where the mass actually sits. Falls back to the single-window `_PRIMARY` rule when there are no interior breaks (a window that's already narrow, or every cause lacking a usable quantile/moment marker).

See also: [`probs`](/lib/internals#Distributions.probs-Tuple{ComposedDistributions.Resolve}), [`mean`](/lib/internals#Statistics.mean-Tuple{ComposedDistributions.Resolve}), [`var`](/lib/internals#Statistics.var-Tuple{ComposedDistributions.Sequential})

Distributions.ccdf

```julia
ccdf(c::ComposedDistributions.Compete, t::Real) -> Any

```

Survival of the racing-hazard marginal any-event time at `t`: `∏_k S_k(t)`.

See also: [`Compete`](/lib/internals#ComposedDistributions.Compete)

Distributions.cdf

```julia
cdf(c::ComposedDistributions.Resolve, x::Real) -> Any

```

Cumulative distribution function of the one_of-outcome marginal at `x`.

The branch-prob-weighted mixture cdf `Σ_i p_i F_i(x)`, summed directly so the probabilities keep their (possibly AD `Dual`) element type rather than being stripped by `as_mixture`'s `float.(branch_probs)`. This keeps the cdf AD-safe on a differentiated path (e.g. a censored-survival term), matching `logpdf`.

For a defective node (a no-event branch present) a no-event branch never contributes to "occurred by `x`" at any `x`, so it is skipped rather than scored; the sum rises only to [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})`(c)` as `x → ∞`, a proper sub-stochastic law rather than one coerced back to mass one. [`ccdf`](/lib/internals#Distributions.ccdf-Tuple{ComposedDistributions.Compete,%20Real}) is `1 - cdf`, the generic `Distributions` fallback, so it comes along for free: the defective survival that flattens at the no-event probability instead of decaying to zero.

See also: [`as_mixture`](/lib/public#ComposedDistributions.as_mixture), [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})

ConvolvedDistributions.difference

```julia
difference(
    a::ComposedDistributions.Sequential,
    b;
    kwargs...
) -> Any

```

Difference of two observed total delays, `Z = X - Y`.

`difference(a, b)` accepts a [`Sequential`](/lib/internals#ComposedDistributions.Sequential) chain for either operand and collapses it to its observed total delay ([`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution)) before forming the `Difference`. With both operands chains, `Z` is the difference of the two convolved totals; a bare distribution operand is used as-is. This extends the univariate ConvolvedDistributions `difference` to composed stacks.

**Examples**

```julia
using ComposedDistributions, ConvolvedDistributions, Distributions

onset = sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
report = sequential(Gamma(1.5, 1.0), Gamma(1.0, 2.0))
gap = difference(onset, report)
gap isa Difference

# output

true
```

**See also**
- [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution): the chain-to-total-delay collapse.

- `Difference`: the univariate difference distribution.

Distributions.logpdf

```julia
logpdf(d::Distribution{ArrayLikeVariate{N}}, x::AbstractArray{<:Real,N}) where {N}
```

Evaluate the logarithm of the probability density function of `d` at `x`.

This function checks if the size of `x` is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

**Implementation**

Instead of `logpdf` one should implement `_logpdf(d, x)` which does not have to check the size of `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`gradlogpdf`](@ref).

```julia
logpdf(d::Distribution{ArrayLikeVariate{N}}, x) where {N}
```

Evaluate the logarithm of the probability density function of `d` at every element in a collection `x`.

This function checks for every element of `x` if its size is compatible with distribution `d`. This check can be disabled by using `@inbounds`.

Here, `x` can be
- an array of dimension `> N` with `size(x)[1:N] == size(d)`, or

- an array of arrays `xi` of dimension `N` with `size(xi) == size(d)`.

```julia
logpdf(d::UnivariateDistribution, x::Real)
```

Evaluate the logarithm of probability density (mass) at `x`.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}).

```julia
logpdf(d::Union{UnivariateMixture, MultivariateMixture}, x)
```

Evaluate the logarithm of the (mixed) probability density function over `x`. Here, `x` can be a single sample or an array of multiple samples.

```julia
logpdf(d::ConvolvedDistributions.Convolved, x::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`logcdf`](@ref)

```julia
logpdf(
    d::ConvolvedDistributions.Convolved,
    x::AbstractVector{<:Real}
) -> Any

```

Compute log densities for a vector of points, analytically where [`convolved_logpdf`](@ref) has an exact route, otherwise as the log of the batched PDF solve.

Each numeric point is integrated over the same window the scalar path picks (shared composite panels plus per-point end corrections), so batched and scalar numeric log densities agree to well within ~1e-8 even for wide batches (typically near machine precision; extreme 100x-plus point spans stay within ~1e-6).

See also: [`logpdf`](/lib/internals#Distributions.logpdf), [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector})

```julia
logpdf(d::ConvolvedDistributions.Difference, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`logcdf`](@ref)

```julia
logpdf(d::ConvolvedDistributions.Product, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`logcdf`](@ref)

```julia
logpdf(d::ConvolvedDistributions.Ratio, z::Real) -> Any

```

Compute the log probability density function.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`logcdf`](@ref)

```julia
logpdf(d::ConvolvedDistributions.Compound, z::Real) -> Any

```

Compute the log probability density (or mass) function.

See also: [`pdf`](/lib/internals#Distributions.pdf-Tuple{ComposedDistributions.Sequential,%20AbstractVector}), [`logcdf`](@ref)

```julia
logpdf(
    d::ComposedDistributions.Sequential,
    x::AbstractVector
) -> Any

```

Log probability density of a chain's step-value vector.

See also: [`Sequential`](/lib/internals#ComposedDistributions.Sequential)

```julia
logpdf(
    d::ComposedDistributions.Sequential,
    x::AbstractVector{>:Missing}
) -> Any

```

Log probability density of a chain's step-value vector admitting `missing` steps: `missing` in a slot means that step was not observed (the ecosystem- wide convention), scoring the observed steps and integrating out the rest (each unobserved step's own marginal contributes zero log density).

See also: [`Sequential`](/lib/internals#ComposedDistributions.Sequential)

```julia
logpdf(
    d::ComposedDistributions.Parallel,
    x::AbstractVector
) -> Any

```

Log probability density of a branch-value vector, summed over branches.

See also: [`Parallel`](/lib/internals#ComposedDistributions.Parallel)

```julia
logpdf(
    d::ComposedDistributions.Parallel,
    x::AbstractVector{>:Missing}
) -> Any

```

Log probability density of a branch-value vector admitting `missing` branches: `missing` in a slot means that branch was not observed (the ecosystem-wide convention), scoring the observed branches and integrating out the rest (each unobserved branch's own marginal contributes zero log density).

See also: [`Parallel`](/lib/internals#ComposedDistributions.Parallel)

```julia
logpdf(c::ComposedDistributions.Resolve, x::Real) -> Any

```

Log probability density of the one_of-outcome marginal at `x`.

Routed through the AD-safe `_one_of_logmix` reduction rather than `logpdf(as_mixture(c), x)`: `as_mixture` does `float.(branch_probs)`, which strips an AD `Dual`/tracked type from the branch probabilities, breaking the gradient w.r.t. a covariate case-fatality term (`logistic(Xβ)`) when a `Resolve` is scored as a leaf of a plain (non-censored) `compose(...)` tree. The explicit log-sum-exp keeps the probabilities' element type, so a `Dual` propagates exactly as on the censored-tree scorer.

For a defective node (a no-event branch present) a no-event branch has no density, so it is skipped: the result is the log sub-density `log Σ_i p_i f_i(x)` over the occurring branches, which integrates to [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})`(c)` and matches [`cdf`](/lib/internals#Distributions.cdf-Tuple{ComposedDistributions.Resolve,%20Real}).

See also: [`as_mixture`](/lib/public#ComposedDistributions.as_mixture), [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})

```julia
logpdf(
    c::ComposedDistributions.Resolve,
    x::NamedTuple
) -> Any

```

Score a standalone [`Resolve`](/lib/internals#ComposedDistributions.Resolve) outcome record (the shape a bare `rand(c)` returns): `log p_i + logpdf(delay_i, t)` for the fired outcome `i` at time `t`, so `logpdf(c, rand(c))` round-trips. A column table (a `NamedTuple` of vectors) is a multi-record source, summed per row.

A record with no outcome scores `0` unless it carries a follow-up time `obs_time = D`: it is then right censored at `D` and scores `log(1 - Σ_k p_k F_k(D - o))`, the probability that no outcome has occurred by `D` (a `NoEvent` outcome's mass stays in it). An outcome observed after `D` is an error.

See also: [`rand`](/lib/internals#Base.rand), [`event_names`](/lib/public#ComposedDistributions.event_names), [`reserved_record_fields`](/lib/public#ComposedDistributions.reserved_record_fields)

```julia
logpdf(c::ComposedDistributions.Compete, t::Real) -> Any

```

Log density of the racing-hazard marginal any-event time `T = min_k D_k`.

The marginal density is `∑_j f_j(t) ∏_{k≠j} S_k(t)`; this is its log via the log-sum-exp of the cause-resolved sub-densities, AD-safe (the leaf params propagate, no `float` stripping).

See also: [`Compete`](/lib/internals#ComposedDistributions.Compete), `Distributions.probs`

```julia
logpdf(
    c::ComposedDistributions.Compete,
    x::NamedTuple
) -> Any

```

Score a standalone [`Compete`](/lib/internals#ComposedDistributions.Compete) cause record (the shape a bare `rand(c)` returns): the cause-resolved sub-density `f_j(t) ∏_{k≠j} S_k(t)` of the winning cause `j` at time `t` (the winning probability is derived from the hazards, so there is no branch-probability term), so `logpdf(c, rand(c))` round-trips. A column table (a `NamedTuple` of vectors) is a multi-record source, summed per row.

A record with no cause scores `0` unless it carries a follow-up time `obs_time = D`: it is then right censored at `D` and scores `Σ_k log S_k(D - o)`, the probability that no cause has fired by `D` (a defective cause's never-firing mass stays in it). A cause observed after `D` is an error.

See also: [`rand`](/lib/internals#Base.rand), [`event_names`](/lib/public#ComposedDistributions.event_names), [`reserved_record_fields`](/lib/public#ComposedDistributions.reserved_record_fields)

```julia
logpdf(
    d::ComposedDistributions.Choose,
    x::NamedTuple;
    kind
) -> Any

```

Score a self-describing [`Choose`](/lib/internals#ComposedDistributions.Choose) record (the shape a bare `rand(d)` returns).

A bare `rand(d)` draw is a `NamedTuple` whose `selector` field names the drawn alternative and whose remaining fields are that alternative's labelled draw, so `logpdf(d, rand(d))` round-trips with no `kind` argument: the selector field is read to pick the alternative, then the rest of the record is scored under that alternative's own `logpdf`. A leaf alternative's value rides in the `:value` field; a composer alternative is scored on its own labelled record fields. A column table of such records is summed per row.

Passing `kind` names the alternative instead of reading a selector field, which is how a committed-selection draw from a composer alternative scores: both the single labelled record and the column table `rand(d, n; kind)` returns are handed to that alternative's own `logpdf`, which already sums a table per row.

**Arguments**
- `d`: the [`Choose`](/lib/internals#ComposedDistributions.Choose) node to score under.

- `x`: a self-describing record, or a column table of them.

- `kind`: name of the active alternative, for records drawn with an explicit selection (so carrying no selector field). Defaults to reading the selector.

**Examples**

```julia
using ComposedDistributions, Distributions, Random

d = choose(:leaf => Gamma(2.0, 1.0),
    :path => sequential(:a => Gamma(2.0, 1.0), :b => Gamma(3.0, 1.0)))
logpdf(d, rand(Xoshiro(1), d, 4; kind = :path); kind = :path)

# output

-15.267397363791588
```

See also: [`Choose`](/lib/internals#ComposedDistributions.Choose), [`rand`](/lib/internals#Base.rand)

```julia
logpdf(
    d::ComposedDistributions.Sequential,
    x::AbstractVector{<:NamedTuple}
) -> Any

```

Log density of a batch of labelled records, summed over the batch.

A `Vector` of `NamedTuple` records (e.g. `[rand(d) for _ in 1:n]`) scores each record through the single-record [`logpdf`](/lib/internals#Distributions.logpdf)`(d, ::NamedTuple)` value-name path and sums. The `AbstractVector{<:NamedTuple}` element type is disjoint from the flat single-record `logpdf(d, ::AbstractVector{<:Real})` method, so a scalar-valued record vector is never mistaken for a batch (and vice versa). The concrete `Sequential`/`Parallel` methods (rather than a `Union`) keep this strictly more specific than the flat per-type methods, so dispatch is unambiguous. A column table (as [`rand`](/lib/internals#Base.rand)`(d, n)` returns) is scored by the `NamedTuple` method's table branch.

See also: [`rand`](/lib/internals#Base.rand), [`event_names`](/lib/public#ComposedDistributions.event_names)

```julia
logpdf(
    d::ComposedDistributions.Choose,
    x::AbstractVector{<:NamedTuple};
    kind
) -> Any

```

Log density of a batch of [`Choose`](/lib/internals#ComposedDistributions.Choose) records, summed over the batch.

A kind-less `rand(d, n)` returns a `Vector` of self-describing records rather than a column table (the drawn alternative varies row to row, so there is no one column layout), and each record scores through the selector-reading [`logpdf`](/lib/internals#Distributions.logpdf)`(d, ::NamedTuple)` path. Passing `kind` instead hands the whole vector to the named alternative's own batch `logpdf`.

**Arguments**
- `d`: the [`Choose`](/lib/internals#ComposedDistributions.Choose) node to score under.

- `x`: a vector of records, as a kind-less `rand(d, n)` returns.

- `kind`: name of the active alternative, when the records were drawn with an explicit selection. Defaults to reading each record's selector field.

**Examples**

```julia
using ComposedDistributions, Distributions, Random

d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
logpdf(d, rand(Xoshiro(1), d, 4))

# output

-7.008792454665993
```

See also: [`rand`](/lib/internals#Base.rand), [`Choose`](/lib/internals#ComposedDistributions.Choose)

```julia
logpdf(b::Branching, tree::NamedTuple) -> Any

```

```julia
logpdf(b::Branching, tree)
```

The log-likelihood of an observed transmission tree, right-censored at its `obs_time`.

Each case contributes its course, scored with the case tree instantiated at its infector's course, and, when its contacts are known (`n_contacts` not `missing`), the offspring term and one term per contact. A contact resolved by `obs_time` scores its outcome at its time; one not resolved scores the probability that no outcome had happened by then. A case course step not seen by `obs_time` scores its survival, as for any Composed record. An infector's course event not seen enters its children's trees as `Inf`.

**See also**
- [`branching`](/lib/public#ComposedDistributions.branching)

Statistics.mean

```julia
mean(c::ComposedDistributions.Resolve) -> Any

```

Mean of the one_of-outcome marginal.

For a proper node this is the ordinary mixture mean. For a defective node (a no-event branch present) there is no unconditional mean — the marginal has an atom at "never", no finite time — so this reports the conditional-on- occurrence mean instead: the branch-prob-weighted average of the observed branches' means, renormalised by [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve}).

See also: [`as_mixture`](/lib/public#ComposedDistributions.as_mixture), [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})

Statistics.mean

```julia
mean(d::ComposedDistributions.Sequential) -> Any

```

Overall mean of a composed distribution (the simple "mean delay").

`mean(d)` behaves like a normal delay distribution's mean. For a univariate-collapsible composer (a [`Sequential`](/lib/internals#ComposedDistributions.Sequential) chain, a `Convolved` (ConvolvedDistributions.jl), a [`Resolve`](/lib/internals#ComposedDistributions.Resolve)) it returns the scalar mean of the overall observed delay — the mean of [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution)`(d)` (the convolved total for a chain, the marginal time-to-resolution for a `Resolve`). For a genuinely multivariate [`Parallel`](/lib/internals#ComposedDistributions.Parallel) (several independent observed endpoints) it returns the per-endpoint `Vector`, one overall mean per branch endpoint, _not_ the origin / intermediate events. Censoring is seen through to the free delay. An [`uncertain`](/lib/public#ComposedDistributions.uncertain) leaf contributes its template moment (parameter uncertainty is _not_ propagated); guard with [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain)`(d)` if that matters, draw the marginal with `rand`, or collapse the leaf to its concrete template with [`update`](/lib/public#ComposedDistributions.update)`(tree, params)` to work with fixed parameters.

For a single event's own moment, fetch its distribution with [`event`](/lib/public#ComposedDistributions.event) and take its mean directly, e.g. `mean(event(d, :onset_admit))`.

**Examples**

```julia
using ComposedDistributions, Distributions

seq = sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
mean(seq)                 # overall mean delay (a scalar)

# output

3.7860384307500734
```

**See also**
- [`var`](/lib/internals#Statistics.var-Tuple{ComposedDistributions.Sequential}), [`std`](/lib/internals#Statistics.std-Tuple{ComposedDistributions.Sequential}): the matching overall variance / std

- [`event`](/lib/public#ComposedDistributions.event): fetch an edge/event's own distribution

- [`event_names`](/lib/public#ComposedDistributions.event_names): the flat per-event labels

- [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution): collapse a chain to its terminal scalar

StatsAPI.params

```julia
params(d::ComposedDistributions.Sequential) -> NamedTuple

```

Nested, name-keyed parameters of the chain.

Returns a `NamedTuple` keyed by the step names, each value the `params` of that step (recursing into nested composers; a leaf delegates to its standard/extended `Distributions.params`). This nested form is for prior introspection via [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table); a composed distribution reconstructs through [`compose`](/lib/public#ComposedDistributions.compose), not through `Distribution(params...)`.

See also: [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`event_names`](/lib/public#ComposedDistributions.event_names), [`event`](/lib/public#ComposedDistributions.event)

StatsAPI.params

```julia
params(d::ComposedDistributions.Parallel) -> NamedTuple

```

Nested, name-keyed parameters of the branches.

Returns a `NamedTuple` keyed by the branch names, each value the `params` of that branch (recursing into nested composers; a leaf delegates to its standard/ extended `Distributions.params`). This nested form is for prior introspection via [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table); a composed distribution reconstructs through [`compose`](/lib/public#ComposedDistributions.compose), not through `Distribution(params...)`.

See also: [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`event_names`](/lib/public#ComposedDistributions.event_names), [`event`](/lib/public#ComposedDistributions.event)

Distributions.pdf

```julia
pdf(
    d::ComposedDistributions.Sequential,
    x::AbstractVector
) -> Any

```

Probability density of a chain's step-value vector.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

Distributions.pdf

```julia
pdf(
    d::ComposedDistributions.Parallel,
    x::AbstractVector
) -> Any

```

Probability density of a branch-value vector.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

Distributions.pdf

```julia
pdf(c::ComposedDistributions.Resolve, x::Real) -> Any

```

Probability density of the one_of-outcome marginal at `x`.

`exp` of the AD-safe [`logpdf`](/lib/internals#Distributions.logpdf), so branch-prob gradients survive (see the `logpdf` note on why `as_mixture` is avoided on a differentiated path).

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

Distributions.pdf

```julia
pdf(d::ComposedDistributions.Choose, x::Real; kind)

```

Probability density of the selected alternative at `x`.

See also: [`logpdf`](/lib/internals#Distributions.logpdf)

Distributions.probs

```julia
probs(c::ComposedDistributions.Resolve) -> NamedTuple

```

The per-outcome probabilities of a fixed-probability [`Resolve`](/lib/internals#ComposedDistributions.Resolve) node: its declared branch probabilities (the no-event branch's mass is the non-occurrence probability), returned as a `NamedTuple` keyed by the outcome names.

This is the [`Resolve`](/lib/internals#ComposedDistributions.Resolve) method of `Distributions.probs`, the standard mixture-weight reader: a `Resolve` lowers to a `MixtureModel` (see [`as_mixture`](/lib/public#ComposedDistributions.as_mixture)), so its weights _are_ the declared branch probabilities. The racing-hazard [`Compete`](/lib/internals#ComposedDistributions.Compete) sibling derives the same split from the hazards instead.

**Arguments**
- `c`: the [`Resolve`](/lib/internals#ComposedDistributions.Resolve) node whose declared branch probabilities to read.

**Examples**

```julia
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.7))
probs(node)

# output

(death = 0.3, disch = 0.7)
```

See also: [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})

Distributions.probs

```julia
probs(c::ComposedDistributions.Compete) -> NamedTuple

```

The derived per-cause winning probabilities of a racing-hazard [`Compete`](/lib/internals#ComposedDistributions.Compete) node: `P(cause = j) = ∫ f_j(t) ∏_{k≠j} S_k(t) dt`, returned as a `NamedTuple` keyed by the outcome names.

This is the [`Compete`](/lib/internals#ComposedDistributions.Compete) method of `Distributions.probs`, the standard mixture-weight reader: it gives the same per-outcome split [`Resolve`](/lib/internals#ComposedDistributions.Resolve) returns from its declared branch probabilities, but derived here from the hazards rather than declared.

Computed by AD-safe fixed-node Gauss-Legendre quadrature of the cause-resolved sub-density over the marginal support, panelled at each cause's own quantile (or moment) markers so a wide window doesn't starve the region where the mass actually sits (`_hazard_panelled_integrate`). The probabilities are sub-stochastic-free (they sum to one for proper, eventually-certain causes); a node whose causes can leave residual survival at `+∞` (a defective cause) sums to less than one, the deficit being the never-resolved mass.

**Arguments**
- `c`: the [`Compete`](/lib/internals#ComposedDistributions.Compete) node whose derived per-cause winning split to read.

**Examples**

```julia
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
probs(node)

# output

(death = 0.5247999998443356, recover = 0.4751999997734858)
```

See also: [`Compete`](/lib/internals#ComposedDistributions.Compete), [`occurrence_probability`](/lib/public#ConvolvedDistributions.occurrence_probability-Tuple{ComposedDistributions.Resolve})

Statistics.quantile

```julia
quantile(
    d::ComposedDistributions.AbstractOneOf,
    p::Real
) -> Any

```

Compute the quantile (inverse cdf) of a one_of node's marginal: the fixed-probability mixture of a [`Resolve`](/lib/internals#ComposedDistributions.Resolve), or the racing-hazard any-event time of a [`Compete`](/lib/internals#ComposedDistributions.Compete), the minimum over its causes.

Neither marginal has a closed-form inverse in general, so [`cdf`](/lib/internals#Distributions.cdf-Tuple{ComposedDistributions.Resolve,%20Real}) is inverted numerically by bisection over a bracket grown from the node's support. A cdf is monotone, so this is a root find with a step count bounded by construction, and it resolves the quantile to floating-point precision.

`p = 0` and `p = 1` return the support ends exactly. A racing node whose causes need not all fire has a cdf that tops out below one, so any `p` above that ceiling returns `maximum(d)`.

**Arguments**
- `d`: the one_of node ([`Resolve`](/lib/internals#ComposedDistributions.Resolve) or [`Compete`](/lib/internals#ComposedDistributions.Compete)) to invert.

- `p`: the probability to invert at, in `[0, 1]`.

**Examples**

```julia
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.7))
round(quantile(node, 0.5); digits = 4)

# output

2.0395
```

```julia
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
round(quantile(node, 0.9); digits = 4)

# output

7.0697
```

See also: [`Resolve`](/lib/internals#ComposedDistributions.Resolve), [`Compete`](/lib/internals#ComposedDistributions.Compete), [`cdf`](/lib/internals#Distributions.cdf-Tuple{ComposedDistributions.Resolve,%20Real})

Base.rand

```julia
rand([rng::AbstractRNG,] s::Sampleable)
```

Generate one sample for `s`.

```julia
rand([rng::AbstractRNG,] s::Sampleable, n::Int)
```

Generate `n` samples from `s`. The form of the returned object depends on the variate form of `s`:
- When `s` is univariate, it returns a vector of length `n`.

- When `s` is multivariate, it returns a matrix with `n` columns.

- When `s` is matrix-variate, it returns an array, where each element is a sample matrix.
    rand([rng::AbstractRNG,] s::Sampleable, dim1::Int, dim2::Int...)   rand([rng::AbstractRNG,] s::Sampleable, dims::Dims)

Generate an array of samples from `s` whose shape is determined by the given dimensions.

```julia
rand(rng::AbstractRNG, d::UnivariateDistribution)
```

Generate a scalar sample from `d`. The general fallback is `quantile(d, rand())`.

```julia
rand(::AbstractRNG, ::Distributions.AbstractMvNormal)
```

Sample a random vector from the provided multi-variate normal distribution.

```julia
rand(::AbstractRNG, ::Sampleable)
```

Samples from the sampler and returns the result.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture})
```

Draw a sample from the mixture model `d`.

```julia
rand(d::Union{UnivariateMixture, MultivariateMixture}, n)
```

Draw `n` samples from `d`.

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Sequential
) -> NamedTuple

```

Sample a chain realisation as a `NamedTuple` keyed by the per-step value names: one entry per leaf step, a nested [`Sequential`](/lib/internals#ComposedDistributions.Sequential)/[`Parallel`](/lib/internals#ComposedDistributions.Parallel) step contributing its own sub-values under dotted-joined names, and a [`Resolve`](/lib/internals#ComposedDistributions.Resolve) step contributing its own collapsed scalar.

See also: [`Sequential`](/lib/internals#ComposedDistributions.Sequential)

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Parallel
) -> NamedTuple

```

Sample a branch realisation as a `NamedTuple` keyed by the per-branch value names: one entry per leaf branch, a nested [`Sequential`](/lib/internals#ComposedDistributions.Sequential)/[`Parallel`](/lib/internals#ComposedDistributions.Parallel) branch contributing its own sub-values under dotted-joined names, and a [`Resolve`](/lib/internals#ComposedDistributions.Resolve) branch contributing its own collapsed scalar.

See also: [`Parallel`](/lib/internals#ComposedDistributions.Parallel)

```julia
rand(
    rng::Random.AbstractRNG,
    c::ComposedDistributions.AbstractOneOf;
    outcome
) -> NamedTuple{_A, NTuple{_A1, T}} where {_A, _A1, T}

```

Sample a one_of node ([`Resolve`](/lib/internals#ComposedDistributions.Resolve) / [`Compete`](/lib/internals#ComposedDistributions.Compete)).

By default (`outcome = false`) the draw returns the full named event record of the outcome that fired: a `NamedTuple` keyed by [`event_names`](/lib/public#ComposedDistributions.event_names), a positional origin slot then one slot per outcome, with the fired outcome's time present and the others `missing`. This is the same self-describing record the in-tree path produces (the node nested in a `compose(...)` tree), so a standalone draw identifies which outcome won and feeds straight back into [`logpdf`](/lib/internals#Distributions.logpdf).

With `outcome = true` the draw instead returns the compact `(name, time)` pair of the outcome that fired, so a standalone draw tells you which outcome/cause won without reading the sparse record. For a [`Resolve`](/lib/internals#ComposedDistributions.Resolve) the outcome is drawn from the branch probabilities and the time from that outcome's own delay; for a [`Compete`](/lib/internals#ComposedDistributions.Compete) a latent time is drawn per cause and the `argmin` cause with its `min` time is returned (the marginal any-event time `min_k D_k` alone is the pair's second element). A no-event win yields a `missing` time.

To recover the marginal time-to-resolution alone (the mixture over outcomes, discarding which fired) sample [`as_mixture`](/lib/public#ComposedDistributions.as_mixture)`(c)` instead.

A [`Resolve`](/lib/internals#ComposedDistributions.Resolve) whose `branch_prob_prior` still carries an unresolved [`no_prior`](/lib/public#ComposedDistributions.no_prior)`()` marker has nothing to draw the branch probabilities from, so `rand` refuses eagerly, naming the node, rather than silently drawing from the node's current fixed `branch_probs` (matching [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain)'s leaf-level guard).

**Examples**

```julia
using ComposedDistributions, Distributions, Random

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.7))
rand(MersenneTwister(1), node)                      # the named event record
rand(MersenneTwister(1), node; outcome = true)      # the (name, time) pair

# output

(:death, 2.541234182575806)
```

See also: [`event_names`](/lib/public#ComposedDistributions.event_names), [`as_mixture`](/lib/public#ComposedDistributions.as_mixture)

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Choose;
    kind
) -> NamedTuple

```

Sample a [`Choose`](/lib/internals#ComposedDistributions.Choose), returning a self-describing record tagging which alternative was drawn.

Without a `kind` (the forward-simulation path, where no data names the branch) an alternative is sampled uniformly and the result is a `NamedTuple` carrying the `selector` field set to the drawn alternative's name plus that alternative's own draw, so the record identifies which alternative fired and feeds straight back into [`logpdf`](/lib/internals#Distributions.logpdf) with no extra arguments. A leaf alternative's value is labelled `:value`; a composer alternative contributes its own flat event-record fields.

With a `kind` (explicit selection) the draw is that alternative's own `rand` returned directly (a scalar for a leaf, a labelled `NamedTuple` for a composer), not wrapped in a selector tag: the caller already named the alternative, so this is the in-tree / committed-selection path (`logpdf(d, draw; kind)` scores it).

See also: [`Choose`](/lib/internals#ComposedDistributions.Choose), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Choose,
    n::Int64;
    kind
) -> Vector

```

Draw `n` independent [`Choose`](/lib/internals#ComposedDistributions.Choose) realisations.

Mirrors the single-draw `rand(d; kind)` convention. With a `kind`, the batch draws directly from that alternative (`rand(rng, dist, n)`, the alternative's own multi-draw form) — the committed-selection path, no selector tag. Without a `kind`, each of the `n` draws is its own self-describing tagged record (a `Vector` of `NamedTuple`s, one per draw), the forward-simulation path, so each round-trips through [`logpdf`](/lib/internals#Distributions.logpdf) with no extra argument.

Either shape scores as a batch in one call, `logpdf(d, rand(d, n; kind))`, passing back the same `kind` the draw used. The result is the summed log density, matching the single-record scorer applied row by row.

**Arguments**
- `rng`: random number generator. Defaults to the global one.

- `d`: the [`Choose`](/lib/internals#ComposedDistributions.Choose) node to draw from.

- `n`: number of independent realisations.

- `kind`: name of the alternative to draw from. Defaults to sampling an alternative uniformly per draw and tagging each record with it.

**Examples**

```julia
using ComposedDistributions, Distributions, Random

d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
xs = rand(Xoshiro(1), d, 5; kind = :short)
logpdf(d, xs; kind = :short)

# output

-9.058565201849696
```

See also: [`rand`](/lib/internals#Base.rand)`(::Choose)`, [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Uncertain
) -> Any

```

Draw the marginal of an uncertain distribution: draw every uncertain parameter from its spec (recursively, so a nested `Uncertain` spec draws via its own `rand`), rebuild the concrete leaf (fixed wrapper structure re-applied), then draw the value. Each call draws a fresh parameter set, so repeated draws are iid from the marginal.

A parameter still marked [`no_prior`](/lib/public#ComposedDistributions.no_prior)`()` (free, no prior chosen yet) has nothing to draw from, so `rand` refuses eagerly, naming every such parameter, rather than failing deep inside the draw with a confusing `MethodError`.

See also: [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain), [`update`](/lib/public#ComposedDistributions.update), [`no_prior`](/lib/public#ComposedDistributions.no_prior)

```julia
rand(
    rng::Random.AbstractRNG,
    p::ComposedDistributions.Pool
) -> Any

```

Draw the marginal of one pooled parameter: draw from the population (its own hyperparameters, then the parameter).

This is the marginal of a single pooled parameter in isolation; the joint prior-predictive of a whole pooled tree, where the population is shared across members, comes from sampling the flat priors and rebuilding with [`update`](/lib/public#ComposedDistributions.update)`(tree,`[`unflatten`](/lib/public#ComposedDistributions.unflatten)`(tree, x))`.

See also: [`Pool`](/lib/internals#ComposedDistributions.Pool), [`pool`](/lib/public#ComposedDistributions.pool)

```julia
rand(
    rng::Random.AbstractRNG,
    p::ComposedDistributions.Pool,
    n::Int64
) -> Any

```

Draw `n` independent marginal draws of one pooled parameter.

Mirrors the single-draw [`rand`](/lib/internals#Base.rand)`(::Pool)`: delegates to the population's own multi-draw `rand(rng, population, n)`. As with the single-draw form, this is the marginal of one pooled parameter in isolation, not the joint prior-predictive of a whole pooled tree.

See also: [`Pool`](/lib/internals#ComposedDistributions.Pool), [`pool`](/lib/public#ComposedDistributions.pool)

```julia
rand(
    rng::Random.AbstractRNG,
    d::ComposedDistributions.Choose,
    ctx::ComposedDistributions.AbstractContext
) -> NamedTuple

```

```julia
rand(rng, d::Choose, ctx)
```

Draw from the alternative a covariate context picks, as a record tagging it.

The context picks by its `selector` value when it has one, and otherwise by the alternatives' predicates (see [`choose`](/lib/public#ComposedDistributions.choose)). The draw is the chosen alternative, resolved at `ctx`, in a record whose `selector` field names it, so [`logpdf`](/lib/internals#Distributions.logpdf) scores it with no extra argument.

**Arguments**
- `rng`: random number generator. Defaults to the global one.

- `d`: the [`Choose`](/lib/internals#ComposedDistributions.Choose) node to draw from.

- `ctx`: the covariate [`Context`](/lib/internals#ComposedDistributions.Context).

**Examples**

```julia
using ComposedDistributions, Distributions, Random
using ComposedDistributions: Context

d = choose(
    :severe => (Gamma(4.0, 1.5), x -> x.age > 65),
    :mild => Gamma(2.0, 1.0); selector = :severity
)
rand(Xoshiro(1), d, Context(age = 72)).severity

# output

:severe
```

See also: [`choose`](/lib/public#ComposedDistributions.choose), [`logpdf`](/lib/internals#Distributions.logpdf)

```julia
rand(
    rng::Random.AbstractRNG,
    b::Branching;
    given,
    max_cases,
    max_generations,
    max_time,
    observed
) -> NamedTuple

```

```julia
rand(rng, b::Branching; given = nothing, max_cases = Inf,
     max_generations = Inf, max_time = Inf, observed = :contacts)
```

Draw one transmission tree from `b`, as `(; cases, contacts, obs_time)`.

The keywords are sampling budgets, not part of the law: a draw stops at the first one reached, and reports where it stopped as right-censoring that `logpdf` reads. `max_time` and `max_cases` stop at an observation time, the `max_time` or the infection time of the `max_cases`-th case, returned as `obs_time`: contacts not resolved by then are censored. `max_generations` leaves the contacts of the last generation undrawn (`n_contacts` is `missing`).

With `given`, an observed tree, the draw is a forecast that continues it: the observed cases and contacts are kept, what each case had not shown by the observed `obs_time` is drawn given that it happens after it, the contacts of cases whose contacts were not observed are drawn afresh, and the tree then grows as above. `max_time` must not be before the observed `obs_time`.

`cases` has one row per case: `id`, `parent` (`missing` for the index case), `generation` (0 for the index case), `infection_time`, `n_contacts`, `open` and `course` (the case's course, steps not seen by `obs_time` `missing`). `contacts` has one row per potential contact: `infector`, `infectee` (`missing` unless it transmitted), `outcome` and `time` (from the infector's infection; both `missing` when not resolved by `obs_time`).

With `observed = :infections` the record keeps only the contacts that infected someone, as when only infected cases are seen, and carries `observed = :infections` so that `logpdf` scores it that way.

**See also**
- [`branching`](/lib/public#ComposedDistributions.branching), [`open_cases`](/lib/public#ComposedDistributions.open_cases)

ComposedDistributions.rebind_covariates

```julia
rebind_covariates(
    ctx::ComposedDistributions.Context;
    covariates...
) -> ComposedDistributions.Context

```

Change covariates a [`Context`](/lib/internals#ComposedDistributions.Context) already carries, returning a new context.

This is the explicit update for a shared covariate that is meant to be re-bound, such as a sampler writing a new latent value into a covariate it added earlier. Every name must already be in the context: a name it does not carry is an error, which catches a misspelled covariate. Add new covariates with [`with_covariates`](/lib/internals#ComposedDistributions.with_covariates).

**Arguments**
- `ctx`: the [`Context`](/lib/internals#ComposedDistributions.Context) to update.

**Keyword Arguments**
- `covariates...`: covariate `name = value` pairs, each already in `ctx`.

**Examples**

```julia
using ComposedDistributions
using ComposedDistributions: Context, rebind_covariates

ctx = Context(time = 4.0, inc_shape = 2.3)
rebind_covariates(ctx; inc_shape = 2.5).covariates

# output

(time = 4.0, inc_shape = 2.5)
```

**See also**
- [`with_covariates`](/lib/internals#ComposedDistributions.with_covariates): add new covariates.

- [`Context`](/lib/internals#ComposedDistributions.Context), [`Varying`](/lib/internals#ComposedDistributions.Varying).

Base.show

```julia
show(io::IO, mime, x)
```

The [`display`](@ref) functions ultimately call `show` in order to write an object `x` as a given `mime` type to a given I/O stream `io` (usually a memory buffer), if possible. In order to provide a rich multimedia representation of a user-defined type `T`, it is only necessary to define a new `show` method for `T`, via: `show(io, ::MIME"mime", x::T) = ...`, where `mime` is a MIME-type string and the function body calls [`write`](@ref) (or similar) to write that representation of `x` to `io`. (Note that the `MIME""` notation only supports literal strings; to construct `MIME` types in a more flexible manner use `MIME{Symbol("")}`.)

For example, if you define a `MyImage` type and know how to write it to a PNG file, you could define a function `show(io, ::MIME"image/png", x::MyImage) = ...` to allow your images to be displayed on any PNG-capable `AbstractDisplay` (such as IJulia). As usual, be sure to `import Base.show` in order to add new methods to the built-in Julia function `show`.

Technically, the `MIME"mime"` macro defines a singleton type for the given `mime` string, which allows us to exploit Julia's dispatch mechanisms in determining how to display objects of any given type.

The default MIME type is `MIME"text/plain"`. There is a fallback definition for `text/plain` output that calls `show` with 2 arguments, so it is not always necessary to add a method for that case. If a type benefits from custom human-readable output though, `show(::IO, ::MIME"text/plain", ::T)` should be defined. For example, the `Day` type uses `1 day` as the output for the `text/plain` MIME type, and `Day(1)` as the output of 2-argument `show`.

**Examples**

```julia
julia> struct Day
           n::Int
       end

julia> Base.show(io::IO, ::MIME"text/plain", d::Day) = print(io, d.n, " day")

julia> Day(1)
1 day
```

Container types generally implement 3-argument `show` by calling `show(io, MIME"text/plain"(), x)` for elements `x`, with `:compact => true` set in an [`IOContext`](@ref) passed as the first argument.

```julia
show(
    io::IO,
    _::MIME{Symbol("text/plain")},
    d::ComposedDistributions.Sequential
)

```

Print a [`Sequential`](/lib/internals#ComposedDistributions.Sequential) chain as a recursive indented tree, descending into any nested composer children so the whole structure is shown at once.

See also: [`Sequential`](/lib/internals#ComposedDistributions.Sequential)

```julia
show(
    io::IO,
    _::MIME{Symbol("text/plain")},
    d::ComposedDistributions.Parallel
)

```

Print a [`Parallel`](/lib/internals#ComposedDistributions.Parallel) composer as a recursive indented tree, descending into any nested composer children so the whole structure is shown at once.

See also: [`Parallel`](/lib/internals#ComposedDistributions.Parallel)

```julia
show(
    io::IO,
    _::MIME{Symbol("text/plain")},
    c::ComposedDistributions.Resolve
)

```

Print a [`Resolve`](/lib/internals#ComposedDistributions.Resolve) node as a recursive indented tree, labelling each outcome with its name and branch probability and descending into any nested composer outcome so the whole structure is shown at once.

See also: [`Resolve`](/lib/internals#ComposedDistributions.Resolve)

```julia
show(
    io::IO,
    _::MIME{Symbol("text/plain")},
    c::ComposedDistributions.Compete
)

```

Print a [`Compete`](/lib/internals#ComposedDistributions.Compete) node as a recursive indented tree.

See also: [`Compete`](/lib/internals#ComposedDistributions.Compete)

```julia
show(
    io::IO,
    _::MIME{Symbol("text/plain")},
    d::ComposedDistributions.Choose
)

```

Print a [`Choose`](/lib/internals#ComposedDistributions.Choose) node as its selector and named alternatives.

See also: [`Choose`](/lib/internals#ComposedDistributions.Choose)

```julia
show(io::IO, d::ComposedDistributions.Shared{tag})

```

Print a [`Shared`](/lib/internals#ComposedDistributions.Shared) tagged leaf as its tag and wrapped distribution.

See also: [`shared`](/lib/public#ComposedDistributions.shared)

```julia
show(io::IO, d::ComposedDistributions.Uncertain)

```

Print an [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain) leaf as its constructor form: the template and the `name = spec` pairs.

See also: [`uncertain`](/lib/public#ComposedDistributions.uncertain)

```julia
show(io::IO, p::ComposedDistributions.Pool)

```

Print a [`Pool`](/lib/internals#ComposedDistributions.Pool) spec as its constructor form.

See also: [`pool`](/lib/public#ComposedDistributions.pool)

```julia
show(io::IO, d::ComposedDistributions.Varying)

```

Print a [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf as its constructor form: the covariate it maps and its reference distribution.

See also: [`varying`](/lib/public#ComposedDistributions.varying)

```julia
show([io::IO = stdout], x)
```

Write a text representation of a value `x` to the output stream `io`. New types `T` should overload `show(io::IO, x::T)`. The representation used by `show` generally includes Julia-specific formatting and type information, and should be parseable Julia code when possible.

[`repr`](@ref) returns the output of `show` as a string.

For a more verbose human-readable text output for objects of type `T`, define `show(io::IO, ::MIME"text/plain", ::T)` in addition. Checking the `:compact` [`IOContext`](@ref) key (often checked as `get(io, :compact, false)::Bool`) of `io` in such methods is recommended, since some containers show their elements by calling this method with `:compact => true`.

See also [`print`](@ref), which writes un-decorated representations.

**Examples**

```julia
julia> show("Hello World!")
"Hello World!"
julia> print("Hello World!")
Hello World!
```

Statistics.std

```julia
std(d::ComposedDistributions.Sequential) -> Any

```

Overall standard deviation of a composed distribution.

`std(d)` is `sqrt(var(d))` (or its elementwise form for a [`Parallel`](/lib/internals#ComposedDistributions.Parallel)). For a single event's own std, use `std(event(d, name))`.

**See also**
- [`mean`](/lib/internals#Statistics.mean-Tuple{ComposedDistributions.Resolve}), [`var`](/lib/internals#Statistics.var-Tuple{ComposedDistributions.Sequential}), [`event`](/lib/public#ComposedDistributions.event)

Distributions.truncated

```julia
truncated(b::Branching; on, upper)

```

```julia
truncated(b::Branching; on = :infection, upper)
```

The law of a transmission tree observed to time `upper`: only infections by `upper` are in the tree, and its record is right-censored at `obs_time = upper`.

`rand` draws to `upper`. For one outbreak observed to `upper`, the censoring at `obs_time` is already its likelihood, so `logpdf` is that of `b` on a tree whose `obs_time` is at most `upper`.

**Examples**

```julia
using ComposedDistributions, Distributions, Random

b = branching(Poisson(1.5), Exponential(5.0))
seen = truncated(b; on = :infection, upper = 10.0)
tree = rand(MersenneTwister(3), seen)
(tree.obs_time, all(c -> c.infection_time <= 10.0, tree.cases))

# output

(10.0, true)
```

Statistics.var

```julia
var(d::ComposedDistributions.Sequential) -> Any

```

Overall variance of a composed distribution.

`var(d)` mirrors [`mean`](/lib/internals#Statistics.mean-Tuple{ComposedDistributions.Resolve}): the scalar variance of the overall observed delay for a univariate-collapsible composer (the variance of [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution)`(d)`), or the per-endpoint `Vector` for a [`Parallel`](/lib/internals#ComposedDistributions.Parallel). For a single event's own variance, use `var(event(d, name))`.

**See also**
- [`mean`](/lib/internals#Statistics.mean-Tuple{ComposedDistributions.Resolve}), [`std`](/lib/internals#Statistics.std-Tuple{ComposedDistributions.Sequential}), [`event`](/lib/public#ComposedDistributions.event)

ComposedDistributions.with_covariates

```julia
with_covariates(
    ctx::ComposedDistributions.Context;
    covariates...
) -> ComposedDistributions.Context

```

Add or override covariates on a [`Context`](/lib/internals#ComposedDistributions.Context), returning a new context.

`with_covariates(ctx; kwargs...)` is how the sampling layer of the _uncertain distributions_ work threads its _latent_ index into the same covariate channel an _observed_ covariate uses: starting from a per-record observed context (calendar `time`, `region`), it adds the parameter values it has sampled (`with_covariates(ctx; inc_shape = θ)`), and a [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf keyed on that name resolves against them exactly as a time-varying leaf resolves against `time`. Observed and latent indices are the same covariate channel; the only difference is who fills the slot — the data, or the sampler.

The context is one shared bag keyed by bare name, so two components that pick the same name would collide. `with_covariates` therefore only adds names: a name the context already carries is an error. Re-bind an existing covariate with [`rebind_covariates`](/lib/internals#ComposedDistributions.rebind_covariates).

**Arguments**
- `ctx`: the [`Context`](/lib/internals#ComposedDistributions.Context) to extend.

**Keyword Arguments**
- `covariates...`: new covariate `name = value` pairs to add.

**Examples**

```julia
using ComposedDistributions
using ComposedDistributions: Context, with_covariates

base = Context(time = 4.0)                       # observed covariates
drawn = with_covariates(base; inc_shape = 2.3)   # sampler adds a latent param
(drawn.covariates.time, drawn.covariates.inc_shape)

# output

(4.0, 2.3)
```

**See also**
- [`rebind_covariates`](/lib/internals#ComposedDistributions.rebind_covariates): change covariates the context already carries.

- [`Context`](/lib/internals#ComposedDistributions.Context), [`instantiate`](/lib/public#ComposedDistributions.instantiate), [`Varying`](/lib/internals#ComposedDistributions.Varying).
