# Public API — ComposedDistributions.jl

    ComposedDistributions

The verb grammar for n-ary composition over any `Distributions.jl`
`UnivariateDistribution`. Compose delays into chains ([`Sequential`](@ref)),
independent branches ([`Parallel`](@ref)), fixed-probability or racing one_of
outcomes ([`Resolve`](@ref) / [`Compete`](@ref)) and data-selected disjunctions
([`Choose`](@ref)); the [`compose`](@ref) front-end lowers a NamedTuple, a
Tables.jl table, or a nested matrix to the same stack. Read the structure with
[`composed_to_table`](@ref) / [`event_names`](@ref) / [`event`](@ref), and edit
the tree with [`update`](@ref) / [`prune`](@ref) / [`splice`](@ref). Attach
parameter uncertainty with [`uncertain`](@ref) (parameters that are themselves
distributions, or the [`no_prior`](@ref) marker for a parameter that is free
with no prior chosen yet, nestable): `rand` draws the marginal, and
[`update`](@ref) collapses an uncertain leaf to its concrete template. Prior
selection itself belongs to DistributionsInference.jl, not this package (see
[`no_prior`](@ref)).

Hard-deps `ConvolvedDistributions` (a chain collapses to a convolved total via
[`observed_distribution`](@ref)) and extends its `difference` generic
for composed tree types; its own convolution/quadrature surface
(`convolved`, `integrate`/`gl_integrate`, the solver-method types) is reached
with a separate `using ConvolvedDistributions`, not re-exported here. No
censoring: this is the generic composition layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A two-step delay chain, then its structural table.
tree = compose((onset_admit = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],))
composed_to_table(tree)

# output

composed table (8 rows)
  edge                param  node        role   value  support     prior
  ──────────────────  ─────  ──────────  ─────  ─────  ──────────  ─────
                             Parallel    node
  onset_admit                Sequential  node
  onset_admit.step_1         Gamma       node
  onset_admit.step_1  alpha  Gamma       param  2.0    (0.0, Inf)
  onset_admit.step_1  theta  Gamma       param  1.0    (0.0, Inf)
  onset_admit.step_2         LogNormal   node
  onset_admit.step_2  mu     LogNormal   param  0.5    (0.0, Inf)
  onset_admit.step_2  sigma  LogNormal   param  0.4    (0.0, Inf)
```

## `@events`


Declare an event-tree topology as a readable operator diagram.

`@events` lowers an operator diagram of event names to an [`EventSkeleton`](@ref)
carrying structure only, no distributions. Fill the holes later with
[`update`](@ref)`(skeleton; name = dist, ...)` to build the concrete composed
tree, so one delay topology is reused across pathogens or settings.

The operators (parentheses group for precedence):

- `→` (`\to`, typed `\to<tab>`) chains events into a [`Sequential`](@ref); a
  nested `→` chain flattens into one sequential of all events.
- `|` branches into a one_of outcome. Whether the node becomes a
  fixed-probability [`Resolve`](@ref) or a racing-hazard [`Compete`](@ref) is
  decided at fill time by the fill value type (see [`update`](@ref)), so `|`
  stays one syntax.
- `&` runs branches in [`Parallel`](@ref).

A bare identifier is an event name and becomes a named hole, the key the fill
substitutes. A nested one_of or parallel group inside a `→` chain is named
deterministically from its branches (`_or_` for one_of, `_and_` for parallel,
e.g. `death | discharge` names its enclosing step `death_or_discharge`); a fill
names only the branch holes, never the group.

# Arguments
- `body`: the event diagram, either a bare expression or a `begin ... end` block
  holding exactly one diagram expression.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

skeleton = @events begin
    onset → admission → (death | discharge)
end
tree = update(skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), 0.3),
    discharge = Gamma(2.0, 1.5))
event_names(tree)

# output

(:event_1, :event_2, :event_3, :death, :discharge)
```

# See also
- [`EventSkeleton`](@ref): the topology type this builds.
- [`update`](@ref): fill the holes to build the concrete tree.
- [`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
  [`compete`](@ref): the verbs the fill lowers to.

## `@uncertain`


Read distribution-valued constructor arguments as parameter priors.

`@uncertain expr` rewrites `expr` so that a distribution literal passed as a
positional argument to a distribution constructor becomes that parameter's
prior, the natural spelling of the positional [`uncertain`](@ref) family form.
It walks the whole expression, so it composes with [`compose`](@ref), the
composer verbs and the ModifiedDistributions wrappers.

Each call `D(pos_args...)` whose head `D` is a distribution type (a bare name
beginning with an uppercase letter) and at least one of whose positional
arguments is itself such a distribution literal is rewritten to
`uncertain(D, pos_args...)`. The runtime then sorts each positional argument: a
`UnivariateDistribution` marks that parameter uncertain (a prior), a `Real`
fixes it. So `@uncertain LogNormal(Normal(0.0, 1.0), 0.5)` is
`uncertain(LogNormal, Normal(0.0, 1.0), 0.5)` (`mu` uncertain, `sigma` fixed at
`0.5`). A constructor with only literal arguments (`LogNormal(0.5, 0.4)`) has no
distribution-valued argument and is left unchanged, and lowercase-headed calls
(`compose`, `affine`, ...) are not themselves rewritten, though their arguments
still are, so a modifier wraps the rewritten uncertain leaf.

A keyword-carrying constructor call and a qualified head (`Base.Gamma`) are left
unrewritten; reach those through the explicit [`uncertain`](@ref) constructor.

# Arguments
- `expr`: an expression building a (possibly composed) distribution, with a
  distribution literal in a parameter slot standing for that parameter's prior.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# `alpha` uncertain, `theta` fixed at 1.0.
@uncertain Gamma(Normal(0.7, 0.2), 1.0)

# A whole tree: only the Gamma leaf's alpha is made uncertain.
@uncertain compose((
    onset = Gamma(LogNormal(log(2.0), 0.2), 1.0),
    admit = LogNormal(0.5, 0.4)))

# output

Parallel (2 branches)
├─ onset: uncertain(Gamma(1.0, 1.0); alpha = LogNormal(0.6931471805599453, 0.2))
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`uncertain`](@ref): the constructor this expands to.
- [`Uncertain`](@ref): the leaf type it builds.

## `AbstractComposedDistribution`

    AbstractComposedDistribution{F<:VariateForm, S<:ValueSupport}

Supertype of the composer nodes that combine named child distributions into an
event tree: the multivariate [`Sequential`](@ref) / [`Parallel`](@ref) /
[`Choose`](@ref) and the univariate one_of family
([`AbstractOneOf`](@ref): [`Resolve`](@ref) / [`Compete`](@ref)). Parametric on
variate form so the one supertype spans both.

Required methods a concrete subtype implements (the node interface; see
[Adding a valid composer node](@ref new-composer-node) for the full contract
and a worked example):

- [`node_children`](@ref)`(node)` and [`node_rebuild`](@ref)`(node, children)`
  — the node's children and how to rebuild around new ones;
- [`component_names`](@ref)`(node)` — the child names.

Those three alone are enough for a node to compose, table
([`composed_to_table`](@ref)), and `update`; [`params`](@ref),
`child_nleaves`/`child_logpdf`/`child_rand!` (the flat event-vector walk) and
the flat-vector codec (`flat_dimension`/`flatten`/`unflatten`/`reconstruct`)
all derive from them generically for a plain "concatenating" node (one whose
realisation is just its children's laid end to end, `Sequential`/`Parallel`'s
own semantics). A node with different combination semantics (a disjunction, a
mixture) overrides `child_nleaves`/`child_logpdf`/`child_rand!` directly, as
[`Choose`](@ref) does. Codec (flatten/unflatten/fit) support additionally
needs the node's own child names and children's types as its first two type
parameters — see [`node_children`](@ref)'s docstring for why.

Not yet part of the generic contract: a
downstream node's `event_names`/`event_tree` (flat/nested event naming),
top-level `rand`/`logpdf` when the node is used as a standalone root
distribution, and `Base.show`.

Verify a subtype with
`ComposedDistributions.TestUtils.test_node_interface` (the node contract) and
`ComposedDistributions.TestUtils.test_composed_interface` (the fuller public
checklist too, for a node also exercising `rand`/`logpdf`/moments as a root).

## `AbstractContext`


Supertype of the covariate contexts a composed tree is resolved against.

A subtype carries the covariates a [`Varying`](@ref) leaf reads. [`Context`](@ref)
is the concrete open-`NamedTuple` implementation; the abstract type is what the
`uncertain distributions` work can extend with its own sampled-parameter
context. [`instantiate`](@ref) dispatches on `AbstractContext`.

# See also
- [`Context`](@ref): the concrete covariate bag.
- [`instantiate`](@ref): resolves a tree against a context.

## `AbstractMultiChild`

    AbstractMultiChild{S<:ValueSupport}

Supertype of the positional multi-child composers [`Sequential`](@ref) and
[`Parallel`](@ref) (subtype of
`AbstractComposedDistribution{Multivariate, S}`). These two store `.components`
and carry their child names in a `names` type parameter (read with
[`component_names`](@ref)), and are walked positionally by the tree machinery,
so they share dispatch on `::AbstractMultiChild` (the supertype the tree
walkers key off). [`Choose`](@ref) (disjoint alternatives) is a sibling, not a
multi-child node.

## `AbstractOneOf`


Shared supertype of the one_of-outcome composers.

The two one_of-outcome nodes — the fixed-probability mixture [`Resolve`](@ref)
(cause and timing independent) and the racing-hazard [`Compete`](@ref) (the
winning probability derived from the hazards, timing coupled) — subtype
`AbstractOneOf`. The tree walkers dispatch on it wherever the behaviour is shared
(one event slot per outcome, the shared origin, the per-outcome `rand`) and on
the concrete type only where the scoring arithmetic differs.

`AbstractOneOf` is the univariate arm of the composer hierarchy: it subtypes
[`AbstractComposedDistribution`](@ref)`{Univariate, Continuous}`, so it stays a
`UnivariateDistribution` while sharing the composed supertype the multivariate
`Sequential` / `Parallel` / `Choose` also sit under.

# Examples
```jldoctest
using ComposedDistributions, Distributions

r = resolve(:death => (Gamma(1.5, 1.0), 0.3), :disch => Gamma(2.0, 1.5))
r isa ComposedDistributions.AbstractOneOf

# output

true
```

# See also
- [`Resolve`](@ref), [`Compete`](@ref): the concrete one_of nodes.

## `CentredPoolPrior`

The centred latent's prior marker, carried on the `prior` column of a centred
pooled parameter's row.

It is not a fixed distribution (the population depends on the estimated
hyperparameters), so DistributionsInference.jl's
`distribution_to_logdensity`/`logdensity` scores it separately
([`pool_centred_logprior`](@ref)) and skips it in the fixed per-row prior
sum.
A non-`nothing` entry, so the row still counts as estimated.

Reached by qualified name from outside this package — DistributionsInference.jl's
fit-protocol extension pattern-matches on this marker to translate a
centred-pooled row's prior to `nothing`.

See also: [`centred_pool_rows`](@ref), [`pool_centred_logprior`](@ref),
[`pool`](@ref)

## `Choose`


A data-selected disjunction over independent named alternatives.

`Choose` holds ``n`` named alternatives ``D_1, \dots, D_n``, each an independent
sub-distribution, and a `selector` naming the data field that picks which
alternative applies to a record. Exactly one alternative is active per record,
chosen by the selector value, *not* by a branch probability and *not* off a
shared origin. This is the disjunctive split that neither [`Parallel`](@ref) (shared
origin, product over branches) nor [`Resolve`](@ref) (shared origin,
probabilistic mixture) expresses: the alternatives are genuinely independent
sub-models with different origins, and the data says which one generated the
record.

Scoring and model dispatch route to the selected alternative: `logpdf(d, x; kind)`
takes the chosen name as the `kind` keyword (no default — a `Choose` has no
single distribution to score without a selection). Sampling has two forms:
`rand(d; kind)` draws the named alternative directly, while a bare `rand(d)` (no
`kind`, the forward-simulation path) samples an alternative uniformly and
returns a self-describing record tagging which was drawn (the `selector` field
set to its name plus the alternative's own draw), so `logpdf(d, rand(d))`
round-trips with no `kind` argument. The selection walk is type-stable: the
selected alternative is found by a hand-rolled recursion over the name tuple
that barriers into the chosen alternative's concrete type, so inference of the
hot-path `logpdf` is preserved.

An alternative may itself be any distribution or a nested composer
([`Sequential`](@ref), [`Parallel`](@ref), [`Resolve`](@ref), or another
`Choose`), so a composed tree nests inside a data-selected split. A `Choose`
may also nest the other way, as a child of a `Sequential` / `Parallel` /
[`compose`](@ref) composer: the flat, data-free value path (`logpdf`/`rand`
without a `kind`) commits to its first alternative, so the node's flat width is
that alternative's leaf count; every alternative must share that leaf count for
the nested `Choose` to occupy one fixed flat slot, or the parent's width query
errors.

For parameter introspection ([`composed_to_table`](@ref), [`update`](@ref)) the
alternatives' parameters are namespaced per alternative:
independent per-branch params live under their alternative name (`index.…` /
`sourced.…`), so each branch's parameters are inventoried and sampled separately.
A parameter tied across alternatives via [`shared`](@ref)`(:tag, ...)` is keyed
once by its `tag` and is inventoried once and sampled once, so the tied value is
shared by every alternative that uses it.

# Fields
- the alternative names (`Symbol`s) live in the `names` type parameter (read
  with [`component_names`](@ref)).
- `alternatives`: tuple of the alternative distributions, one per name.
- `selector`: the row field name (`Symbol`) whose value selects an alternative.

# See also
- [`choose`](@ref): friendly constructor over `name => dist` pairs
- [`Resolve`](@ref): exactly one of several shared-origin outcomes (mixture)
- [`Parallel`](@ref): independent shared-origin branches (product)

## `Compete`


Resolve risks by racing hazards: the dual of `convolved`
under minimum instead of sum.

Given cause-specific delay distributions `D_1, ..., D_n`, `Compete`
represents the first-event time `T = min_k D_k` together with which cause won.
The marginal `any-event` survival is `∏_k S_k(t)` and density
`∑_j f_j(t) ∏_{k≠j} S_k(t)`, so it nests as a univariate leaf. Observing a
resolved `(cause j, time t)` scores `f_j(t) ∏_{k≠j} S_k(t)`. The winning
probability of each cause is *derived* from the hazards
(`P(cause = j) = ∫ f_j ∏_{k≠j} S_k`), *not* a free parameter — this is the key
difference from the fixed-probability mixture [`Resolve`](@ref).

Build it with the [`compete`](@ref) constructor by giving bare delays
(no branch probabilities): `compete(:death => D1, :recover => D2)`.

A cause may be a defective law: one that occurs only with probability
`p = occurrence_probability(D)` below one. Following the ecosystem convention
(owned by ConvolvedDistributions), a defective law's `cdf` and `pdf` are
already scaled by `p`, so `cdf(D, ∞) = p`, and its `rand` returns `missing`
with probability `1 - p`. The race uses each cause's own survival
`1 - cdf(D, t)` and density as they are. The race is then defective too:
with probability `∏_k (1 - p_k)` no cause fires, and `occurrence_probability`
of the node is one minus that. ModifiedDistributions' `thin` and `gate` are
defective laws of this kind, so either is a race cause. A point-mass cause
such as `Dirac(c)` is a deterministic cut-off: it wins when every other cause
is still waiting at `c`, with probability `∏_k S_k(c)` over the other causes.
A custom cause type also defines `EpiAwareADTools.primal_distribution` when its
`params` do not match its constructor, because censoring the race on a grid
rebuilds each cause from AD-stripped parameters (see the extending guide).

Three views must agree: [`rand`](@ref) draws a latent time per cause (a
`missing` draw is a cause that does not fire) and returns the winning cause's
named event record, with every time `missing` when no cause fires;
[`logpdf`](@ref) is the one_of-risks likelihood (marginal or cause-resolved);
and each outcome's cause-resolved sub-density is sub-stochastic (not
renormalised). `Compete`
ships against plain `Distributions.ccdf`/`logccdf`, so any stock univariate
leaf races without a package-specific interface.

# Fields
- the one_of outcome names (`Symbol`s) live in the `names` type parameter
  (read with [`component_names`](@ref)).
- `delays`: tuple of the cause-specific delay distributions.

# See also
- [`compete`](@ref): the constructor (bare delays; no branch probabilities).
- [`Resolve`](@ref): the fixed-probability mixture sibling.
- `Distributions.probs`: the derived per-cause winning probabilities.
- [`outcome_time`](@ref): the winning time given the cause.
- `convolved`: the sum dual (events in series).


Build a racing-hazard [`Compete`](@ref) node from `name => delay`
outcomes (bare delays, no branch probabilities).

Each outcome is `name => delay`. The winning probability of each cause is derived
from the hazards, so no branch probability is supplied (that is what selects this
type over the fixed-probability mixture [`Resolve`](@ref)). At least two
outcomes are required.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = Compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
probs(node)

# output

(death = 0.5247999998443356, recover = 0.4751999997734858)
```

# See also
- [`compete`](@ref): the racing-hazard constructor.
- [`Resolve`](@ref): the fixed-probability mixture sibling.

## `Context`


The covariate context a [`Varying`](@ref) leaf is resolved against.

A `Context` is an open bag of covariates (a `NamedTuple`) — calendar `time`, a
`region`/`stratum`, or (for the uncertain-distributions work) sampled parameter
values. [`instantiate`](@ref) reads the covariate a leaf names from it. Build one
with keyword covariates. It is open (rather than a fixed `time` field) so it can
also carry the uncertain-distributions work's sampled parameters.

# Examples
```jldoctest
using ComposedDistributions

ctx = Context(time = 4.0)
ctx.covariates.time

# output

4.0
```

# See also
- [`instantiate`](@ref): resolve a tree/leaf against a context.
- [`Varying`](@ref): the context-indexed leaf.

## `EventSkeleton`


An event-tree topology: named events and their composition structure, with *no*
distributions attached yet.

An `EventSkeleton` is built by [`@events`](@ref) from a readable operator
diagram: `→` (`\to`) chains events into a [`Sequential`](@ref), `|` branches
into a one_of outcome, `&` runs branches in [`Parallel`](@ref), and parentheses
group for precedence. A bare identifier is an event name and becomes a named
hole. Fill the holes with [`update`](@ref)`(skeleton; name = dist, ...)` to build
the concrete composed tree; whether a `|` node becomes a fixed-probability
[`Resolve`](@ref) or a racing-hazard [`Compete`](@ref) is decided there by the
fill value type.

A skeleton carries names and structure only, so one delay topology is reused
across pathogens or settings by filling it with different distributions. It is
independent of Distributions.jl families and of ModifiedDistributions: the fill
value at each hole is any valid leaf.

# Arguments
- `spec`: the root structural spec node (a `_Hole`, a `→`-chain, a
  `|`-one_of group, or a `&`-parallel group).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

skeleton = @events begin
    onset → admission → (death | discharge)
end
tree = update(skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), 0.3),
    discharge = Gamma(2.0, 1.5))
event_names(tree)

# output

(:event_1, :event_2, :event_3, :death, :discharge)
```

# See also
- [`@events`](@ref): the macro that builds a skeleton from an operator diagram.
- [`update`](@ref): fill the holes to build the concrete composed tree.
- [`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
  [`compete`](@ref): the verbs the fill lowers to.

## `FromEvent`


A leaf timed from a named earlier event of the same record.

`FromEvent{name}` wraps a delay `dist` so its event happens `dist` after the
event `name`, not after the leaf's own origin in the tree.
The anchor is drawn and scored once.
Once the anchor's time is known the leaf is the delay shifted by the gap from
its own origin to the anchor, so it races, branches and chains like any other
delay.

It is built with [`from_event`](@ref); see there for what is supported.

# Fields
- the anchor event (`Symbol`) lives in the `name` type parameter.
- `dist`: the delay from the anchor event.

See also: [`from_event`](@ref)

## `NoEvent`


Marker distribution for a no-event (absorbing) outcome of a [`resolve`](@ref)
node: the outcome where *nothing happens* and no event time is written.

A `none => (NoEvent(), q)` branch carries no delay; its mass `q` is the
probability that no event occurs. On `rand` a no-event win yields `missing` (no
time recorded). On `logpdf` an *observed* non-occurrence (an explicit `no event
by the horizon` record) scores the survival term `log q` (mixture) or the
racing-hazard survival `∏ S_k`; a *latent* non-occurrence (a record whose no-event
slot is simply missing) contributes no one_of term.

`NoEvent` is a degenerate placeholder, not a sampling distribution: it has no
support and errors if asked for a density or a draw. It exists only to mark the
absorbing branch so the one_of node carries its mass `q`.

# See also
- [`resolve`](@ref): the fixed-probability constructor.
- [`Resolve`](@ref): the mixture one_of node.

## `NoPrior`


A singleton marker: this parameter is estimated, with no prior chosen yet.

`no_prior()` builds the marker. It is a spec value alongside a `Distribution`
(a prior) and a [`pool`](@ref)`(...)` spec (partial pooling) wherever
[`uncertain`](@ref)/[`update`](@ref) accept one: it says a parameter is free
without saying what its prior is. Every place a spec drives structure
([`composed_to_table`](@ref)'s `prior` column, [`has_uncertain`](@ref), the flat
codec) treats `NoPrior` exactly like an attached prior — it occupies a
flat-vector slot and marks the parameter estimated. What it cannot do is
*draw*: `rand` on an [`Uncertain`](@ref) leaf, or a [`Resolve`](@ref) node,
that still carries an unresolved `NoPrior` marker is refused, naming the
parameter (or, for `Resolve`, the node) and how to fix it (attach a prior, or
collapse first with [`update`](@ref)).

Bare `uncertain(tree)` (no `params`/keywords) is built on this marker: it
promotes every currently-fixed free parameter to `no_prior()`, the explicit
estimate-everything path with no guessed prior anywhere — including a
[`Resolve`](@ref)'s branch-probability simplex, which accepts `no_prior()` at
its `branch_probs` slot exactly like an attached `Dirichlet`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# Mark a parameter estimated with no prior chosen yet.
u = uncertain(Gamma(2.0, 1.0); alpha = no_prior())
has_uncertain(u)

# output

true
```

# See also
- [`no_prior`](@ref): the constructor.
- [`uncertain`](@ref): attaches a spec (a prior, `no_prior()`, or `pool(...)`).
- [`Uncertain`](@ref): the leaf a spec attaches to.

## `Parallel`


Independent branches composed from any univariate distributions.

`Parallel` places ``n`` branch distributions ``D_1, \dots, D_n`` off one origin,
with the realisation the vector of branch values ``[v_1, \dots, v_n]``. A branch
may itself be a [`Sequential`](@ref), [`Parallel`](@ref), [`Resolve`](@ref),
[`Compete`](@ref) or [`Choose`](@ref) composer, so trees nest recursively and
the nesting is the tree.

`logpdf` is the sum of the per-branch log-densities,

```math
\log f(v_1, \dots, v_n) = \sum_{i=1}^{n} \log f_{D_i}(v_i).
```

The branches are independent here: this is the plain generic composition. The
shared-origin coupling (where every branch shares one latent primary event) is a
censored specialisation layered on top elsewhere, not part of this type.

# Fields
- `components`: tuple of the branch distributions (each univariate or a nested
  composer).
- the branch names (`Symbol`s), one per component, live in the `names` type
  parameter (read with [`component_names`](@ref)); the `compose` front-ends
  thread the user's names through, positional construction assigns
  `:branch_1, :branch_2, ...`.

# See also
- [`Sequential`](@ref): a chain of additive steps
- [`Resolve`](@ref): exactly one of several outcomes


Compose univariate distributions into [`Parallel`](@ref) branches.

Each argument is a branch distribution; the realisation is the vector of branch
values. Pass branches as positional arguments or a single vector/tuple. Any
[`Sequential`](@ref), [`Resolve`](@ref), [`Compete`](@ref) or [`Choose`](@ref)
child nests.

# Examples
```jldoctest
using ComposedDistributions, Distributions

d = Parallel(Gamma(2.0, 1.0), LogNormal(1.0, 0.5))
length(rand(d))

# output

2
```

# See also
- [`Parallel`](@ref): the composer type

## `Pool`

A partial-pooling spec: a parameter drawn, across a group of leaves, from one
shared population distribution.

`Pool` marks a parameter (an entry of an [`uncertain`](@ref) leaf's specs) as
partially pooled across the leaves that name the same `group`: every member's
parameter is drawn from one common `population` distribution whose own free
parameters are the estimated hyperparameters. It is the middle of the pooling
spectrum — [`shared`](@ref)/[`tie`](@ref) is complete pooling (one value
everywhere) and independent [`uncertain`](@ref) specs are no pooling (K unlinked
values).

The `population` is an ordinary distribution — usually an [`uncertain`](@ref)
one, so its free parameters carry their priors through the same machinery as any
uncertain leaf. A location-scale population (`Normal`/`LogNormal`) is
reparameterised non-centred (one `Normal(0, 1)` latent per member); a general
population is scored centred (each member's parameter directly against the
population).

# Fields
- the pooling-group name (`Symbol`) lives in the `group` type parameter (read
  with [`pool_group`](@ref)); leaves naming the same group are one population.
- `population`: the population distribution (its free parameters are the
  hyperparameters).
- whether the non-centred (location-scale) parameterisation is used (only for
  a `Normal`/`LogNormal` population) lives in the `noncentred` type parameter
  (read with [`pool_noncentred`](@ref)).

# See also
- [`pool`](@ref): the public constructor.
- [`shared`](@ref)/[`tie`](@ref): complete pooling (the tied extreme).
- [`uncertain`](@ref): builds a population with hyperparameter priors.

## `Resolve`


Resolve outcomes composed from any univariate distributions: exactly one of
several outcomes occurs, governed by branch probabilities summing to one.

`Resolve` names each one_of outcome, its delay distribution, and the branch
probability of that outcome. It lowers to a `Distributions.MixtureModel`
(see [`as_mixture`](@ref)) over the outcome delays weighted by the branch
probabilities, so the realisation is a single time and the type is univariate.
A death-versus-recovery competition makes the death branch probability the
case-fatality ratio.

Being univariate, a `Resolve` nests as a child of [`Sequential`](@ref) or
[`Parallel`](@ref). This is the plain generic composition; per-record outcome
selection and censoring are not part of this type.

The branch probabilities are ordinarily fixed structure. To estimate them,
attach a simplex-valued `Distributions.Dirichlet` prior (or the
[`no_prior`](@ref)`()` marker, free with no prior chosen yet) with
[`update`](@ref)`(node, (branch_probs = Dirichlet(α),))`: the `Dirichlet` is
what you write, but the codec estimates the node through the `Dirichlet`'s K-1
stick-breaking coordinates (`:stick_1 … :stick_{K-1}`, each a `Beta`, so every
draw lands on the simplex and the gradient is well-defined), and the
probabilities are recovered from any draw (via [`update`](@ref) /
`Distributions.probs`). See [`update`](@ref) for the full story.

# Fields
- the one_of outcome names (`Symbol`s) live in the `names` type parameter
  (read with [`component_names`](@ref)).
- `delays`: tuple of the one_of outcome delay distributions.
- `branch_probs`: tuple of the branch probabilities, summing to one.
- `branch_prob_prior`: the attached `Dirichlet` prior (or [`no_prior`](@ref)
  marker) when the branch probabilities are uncertain, else `nothing` (fixed
  structure).

# See also
- [`as_mixture`](@ref): the `MixtureModel` lowering
- [`update`](@ref): attach a `Dirichlet`/`no_prior()` to estimate the branch
  probabilities
- [`Sequential`](@ref): a chain of additive steps
- [`Parallel`](@ref): independent branches


Build a [`Resolve`](@ref) node from `name => (delay, branch_prob)` outcomes.

Each outcome is `name => (delay, branch_prob)`: the outcome name (a `Symbol`),
its delay distribution, and the probability that this outcome occurs. The branch
probabilities must each lie in ``[0, 1]`` and sum to one, and at least two
outcomes are required.

# Examples
```jldoctest
using ComposedDistributions, Distributions

cfr = 0.3
node = Resolve(:death => (Gamma(1.5, 1.0), cfr),
    :disch => (Gamma(2.0, 1.5), 1 - cfr))
mean(node)

# output

2.55
```

# See also
- [`Resolve`](@ref): the composer type
- [`as_mixture`](@ref): the `MixtureModel` lowering

## `Sequential`


A chain of independent steps composed from any univariate distributions.

`Sequential` links events ``E_0 \to E_1 \to \dots \to E_k`` through independent
step distributions ``D_1, \dots, D_k``. A realisation is the flat vector of step
values ``[v_1, \dots, v_k]`` (one value per step). A step may itself be a
[`Sequential`](@ref), [`Parallel`](@ref), [`Resolve`](@ref), [`Compete`](@ref)
or [`Choose`](@ref) composer, in which case it contributes its own flat
sub-vector, so chains nest recursively and the nesting is the tree.

`logpdf` sums the per-step log-densities over the matching slices of the value
vector:

```math
\log f(v_1, \dots, v_k) = \sum_{i=1}^{k} \log f_{D_i}(v_i).
```

This is the plain generic composition; censoring and per-record marginalisation
are not part of this type. Cumulative event times, if wanted, are the running
sum of the step values.

# Fields
- `components`: tuple of the step distributions (each univariate or a nested
  composer).
- the step names (`Symbol`s), one per component, live in the `names` type
  parameter (read with [`component_names`](@ref)); the `compose` front-ends
  thread the user's names through, positional construction assigns
  `:step_1, :step_2, ...`.

# See also
- [`Parallel`](@ref): independent branches
- [`Resolve`](@ref): exactly one of several outcomes


Compose univariate distributions into a [`Sequential`](@ref) chain.

Each argument is a step distribution; the realisation is the vector of
cumulative event times. Pass components as positional arguments or a single
vector/tuple. Any [`Parallel`](@ref), [`Resolve`](@ref), [`Compete`](@ref) or
[`Choose`](@ref) child nests.

# Examples
```jldoctest
using ComposedDistributions, Distributions

d = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
length(rand(d))

# output

2
```

# See also
- [`Sequential`](@ref): the composer type

## `Shared`


A name-tagged leaf tied across the branches of a composed distribution.

`Shared` wraps a leaf distribution with a `tag` (a `Symbol`) marking it as a
shared parameter group. Two `Shared` leaves carrying the same tag are treated as
the same free parameter by the prior/params interface:
[`composed_to_table`](@ref) lists the group's parameters once (deduped by tag),
a downstream `composed_parameters_model` samples the group once and places the
sampled values in every occurrence, and [`update`](@ref) updates all occurrences
from one entry. The wrapper is transparent to scoring and sampling (every
distribution method delegates to the wrapped leaf), so it only changes how
parameters are inventoried, sampled and reconstructed.

# Fields
- the shared-parameter group name (`Symbol`) lives in the `tag` type parameter
  (read with [`shared_tag`](@ref)).
- `dist`: the wrapped leaf distribution.

# See also
- [`shared`](@ref): constructor over a name and a distribution.
- [`composed_to_table`](@ref), [`update`](@ref): dedup occurrences by tag.

## `TruncatedTree`

A composed tree whose records are truncated on one event.

Built by `truncated(tree; on = event)`. Scoring a record divides the tree's
record likelihood by the probability that event `on` had happened by the
record's `obs_time`, given the record's origin, so a data set holding only
cases whose `on` event was seen by the cut-off is scored without bias. With
the reserved field `obs_window = δ`, the selection is instead that `on`
happened in `[obs_time - δ, obs_time]`. Every record needs an `obs_time`.

See also: [`reserved_record_fields`](@ref)

## `Uncertain`


A leaf distribution whose parameters are themselves distributions.

`Uncertain` pairs a concrete `template` leaf with `specs`, a `NamedTuple`
mapping parameter names (as in [`composed_to_table`](@ref)'s `param` column) to
distributions. A spec entry may itself be an `Uncertain`, so parameter
uncertainty nests. Parameters without a spec stay fixed at the template's
values, and the template's fixed wrapper structure (truncation, censoring) is
carried through every draw via [`free_leaf`](@ref)/[`rewrap_leaf`](@ref).

The generative model is hierarchical:

```math
\theta_j \sim \text{spec}_j, \qquad x \sim D(\theta),
```

with fixed parameters taken from the template. `rand` draws the marginal
(parameters drawn internally). The density and distribution functions
(`logpdf`, `pdf`, `cdf`, `logcdf`, `ccdf`, `logccdf`) refuse with an error: at
the template's values they would not be the marginal, so a score would be
silently wrong. `quantile` and the moments report the template's central
values. Collapse an uncertain leaf to a concrete distribution by pinning its
parameters with [`update`](@ref)`(tree, params)`.

!!! warning "Only `rand` is marginal"
    Scoring a raw `Uncertain` leaf is an error. `quantile` and the moments
    `mean`/`var`/`std` report the template's central values, not the
    marginal, so a summary answers "as if" its parameters were fixed at the
    template. Check a tree with [`has_uncertain`](@ref), and collapse to
    concrete values first with [`update`](@ref)`(tree, params)`.

# Fields
- `template`: the concrete (possibly wrapped) leaf supplying the family, the
  fixed parameter values, and the fixed wrapper structure.
- `specs`: `NamedTuple` of the uncertain parameters, each value a distribution
  (possibly itself an `Uncertain`).

# See also
- [`uncertain`](@ref): the public constructor.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.

## `Varying`


A context-indexed leaf: a delay whose distribution varies with a covariate.

`Varying` holds a map `f` from a covariate value to a `UnivariateDistribution`
(e.g. `t -> Gamma(alpha(t), theta)`), the `covariate` name it reads from a
[`Context`](@ref) (default `:time`), and a `reference` distribution used whenever
the leaf is queried *without* a context. Because `Varying <: UnivariateDistribution`
it drops into [`Sequential`](@ref) / [`Parallel`](@ref) / [`compose`](@ref) as an
ordinary leaf, and every `Distributions` method (`logpdf`, `cdf`, `mean`, `rand`,
`params`, ...) delegates to the `reference`, so a tree with varying leaves still
scores and samples at its reference by default.

[`instantiate`](@ref)`(d, ctx)` is the step that swaps the reference for `f`
evaluated at the context's covariate: `instantiate(leaf, Context(time = 4.0))`
returns `f(4.0)`. Resolve a whole tree at a context and then score / sample /
convolve the concrete result.

!!! warning
    Because the leaf delegates to `reference`, scoring or sampling a tree that
    still holds a `Varying` leaf does *not* error — it silently uses the reference
    (a wrong answer against real per-record covariates). Always
    [`instantiate`](@ref) first, and guard a fitting loop with
    [`has_varying`](@ref).

The varying map `f` is fixed structure (like a truncation bound or a censoring
window), so the introspection interface ([`composed_to_table`](@ref),
[`update`](@ref)) treats the `reference`'s parameters as the free parameters and
peels/rewraps through the wrapper; the coefficients of `f` are not (yet)
inventoried (see the design note's open questions).

# Fields
- `f`: map from a covariate value to a `UnivariateDistribution`.
- `covariate`: the [`Context`](@ref) field name to read (`Symbol`, default `:time`).
- `reference`: the distribution used when no context is supplied.

# See also
- [`varying`](@ref): friendly constructor.
- [`instantiate`](@ref): resolves the leaf against a context.
- [`Context`](@ref): the covariate bag.

## `as_mixture`


Lower a [`Resolve`](@ref) node to a `Distributions.MixtureModel`.

Returns the `MixtureModel` over the outcome delays weighted by the branch
probabilities, the marginal time-to-resolution regardless of which outcome
occurs.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = Resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.7))
as_mixture(node)

# output

MixtureModel distribution
Components:
  [1] Gamma(1.5, 1.0)
  [2] Gamma(2.0, 1.5)
Prior:
  Categorical([0.3, 0.7])
```

# See also
- [`Resolve`](@ref): the composer type

## `branch_logdensity`


The log density a one_of node uses for a branch's delay in its model
quantities.

A [`Resolve`](@ref) mixture and a [`Compete`](@ref) race form their marginal
density, cdf, quantile and outcome probabilities from each branch's density.
Those must be a proper density for the branch's `cdf`. The default is the
delay's own `logpdf`. A wrapper whose `logpdf` is not the density of its `cdf`
(a likelihood weight, say) adds a method that returns the density underneath,
so the model quantities ignore the weight.

The record likelihood of an observed outcome, `logpdf(node, record)`, still
uses the branch's own `logpdf`, so a weight there still weights that record.
An outcome a record does not observe is marginalised with the model density.
A weight meant for the whole node belongs on the node instead.

# Arguments
- `d`: a branch delay of a [`Resolve`](@ref) or [`Compete`](@ref) node.
- `t`: the time since the node's origin.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.branch_logdensity(Gamma(2.0, 1.0), 1.5) ≈
    logpdf(Gamma(2.0, 1.0), 1.5)

# output

true
```

## `centred_pool_rows`


The centred pooled parameters' `(path, param, pool)` triples, in table order.

Collected from one `_ParamSink` walk (typically at
`distribution_to_logdensity` construction time) — the same zero-extra-work
parameter-only walk [`composed_to_table`](@ref) widens, run directly rather
than through the full table, so a tree with only non-centred (or no) pooling
adds no per-evaluation cost. Reached by qualified name from outside this
package — DistributionsInference.jl's fit-protocol extension calls this
directly to find the rows [`pool_centred_logprior`](@ref) needs to score.

A bare pooled leaf (no enclosing composer) has no name path, so its row's
`path` is the single empty-`Symbol` component `(Symbol(""),)` — the same
root-row convention [`composed_to_table`](@ref) uses for a leaf at the tree
root.

# Arguments
- the composed tree whose centred-pooled rows are collected.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

tree = compose((north = uncertain(Gamma(2.0, 1.0);
        alpha = pool(:region, Beta(2.0, 3.0))),
    south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))))
ComposedDistributions.centred_pool_rows(tree)

# output

2-element Vector{Tuple{Tuple, Symbol, Pool}}:
 ((:north,), :alpha, pool(:region, Beta(2.0, 3.0)))
 ((:south,), :alpha, pool(:region, Beta(2.0, 3.0)))
```

# See also
- [`CentredPoolPrior`](@ref), [`pool_centred_logprior`](@ref)

## `child_logpdf`

    child_logpdf(node, x, offset, n)

A composer node's contribution to the joint log density, scoring its `n`-wide
slice `x[offset + 1 : offset + n]` of the flat event vector. Part of the public
composer-node extension contract, alongside [`child_nleaves`](@ref) and
[`child_rand!`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf scores
the one scalar at its slot; a nested node recurses into its children, passing
each its own offset.

# Arguments
- `node`: the composer node or leaf distribution to score.
- `x`: the flat event vector being scored.
- `offset`: the zero-based start index of this node's slice in `x`.
- `n`: the slice width, `child_nleaves(node)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
n = ComposedDistributions.child_nleaves(node)
x = [1.5, 2.0]
ComposedDistributions.child_logpdf(node, x, 0, n)

# output

-2.6271790639766177
```

# See also
- [`child_nleaves`](@ref): the slice width `n` to pass.
- [`child_rand!`](@ref): draw a node into its slice of the flat vector.

## `child_nleaves`

    child_nleaves(node)

Number of flat event-vector slots a composer node occupies (one per leaf below
it). Part of the public composer-node extension contract, alongside
[`child_logpdf`](@ref) and [`child_rand!`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf occupies
one slot; a nested node occupies the sum of its children's widths.

# Arguments
- `node`: the composer node or leaf distribution whose flat slot width is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.child_nleaves(node)

# output

2
```

# See also
- [`child_logpdf`](@ref): score a node's slice of the flat vector.
- [`child_rand!`](@ref): draw a node into its slice of the flat vector.

## `child_rand!`

    child_rand!(out, offset, rng, node)

Draw a composer node in place into its slice `out[offset + 1 : offset + n]` of the
flat output vector, where `n` is [`child_nleaves`](@ref)`(node)`. Returns
`nothing`. Part of the public composer-node extension contract, alongside
[`child_nleaves`](@ref) and [`child_logpdf`](@ref); see
[Writing a new composer node](@ref new-composer-node). A univariate leaf writes
its one slot; a nested node fills its slice by recursing into its children.

# Arguments
- `out`: the flat output vector to write into.
- `offset`: the zero-based start index of this node's slice in `out`.
- `rng`: the random number generator to draw from.
- `node`: the composer node or leaf distribution to draw.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
out = zeros(ComposedDistributions.child_nleaves(node))
ComposedDistributions.child_rand!(out, 0, Random.default_rng(), node)
all(>(0), out)

# output

true
```

# See also
- [`child_nleaves`](@ref): the slice width written.
- [`child_logpdf`](@ref): score a node's slice of the flat vector.

## `choose`


Build a [`Choose`](@ref) data-selected disjunction from `name => dist`
alternatives.

Each alternative is `name => dist`: the alternative name (a `Symbol`) and its
independent sub-distribution. The `selector` keyword names the data field a
record carries to pick an alternative (default `:kind`). At least two
alternatives are required and their names must be unique.

# Arguments
- `alternatives`: the `name => dist` pairs, each an independent sub-distribution
  (a `UnivariateDistribution` or a nested composer). A single named tuple
  `(name = dist, …)` is the equivalent positional spelling for hand-written
  alternatives, kept separate from the `selector` keyword; use Pairs for
  data-driven or computed names.

# Keyword Arguments
- `selector`: the row field name (`Symbol`) whose value picks an alternative
  (default `:kind`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

# An index case (a short delay) vs a sourced case (a longer coupled delay),
# selected by the row's `:kind` field.
d = choose(:index => Gamma(2.0, 1.0),
    :sourced => Gamma(4.0, 1.5))

# Score the alternative the data names.
logpdf(d, 3.0; kind = :index)

# output

-1.9013877113318902
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling; `selector` stays a keyword.
d = choose((index = Gamma(2.0, 1.0), sourced = Gamma(4.0, 1.5)); selector = :kind)
logpdf(d, 3.0; kind = :index)

# output

-1.9013877113318902
```

# See also
- [`Choose`](@ref): the disjunction type

## `compete`


Build a racing-hazard [`Compete`](@ref) node from bare `name => delay`
outcomes: the cause-specific delays race, the first wins, and the winning
probability of each cause is *derived* from the hazards (cause coupled to timing).

Each outcome is `name => delay` (a bare delay, no branch probability). At least
two outcomes are required. To give an explicit fixed probability per outcome (a
mixture where cause is independent of timing) use [`resolve`](@ref) instead.

# Arguments
- `outcomes`: two or more bare `name => delay` pairs, each giving the outcome
  name (a `Symbol`) and its cause-specific delay distribution (no branch
  probability). A single named tuple `(name = delay, …)` is the equivalent
  positional spelling for hand-written outcomes; use Pairs for data-driven or
  computed names.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
probs(node)

# output

(death = 0.5247999998443356, recover = 0.4751999997734858)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling for hand-written outcomes.
node = compete((death = Gamma(2.0, 3.0), recover = Gamma(3.0, 2.0)))
probs(node)

# output

(death = 0.5247999998443356, recover = 0.4751999997734858)
```

# See also
- [`Compete`](@ref): the composer type
- [`resolve`](@ref): the fixed-probability sibling constructor (`(delay, prob)`)
- `Distributions.probs`: the derived per-cause winning probabilities
- [`compose`](@ref): the front-end that nests the node as a branch

## `component_names`


The child names of a composer node, positionally matching
[`node_children`](@ref).

Read from the node's FIRST type parameter by default, which is the layout the
flat-vector codec already requires of any node wanting `flatten`/`unflatten`
support (see [Writing a new composer node](@ref new-composer-node)). A node
declaring its names there — the shape `Sequential`, `Parallel`, `Choose`,
`Compete` and `Resolve` all use — therefore needs no method of its own, and
the node contract is [`node_children`](@ref) and [`node_rebuild`](@ref) alone.

A node holding its names elsewhere defines this explicitly; the default throws
naming the type rather than guessing.

# Arguments
- `node`: the composer node whose child names are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.component_names(compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0))))

# output

(:onset, :report)
```

# See also
- [`node_children`](@ref): the children these name.

## `compose`


Build a nested composer stack from a friendly front-end input.

`compose` lowers a NamedTuple, a Tables.jl table, or a nested matrix to the same
[`Sequential`](@ref) / [`Parallel`](@ref) stack. It is a constructor over the
composers, not a new tree type.

# Arguments
- `input`: the front-end to lower, one of the three forms below.

# Inputs

- `NamedTuple` (named, recursive): a [`Parallel`](@ref) over the named children.
  A child that is itself a `NamedTuple` nests as a `Parallel`, a child that is a
  `Vector` or `Tuple` of distributions nests as a [`Sequential`](@ref), and a
  bare `UnivariateDistribution` is a leaf branch.
- Tables.jl AUTHORING table, with `name` and `dist` columns: a
  [`Parallel`](@ref) over the rows, the column-table equivalent of a flat
  `NamedTuple`. An optional `chain` column folds rows sharing a non-zero group
  id into a [`Sequential`](@ref) branch, and an optional `compete`/`prob`
  column pair folds rows sharing a non-zero `compete` id into a
  [`Resolve`](@ref) node whose `prob` entries are the branch probabilities
  (each in ``[0, 1]`` and summing to one per group). One row per branch, a
  whole distribution per `dist` cell: the shape for writing a tree by hand.
- Tables.jl ROUND-TRIP table, with the `edge`/`param`/`node`/`role`/`value`
  columns [`composed_to_table`](@ref) writes: the inverse of that function, so
  `compose(composed_to_table(d)) == d`. One row per structural atom with
  scalar values, so a parameter can be edited in place (in a `DataFrame`, say)
  and composed back. Only an in-memory round trip is supported, as
  [`composed_to_table`](@ref) documents.
- nested `Matrix` of distributions: rows are [`Parallel`](@ref) branches and the
  columns within a row are [`Sequential`](@ref) steps. This orientation is
  canonical, so a one-column matrix is parallel leaf branches (one row each) and
  a one-row matrix is a [`Parallel`](@ref)-of-one wrapping a [`Sequential`](@ref)
  of the row's columns.

A varargs-pairs spelling, `compose(:a => d1, :b => d2, ...)`, is also
available as a convenience over the NamedTuple form (see the
`compose(pairs::Pair{Symbol}...)` method below); the NamedTuple form above
stays primary.

The two table shapes are told apart by their columns, not by a separate
function, and they are deliberately different because they do different jobs:
the authoring shape puts a whole distribution in a cell, the round-trip shape
one scalar per row. A table carrying both column sets is refused as ambiguous.
Only the round-trip shape is an inverse; the authoring shape has none.

# Contract

`compose` *always* returns a composer, never a bare univariate leaf.
A single branch stays a [`Parallel`](@ref)-of-one and a single step a
one-element [`Sequential`](@ref); the wrapper is never collapsed away.
A bare leaf needs no `compose`: score it directly.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A regular 2x2 grid built three ways, all equal.
nt = (r1 = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],
    r2 = [Gamma(1.0, 1.0), Gamma(3.0, 1.0)])
table = (name = [:a, :b, :c, :d],
    dist = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4),
        Gamma(1.0, 1.0), Gamma(3.0, 1.0)],
    chain = [1, 1, 2, 2])
mat = [Gamma(2.0, 1.0) LogNormal(0.5, 0.4); Gamma(1.0, 1.0) Gamma(3.0, 1.0)]
compose(nt) == compose(table) == compose(mat)

# output

true
```

The three front-ends are chosen to build identical stacks for the same
structure, as the example above shows.

# See also
- [`Sequential`](@ref), [`Parallel`](@ref), [`Resolve`](@ref): the composers


Varargs-pairs spelling of the [`compose`](@ref) NamedTuple front-end.

`compose(:a => d1, :b => d2, ...)` lowers to `compose((a = d1, b = d2, ...))`
and returns exactly the same stack; this is a convenience spelling for
data-driven or computed branch names, and for callers migrating from
CensoredDistributions' pairs-based `compose`. The NamedTuple form stays the
primary spelling (see the FAQ for the migration note).

# Arguments
- `pairs`: one or more `name => dist_or_composer` pairs, `name` a `Symbol`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

compose(:onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)) ==
    compose((onset_admit = Gamma(2.0, 1.0), admit_death = LogNormal(0.5, 0.4)))

# output

true
```

# See also
- [`compose`](@ref): the primary NamedTuple/table/matrix front-end.

## `composed_to_table`


Flatten a composed distribution's full structure into one node/attribute/
parameter table.

`composed_to_table(d)` returns a Tables.jl column table (a
[`_ComposedTable`](@ref) wrapping a `NamedTuple` of equal-length column vectors)
with one row per composer node, per leaf (wrapper) layer, per fixed-structure
attribute, and per scalar free parameter. Columns:

- `edge`: the dotted path of names to the row's node/leaf (e.g. `:onset_admit`),
  or the tag/group for a [`shared`](@ref)/pooled parameter row (see below).
- `param`: the parameter or attribute name; the empty `Symbol` on a `:node`
  row.
- `node`: the TYPE of the owning composer node or leaf layer (e.g.
  `Sequential`, `Gamma`, `Truncated`) — the type object, not its name, so a
  row can be rebuilt by ordinary dispatch with no name-to-type registry. It
  prints as the bare name, and `nameof` gives that name as a `Symbol`.
- `role`: one of `:node`, `:attribute`, `:param`.
- `value`: the current value (a `:param`/`:attribute` row), or `nothing` (a
  `:node` row).
- `support`: the parameter's domain (a `:param` row), else `nothing`.
- `prior`: the attached spec of an [`uncertain`](@ref) parameter (a `:param`
  row) — a distribution, a [`pool`](@ref)`(...)` group, or the
  [`no_prior`](@ref)`()` marker (free, no prior yet) — or `nothing` for a
  fixed parameter.

The parameter-only view (the `role == :param` rows, minus the `node`/`role`
columns) is a filter over this table, not a separate function: `filter(row ->
row.role == :param, Tables.rows(composed_to_table(d)))`. `composed_to_table`
recovers structure a parameter-only view alone cannot: whether two branches
with the same names are the same node kind, whether a leaf carries a wrapper
(`Truncated`, `Censored`, ...), and a wrapper's own fixed attributes (a
`Truncated`'s bounds, a `Choose`'s `selector`). Read parameter structure off
the rows of this table instead of hand-matching names, and write priors back
onto it (edit `prior`, then [`update`](@ref)`(tree, table)`) instead of
hand-matching the tree. Built from [`params`](@ref) (nested, name-keyed
values) plus the edge distributions' support.

A node row's `edge` is always the row's real dotted tree path. A `:param` row's
`edge` is the real path too, *except* for a [`shared`](@ref)`(:tag, ...)` leaf
(keyed by its tag) or a pooled parameter's hyperparameter rows (keyed by its
[`pool`](@ref) group). A shared leaf's params are inventoried once, at the
first occurrence; every later occurrence still gets its own `:node` and
`:attribute` rows at its real path, so the `tag` attribute row is there to
point at the one set of param rows. So a node row and a `:param` row at the
same object can
legitimately disagree on `edge` — do not join the two by `edge` alone; join a
leaf's node rows to its param rows by path prefix instead. A `Resolve`'s own
`branch_probs` param rows are emitted after its children's rows (not
immediately after its own node/attribute rows), so a node's rows are not
generally contiguous in the table.

The composed distribution `d` itself is a Tables.jl source forwarding to this
table (`Tables.columns(d) == Tables.columns(composed_to_table(d))`), so
`DataFrame(tree)` yields the full table; filter its `role` column to `:param`
for the parameter-only projection.

Only an in-memory (DataFrame) round trip is supported: the `node` column holds
types, and a `Varying` leaf's `map` attribute, a `Convolved`/`Difference`
composite's `method` solver and a pooled parameter's [`pool`](@ref) spec are
live objects — none are values a text format (CSV) can carry.

# Arguments
- `d`: the composed distribution to flatten.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = LogNormal(1.5, 0.4),
    admit_death = truncated(Gamma(2.0, 1.0); upper = 10.0)))
tbl = composed_to_table(tree)
tbl.node  # Parallel, LogNormal, Truncated, Gamma, ...

# output

10-element Vector{Any}:
 Parallel
 LogNormal
 LogNormal
 LogNormal
 Truncated
 Truncated
 Truncated
 Gamma
 Gamma
 Gamma
```

# See also
- [`node_attributes`](@ref): the one hook a downstream node or leaf-wrapper
  type defines to control its own rows here.
- [`inner_dist`](@ref): the peel a wrapped leaf's per-layer rows follow.

## `elapsed_between`


Distribution of the elapsed distance between two named events of a chain.

`elapsed_between(chain, from, to)` returns the LAW of the elapsed distance from
event `from` to event `to` on a [`Sequential`](@ref) chain, as an ordinary
univariate distribution: the convolution of the steps strictly between the two
events. `elapsed_between(chain, to)` is the common origin-to-`to` form (the
convolution of the chain prefix up to `to`).

This is the distribution-level counterpart to the sample-level difference of two
event positions, and is deliberately NOT [`difference`](@ref): two events on one
chain descend from a shared origin, so their absolute positions are not
independent and `difference(chain, chain)` would double-count the shared leading
steps. `elapsed_between` convolves only the intervening steps, so it is the
correct same-chain law. The result discretises and composes like any other
univariate component, and recomputes when an upstream step's parameters change.

Only a plain continuous chain (every step a delay leaf or a nested plain chain,
no branching) has a single elapsed-distance law between two of its events; a
chain with a branching step, or a pair whose ordering has no single scalar law,
is rejected with a clear error. An uncertain-leaf chain must be pinned with
[`update`](@ref) first, as the template density is not the marginal.

# Arguments
- `chain`: a [`Sequential`](@ref) chain.
- `from`: the earlier event name (origin-to-`to` form omits it).
- `to`: the later event name.

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:origin_onset => Gamma(2.0, 1.0),
    :onset_admit => LogNormal(0.5, 0.4),
    :admit_exit => Gamma(1.5, 1.0))

# Between two named events: the single intervening step.
law = elapsed_between(chain, :onset, :admit)
rand(law)

# Origin to a named intermediate event: the convolution of the prefix.
law0 = elapsed_between(chain, :admit)
mean(law0)

# output

3.7860384307500734
```

# See also
- `ConvolvedDistributions.convolved`: the chain-step convolution this returns.
- [`event_names`](@ref): the chain's event names, the valid selectors.
- [`difference`](@ref): the difference of two INDEPENDENT observed totals.

## `event`


Fetch a composed distribution's child (event/edge), or descend a name path.

`event(d, path...)` returns the sub-distribution of `d` at the named location: a
single `Symbol` fetches a direct child (a branch of a [`Parallel`](@ref), a step
of a [`Sequential`](@ref), an outcome delay of a [`Resolve`](@ref), or an
alternative of a [`Choose`](@ref)); multiple `Symbol`s, or a single dotted-path
`Symbol` (`:admit_path.admit_death`, as in [`composed_to_table`](@ref)'s `edge`
column), descend the tree one name per step. Throws an `ArgumentError` naming
the valid children if a name along the path is not a child at that level
(mirroring [`update`](@ref)/[`prune`](@ref)/[`splice`](@ref)).

# Arguments
- `d`: the composed distribution to look up a child of (or descend into).
- `path`: one or more edge/event names (`Symbol`s) from `d` down to the target,
  or a single dotted-path `Symbol`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event

tree = compose((admit_path = compose((onset_admit = Gamma(2.0, 1.0),
        admit_death = LogNormal(0.5, 0.4))),
    onset_recover = Gamma(3.0, 1.0)))
event(tree, :onset_recover)
event(tree, :admit_path, :admit_death)

# output

LogNormal distribution
Parameters:
  μ = 0.5
  σ = 0.4
```

# See also
- [`event_names`](@ref): list a node's flat event names
- [`event_tree`](@ref): the nested tree of event names

## `event_convolutions`

Push a series through a composed tree: one ComposableRecurrences
`Convolution` per output event.

`event_convolutions(tree; lags, width = 1)` compiles `tree` into a
`NamedTuple` of `ComposableRecurrences.Convolution` operators keyed by the
tree's non-origin [`event_names`](@ref).
Applying each to an input series gives the expected series at that event,
`map(op -> op(x), event_convolutions(tree; lags))`.
It needs ComposableRecurrences loaded; continuous leaves also need
CensoredDistributions, which ComposableRecurrences uses to censor them.

Each event's kernel is the chain of delays from the root origin to it,
as a ComposableRecurrences tuple chain, so each link is censored on the lag
grid and the links are convolved:

  - a [`Sequential`](@ref) step extends the chain;
  - a [`Parallel`](@ref) branch starts from the chain to the branch origin;
  - a [`Resolve`](@ref) outcome adds a one-element link `[p]` that scales the
    chain by the outcome probability; a [`NoEvent`](@ref) outcome has no
    event, and its mass is left out rather than renormalised;
  - a [`Compete`](@ref) cause adds its cause-resolved (defective) delay.

This is the per-link model.
To censor a chain's collapsed total once instead, use
`ComposableRecurrences.delay_masses(observed_distribution(chain), lags)`, or
[`elapsed_between`](@ref) for an intermediate event.
A tree is also a ComposableRecurrences delay with a single output:
`ComposableRecurrences.delay_masses(tree, lags)` is the kernel of its
terminal event (summed over one_of outcomes; intermediate events are not
included), so `Convolution(tree; lags)` and `Recurrence(tree; lags)` take it.

A tree with an uncertain or varying leaf is rejected: pin it with
[`update`](@ref) or resolve it with [`instantiate`](@ref) first (per time,
inside a `ComposableRecurrences.TimeVarying`).
A [`Choose`](@ref), a `Compete` whose cause is itself a tree, and a chain step
after a `Parallel` or one_of node are rejected too.

# Arguments
- `tree`: a composed distribution from [`compose`](@ref).

# Keyword Arguments
- `lags`: the number of lags in each kernel, from lag 0.
- `width`: the width of a lag in the delays' own unit; `1` by default.

# Examples
```julia
using ComposedDistributions, ComposableRecurrences, CensoredDistributions
using Distributions

chain = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
ops = event_convolutions(chain; lags = 10)
infections = [0.0, 1.0, 3.0, 6.0, 8.0, 5.0, 2.0, 1.0, 0.0, 0.0]
map(op -> op(infections), ops)  # (admit = [...], death = [...])
```

# See also
- [`observed_distribution`](@ref): the collapsed total of a chain.
- [`event_names`](@ref): the event names the result is keyed by.

## `event_increments`

Invert [`event_times`](@ref): convert a record of absolute positions back into
the per-step increments the scorer (`logpdf`) consumes.

`event_increments(d, event_times(d, record)) == record`. Pass a `Vector` of
records for a batch.

# Arguments
- `d`: the composed tree (a `Sequential` or `Parallel`) the record was drawn
  from; a bare leaf or one_of node errors, having no per-step chain.
- `record`: a single record (`NamedTuple`) of absolute positions, or a `Vector`
  of such records for a batch.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(:a => LogNormal(0.5, 0.4), :b => Gamma(2.0, 1.0))
event_increments(tree, (a = 1.0, b = 3.0))

# output

(a = 1.0, b = 2.0)
```

# See also
- [`event_times`](@ref): the forward transform.

## `event_names`


The *flat* event names of a composed distribution.

`event_names(d)` returns the tuple of event names in flat depth-first order:
the root origin event followed by one target event per leaf edge.
An inner composer's events are exposed, so `compose((path = [a, b],))` lists the
inner `(:onset, ...)` events rather than just the `(:path,)` edge. Event names
are derived from the edge names (an edge `:onset_admit` gives origin `:onset` and
target `:admit`); a positional default edge contributes `:event_i`. These event
names key a data row, distinct from the nested edge/child structure of
[`event_tree`](@ref) (whose first level is the top-level child names).

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = LogNormal(1.5, 0.4),
    admit_death = Gamma(2.0, 1.0)))
event_names(tree)

# output

(:onset, :admit, :death)
```

# See also
- [`event_tree`](@ref): the *nested* tree of event names
- [`event`](@ref): fetch a child or subtree by name path
- [`composed_to_table`](@ref): the flat structural table

## `event_record`

Convert a drawn record of per-step values into an event-time record.

The result is keyed by [`event_names`](@ref): the origin at `origin` and each
later event at its absolute time. It is the record shape that
`logpdf(chain, record)` scores by event time, where an event may also be
`missing` or given as a window `<event>_lower`/`<event>_upper`.

A chain ending in a [`Resolve`](@ref) or [`Compete`](@ref) node draws a nested
record for that node; each of its outcomes becomes an event, at its time if it
occurred and `missing` otherwise.

# Arguments
- `d`: the chain (`Sequential` of leaf delays, optionally ending in a
  `Resolve` or `Compete`) the draw came from.
- `draw`: a drawn record of per-step values, as `rand(d)` returns.

# Keyword arguments
- `origin`: the time of the chain's first event (default `0.0`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:onset_admit => Gamma(2.0, 1.0), :admit_death => Gamma(1.0, 1.0))
event_record(chain, (onset_admit = 2.5, admit_death = 1.0))

# output

(onset = 0.0, admit = 2.5, death = 3.5)
```

# See also
- [`event_times`](@ref): absolute times keyed by step.

## `event_times`

Convert a drawn record of per-step increments into absolute positions measured
from the composed tree's origin.

A draw from `d` (`rand(d)`) records each event as an increment from its
predecessor. `event_times` accumulates these into absolute positions: chain
steps sum along the chain, parallel branches each measure from the shared
origin, and a resolved/racing node reports the position of the outcome that
fired. The result is keyed exactly like the input record and stays in unitless
distance from the origin. [`event_increments`](@ref) is the inverse.

Pass a `Vector` of records for a batch; each row is transformed independently.

# Arguments
- `d`: the composed tree (a `Sequential` or `Parallel`) the record was drawn
  from; a bare leaf or one_of node errors, having no per-step chain.
- `record`: a single drawn record (`NamedTuple`) of per-step increments, or a
  `Vector` of such records for a batch.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    path = sequential(:step_a => LogNormal(0.5, 0.4),
        :step_b => Gamma(2.0, 1.0)),
    side = Gamma(1.5, 1.0)))
event_times(tree, (path_step_a = 1.0, path_step_b = 2.0, side = 3.0))

# output

(path_step_a = 1.0, path_step_b = 3.0, side = 3.0)
```

# See also
- [`event_increments`](@ref): the inverse transform.
- [`event_names`](@ref): the flat event layout this reuses.

## `event_tree`


The *nested* tree of event names of a composed distribution.

`event_tree(d)` returns the event-name structure as data: a nested `NamedTuple`
keyed by child name down to the leaves, mirroring the tree. Its first level is
the top-level child names; a
[`Sequential`](@ref)/[`Parallel`](@ref)/[`Choose`](@ref) child recurses to its
own nested NamedTuple, a [`Resolve`](@ref) child to its outcome names, and a
leaf to its own name. Pair with [`event_names`](@ref) for the *flat* per-event
layout that matches `rand`/`mean`/`var`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((admit_path = compose((onset_admit = Gamma(2.0, 1.0),
        admit_death = LogNormal(0.5, 0.4))),
    onset_recover = Gamma(3.0, 1.0)))
event_tree(tree)

# output

(admit_path = (onset_admit = :onset_admit, admit_death = :admit_death), onset_recover = :onset_recover)
```

# See also
- [`event_names`](@ref): the *flat* per-event names
- [`event`](@ref): fetch a child or subtree by name path

## `extra_leaf_params`

The extra, modifier-owned parameters of a leaf, keyed by name.

A `NamedTuple` mapping each extra-parameter name to a `(value, support)`
`NamedTuple`: `value` is the parameter's current value and `support` the
`(lower, upper)` bounds a default prior is derived from. The default (a plain
leaf, no extras) is the empty `NamedTuple` `(;)`, and a `Truncated` peels to its
untruncated inner delay. A modifier layer that owns a free parameter which is
not one of the inner delay's native parameters plugs in by defining this on its
own wrapper type. The thinning factor of `thin(d, p)` (ModifiedDistributions'
`ThinOp`) is the first instance: it reports `(thin = (value = p, support =
(0.0, 1.0)),)`, at which point [`composed_to_table`](@ref) surfaces a `:thin`
row and [`update`](@ref) round-trips it.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.extra_leaf_params(Gamma(2.0, 1.0))

# output

NamedTuple()
```

# See also
- [`set_extra_leaf_params`](@ref): the setter dual that rebuilds the leaf.
- [`leaf_param_names`](@ref): appends the extra names after the native ones.

## `flat_dimension`


The estimated parameter dimension of a composed distribution.

`flat_dimension(d)` is the number of scalar estimated parameters: the count of
[`uncertain`](@ref) specs across the tree, i.e. the [`composed_to_table`](@ref)
`:param` rows whose `prior` column carries a spec. A fixed (non-uncertain) leaf
contributes nothing, so a tree with no uncertain leaves has flat dimension 0.
It is the
length of the flat vector [`flatten`](@ref) produces and [`unflatten`](@ref)
consumes. Read straight off the same compile-time layout walk `unflatten` uses
(a literal count baked in at generation time), so it cannot drift from the
codec.

# Arguments
- `d`: a composed distribution.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    onset_admit = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
# Public but not exported; reach it by the qualified name. Only onset_admit's
# alpha is uncertain, so the dimension is 1.
ComposedDistributions.flat_dimension(tree)

# output

1
```

# See also
- [`flatten`](@ref), [`unflatten`](@ref): the flat <-> nested codec.

## `flatten`


Flatten a nested parameter `NamedTuple` to the estimated flat vector.

`flatten(d, nt)` reads `nt` (keyed like [`params`](@ref)`(d)`, the shape
[`update`](@ref) consumes) at each estimated [`composed_to_table`](@ref)
`:param` row (an [`uncertain`](@ref) spec's parameter) and returns those
values as a `Vector`, in table order restricted to the spec'd rows. A fixed
parameter is not read. It is the inverse of [`unflatten`](@ref): `flatten(d,
unflatten(d, x)) == x`.

Shares the same compile-time layout walk `unflatten` uses (a thin generated
view over it), so the two cannot drift apart.

# Arguments
- `d`: the composed distribution whose table fixes the order.
- `nt`: a nested parameter `NamedTuple` keyed like `params(d)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    onset_admit = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
# The estimated vector is 1-long (onset_admit.alpha); round-trip it.
# Public but not exported; reach the codec by the qualified name.
nt = ComposedDistributions.unflatten(tree, [2.0])
ComposedDistributions.flatten(tree, nt)

# output

1-element Vector{Float64}:
 2.0
```

# See also
- [`unflatten`](@ref): the inverse, flat vector -> nested NamedTuple.
- [`flat_dimension`](@ref): the estimated length.

## `free_leaf`


Innermost free delay of a (possibly wrapped) leaf.

The base identity contract: a plain leaf is its own free leaf, and a wrapper
peels one [`inner_dist`](@ref) layer at a time to the inner free delay. A
wrapper type (censoring in CensoredDistributions, the modifiers in
ModifiedDistributions) defines [`inner_dist`](@ref) on its own type and the
peel follows automatically. Pair with [`rewrap_leaf`](@ref), which rebuilds
the same wrapper around a new inner delay.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to peel.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.free_leaf(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`rewrap_leaf`](@ref): the inverse rebuild.
- [`inner_dist`](@ref): the single-layer peel hook this recurses through.

## `from_event`


Time a delay from a named earlier event of the same record.

`from_event(name, d)` is a leaf whose event happens `d` after the event `name`,
which is drawn and scored once.
Use it when two laws on different clocks meet in one case, for example a race
between a delay from onset and a delay from the root.
The anchor is an event name, as [`event_names`](@ref) lists them, drawn before
the leaf: an earlier sibling or step, or an event on the path to the leaf.
A leaf edge names its event with a split name, so `infection_onset` ends at
the event `onset`.

`rand` of the whole tree draws the anchor first and times the leaf from it, so
a race picks its winner on one clock.
An event-keyed record scores the leaf from the anchor's time; the anchor and
the leaf's own origin must be observed exactly.
A windowed or missing anchor, a step-keyed record and the leaf's marginal
`logpdf` throw an error.
An `Uncertain` delay stays uncertain: the wrapper goes inside it.

# Arguments
- `name`: the anchor event.
- `d`: the delay from the anchor.

# Examples
```jldoctest
using ComposedDistributions, Distributions

case = compose((
    infection_onset = LogNormal(1.5, 0.5),
    isolation = compete(
        :self => from_event(:onset, Exponential(2.0)),
        :traced => Gamma(4.0, 2.0),
    ),
))
record = (infection = 0.0, onset = 4.0, self = 5.0, traced = missing)
isfinite(logpdf(case, record))

# output

true
```

See also: [`FromEvent`](@ref)

## `from_table`


Rebuild a tree component from its [`composed_to_table`](@ref) rows.

One generic, three arities — two, three and four arguments for a leaf, a
wrapper layer and a node — dispatched on the type the table's `node` column
carries (there is no instance yet — that is the point). The arity is the
role, so the three methods can never collide, and a downstream method cannot
introduce a dispatch ambiguity:

- `from_table(T, values::NamedTuple)` rebuilds a **leaf** from its
  parameter values, keyed as [`leaf_param_names`](@ref) reports them. Defaults
  to `T(values...)`, right for any Distributions.jl family whose `params` are
  its constructor arguments — a leaf still costs zero methods. The default
  checks the rebuilt leaf reports back the coordinates it was given and throws
  naming this function if not, so a moment-parameterised family gets an error
  rather than a silently different distribution.
- `from_table(T, inner, attrs)` re-applies a **leaf-wrapper layer** around an
  already-rebuilt inner distribution, from its `:attribute` rows. No default —
  a wrapper's fixed structure is its own — so an unknown wrapper throws naming
  itself and this function. The built-ins (`Truncated`, `Censored`,
  [`Shared`](@ref), [`Varying`](@ref)) have methods; an [`uncertain`](@ref)
  layer needs none, its specs riding the `prior` column through
  [`update`](@ref).
- `from_table(T, names::Tuple, children::Tuple, attrs)` rebuilds a **composer
  node** around its rebuilt children. Defaults to `T(children, names)`, the
  shape [`Sequential`](@ref)/[`Parallel`](@ref) and the documented third-party
  pattern use — a node following the two-method contract needs nothing here.

Each arity is the type-dispatched counterpart of an instance hook —
[`rebuild_leaf`](@ref), [`inner_dist`](@ref)'s peel, and
[`node_rebuild`](@ref) — and dispatching on the type is what lets the round
trip work with no name-to-type registry anywhere.

A leaf's rows list its own parameters, then any extra parameters a wrapper
layer owns ([`extra_leaf_params`](@ref)), all on the leaf's node. The reader
takes the longest leading run of values the leaf arity accepts and hands the
rest to the wrapper stack, so a custom leaf method must reject parameter names
it does not know rather than ignore them.

# Arguments
- `T`: the component's type, as carried by the table's `node` column.
- the middle arguments select the arity, as above.
- `attrs` (wrapper and node arities): the [`node_attributes`](@ref) entries
  recovered from the component's `:attribute` rows. A leaf family has none —
  a leaf carrying fixed structure of its own is a wrapper layer, and the
  parser says so rather than dropping the rows.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.from_table(Gamma, (alpha = 2.0, theta = 1.0))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.from_table(
    Truncated, Gamma(2.0, 1.0), (lower = nothing, upper = 10.0))

# output

Truncated Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
Truncation:
  upper = 10.0
```

```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.from_table(
    Sequential, (:onset, :admit), (Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (;))

# output

Sequential (2 steps)
├─ onset: Gamma(2.0, 1.0)
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`composed_to_table`](@ref): the table this reads.
- [`compose`](@ref): the front end that drives it.

## `has_uncertain`


Whether a composed distribution still contains an [`Uncertain`](@ref) leaf.

An `Uncertain` leaf refuses to be scored until it is collapsed with
[`update`](@ref)`(tree, params)`, while `quantile` and the moments report the
template's central values rather than the marginal. Check a tree with this
predicate before summarising it or handing it to a fit:

```julia
collapsed = update(tree, fitted_params)
@assert !has_uncertain(collapsed)   # catch a forgotten update before scoring
logpdf(collapsed, x)
```

`has_uncertain` walks the tree (through `Sequential`/`Parallel`/`Choose`/the
one_of composers, and through wrapper leaves via the `uncertain_specs` routing
hook so a `shared`/modifier-wrapped uncertain leaf is still seen) and returns
`true` as soon as any leaf carries a spec; a fully collapsed tree returns
`false`.

# Arguments
- `d`: the composed distribution, node, or leaf to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
tree = compose((onset_admit = u, admit_death = LogNormal(0.5, 0.4)))
has_uncertain(tree)   # an uncertain leaf remains

collapsed = update(tree, (onset_admit = (alpha = 3.0, theta = 1.5),
    admit_death = (mu = 0.7, sigma = 0.5)))
has_uncertain(collapsed)   # resolved: false

# output

false
```

# See also
- [`Uncertain`](@ref), [`uncertain`](@ref): the leaf and its constructor.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.
- [`has_varying`](@ref): the same guard for the observed (varying) case.

## `has_varying`


Whether a composed distribution still contains an un-resolved [`Varying`](@ref) leaf.

A `Varying` leaf delegates every `Distributions` method to its `reference` until
the tree is resolved with [`instantiate`](@ref)`(tree, ctx)`, so scoring or
sampling a raw tree that still holds a `Varying` leaf silently uses the reference
(e.g. the `t = 0` delay) instead of the per-record value — a silent wrong answer,
not an error. Guard a scoring/sampling call in a fitting loop with this predicate:

```julia
resolved = instantiate(tree, Context(time = t))
@assert !has_varying(resolved)   # catch a forgotten instantiate before scoring
logpdf(resolved, x)
```

`has_varying` walks the tree and returns `true` as soon as any leaf is a
`Varying`; a fully stationary or fully-`instantiate`d tree returns `false`.

# Arguments
- `d`: the composed distribution, node, or leaf to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
has_varying(tree)                                    # a varying leaf remains
has_varying(instantiate(tree, Context(time = 5.0)))  # resolved: false

# output

false
```

# See also
- [`instantiate`](@ref): resolve every varying leaf against a context.
- [`Varying`](@ref): the context-indexed leaf.
- [`has_uncertain`](@ref): the same guard for the latent (uncertain) case.

## `inner_dist`


The next inner distribution layer of a (possibly wrapped) leaf.

The single peel hook the read-through leaf-wrapper hooks recurse through:
a wrapper type (censoring in CensoredDistributions, the modifiers in
ModifiedDistributions, or ComposedDistributions' own `Truncated`/`Shared`/
`Uncertain`/`Varying`) defines ONE method here returning its inner
distribution, and every read-through hook (`free_leaf`, `uncertain_specs`,
`extra_leaf_params`, `shared_tag`) that simply forwards through the wrapper
gets that forwarding for free. A plain leaf's inner is itself — the base
identity is the terminal that stops the peel.

The peel stops when `inner_dist` returns a value of the leaf's own type, so a
wrapper's inner must have a different type from the wrapper. A wrapper that
stores its inner distribution in a field typed by its own type parameter (as
every built-in wrapper does) meets this. A wrapper with an abstractly typed
field would stop the peel early when nested inside itself;
`TestUtils.test_leaf_protocol_completeness` checks for that case.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.inner_dist(Gamma(2.0, 1.0)) === Gamma(2.0, 1.0)
ComposedDistributions.inner_dist(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`free_leaf`](@ref): reach the innermost free delay via this hook.
- [`rewrap_leaf`](@ref): the inverse rebuild.

## `inspect`


Print a composed distribution's full nested detail.

`inspect(io, d)` walks the same tree as `show` but prints each leaf's full
`text/plain` representation (every field), so it is the opt-in companion to
the compact structural `show`. A composer node prints its header and
recurses; a leaf prints its detailed representation indented under its name.
Writes to `io` (default `stdout`) and returns nothing.

# Arguments
- `io`: the IO stream to print to (default `stdout`).
- `d`: the composed distribution (or bare leaf) to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: inspect

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
inspect(tree)

# output

Parallel (2 branches)
├─ onset_admit:
│  Gamma distribution
│  Parameters:
│    α = 2.0
│    θ = 1.0
└─ admit_death:
   LogNormal distribution
   Parameters:
     μ = 0.5
     σ = 0.4
```

# See also
- [`event_tree`](@ref): the nested tree of event names
- [`composed_to_table`](@ref): the flat structural inventory

## `instantiate`


Resolve a composed tree (or a leaf) against a [`Context`](@ref).

`instantiate(d, ctx)` walks a composed distribution and returns the same tree
with every [`Varying`](@ref) leaf replaced by its distribution at the context's
covariate; a fixed leaf is returned unchanged (the identity default), so a
stationary tree is untouched and passing `nothing` is always a no-op. The result
is a fully concrete composer that scores, samples and convolves exactly as a
hand-built stationary tree would — non-stationarity is resolved here, before
those steps, so the convolution / renewal layer receives a concrete kernel per
context.

# Arguments
- `d`: a composer, a leaf, or a `Varying` leaf.
- `ctx`: a [`Context`](@ref) of covariates, or `nothing` (a no-op).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event

chain = sequential(:onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    :admit_death => LogNormal(0.5, 0.4))
at_day5 = instantiate(chain, Context(time = 5.0))  # concrete, stationary chain
event(at_day5, :onset_admit)                       # the step's law at t = 5

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.5
```

# See also
- [`Varying`](@ref), [`Context`](@ref): the leaf and the covariate bag.
- [`observed_distribution`](@ref): collapse the resolved chain to its kernel.

## `is_composable`


Whether a value is admissible as a composer child.

A leaf must *implement* the univariate `Distributions` interface (`params`,
`logpdf`, `rand`, `minimum`, `maximum`) but need not *subtype*
`UnivariateDistribution`, so this is a blacklist rather than a whitelist: only
the shapes the [`compose`](@ref) front ends already spend on something else are
rejected, and any other object composes with no method defined here. A `Real`
is a one_of branch probability, a `Tuple`/`AbstractVector` is a chain to lower
and a `NamedTuple` a subtree to recurse, a `Pair` is an unsplatted outcome, a
`Symbol`/`AbstractString` is a label, a `Type` is a distribution left
unconstructed and a `Function` a [`varying`](@ref) body left unwrapped.

A leaf that genuinely has one of those shapes — a leaf that subtypes `Number`,
say — opts back in with a single method, which is the only registration a leaf
ever needs:

    ComposedDistributions.is_composable(::MyNumberLeaf) = true

# Arguments
- `x`: the candidate child (a leaf, a composer node, or neither).

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.is_composable(Gamma(2.0, 1.0))

# output

true
```

```jldoctest
using ComposedDistributions, Distributions

# A branch probability is not a delay.
ComposedDistributions.is_composable(0.5)

# output

false
```

# See also
- [`value_support`](@ref): the matching type-domain leaf hook.
- [`compose`](@ref): the front end whose children this gates.

## `leaf_ctor`


The constructor that rebuilds a leaf's free delay from a positional tuple of
parameter values, in [`leaf_param_names`](@ref) order (excluding any trailing
[`extra_leaf_params`](@ref), which `_update_leaf` splits off and re-attaches
around the rebuild).

The base identity returns the inner delay's type constructor, which is right
for a Distributions.jl family whose `params` are its constructor arguments.

A leaf type whose free parameters are not its native constructor arguments
needs a different rebuild. [`rebuild_leaf`](@ref) is the extension point for
that — an ordinary method taking the leaf and the value tuple, with no
constructor-identity contract to keep — and should be overridden first. Only
override `leaf_ctor` itself when the constructor value is also needed on its
own, e.g. as half of a tied group's identity (see [`leaf_signature`](@ref)).

# Arguments
- `leaf`: the leaf whose free delay is rebuilt.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ctor = ComposedDistributions.leaf_ctor(Gamma(2.0, 1.0))
ctor(3.0, 1.5)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# See also
- [`rebuild_leaf`](@ref): the value-tuple rebuild `_update_leaf` actually
  calls; override this first for a non-native leaf.
- [`leaf_signature`](@ref): the tie-identity pairing this constructor feeds.
- [`free_leaf`](@ref): peel to the inner free delay.
- [`rewrap_leaf`](@ref): re-apply the fixed structure around a rebuilt delay.

## `leaf_detail_lines`


Per-leaf `inspect` detail lines for a (possibly wrapped) leaf.

The leaf-detail extension point [`inspect`](@ref) reads through
`_inspect_leaf`: the generic method returns the leaf's full `text/plain` show,
split into lines so a multi-line struct dump stays aligned under its tree
prefix. A leaf-wrapper type (censoring in CensoredDistributions, the modifiers
in ModifiedDistributions) adds its own method dispatching on its own type, to
surface the inner free delay's detail instead of the wrapper's raw struct
dump. Pair with [`uncertain_specs`](@ref), the sibling extension hook for the
`prior` column.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to render.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_detail_lines(Gamma(2.0, 1.0))

# output

4-element Vector{SubString{String}}:
 "Gamma distribution"
 "Parameters:"
 "  α = 2.0"
 "  θ = 1.0"
```

# See also
- [`free_leaf`](@ref), [`rewrap_leaf`](@ref): the sibling leaf-wrapper hooks.
- [`inspect`](@ref): the tree-printing entry point this feeds.

## `leaf_mean`

Mean of a (possibly wrapped) leaf, seen through its fixed wrapper structure.

The default is that of the inner free delay (`mean(free_leaf(leaf))`): a plain
leaf is its own free leaf, a `Convolved` free-leafs to itself and reuses its
additive `mean`, and an `Uncertain` leaf free-leafs to its template (so a tree
containing one reports the template moment; guard with [`has_uncertain`](@ref)
first if that matters). A wrapper whose fixed structure changes the moment
(`Truncated`, `Distributions.Censored`, or a modifier's `Affine` scale/shift)
overrides this to report its own analytic moment instead of the untransformed
inner one when Distributions.jl provides one — peeling past a moment-changing
layer to its `free_leaf` silently reports the wrong number (peeling
`truncated(Normal(0, 1); lower = 0.0)` gives `0.0`, the untruncated `Normal`
mean, against a true truncated mean of `0.7979`).

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose mean is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_mean(Gamma(2.0, 1.0))

# output

2.0
```

# See also
- [`leaf_var`](@ref): the matching per-leaf variance.

## `leaf_param_names`

The estimable parameter names of a (possibly wrapped) leaf.

The inner free delay's `param_names`, padding with positional fallbacks
(`:param_1`, ...) so every value has a label even when the leaf's fields don't
line up 1:1 with its `params`, then the names of any
[`extra_leaf_params`](@ref) appended in order. A censored or modified leaf
delegates to its free delay (`free_leaf`), so the fixed wrapper structure
never appears, while a thinning modifier's `:thin` factor rides the trailing
extra-parameter slot. These names are the coordinates
[`composed_to_table`](@ref) and [`uncertain`](@ref) key on.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose parameter names are
  read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`extra_leaf_params`](@ref): the extra names appended after the native ones.

## `leaf_signature`


The `(constructor, parameter-names)` signature [`tie`](@ref) groups leaves by:
tied leaves become one free parameter, so they must share a rebuild and a
parameter structure. The default pairs [`leaf_ctor`](@ref) with
[`leaf_param_names`](@ref), peeling one [`free_leaf`](@ref) layer at a time so
the constructor half is read from the inner leaf's own signature (honouring an
override there) while the parameter-names half stays the outer leaf's
[`leaf_param_names`](@ref) — a wrapper's own name set, including any
[`extra_leaf_params`](@ref) it adds, which a naive full peel would drop.

An override must return an **egal-stable** value: two structurally identical
leaves must return `==`-equal signatures, since a tie compares them. In
particular a constructor closing over a runtime *value* is not egal-stable —
two structurally identical leaves would build two different, unequal,
closures — and would make `tie` wrongly reject two compatible leaves. A
callable closing over a type parameter is egal-stable; prefer a callable
struct over an anonymous closure when a signature needs to carry one. A leaf
that overrides [`rebuild_leaf`](@ref) instead of `leaf_ctor` usually overrides
this too, pairing the leaf's family (a type or a callable struct) with its
parameter names.

# Arguments
- `leaf`: the leaf whose tie-identity signature is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_signature(Gamma(2.0, 1.0))

# output

(Gamma, (:alpha, :theta))
```

# See also
- [`leaf_ctor`](@ref), [`rebuild_leaf`](@ref): the reconstruction hooks a
  non-native leaf's signature is built from, or replaces.
- [`tie`](@ref): the leaf-grouping verb keyed on this signature.

## `leaf_var`

Variance of a (possibly wrapped) leaf, seen through its fixed wrapper structure.

The variance dual of [`leaf_mean`](@ref): the inner free delay's variance by
default (`var(free_leaf(leaf))`), overridden for `Truncated`/`Censored` (and by
a modifier whose transform changes the moment, such as an `Affine`) to report
the wrapper's own variance rather than the untransformed inner one, when
Distributions.jl provides one (see [`leaf_mean`](@ref)'s docstring for the
fallback rule).

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose variance is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.leaf_var(Gamma(2.0, 1.0))

# output

2.0
```

# See also
- [`leaf_mean`](@ref): the matching per-leaf mean.

## `missing_covariates`


The covariate names [`required_covariates`](@ref)`(d)` lists that a
[`Context`](@ref) does not carry.

`missing_covariates(d, ctx)` returns the (possibly empty) vector of covariate
names required by `d` but absent from `ctx`, so a caller can validate a data
source up front — confirming every needed covariate column is present before
the first [`instantiate`](@ref) — rather than discovering a gap reactively,
one covariate at a time, mid-resolution.

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.
- `ctx`: the [`Context`](@ref) to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
missing_covariates(tree, Context(region = "a"))
missing_covariates(tree, Context(time = 4.0))

# output

Symbol[]
```

# See also
- [`required_covariates`](@ref): the full set this checks against.
- [`instantiate`](@ref): resolve a tree once its covariates are all present.

## `named_value_vector`


The positional value vector of a `Sequential` or `Parallel` composer from a
labelled draw.

Matches the fields of `x` to the composer's value layout by name, so the
fields may come in any order, and returns a `Vector{Union{Missing, Float64}}`
in the order the composer's positional `logpdf` expects. A `missing` field
passes through unchanged. A field that is not a value of the composer, or a
value with no field, is an `ArgumentError`.

# Arguments
- `d`: the `Sequential` or `Parallel` composer.
- `x`: a labelled draw, as `rand(d)` returns.

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:a_b => Gamma(2.0, 1.0), :b_c => Gamma(1.0, 1.0))
ComposedDistributions.named_value_vector(chain, (b_c = 1.0, a_b = 2.5))

# output

2-element Vector{Union{Missing, Float64}}:
 2.5
 1.0
```

## `no_prior`


Mark a parameter estimated, with no prior chosen yet.

`no_prior()` builds the [`NoPrior`](@ref) marker: a spec value wherever
[`uncertain`](@ref)/[`update`](@ref) accept one, saying a parameter is free
without choosing its prior. `uncertain(tree)` (bare) applies it to every
currently-fixed free parameter; write it explicitly to mark just one.

# Examples
```jldoctest
using ComposedDistributions, Distributions

uncertain(Gamma(2.0, 1.0); alpha = no_prior())

# output

Uncertain distribution
Parameters:
  template = Gamma(2.0, 1.0)
  specs    = (alpha = no_prior(),)
```

# See also
- [`NoPrior`](@ref): the marker type.
- [`uncertain`](@ref): attaches it (or a real prior) as a spec.

## `node_attributes`


A node or leaf (wrapper) layer's own fixed-structure attributes, for the
`:attribute` rows of [`composed_to_table`](@ref).

Returns a `NamedTuple` of name-value pairs that are fixed structure, not free
parameters (a `Truncated`'s bounds, a `Choose`'s `selector`, a `Shared`'s
tag): each entry becomes one `:attribute` row at the node's edge. The default
is the empty `NamedTuple` `(;)` (no attributes), which is right for a leaf
family whose parameters are already fully covered by the `:param` rows. A
node or leaf-wrapper type with fixed, non-parameter structure overrides this
on its own type.

This is the only node-emission method a downstream type supplies. A row's
structural label is the type itself, and a wrapped leaf's layers are peeled
through [`inner_dist`](@ref), so neither needs a method of its own.

# Arguments
- `x`: the composer node or (possibly wrapped) leaf layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.node_attributes(Gamma(2.0, 1.0))
ComposedDistributions.node_attributes(truncated(Gamma(2.0, 1.0); upper = 10.0))

# output

(lower = nothing, upper = 10.0)
```

# See also
- [`composed_to_table`](@ref): the table this feeds.
- [`inner_dist`](@ref): the peel a wrapper layer's own rows follow.

## `node_children`


The children of a composer node, positionally matching its names.

`node_children(node)` returns the `Tuple` of `node`'s children (steps,
branches, outcome delays or alternatives), in the same order as
[`component_names`](@ref)`(node)`. Part of the public node-extension
contract, alongside [`node_rebuild`](@ref); see
[Writing a new composer node](@ref new-composer-node). Required from every
composer node: only the node's own type knows which field holds them (a leaf
has no children, so it needs no method — every leaf's flat width is its own
free-parameter count, read from [`params`](@ref) instead). The built-ins each
hold their children in a differently-named field (`.components`, `.delays`,
`.alternatives`), which is exactly what this accessor is for: one uniform
name over that variation.

Defining it also gets [`has_varying`](@ref) and [`has_uncertain`](@ref) for
free: both walk a node generically as `any(f, node_children(node))`,
dispatching on the public `AbstractComposedDistribution` root rather than a
closed list of the built-in types, so a third-party node needs no
registration to answer either predicate.

# Arguments
- `node`: the composer node whose children are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.node_children(node)

# output

(Gamma(2.0, 1.0), Gamma(1.5, 1.0))
```

# See also
- [`node_rebuild`](@ref): the matching rebuild verb.
- [`component_names`](@ref): the matching names.
- [`has_varying`](@ref), [`has_uncertain`](@ref): the two generic walks built
  on this accessor.

## `node_rebuild`


Rebuild a composer node around a new children tuple.

`node_rebuild(node, children)` returns a node of the same type and own fixed
structure (a `Choose`'s `selector`, a `Resolve`'s branch probabilities) as
`node`, with its children replaced by `children` (in the same order as
[`component_names`](@ref)`(node)`). Part of the public node-extension
contract, alongside [`node_children`](@ref); see
[Writing a new composer node](@ref new-composer-node). Required from every
composer node: only the node's own constructor knows how to put a new set of
children back together (a leaf recurses no further, so it needs no method).

# Arguments
- `node`: the composer node to rebuild.
- `children`: a `Tuple` of replacement children, one per
  [`component_names`](@ref)`(node)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compose((onset = Gamma(2.0, 1.0), report = Gamma(1.5, 1.0)))
ComposedDistributions.node_rebuild(node, (LogNormal(0.5, 0.4), Gamma(1.5, 1.0)))

# output

Parallel (2 branches)
├─ onset: LogNormal(0.5, 0.4)
└─ report: Gamma(1.5, 1.0)
```

# See also
- [`node_children`](@ref): the matching read accessor.

## `observed_distribution`


The univariate scalar a downstream observation observes for a composer.

An observation model observes one quantity, so lowering a composer first reduces
it to that quantity:

- a `Convolved` or [`Resolve`](@ref) is already univariate (the
  observed sum, resp. the marginal time-to-resolution) and is returned
  unchanged;
- a [`Sequential`](@ref) chain's observed quantity is the total elapsed time
  from origin to the terminal event, the convolution of its steps, returned as
  a `Convolved`.

A [`Parallel`](@ref) has several independent endpoints and so no single observed
scalar; it is not lowered here.

# Examples
```jldoctest
using ComposedDistributions, Distributions

seq = Sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
od = observed_distribution(seq)
nameof(typeof(od)), length(od.components)

# output

(:Convolved, 2)
```

# See also
- `convolved`: the chain-step convolution

## `occurrence_probability`


The probability that an outcome occurs for a fixed-probability
[`Resolve`](@ref) node.

Each branch is taken with its probability, and its outcome then occurs with
its delay's own occurrence probability: zero for a [`NoEvent`](@ref), below
one for a defective delay (such as a gated one), and one otherwise. The node's
occurrence probability is the sum of those products.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(1.5, 1.0), 0.3), :recover => NoEvent())
occurrence_probability(node)

# output

0.3
```

See also: `Distributions.probs`


The probability that any (non-no-event) outcome occurs for a one_of node.

For a racing-hazard [`Compete`](@ref) node it is `1 - ∏_k (1 - p_k)`, where
`p_k` is each cause's own `occurrence_probability`: one when every cause is
proper, below one when every cause can fail to fire. It equals the sum of the
per-cause split `Distributions.probs` returns, computed exactly rather than by
quadrature. For a fixed-probability [`Resolve`](@ref) node it is one minus the
no-event branch mass.

# Arguments
- `c`: the [`Compete`](@ref) node whose any-event probability to read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
occurrence_probability(node)

# output

1.0
```

# See also
- `Distributions.probs`: the per-outcome winning split.

## `outcome_time`


The law of a one-of node's outcome time, given that a named outcome happens.

For a [`Compete`](@ref) race this is the law of the winning time given that
cause `name` wins: the cause's sub-density `f_name(t) ∏_{k ≠ name} S_k(t)`
divided by its winning probability `probs(node)[name]`. In a transmission
model racing transmission against isolation, it is the realised generation
time: the transmission times that happen before isolation.

For a [`Resolve`](@ref) node it is the outcome's own delay, given that the
outcome happens: a defective delay (one that may not occur) is divided by its
occurrence probability.

The result is a `UnivariateDistribution` with `pdf`, `logpdf`, `cdf`, `ccdf`,
`quantile` and `rand`. A draw from a race resolves the race until `name` wins.
A [`NoEvent`](@ref) outcome has no time, so asking for it is an error.

# Arguments
- `node`: a [`Compete`](@ref) or [`Resolve`](@ref) node.
- `name`: the outcome's name.

# Examples
```jldoctest
using ComposedDistributions, Distributions

race = compete(:transmit => Gamma(2.5, 2.0), :isolate => Gamma(3.0, 1.0))
gt = outcome_time(race, :transmit)
round(cdf(gt, Inf); digits = 6)

# output

1.0
```

# See also
- `Distributions.probs`: the probability of each outcome.
- [`event`](@ref): an outcome's latent delay, before the race.

## `panel_breaks`

    panel_breaks(d)

Interior points where cause `d`'s density or hazard is discontinuous, so
[`Compete`](@ref) quadrature places panel edges at them instead of integrating
across a jump.

Defaults to `()`; wrapper types such as `Shared`, `Uncertain` and `Truncated`
forward to their underlying distribution.

# Arguments
- `d`: a cause distribution in a [`Compete`](@ref) node.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.panel_breaks(Gamma(2.0, 1.0))

# output

()
```

# See also
- [`Compete`](@ref), [`outcome_time`](@ref)

## `parallel`


Compose univariate distributions into [`Parallel`](@ref) branches.

Lowercase verb mirroring [`sequential`](@ref) / [`resolve`](@ref): the public
constructor for a [`Parallel`](@ref) branch set. Pass branch distributions
positionally (default names `:branch_1, :branch_2, ...`) or `name => dist` pairs
to name the branches; a branch may itself be a [`Sequential`](@ref),
[`Resolve`](@ref), [`Compete`](@ref), [`Choose`](@ref) or nested set. Prefer
this verb over the bare struct constructor.

# Arguments
- `branches`: the branch distributions, either as positional distributions or as
  `name => dist` pairs naming each branch. A single named tuple
  `(name = dist, …)` is the equivalent positional spelling for hand-written
  branches; use Pairs for data-driven or computed names.

# Examples
```jldoctest
using ComposedDistributions, Distributions

d = parallel(:admit => Gamma(2.0, 1.0), :notif => LogNormal(1.0, 0.5))
event_names(d)

# output

(:event_1, :event_2, :event_3)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling.
d = parallel((admit = Gamma(2.0, 1.0), notif = LogNormal(1.0, 0.5)))
event_names(d)

# output

(:event_1, :event_2, :event_3)
```

# See also
- [`Parallel`](@ref): the composer type
- [`sequential`](@ref), [`resolve`](@ref), [`compete`](@ref): the sibling constructors
- [`compose`](@ref): the NamedTuple/table/matrix front-end

## `param_names`


The scalar parameter names of a leaf distribution, matched positionally to
`params(leaf)`.

Distributions.jl exposes parameter values through `params` but not their names,
so the names are derived from the leaf's own type: the first `N` fieldnames of
`typeof(leaf)`, transliterated (Greek letters to their English spelling), where
`N` is the arity of `params(leaf)`. This works with no method of its own for
any type whose fields line up 1:1 with `params`, in order -- the common case for
a Distributions.jl-conforming family. A leaf whose fields don't line up (either
because the arity is short, or because a field's declared type disagrees with
the matching `params` slot, or because two transliterated names collide) falls
back to `:param_1, :param_2, ...`. A wrapper (`Truncated`, `Uncertain`,
`Shared`, a censoring/modifier layer) reports its inner leaf's names, read
through [`inner_dist`](@ref).

A leaf type whose free parameters are not aligned with its own fields overrides
this explicitly, in step with [`leaf_ctor`](@ref): the two together fix the
coordinates that `composed_to_table`, `uncertain` and the flat codec work in. A
moment-parameterised wrapper naming a mean and a standard deviation, rather
than a shape and a scale, is the motivating case.

# Arguments
- the leaf distribution whose parameter names are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.param_names(Gamma(2.0, 1.0))

# output

(:alpha, :theta)
```

# See also
- [`leaf_ctor`](@ref): the matching rebuild.
- [`inner_dist`](@ref): the peel a wrapper's own names follow.

## `pool`

Declare a parameter partially pooled across the leaves of a `group`, drawn from
a shared `population` distribution.

`pool(group, population)` returns a [`Pool`](@ref) spec to place inside an
[`uncertain`](@ref) leaf where a prior would go, e.g.

```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

uncertain(Gamma(2.0, 1.0);
    alpha = pool(:district,
        uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0),
            sigma = truncated(Normal(0.0, 1.0); lower = 0.0))))

# output

Uncertain distribution
Parameters:
  template = Gamma(2.0, 1.0)
  specs    = (alpha = pool(:district, uncertain(LogNormal(0.0, 1.0); mu = Normal(0.0, 1.0), sigma = truncated(Normal(0.0, 1.0), 0.0, nothing))),)
```

reading as: *`alpha` is partially pooled across the `:district` leaves — each
district's `alpha` is drawn from one shared `LogNormal` population whose
`(mu, sigma)` are estimated.* The `population` is an ordinary distribution;
build it with [`uncertain`](@ref) so its free parameters carry their priors
through the same machinery as any uncertain leaf (those become the
hyperparameter rows `<group>.mu`, `<group>.sigma`, ...). The leaves that name
the same `group` are one population, grouped by tag the way [`shared`](@ref)
groups tied leaves. `pool(group)` uses a default estimated-`LogNormal`
population.

A location-scale population (`Normal`/`LogNormal`) is reparameterised
*non-centred* — one `Normal(0, 1)` latent per member, reconstructed
`loc + scale*z` (`Normal`) or `exp(loc + scale*z)` (`LogNormal`) — keeping the
CensoredDistributions-compatible `[hyper..., z...]` flat vector. A general
population takes the *centred* path (each member's parameter scored directly
against the population). Pass `noncentred = false` to force the centred form on
a location-scale population; `noncentred = true` is rejected for a general one.

`rand` on a pooled leaf draws that one parameter's marginal from the population;
the joint prior-predictive of a whole pooled tree (population shared across
members) comes from sampling the flat priors and rebuilding with
[`update`](@ref)`(tree, `[`unflatten`](@ref)`(tree, x))`.

# Arguments
- `group`: the pooling-group name (`Symbol`).
- `population`: the shared population distribution (default: an estimated
  `LogNormal`). Its free parameters are the hyperparameters.

# Keyword Arguments
- `noncentred`: force the parameterisation. Defaults to `true` for a
  location-scale (`Normal`/`LogNormal`) population, `false` otherwise.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

# Three districts' onset->death delays with a partially pooled alpha, drawn
# from a shared estimated-LogNormal population.
model = compose((
    north = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
    east  = uncertain(Gamma(2.0, 1.0); alpha = pool(:district)),
    south = uncertain(Gamma(2.0, 1.0); alpha = pool(:district))))
# 2 hyperparameters + 3 latents = 5 estimated parameters.
ComposedDistributions.flat_dimension(model)

# output

5
```

# See also
- [`Pool`](@ref): the spec type.
- [`uncertain`](@ref): builds the population with hyperparameter priors.
- [`shared`](@ref)/[`tie`](@ref): the complete-pooling (tied) extreme.

## `pool_centred_logprior`


Sum each centred member's log-density against its population reconstructed at
the current hyperparameters (read from the flattened draw `nt`).

Reached by qualified name from outside this package — DistributionsInference.jl's
fit-protocol extension calls this to score a composed tree's centred-pooled
population term.

# Arguments
- `rows`: the `(path, param, pool)` triples from [`centred_pool_rows`](@ref).
- `nt`: the nested `NamedTuple` from `unflatten` at the same draw.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

tree = compose((north = uncertain(Gamma(2.0, 1.0);
        alpha = pool(:region, Beta(2.0, 3.0))),
    south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))))
rows = ComposedDistributions.centred_pool_rows(tree)
x = fill(0.5, ComposedDistributions.flat_dimension(tree))
nt = ComposedDistributions.unflatten(tree, x)
ComposedDistributions.pool_centred_logprior(rows, nt)

# output

0.8109302162163292
```

# See also
- [`centred_pool_rows`](@ref), [`CentredPoolPrior`](@ref)

## `pool_group`

The pooling-group name (`Symbol`) of a [`Pool`](@ref) spec.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: pool

spec = pool(:district)
ComposedDistributions.pool_group(spec)

# output

:district
```

See also: [`pool_noncentred`](@ref), [`pool`](@ref)

## `pool_noncentred`

Whether a [`Pool`](@ref) spec uses the non-centred (location-scale)
parameterisation.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: pool

spec = pool(:district)
ComposedDistributions.pool_noncentred(spec)

# output

true
```

See also: [`pool_group`](@ref), [`pool`](@ref)

## `prune`


Drop a branch from a composed distribution (a topology edit).

`prune(d, path)` removes the node addressed by `path` from its parent, changing
the tree shape. A [`Resolve`](@ref) arm is removed and the remaining branch
probabilities are renormalised to sum to one; a [`Choose`](@ref) alternative or
a [`Sequential`](@ref)/[`Parallel`](@ref) step is removed. The parent must keep
at least the minimum number of children (two for `Resolve`/`Choose`, one for
`Sequential`/`Parallel`). The result is a valid composed distribution that
scores and `rand`s. `path` accepts the same forms as [`event`](@ref): varargs
`Symbol`s, a dotted `Symbol`, or a tuple of edge names.

`prune` and [`splice`](@ref) are the two topology edits (they change the tree
shape); [`update`](@ref) keeps the same shape and replaces contents.

# Arguments
- `d`: the composed distribution to edit.
- `path`: the branch to drop, as varargs `Symbol`s, a dotted `Symbol`, or a
  tuple of edge names.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event, prune

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
    :disch => (Gamma(2.0, 1.5), 0.5),
    :transfer => (Gamma(1.0, 1.0), 0.2))
tree = compose((resolution = node, onset = Gamma(1.0, 1.0)))
tree2 = prune(tree, :resolution, :transfer)
event_names(event(tree2, :resolution))

# output

(:event_1, :death, :disch)
```

# See also
- [`splice`](@ref): insert a before/after step at a node (the other topology edit)
- [`update`](@ref): replace a node or its values (keeps the shape)

## `rebind_covariates`


Change covariates a [`Context`](@ref) already carries, returning a new context.

This is the explicit update for a shared covariate that is meant to be
re-bound, such as a sampler writing a new latent value into a covariate it
added earlier. Every name must already be in the context: a name it does not
carry is an error, which catches a misspelled covariate. Add new covariates
with [`with_covariates`](@ref).

# Arguments
- `ctx`: the [`Context`](@ref) to update.

# Keyword Arguments
- `covariates...`: covariate `name = value` pairs, each already in `ctx`.

# Examples
```jldoctest
using ComposedDistributions

ctx = Context(time = 4.0, inc_shape = 2.3)
rebind_covariates(ctx; inc_shape = 2.5).covariates

# output

(time = 4.0, inc_shape = 2.5)
```

# See also
- [`with_covariates`](@ref): add new covariates.
- [`Context`](@ref), [`Varying`](@ref).

## `rebuild_leaf`


Rebuild a leaf's free delay from a positional tuple of parameter values, in
[`leaf_param_names`](@ref) order (excluding any trailing
[`extra_leaf_params`](@ref), which `_update_leaf` splits off and re-attaches
around the rebuild).

This is the reconstruction hook `_update_leaf` actually calls: `update`, the
`unflatten` then `update` posterior read-back, `uncertain`'s pinning path, and
a tied leaf's rebuild all go through it. The default peels one
[`free_leaf`](@ref) layer at a time and recurses, so an override on the inner
leaf is reached through any wrapper (`Truncated`, `Uncertain`, `Shared`, a
censored or modified leaf), exactly like [`leaf_ctor`](@ref)'s own peeling.
Once the leaf is its own free delay, the default composes `leaf_ctor` with the
value tuple, `leaf_ctor(leaf)(vals...)`, so a native-family leaf needs no
method here. Where that constructor takes a `check_args` keyword, the rebuild
passes `check_args = false`: a proposal at the support boundary (a parameter
underflowed to zero during AD or HMC) then gives a non-finite log density
rather than throwing. The user-facing constructors keep their checks.

A leaf type whose free parameters are not its native constructor arguments —
a moment-parameterised wrapper reporting a mean and a standard deviation
rather than a shape and a scale, or a type carrying its family in a type
parameter the bare constructor cannot infer positionally — overrides this
directly instead of `leaf_ctor`. Unlike `leaf_ctor`, `rebuild_leaf` carries no
egal-stability contract (see [`leaf_signature`](@ref) for that one): an
ordinary method is enough, no callable struct required. Because the default
peels down to the free delay before dispatching, such an override is honoured
whether the leaf is used bare or under `truncated`, `uncertain`, `shared`, or
any other wrapper.

# Arguments
- `leaf`: the leaf whose free delay is rebuilt.
- `vals`: the leaf's native parameter values, positional, in
  [`leaf_param_names`](@ref) order.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.rebuild_leaf(Gamma(2.0, 1.0), (3.0, 1.5))

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# See also
- [`leaf_ctor`](@ref): the constructor this default rebuild composes.
- [`leaf_signature`](@ref): the tie-identity pairing, kept separate from
  reconstruction.

## `reconstruct`


Rebuild a composed distribution straight from its estimated flat vector.

`reconstruct(d, x)` collapses `d` at the estimated parameters in `x`, holding
each fixed parameter at its template value. It is
`update(d, `[`unflatten`](@ref)`(d, x))` named as one verb, and is the
flat-vector primary a per-gradient hot path routes through
(DistributionsInference.jl's `distribution_to_logdensity` and
`distribution_to_turing`).

Being that composition rather than a generated function of its own,
`reconstruct` is not independently shown `@inferred`-concrete; the guarantee
is [`unflatten`](@ref)'s, and `update`'s inferrability is inherited from it.

# Arguments
- `d`: the composed distribution to rebuild.
- `x`: a flat vector of length [`flat_dimension`](@ref)`(d)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
ComposedDistributions.reconstruct(tree, [3.0])

# output

Parallel (2 branches)
├─ onset_admit: Gamma(3.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`unflatten`](@ref), [`flatten`](@ref): the flat <-> nested codec.
- [`update`](@ref): the general edit verb this composes.

## `required_covariates`


The covariate names a composed distribution's [`Varying`](@ref) leaves and
data-selected [`Choose`](@ref) disjunctions will read, keyed to the node paths
that read them.

Returns a `Dict{Symbol, Vector{Symbol}}`: each key is a covariate name a
[`Varying`](@ref) leaf's `covariate` field or a [`Choose`](@ref)'s `selector`
names, and each value is the dotted edge path (the same `edge` namespace
[`composed_to_table`](@ref) uses) of every node that reads it. A stationary tree
(no `Varying` leaf, no data-selected `Choose`) returns an empty `Dict`.

Pair with [`missing_covariates`](@ref) to check a [`Context`](@ref) up front,
reporting every covariate a fitting loop still needs instead of discovering
each one reactively, one at a time, mid-[`instantiate`](@ref).

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
required_covariates(tree)

# output

Dict{Symbol, Vector{Symbol}} with 1 entry:
  :time => [:onset]
```

# See also
- [`required_parameters`](@ref): the symmetric sibling over unpinned parameters.
- [`missing_covariates`](@ref): check a [`Context`](@ref) against this set.
- [`has_varying`](@ref): the boolean guard this generalises.

## `required_parameters`


The unpinned (estimated) parameters a composed distribution's
[`composed_to_table`](@ref) still needs, as `(edge, param)` pairs.

The symmetric sibling of [`required_covariates`](@ref): where that lists the
covariate columns a tree's [`Varying`](@ref)/[`Choose`](@ref) leaves still
need from a [`Context`](@ref), this lists the parameters an [`uncertain`](@ref)
leaf still needs a value for (every `:param` row whose `prior` is not
`nothing`). A fully concrete (pinned) tree returns an empty vector.

A bare leaf (`d` is not wrapped in a composer) has no name path, so its edge
is the empty `Symbol` (`Symbol("")`) — the same root-row convention
[`composed_to_table`](@ref) uses for a leaf at the tree root.

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.3)),
    admit = LogNormal(0.5, 0.4)))
required_parameters(tree)

# output

1-element Vector{@NamedTuple{edge::Symbol, param::Symbol}}:
 (edge = :onset, param = :alpha)
```

# See also
- [`required_covariates`](@ref): the symmetric sibling over covariate columns.
- [`composed_to_table`](@ref): the full structural inventory this reads.

## `reserved_record_fields`

The reserved per-record field names in a scoring row.

A row passed to `logpdf(tree, row)` (or a table of such rows) is matched to the
tree's events by name; these reserved names are read for their own meaning
instead of being treated as events, and every other field must be an event of
the tree. Returned as a `Tuple` of `Symbol`s. Each reserved field, with its
owner, type, default and when it is read:

- `weight` / `count` (the scorer; `Real`; default `1`, unweighted): read when a
  row carries a multiplicity.
- `obs_time` (the record scorer; `Real`; default none): the record's follow-up
  time `D`. An event observed after it is an error, and a node with no outcome
  by `D` is right censored there: it scores the probability that no outcome has
  occurred by `D`. It does not condition the observed events on being seen by
  `D`; that selection is truncation. On a step-keyed `parallel` or
  `sequential` record, a missing step is right censored at `D` in the same way.
- `obs_window` (a [`TruncatedTree`](@ref); `Real`; default none): under
  `truncated(tree; on = event)`, narrows the selection to the event happening
  in `[obs_time - δ, obs_time]`.
- `interval` (the event-time scorer; `Real`; default none): the width of each
  exact event time's window, so a time `t` means the window `[t, t + interval)`
  (daily data has `interval = 1`).
- `branch_probs` / `branch_prob` (a nested `Resolve`; probabilities; default the
  node's own): read when a row overrides a Resolve's branch split.

The covariate context read by a [`Varying`](@ref) leaf is a separate namespace:
a single flat bag keyed by bare covariate name (`Context(time = 4.0)`), shared
across every leaf, so an observed covariate and a sampler-threaded latent
parameter share one channel. Covariate names are open (any `Symbol`), so they
are not validated against a fixed registry the way these reserved row fields
are. Instead `with_covariates` refuses a name the context already carries, and
`rebind_covariates` changes only names it carries, so a collision or a
misspelling is an error rather than a silent overwrite.

# Examples
```jldoctest
using ComposedDistributions

reserved_record_fields()

# output

(:weight, :count, :obs_time, :obs_window, :interval, :branch_probs, :branch_prob)
```

# See also
- [`event_names`](@ref): the event namespace a row is otherwise matched against.
- [`composed_to_table`](@ref): the parameter namespace (dotted node paths).

## `resolve`


Build a fixed-probability [`Resolve`](@ref) node from
`name => (delay, branch_prob)` outcomes: exactly one outcome resolves, with cause
independent of timing.

Each outcome is `name => (delay, branch_prob)`; the branch probabilities must
each lie in ``[0, 1]`` and sum to one, and at least two outcomes are required.

The last outcome's probability may be omitted (a bare `name => delay`): it then
takes the residual `1 - sum(of the others)`, so a probability that is fully
determined by the rest need not be written out (and cannot disagree with them).
The leading probabilities must sum to at most one. Omitting any outcome but the
last, or more than one, is rejected. To omit every probability (a racing-hazard
node where the winning probability is derived from the hazards) use
[`compete`](@ref) instead.

A branch probability may be a function of a covariate, such as
`age -> 1 / (1 + exp(-(age - 60) / 10))`.
The node then depends on the `covariate` keyword's value: [`instantiate`](@ref)
evaluates the probabilities there and renormalises them to sum to one (a
residual outcome takes `1 - sum(others)`), with an error if they cannot be.
Until it is instantiated, `probs`, `mean` and `logpdf` throw an error, and
`rand` draws at covariate `0.0`.

# Arguments
- `outcomes`: two or more `name => (delay, branch_prob)` pairs, each giving the
  outcome name (a `Symbol`), its delay distribution, and the probability that
  the outcome occurs. The last pair's probability may be omitted (a bare
  `name => delay`), taking the residual `1 - sum(of the others)`. A single named
  tuple `(name = (delay, branch_prob), …)` is the equivalent positional spelling
  for hand-written outcomes; use Pairs for data-driven or computed names.

# Keyword Arguments
- `covariate`: the covariate a callable branch probability reads (default
  `:time`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

cfr = 0.3
node = resolve(:death => (Gamma(1.5, 1.0), cfr),
    :disch => (Gamma(2.0, 1.5), 1 - cfr))
mean(node)

# output

2.55
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling for hand-written outcomes.
cfr = 0.3
node = resolve((death = (Gamma(1.5, 1.0), cfr),
    disch = (Gamma(2.0, 1.5), 1 - cfr)))
mean(node)

# output

2.55
```

```jldoctest
using ComposedDistributions, Distributions

# The discharge probability is the residual `1 - cfr`, so it is omitted.
cfr = 0.3
node = resolve(:death => (Gamma(1.5, 1.0), cfr),
    :disch => Gamma(2.0, 1.5))
mean(node)

# output

2.55
```

# See also
- [`Resolve`](@ref): the composer type
- [`compete`](@ref): the racing-hazard sibling constructor (bare delays)
- [`as_mixture`](@ref): the `MixtureModel` lowering
- [`compose`](@ref): the front-end that nests a `Resolve` as a branch
- [`Sequential`](@ref), [`Parallel`](@ref): the sibling composers

## `rewrap_leaf`


Rebuild the same wrapper around a new inner delay `inner`.

The inverse of [`free_leaf`](@ref): the base identity returns `inner`, and a
`Truncated` re-applies its bounds around the rebuilt inner delay. A wrapper type
adds its own method on its own type, so `rewrap_leaf(leaf, free_leaf_of_new)`
carries the fixed structure across a parameter update.

# Arguments
- `leaf`: the wrapped leaf whose fixed structure is re-applied.
- `inner`: the new inner delay to wrap.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: rewrap_leaf

rewrap_leaf(truncated(Gamma(2.0, 1.0); upper = 10.0), Gamma(3.0, 1.5))

# output

Truncated Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
Truncation:
  upper = 10.0
```

# See also
- [`free_leaf`](@ref): peel to the inner free delay.

## `sequential`


Compose univariate distributions into a [`Sequential`](@ref) chain.

Lowercase verb mirroring [`parallel`](@ref) / [`resolve`](@ref): the public
constructor for a [`Sequential`](@ref) chain. Pass step distributions
positionally (default names `:step_1, :step_2, ...`) or `name => dist` pairs to
name the steps; a step may itself be a [`Parallel`](@ref), [`Resolve`](@ref),
[`Compete`](@ref), [`Choose`](@ref) or nested chain. Prefer this verb over the
bare struct constructor.

# Arguments
- `steps`: the step distributions, either as positional distributions or as
  `name => dist` pairs naming each step. A single named tuple `(name = dist, …)`
  is the equivalent positional spelling for hand-written steps; use Pairs for
  data-driven or computed names.

# Examples
```jldoctest
using ComposedDistributions, Distributions

d = sequential(:onset_admit => Gamma(2.0, 1.0),
    :admit_death => LogNormal(0.5, 0.4))
event_names(d)

# output

(:onset, :admit, :death)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling.
d = sequential((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
event_names(d)

# output

(:onset, :admit, :death)
```

# See also
- [`Sequential`](@ref): the composer type
- [`parallel`](@ref), [`resolve`](@ref), [`compete`](@ref): the sibling constructors
- [`compose`](@ref): the NamedTuple/table/matrix front-end

## `set_extra_leaf_params`

Set a leaf's extra, modifier-owned parameters by name and rebuild the leaf.

The setter dual of [`extra_leaf_params`](@ref): `vals` is a `NamedTuple` mapping
each extra name to a new value (the support is fixed structure, not passed), and
the leaf is rebuilt carrying the updated values. The default no-extras method is
the identity on the empty `NamedTuple`, and a `Truncated` re-applies its bounds
around the rebuilt inner delay. A modifier layer that owns an extra parameter
defines this on its own wrapper type, rebuilding around the new value.

# Arguments
- `leaf`: the leaf whose extra parameters are set.
- `vals`: a `NamedTuple` of extra name to new value.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.set_extra_leaf_params(Gamma(2.0, 1.0), (;))

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.0
```

# See also
- [`extra_leaf_params`](@ref): reads the extra parameters and their supports.

## `shared`


Tag a leaf distribution as a shared parameter group named `name`.

`shared(name, dist)` marks `dist` as a tied parameter so multiple occurrences of
the same `name` in a composed distribution are handled once by the prior/params
interface (inventoried, sampled and updated as a single free parameter), with the
shared value placed in every occurrence. The result is transparent to scoring and
sampling.

`shared(name, dist)` is the *leaf-local* spelling of the tie, applied where the
leaf is built. [`tie`](@ref)`(d, paths...; name)` is the *tree-level* spelling of
the same tie: it walks a composed `d` to the named leaves and wraps each in the
exact
`shared(name, leaf)` artefact this produces. Use whichever is convenient; the
tagged occurrences are one free parameter either way.

# Arguments
- `name`: the shared-parameter group name (`Symbol`).
- `dist`: the leaf distribution to tag.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# The same incubation `inc` tied across two branches of a `choose`.
inc = shared(:inc, Gamma(2.0, 1.0))
d = choose(:index => inc,
    :sourced => compose((src = LogNormal(0.5, 0.4), inc = inc)))
event_names(d)

# output

(:index, :sourced)
```

# See also
- [`Shared`](@ref): the tagged-leaf type.
- [`tie`](@ref): the tree-level, path-based spelling of the same tie.

## `shared_tag`

The shared tag of a (possibly wrapped) leaf, or `nothing` when untagged.

A `shared(:tag, dist)` leaf carries a tag that ties every occurrence to one set
of parameters. The tag survives wrapper leaves (a `Truncated`, and the
censoring / modifier wrappers whose own methods live in their owning package or
extension), so a `shared(:inc, ...)` leaf and a bare
`shared(:inc, Gamma(...))` both report `:inc`. An untagged leaf reports
`nothing`. [`composed_to_table`](@ref) uses the tag as a leaf's edge and
inventories a tied parameter once.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution whose tag is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.shared_tag(shared(:inc, Gamma(2.0, 1.0)))

# output

:inc
```

# See also
- [`shared`](@ref): constructs a tagged leaf.
- [`tie`](@ref): the tree-level, path-based spelling of the same tie.

## `splice`


Splice before/after steps around a node in a composed distribution (a topology
edit).

`splice(d, path; before, after)` replaces the node at `path` with a
[`Sequential`](@ref) chain of `before`, the original node, then `after` (any of
which may be omitted). This inserts a change-point step around the addressed
node without rebuilding the rest of the tree, e.g. an extra delay before a
branch or a follow-up step after it, changing the tree shape. The result is a
valid composed distribution that scores and `rand`s. `path` accepts the same
forms as [`event`](@ref): varargs `Symbol`s, a dotted `Symbol`, or a tuple of
edge names.

`splice` and [`prune`](@ref) are the two topology edits (they change the tree
shape); [`update`](@ref) keeps the same shape and replaces contents.

# Arguments
- `d`: the composed distribution to edit.
- `path`: the node to wrap, as varargs `Symbol`s, a dotted `Symbol`, or a tuple
  of edge names.

# Keyword Arguments
- `before`: a `name => dist` step inserted before the node (default: none).
- `after`: a `name => dist` step inserted after the node (default: none).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event, splice

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tree2 = splice(tree, :admit_death; after = :death_report => Gamma(1.0, 2.0))
event_names(event(tree2, :admit_death))

# output

(:admit, :death, :report)
```

# See also
- [`prune`](@ref): drop a branch (the other topology edit)
- [`update`](@ref): replace a node or its values (keeps the shape)

## `threshold`


Build a covariate-threshold [`Varying`](@ref) node: one subtree below a
covariate value, another at or above it.

`threshold(covariate, cutoff; below, above)` is the common activation shape
(a regime that switches at a given index value) as one call rather than a
hand-written `varying` map. Right-continuous at `cutoff`, matching the rest
of the ecosystem's step-function convention: `below` applies for a
covariate strictly less than `cutoff`, `above` for a covariate at or past
it. `below` and `above` may themselves be composite nodes (a `Resolve`/
`Compete`), since `threshold` builds on [`varying`](@ref).

# Arguments
- `covariate`: the [`Context`](@ref) field name to read.
- `cutoff`: the switching value; `above` applies at or past it.

# Keyword Arguments
- `below`: the subtree used for a covariate strictly less than `cutoff`.
- `above`: the subtree used for a covariate at or past `cutoff`.
- `reference`: the distribution used without a context (default `below`,
  the pre-threshold regime).

# Examples
```julia
using ComposedDistributions, Distributions

sw = threshold(:x, 10.0; below = Gamma(2.0, 1.0), above = Gamma(2.0, 3.0))
instantiate(sw, Context(x = 5.0))    # the `below` subtree
instantiate(sw, Context(x = 15.0))   # the `above` subtree
```

# See also
- [`varying`](@ref): the general covariate-indexed map this specialises.

## `tie`


Tie leaves at named paths of a composed distribution into one shared group.

`tie(d, paths...; name)` walks the composed distribution `d` to each leaf named
by `paths` and wraps it in a [`Shared`](@ref) group tagged `name`, returning the
rebuilt composed distribution. This is the tree-level, path-based spelling of
[`shared`](@ref): `tie(d, p1, p2; name = :inc)` produces the exact same artefact
as building `d` with `shared(:inc, leaf)` at each of those leaves, so every tag
consumer ([`composed_to_table`](@ref), [`update`](@ref), a
downstream `composed_parameters_model`) inventories, samples and updates the
tied leaves as a single free parameter.

Each `path` takes the same forms [`event`](@ref) and [`update`](@ref) accept: a
bare `Symbol` direct child, a dotted-path `Symbol` (`:"sourced.inc"`, as in
[`composed_to_table`](@ref)'s `edge` column), or a tuple of edge names from the
root. Every path must resolve to a leaf (not a composer subtree), and the tied
leaves must be parameter-compatible (same inner family and parameter structure),
since they become one group.

# Arguments
- `d`: the composed distribution to tie leaves in.
- `paths`: one or more leaf paths to tie together.

# Keyword Arguments
- `name`: the shared-parameter group name (`Symbol`, required).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: tie

d = choose(:index => compose((inc = Gamma(2.0, 1.0),)),
    :sourced => compose((src = LogNormal(0.5, 0.4), inc = Gamma(2.0, 1.0))))
tied = tie(d, (:index, :inc), (:sourced, :inc); name = :inc)
composed_to_table(tied)  # the tied `inc` parameters appear once

# output

composed table (15 rows)
  edge         param     node       role       value  support     prior
  ───────────  ────────  ─────────  ─────────  ─────  ──────────  ─────
                         Choose     node
               selector  Choose     attribute  kind
  index                  Parallel   node
  index.inc              Shared     node
  index.inc    tag       Shared     attribute  inc
  index.inc              Gamma      node
  inc          alpha     Gamma      param      2.0    (0.0, Inf)
  inc          theta     Gamma      param      1.0    (0.0, Inf)
  sourced                Parallel   node
  sourced.src            LogNormal  node
  sourced.src  mu        LogNormal  param      0.5    (0.0, Inf)
  sourced.src  sigma     LogNormal  param      0.4    (0.0, Inf)
  sourced.inc            Shared     node
  sourced.inc  tag       Shared     attribute  inc
  sourced.inc            Gamma      node
```

# See also
- [`shared`](@ref): the leaf-local spelling of the same tie.
- [`event`](@ref), [`update`](@ref): share the path forms `tie` accepts.

## `uncertain`


Attach parameter uncertainty to a distribution: parameters that are themselves
distributions, nestable to any depth.

`uncertain` has three forms:

- `uncertain(template; kwargs...)` wraps a concrete `template` leaf so the named
  parameters are drawn from the given distributions rather than fixed. Each
  keyword is a parameter name of the template's free delay (as in
  [`composed_to_table`](@ref)'s `param` column); a distribution value makes that
  parameter uncertain, a `Real` value re-pins it to a new fixed value.
- `uncertain(Family, args...)` (a type, e.g. `Gamma`) takes one positional
  argument per parameter, in the family's constructor order: a
  `UnivariateDistribution` makes that parameter uncertain, a `Real` fixes it.
  The template is the family's default instance with the `Real` slots pinned;
  the uncertain slots are driven by their specs.
- `uncertain(Family; kwargs...)` is the keyword form on the family's
  default-constructed template; every parameter must then be given explicitly.

A spec may itself be an [`uncertain`](@ref) distribution, so hyper-uncertainty
nests. The template may be a wrapped leaf (`truncated(...)`, a censoring
wrapper): the wrapper is fixed structure re-applied to every draw. Apply such
wrappers inside the template. `truncated` is the exception: applied outside it
pushes itself into the template automatically.

The result is a `Distributions.UnivariateDistribution` and composes as a leaf
everywhere ([`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
[`compete`](@ref), [`choose`](@ref), [`shared`](@ref)): `rand` draws the
marginal, and [`update`](@ref)`(tree, params)` collapses an uncertain leaf to
its concrete template. In [`composed_to_table`](@ref) an uncertain parameter's
spec rides the row's `prior` column.

!!! warning "Only `rand` is marginal"
    Scoring the result is an error until it is resolved. `quantile` and the
    moments `mean`/`var`/`std` report the template's central values, not the
    marginal. Check a tree with [`has_uncertain`](@ref) before assuming it is
    fully concrete.

A `template` whose parameters are themselves composite (e.g. a `Convolved`/
`Difference` node from the ConvolvedDistributions interop, whose parameters
are its components' own parameter tuples rather than scalars) is refused with
an informative `ArgumentError`: attach uncertainty to an individual component
instead, either by building the composite from uncertain components or by
targeting one through [`update`](@ref) at its `component_i` path (that interop
sees through a composite leaf to its component parameters).

# Arguments
- `template`: the concrete (possibly wrapped) leaf distribution, or a
  distribution type (e.g. `Gamma`).
- `args...`: for the positional family form, one value per parameter (a
  distribution for an uncertain parameter, a `Real` for a fixed one).

# Keyword Arguments
- `kwargs...`: parameter name `=` spec pairs. A distribution spec makes the
  parameter uncertain; a `Real` re-pins the template's fixed value.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A literature-reported Gamma delay with an uncertain alpha.
u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
rand(u)

# The positional family form: alpha uncertain, theta fixed at 1.0.
uncertain(Gamma, LogNormal(log(2.0), 0.2), 1.0)

# Nested: the alpha's prior location is itself uncertain.
uncertain(Gamma(2.0, 1.0);
    alpha = uncertain(LogNormal(log(2.0), 0.2); mu = Normal(log(2.0), 0.1)))

# output

Uncertain distribution
Parameters:
  template = Gamma(2.0, 1.0)
  specs    = (alpha = uncertain(LogNormal(0.6931471805599453, 0.2); mu = Normal(0.6931471805599453, 0.1)),)
```

# See also
- [`Uncertain`](@ref): the wrapper type.
- [`update`](@ref): collapse an uncertain leaf to a concrete distribution.


Promote one or more of an existing tree's free parameters to uncertain.

`uncertain(tree, params)` / `uncertain(tree; kwargs...)` apply `params` (or
the keywords, packed the same way) through the same dotted/nested targeting
[`update`](@ref) uses — a `Shared` tag routes through its tag, a nested edge
targets a descendant node — but restricted to calls that introduce or extend
at least one spec. A distribution or [`no_prior`](@ref)`()` value promotes
that parameter (replacing any spec already there — promoting an
already-uncertain parameter *replaces* its spec; it does not nest a
hyperprior); a `Real` value alongside it re-pins a sibling parameter in the
same call without itself becoming uncertain. A call with no spec anywhere is
refused: use [`update`](@ref) for a purely concrete edit.

`uncertain(tree)` (no `params`) marks every currently-fixed free parameter
[`no_prior`](@ref)`()` — free, no prior chosen yet — including a
[`Resolve`](@ref)'s branch-probability simplex. ComposedDistributions does not
choose a prior (that is DistributionsInference.jl's job): attach one
afterwards with a targeted `uncertain(tree; param = prior, ...)` call, or by
editing `composed_to_table(tree)`'s `prior` column and calling
`update(tree, table)`.

This is the preferred way to write a promotion: `update(tree, nt)` still
accepts the identical spec-valued `nt` directly (unchanged), for a call site
that assembles `nt` programmatically without knowing in advance whether it
promotes anything.

# Arguments
- `tree`: the composed distribution to promote parameters of.
- `params`: a nested `NamedTuple`, dotted/nested like [`update`](@ref)'s
  `params`, with at least one spec-valued entry.

# Keyword Arguments
- `kwargs...`: the same targeting, as keywords (`onset_admit = (alpha = ...,)`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))

# Targeted promotion: only onset_admit.alpha becomes uncertain.
u = uncertain(tree; onset_admit = (alpha = LogNormal(log(2.0), 0.2),))
has_uncertain(u)

# Mark every free parameter estimated, no prior chosen yet.
everything = uncertain(tree)
composed_to_table(everything).prior

# output

9-element Vector{Any}:
 nothing
 nothing
 nothing
 no_prior()
 no_prior()
 nothing
 nothing
 no_prior()
 no_prior()
```

# See also
- [`update`](@ref): the underlying mechanism (merge mode) this promotes
  through; also the concrete-set / node-replacement / flat-vector / table /
  chain verb.
- [`Uncertain`](@ref): the leaf type a promoted parameter's spec builds.
- [`no_prior`](@ref): the marker `uncertain(tree)` (bare) applies.
- [`has_uncertain`](@ref): check whether any promotion remains unresolved.

## `uncertain_specs`


Leaf-level distribution-valued parameter specs, or `nothing` for a fixed leaf.

The uncertain-spec protocol: a `NamedTuple` of a leaf's distribution-valued
parameters (its attached priors), keyed by parameter name, or `nothing` when
the leaf carries no attached prior. The base identity returns `nothing`, and a
`Truncated` peels to its untruncated inner delay's specs (the truncation
bounds are fixed structure, not free parameters). [`Uncertain`](@ref) reports
its own specs (see Uncertain.jl), and a leaf-wrapper type (censoring in
CensoredDistributions, the modifiers in ModifiedDistributions) adds its own
method dispatching on its own type and forwarding to its inner delay's specs,
so an uncertain prior attached under a wrapper still reaches
[`composed_to_table`](@ref)'s `prior` column. Without a forwarding method the
attached prior is silently dropped and the parameter is treated as fixed.

# Arguments
- `leaf`: the (possibly wrapped) leaf distribution to inspect.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.uncertain_specs(Gamma(2.0, 1.0)) === nothing

# output

true
```

# See also
- [`free_leaf`](@ref), [`rewrap_leaf`](@ref): the sibling leaf-wrapper hooks.
- [`leaf_detail_lines`](@ref): the sibling extension hook for `inspect`
  rendering.
- [`has_uncertain`](@ref): the boolean check built on this protocol.

## `unflatten`


Rebuild the full nested parameter `NamedTuple` from an estimated flat vector.

`unflatten(d, x)` maps the estimated flat vector `x` (the spec'd parameters,
e.g. a draw from a sampler) back to the full nested `NamedTuple`
[`update`](@ref) consumes: each estimated parameter takes its value from `x`,
each fixed parameter its template value. It is the inverse of [`flatten`](@ref),
so `update(d, unflatten(d, x))` collapses every uncertain leaf at the draw while
holding the fixed parameters at the template.

Generated once per distinct tree type from a compile-time layout walk (no
`Dict`, no intermediate `Any`-typed accumulation), so the result is
`@inferred`-concrete and the reverse-mode AD backends (including Enzyme)
differentiate through it.

# Arguments
- `d`: the composed distribution whose table fixes the layout.
- `x`: an estimated flat vector of length [`flat_dimension`](@ref)`(d)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

tree = compose((
    onset_admit = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
# One estimated parameter (onset_admit.alpha); the rest stay at the template.
# Public but not exported; reach it by the qualified name.
update(tree, ComposedDistributions.unflatten(tree, [3.0]))

# output

Parallel (2 branches)
├─ onset_admit: Gamma(3.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`flatten`](@ref): the inverse, nested NamedTuple -> flat vector.
- [`reconstruct`](@ref): flat vector straight to a rebuilt distribution.
- [`update`](@ref): rebuild the distribution from the result.

## `update`


Update a composed distribution's parameters or replace named nodes — the
single verb for every shape-preserving edit, dispatching on the second
argument.

- a nested `NamedTuple` of parameter values/specs (below): fixes or re-specs
  free parameters, the fine-grained value edit;
- one or more `path => new_node` pairs ([`update`](@ref)`(d, edits::Pair...)`
  in `structural_edits.jl`): replaces whole nodes, coarser than a value edit but
  still same-shape.

For topology edits that change the tree shape, use [`prune`](@ref) or
[`splice`](@ref) instead.

# `update(d, params::NamedTuple)` — set free parameters

`update(d, params)` returns a new distribution of the same structure as `d` with
its parameters set from `params`, a nested NamedTuple mirroring the tree: a
[`Sequential`](@ref)/[`Parallel`](@ref) is keyed by its edge names, a leaf by
its parameter names (as in [`composed_to_table`](@ref)'s `param` column), and a
[`Resolve`](@ref) by its outcome names plus an optional `branch_probs` entry. A
censored leaf is transparent: supply only the inner delay's parameters and the
censoring is carried through.

The value type at a leaf parameter decides what happens (the object-level
spelling of "distribution in the slot = estimate, value = fix"):

- a **`Real`** pins the parameter to that fixed value, collapsing any
  [`uncertain`](@ref) spec on it. A NamedTuple of all-`Real` values replaces
  every free parameter (each key required), the plain concrete update;
- a **distribution** makes the parameter [`uncertain`](@ref) with that spec.
  Passing distributions switches to a partial update: only the named parameters
  change (an absent parameter keeps its current spec or fixed value), so
  `update(tree, (onset = (alpha = LogNormal(log(2), 0.2),),))` makes just
  `onset`'s `alpha` uncertain;
- an **[`no_prior`](@ref)`()` marker** makes the parameter uncertain with no
  prior chosen yet. `uncertain(tree)` (bare) is the whole-tree escape hatch
  built on this: it marks every currently-fixed free parameter this way,
  including a [`Resolve`](@ref)'s branch-probability simplex;
- a **[`pool`](@ref) spec** makes the parameter partially pooled across the
  leaves that name the same group (also a partial update), e.g.
  `update(tree, (onset = (alpha = pool(:district),),))`.

A [`Resolve`](@ref) node's `branch_probs` are a node-level parameter, not a
leaf: attach a simplex-valued `Distributions.Dirichlet` (or the
[`no_prior`](@ref)`()` marker) at the `branch_probs` slot to make them
uncertain, `update(node, (branch_probs = Dirichlet(ones(K)),))`. The
`Dirichlet` is the prior you write; the codec estimates the node through the
`Dirichlet`'s K-1 stick-breaking coordinates (labelled `:stick_1 …
:stick_{K-1}` in [`composed_to_table`](@ref) and a fitted chain), each a
`Beta` in (0, 1), so every draw lands on the probability simplex and the
gradient is well-defined. The probabilities are recovered from any draw: a
strict `update` from the stick coordinates (as read back from a chain)
collapses the node to concrete probabilities summing to one (read them with
`Distributions.probs`). `uncertain(tree)` (bare) marks the simplex
`no_prior()` per `Resolve`, no prior chosen.

Read a fitted chain back onto a template with
`DistributionsInference.point_estimate` (or `readback_draws` for every draw)
— this package stays fit-protocol-agnostic, so chain readback lives in
DistributionsInference.jl rather than here; the NamedTuple it returns pairs
directly with `update`.

## Arguments
- `d`: the composed distribution (or bare leaf) to update.
- `params`: a nested NamedTuple keyed like `d`, each leaf value a `Real` (fix)
  or a `UnivariateDistribution` (make uncertain).

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
# Concrete values pin the parameters.
tree2 = update(tree, (onset_admit = (alpha = 3.0, theta = 1.5),
    admit_death = (mu = 0.7, sigma = 0.5)))
event(tree2, :onset_admit)
# A distribution makes just that parameter uncertain (a partial update).
est = update(tree, (onset_admit = (alpha = LogNormal(log(2.0), 0.2),),))
has_uncertain(est)

# output

true
```

# `update(d, path => new_node, ...)` — replace nodes

`update(d, path => new_node, ...)` returns a new composed distribution of the
same outer structure as `d` with the node addressed by each `path` replaced by
`new_node`. A `path` is a `Symbol` (a top-level child), a dotted `Symbol`
(`:admit_path.admit_resolution.death`, as in [`event`](@ref) /
[`composed_to_table`](@ref)), or a tuple of edge names from the root (e.g.
`(:admit_path, :admit_resolution, :death)`); the same address [`event`](@ref)
reads is the one this writes. `new_node` may be a leaf distribution or a nested
composer. This shares the recursive reconstruction with the value-update form
above, so the result scores and `rand`s. It preserves the tree shape; for shape
changes use [`prune`](@ref) or [`splice`](@ref).

## Arguments
- `d`: the composed distribution to edit.
- `edits`: one or more `path => new_node` pairs.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tree2 = update(tree, :admit_death => Gamma(3.0, 1.5))
event(tree2, :admit_death)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.5
```

# `update(d, x::AbstractVector)` — set from flat vector

`update(d, x)` is a shorthand for `update(d, unflatten(d, x))`: rebuild the
distribution with parameters read from the flat estimated vector `x`. Each
estimated parameter (an [`uncertain`](@ref) spec in [`composed_to_table`](@ref))
takes its value from the vector, each fixed parameter its template value. This
collapses the tree at the draw and is commonly used to rebuild a distribution
from a sampler output after reading it into the flat coordinate system.

## Arguments
- `d`: the composed distribution to update.
- `x`: a flat vector of estimated parameters, of length [`flat_dimension`](@ref)
  `(d)`.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update
using ComposedDistributions: event

tree = compose((onset_admit = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)),
    admit_death = LogNormal(0.5, 0.4)))
# The one estimated parameter is onset_admit.alpha; the vector is length 1.
# This is equivalent to
# update(tree, ComposedDistributions.unflatten(tree, [3.0])).
result = update(tree, [3.0])
event(result, :onset_admit)

# output

Gamma distribution
Parameters:
  α = 3.0
  θ = 1.0
```

# `update(d, table)` — bulk-set from a Tables.jl table

`update(d, table)` reads a [`composed_to_table`](@ref)-shaped Tables.jl table
(any `Tables.istable` source with `edge`/`param` columns) and folds every row
into the tree in one call: a row's `prior` (when present and not `nothing`)
promotes that parameter to [`uncertain`](@ref), otherwise its `value` sets it
— the spreadsheet-style bulk-edit route, an input format for `update` rather
than a separate verb.

## Arguments
- `d`: the composed distribution to update.
- `table`: a Tables.jl table with `edge`/`param` columns and a `value` and/or
  `prior` column.

## Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
update(tree, composed_to_table(tree))   # a no-op round-trip here

# output

Parallel (2 branches)
├─ onset_admit: Gamma(2.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`uncertain`](@ref)`(tree, ...)`: the promotion-only entry point built on
  the same merge-mode pipeline as this docstring's distribution-valued forms
- [`composed_to_table`](@ref): the flat inventory whose `param` names key the
  leaves; filter to `role == :param` for the parameter-only rows
- [`no_prior`](@ref): the marker `uncertain(tree)` (bare) applies
- [`flatten`](@ref), [`unflatten`](@ref): the flat <-> nested codec
- [`prune`](@ref), [`splice`](@ref): topology edits that change the shape


Bulk-`update` a composed distribution from a Tables.jl table.

`update(d, table)` reads a [`composed_to_table`](@ref)-shaped Tables.jl table
(any `Tables.istable` source with `edge`/`param` columns, e.g.
`composed_to_table(d)` itself, a `DataFrame`, or a hand-built
`Vector{<:NamedTuple}`) and folds it into the same nested-`NamedTuple`
[`update`](@ref) pipeline used everywhere else: a row's `prior` entry (when
the table carries one and it is not `nothing`) promotes that parameter to
[`uncertain`](@ref); otherwise its `value` entry sets it, so a plain
four-column table (no `prior` column) is a purely concrete bulk write — the
spreadsheet-style workflow this table shape is built to round-trip. This is
`update`'s table input format, not a separate verb: the result is identical
to building the nested `NamedTuple` by hand and calling `update(d, nt)`.

A `Vector{<:NamedTuple}` is `Tables.istable` (a Tables.jl row table) under
both this package's `edge`/`param` convention and
`DistributionsInference`'s dotted-`name` row convention (its
`parameter_rows`) — the two are not interchangeable. Either way it
reaches this same logic (a `Vector{<:NamedTuple}` argument is caught by the
[`update`](@ref)`(d, x::AbstractVector)` method, which checks
`Tables.istable` before treating `x` as a flat numeric vector, and forwards
here). This logic requires `edge` and `param` columns and errors naming the
columns it found otherwise, so a `DistributionsInference`-shaped row vector
is refused loudly rather than silently misread.

A [`composed_to_table`](@ref)-shaped table (a `role` column present, e.g. a
`DataFrame(tree)` — a composed distribution is itself a Tables.jl source over
its full table) is filtered to its `role == :param` rows first, so passing
the whole tree straight to `update` still only writes parameters, never a
`:node`/`:attribute` row. The two exceptions are the parameters that live at
node level rather than at a leaf: a pooled parameter and an uncertain
[`Resolve`](@ref)'s branch-probability simplex are both written from their
`:attribute` row (which carries the [`pool`](@ref) spec and the `Dirichlet`
respectively), because their `:param` rows are a projection — a `z` latent,
a `CentredPoolPrior` marker, stick coordinates — that is not what `update`
takes. Edit those two through the `:attribute` row's value. A composed
distribution as the second argument itself (`update(a, b)`) is rejected with
a clear error rather than silently reaching this table path — pass
`composed_to_table(b)` explicitly to copy `b`'s rows.

`update(d, composed_to_table(d))` is an identity on every tree shape.

# Arguments
- `d`: the composed distribution to edit.
- `table`: a Tables.jl table with `edge`/`param` columns and a `value` and/or
  `prior` column (as in [`composed_to_table`](@ref)).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
tbl = composed_to_table(tree)
# A bulk concrete write: every `value` re-applied (a no-op read/write
# round-trip here, but the same call works after editing `tbl.value` in
# place or in a DataFrame).
update(tree, tbl)

# output

Parallel (2 branches)
├─ onset_admit: Gamma(2.0, 1.0)
└─ admit_death: LogNormal(0.5, 0.4)
```

# See also
- [`composed_to_table`](@ref): the table shape this reads.
- [`update`](@ref)`(d, params::NamedTuple)`: the underlying pipeline.
- [`uncertain`](@ref)`(tree, ...)`: the promotion-only entry point.


Fill an [`EventSkeleton`](@ref)'s holes with distributions and build the concrete
composed tree.

`update(skeleton; name = fill, ...)` walks the skeleton, substitutes each named
hole with its fill, and lowers each structural node through the matching verb: a
`→`-chain becomes a [`Sequential`](@ref), a `&`-group a [`Parallel`](@ref), and a
`|`-group a fixed-probability [`Resolve`](@ref) or a racing-hazard
[`Compete`](@ref) decided by the fill value type.

A fill value is any valid leaf and is never coerced to a distribution family: a
plain `UnivariateDistribution`, an [`uncertain`](@ref) / `@uncertain` leaf, a
ModifiedDistributions modifier leaf (`affine` / `weighted` / `thin` / censored),
or a pre-built composed subtree. A ModifiedDistributions leaf composes through
the existing extension because the verbs admit any `UnivariateDistribution`.

The one_of (`|`) rule, decided at fill time so `|` stays one syntax:

- every branch filled with a `(dist, prob)` tuple builds a [`Resolve`](@ref);
- every branch filled with a bare distribution builds a [`Compete`](@ref);
- the last branch alone may omit its probability, taking the residual
  `1 - sum(of the others)` (a [`Resolve`](@ref));
- any other mix of `(dist, prob)` and bare branches is an error.

The fill is validated: every hole must be filled (an unfilled hole is named in
the error) and every fill key must name a hole (an unknown key is rejected). A
group's auto-name is structural, so a fill names only the branch holes, never the
group.

# Arguments
- `skeleton`: the [`EventSkeleton`](@ref) whose holes to fill.

# Keyword Arguments
- `fills...`: one `name = fill` per hole, the `name` a hole key and the `fill`
  any valid leaf (or a `(dist, prob)` tuple for a fixed-probability one_of
  branch).

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: update

skeleton = @events begin
    onset → admission → (death | discharge)
end
tree = update(skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), 0.3),
    discharge = Gamma(2.0, 1.5))
keys(rand(tree))

# output

(:onset, :admission, :death_or_discharge)
```

# See also
- [`@events`](@ref): the macro that builds the skeleton.
- [`EventSkeleton`](@ref): the topology type.

## `validate_pool_groups`


Check that every leaf of each `pool` group declares the same population
distribution and parameterisation, throwing an `ArgumentError` on a mismatch.

Called once at [`composed_to_table`](@ref) construction time (typically at
`distribution_to_logdensity` construction), not per gradient evaluation.
Reached by qualified name from outside this package —
DistributionsInference.jl's fit-protocol extension calls this directly to
gate a tree before fitting.

# Arguments
- `d`: the composed tree whose pool groups are checked.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

tree = compose((north = uncertain(Gamma(2.0, 1.0);
        alpha = pool(:region, Beta(2.0, 3.0))),
    south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))))
ComposedDistributions.validate_pool_groups(tree)

# output

Parallel (2 branches)
├─ north: uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))
└─ south: uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))
```

# See also
- [`validate_tree_names`](@ref)

## `validate_tree`


Check a composed tree's structural invariants, before fitting or reading it.

Runs every gate in one call: each [`pool`](@ref) group's leaves agree on
population and parameterisation ([`validate_pool_groups`](@ref)), and no pool
group, [`shared`](@ref) tag, or top-level edge name collides with one from
another of those three roles ([`validate_tree_names`](@ref)). Returns `d`, so
it chains. This is the single entry point a caller wants —
DistributionsInference gates a tree with it once at log-density construction,
and `compose(table)` runs the same checks while parsing — the two finer
verbs remaining for a caller needing one gate without the other.

# Arguments
- `d`: the composed tree to check.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = Gamma(2.0, 1.0), admit = LogNormal(0.5, 0.4)))
ComposedDistributions.validate_tree(tree)

# output

Parallel (2 branches)
├─ onset: Gamma(2.0, 1.0)
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`validate_pool_groups`](@ref), [`validate_tree_names`](@ref): the
  individual gates.

## `validate_tree_names`


Check that no `pool` group, `shared` tag, or top-level edge name in the tree
collides with one from another of those three roles, throwing an
`ArgumentError` on a collision.

The root-lifted codec merge (`unflatten`'s `_root_merge_expr`) puts pool
groups, shared tags, and root edge names into the same flat namespace; a name
crossing roles would silently clobber another entry there. Reusing the same
tag for a deliberate tie (`shared`/`tie`, or a pool group with several
members) is the intended feature and is not flagged; only a name crossing
roles is an error. Called once at [`composed_to_table`](@ref) construction
time (typically at `distribution_to_logdensity` construction), not per
gradient evaluation. Reached by qualified name from outside this package —
DistributionsInference.jl's fit-protocol extension calls this directly to
gate a tree before fitting.

# Arguments
- `d`: the composed tree whose pool/shared/root names are checked.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: pool

tree = compose((north = uncertain(Gamma(2.0, 1.0);
        alpha = pool(:region, Beta(2.0, 3.0))),
    south = uncertain(Gamma(2.0, 1.0); alpha = pool(:region, Beta(2.0, 3.0)))))
isnothing(ComposedDistributions.validate_tree_names(tree))

# output

true
```

# See also
- [`validate_pool_groups`](@ref)

## `value_support`


The `Distributions.ValueSupport` a leaf's draws take, in the type domain.

Fixes the `ValueSupport` an [`Uncertain`](@ref) leaf reports on its own
supertype, so a leaf that does not subtype `Distribution` can still be made
uncertain. A leaf that subtypes `Distribution` reports the support it already
declares; any other leaf is read off `Base.eltype`, integer-valued draws being
`Discrete` and anything else (including a leaf declaring no `eltype`)
`Continuous`. A duck-typed leaf therefore needs no method here unless it wants a
support its element type does not imply.

# Arguments
- `L`: the leaf TYPE (not an instance) whose value support is read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.value_support(Gamma{Float64})

# output

Continuous
```

```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.value_support(Poisson{Float64})

# output

Discrete
```

# See also
- [`is_composable`](@ref): the matching admission gate for a leaf.
- [`Uncertain`](@ref): the wrapper whose supertype this fixes.

## `varying`


Build a [`Varying`](@ref) context-indexed leaf.

`varying(f; covariate = :time, reference = f(0.0))` wraps a map `f` (a covariate
value to a `UnivariateDistribution`) as a leaf that varies with the named
`covariate`. The `reference` distribution is used when the leaf is queried
without a context; it defaults to `f(0.0)` (the map at the origin), which suits a
`:time` covariate — pass an explicit `reference` for a categorical covariate
where `f(0.0)` is not meaningful.

# Arguments
- `f`: map from a covariate value to a `UnivariateDistribution`.

# Keyword Arguments
- `covariate`: the [`Context`](@ref) field name to read (default `:time`).
- `reference`: the distribution used without a context (default `f(0.0)`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

# An onset->admit delay whose mean shortens over calendar time.
d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t); covariate = :time)
mean(d)                                   # the reference (t = 0)
mean(instantiate(d, Context(time = 5.0))) # the delay at t = 5

# output

3.0
```

# See also
- [`Varying`](@ref): the leaf type.
- [`instantiate`](@ref): resolve against a context.

## `with_covariates`


Add or override covariates on a [`Context`](@ref), returning a new context.

`with_covariates(ctx; kwargs...)` is how the sampling layer of the *uncertain
distributions* work threads its *latent* index into the same covariate channel
an *observed* covariate uses: starting from a per-record observed context (calendar
`time`,
`region`), it adds the parameter values it has sampled
(`with_covariates(ctx; inc_shape = θ)`), and a [`Varying`](@ref) leaf keyed on
that name resolves against them exactly as a time-varying leaf resolves against
`time`. Observed and latent indices are the same covariate channel; the only
difference is who fills the slot — the data, or the sampler.

The context is one shared bag keyed by bare name, so two components that pick
the same name would collide. `with_covariates` therefore only adds names: a name
the context already carries is an error. Re-bind an existing covariate with
[`rebind_covariates`](@ref).

# Arguments
- `ctx`: the [`Context`](@ref) to extend.

# Keyword Arguments
- `covariates...`: new covariate `name = value` pairs to add.

# Examples
```jldoctest
using ComposedDistributions

base = Context(time = 4.0)                       # observed covariates
drawn = with_covariates(base; inc_shape = 2.3)   # sampler adds a latent param
(drawn.covariates.time, drawn.covariates.inc_shape)

# output

(4.0, 2.3)
```

# See also
- [`rebind_covariates`](@ref): change covariates the context already carries.
- [`Context`](@ref), [`instantiate`](@ref), [`Varying`](@ref).
