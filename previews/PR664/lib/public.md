# Public API — ComposedDistributions.jl

    ComposedDistributions

Join the delays between events, such as symptom onset, admission and death, into
one distribution that you can simulate from and fit to data. Any univariate
distribution from `Distributions.jl` works as a delay. Compose delays into
chains ([`Sequential`](@ref)), independent branches ([`Parallel`](@ref)), fixed-probability or racing one_of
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
  edge                param  node        role   value  support      prior
  ──────────────────  ─────  ──────────  ─────  ─────  ───────────  ─────
                             Parallel    node
  onset_admit                Sequential  node
  onset_admit.step_1         Gamma       node
  onset_admit.step_1  alpha  Gamma       param  2.0    (0.0, Inf)
  onset_admit.step_1  theta  Gamma       param  1.0    (0.0, Inf)
  onset_admit.step_2         LogNormal   node
  onset_admit.step_2  mu     LogNormal   param  0.5    (-Inf, Inf)
  onset_admit.step_2  sigma  LogNormal   param  0.4    (0.0, Inf)
```

## `@events`


Build an event tree from a diagram of its events and their delays.

A diagram joins the names of the events.
Each line `name ~ delay` below it gives the delay of the step to that event, and
`@events` returns the tree.
With no such lines it returns an [`EventSkeleton`](@ref), a diagram to fill with
[`fill_events`](@ref)`(skeleton; name = delay, ...)`, so one diagram serves
several diseases or settings.

A delay is anything [`fill_events`](@ref) takes: a distribution, a plain number,
a `(delay, probability)` pair, [`no_event`](@ref)`()` or another tree.
Inside it, `name ~ prior` marks an unknown parameter, as in
[`@uncertain`](@ref).
Every event needs a delay, or none has one.

The operators (parentheses group for precedence):

- `→` (`\to`, typed `\to<tab>`) chains events into a [`Sequential`](@ref); a
  nested `→` chain flattens into one sequential of all events.
- `|` branches into a one_of outcome. Whether the node becomes a
  fixed-probability [`Resolve`](@ref) or a racing-hazard [`Compete`](@ref) is
  decided at fill time by the fill value type (see [`fill_events`](@ref)), so
  `|` stays one syntax.
- `&` runs branches in [`Parallel`](@ref).

A bare identifier is an event name and becomes a named hole, the key the fill
substitutes. A nested one_of or parallel group inside a `→` chain is named
deterministically from its branches (`_or_` for one_of, `_and_` for parallel,
e.g. `death | discharge` names its enclosing step `death_or_discharge`); a fill
names only the branch holes, never the group.

# Arguments
- `body`: a diagram, or a `begin ... end` block with one diagram and the delays.

# Examples
```jldoctest
using ComposedDistributions, Distributions

@events begin
    onset → admission → (death | discharge)
    onset ~ Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    admission ~ LogNormal(0.5, 0.4)
    death ~ (Gamma(1.5, 1.0), 0.3)
    discharge ~ Gamma(2.0, 1.5)
end

# output

Sequential (3 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
├─ admission: LogNormal(0.5, 0.4)
└─ death_or_discharge: Resolve (2 outcomes)
   ├─ death (p = 0.3): Gamma(1.5, 1.0)
   └─ discharge (p = 0.7): Gamma(2.0, 1.5)
```

```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: fill_events

skeleton = @events onset → admission
tree = fill_events(
    skeleton; onset = Gamma(2.0, 1.0), admission = LogNormal(0.5, 0.4)
)
event_names(tree)

# output

(:origin, :onset, :admission)
```

# See also
- [`EventSkeleton`](@ref): the topology type this builds.
- [`fill_events`](@ref): fill the holes to build the concrete tree.
- [`sequential`](@ref), [`parallel`](@ref), [`resolve`](@ref),
  [`compete`](@ref): the verbs the fill lowers to.

## `@uncertain`


Mark the unknown parameters of a distribution, each with its prior.

`name ~ prior` among the arguments of a call says that the parameter `name` is
unknown and has that prior.
Everything else in the expression is left as it is, so it can be one
distribution or a whole tree.

- The other arguments are fixed. Each is given by name, or in the order of the
  parameters that are not named.
- It works for any distribution, for a name such as `Distributions.Gamma`, and
  for a function that builds a leaf, such as the modifiers of
  ModifiedDistributions, by the names [`composed_to_table`](@ref) gives.
- A prior can have unknown parameters itself.

`f(name ~ prior, other)` is [`uncertain`](@ref)`(f, :name => prior, other)`,
which does the same for names that are not known until the code runs.

# Arguments
- `expr`: an expression that builds a distribution or a tree.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# `alpha` is unknown, `theta` is fixed.
@uncertain Gamma(alpha ~ Normal(0.7, 0.2), theta = 1.0)

# One leaf of a tree.
@uncertain sequential(
    :onset => Gamma(alpha ~ LogNormal(0.7, 0.2), 1.0),
    :admit => LogNormal(0.5, 0.4)
)

# output

Sequential (2 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`uncertain`](@ref): the function this expands to.
- [`@events`](@ref): the same `~` inside a diagram of a tree.

## `AbstractComposedDistribution`

    AbstractComposedDistribution{F<:VariateForm, S<:ValueSupport}

Supertype of the composer nodes that combine named child distributions into an
event tree: the multivariate [`Sequential`](@ref) / [`Parallel`](@ref) /
[`Choose`](@ref) and the univariate one_of family
([`AbstractOneOf`](@ref): [`Resolve`](@ref) / [`Compete`](@ref)). Parametric on
variate form so the one supertype spans both.

Required methods a concrete subtype implements (the node interface; see
[Writing a new composer node](@ref new-composer-node) for the full contract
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

The generic contract does not cover `event_names`/`event_tree`, top-level
`rand`/`logpdf` when the node is the root of a tree, or `Base.show`; a new node
defines its own methods for those it needs.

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

## `Branching`


    Branching{O, C, K, S}

A distribution over branching trees, built with [`branching`](@ref).

`rand` draws a tree as `(; individuals, children, obs_time)`, and `logpdf`
scores an observed tree with right-censoring at its `obs_time`.

# Fields
- `offspring`: the number of potential children per individual.
- `course`: an individual's own course from its birth, or `nothing`.
- `child`: one potential child's resolution from its parent's birth.
- `seeds`: how ancestors arrive: `nothing` (one at time 0), their times, or
  the law of the gap between arrivals.
- `parent_events`: internal; the events of the parent's course that the
  course and the child read, found once when the law is built.

# See also
- [`branching`](@ref): the constructor.

## `BranchingTree`


    BranchingTree

The variate form of a [`Branching`](@ref) distribution: one branching tree,
drawn and scored as `(; individuals, children, obs_time)`.

## `CentredPoolPrior`

The centred latent's prior marker, carried on the `prior` column of a centred
pooled parameter's row.

It is not a fixed distribution (the population depends on the estimated
hyperparameters), so DistributionsInference.jl's
`to_logdensity`/`logdensity` scores it separately
([`pool_centred_logprior`](@ref)) and skips it in the fixed per-row prior
sum.
A non-`nothing` entry, so the row still counts as estimated.

Reached by qualified name from outside this package — DistributionsInference.jl's
fit-protocol extension pattern-matches on this marker to translate a
centred-pooled row's prior to `nothing`.

See also: [`centred_pool_rows`](@ref), [`pool_centred_logprior`](@ref),
[`pool`](@ref)

## `ClosedGroup`


    ClosedGroup{P, C, G, D, X, B}

A distribution over the histories of a closed group in which every event is
seen, built with
[`closed_group`](@ref ComposedDistributions.closed_group).

# Fields
- `pair`: the contact interval, from when a person starts passing it on to
  when they would catch another.
- `course`: the timed stays of a person's course, as a `sequential` tree.
- `passing`: which stay of the course passes it on, counted from the stay
  that starts when a person is caught.
- `returns`: whether the last stay ends with the person susceptible again.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`.
- `moves`: the rate of moving to group `i` from group `j`.
- `by_date`: the factor on every pair rate by date, or `nothing`.
- `exits`: the other ways out of susceptible, each a law of the time since
  a person became susceptible, by the name of its event.
- `by_type`: the factor on the pair rate from a person of each type, or
  `nothing`.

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

## `GroupHistory`


    GroupHistory

The variate form of a [`ClosedGroup`](@ref ComposedDistributions.ClosedGroup)
distribution: the history of one group, drawn and scored as
`(; start, events, obs_time)`.

## `GroupedBranching`


    GroupedBranching{L, K, P, S}

A [`Branching`](@ref) whose individuals are in groups, built with
[`branching`](@ref) and its `groups` keyword.

# Fields
- `laws`: the law of an individual of each group.
- `groups`: how the potential children of one individual of each group (columns)
  are spread over the groups (rows), as expected numbers or as shares.
- `start`: the chance that an ancestor is in each group.
- `sizes`: how many can be born into each group, or `nothing` for no limit.
- `alike`: whether the course, and the child, is one law for every group.
- `names`: the names of the groups in order, or empty for groups by number.

# See also
- [`branching`](@ref): the constructor.

## `MovingBranching`


    MovingBranching{B, F, Q}

A [`GroupedBranching`](@ref) whose individuals move between the groups, built
with [`branching`](@ref) and its `groups` and `moves` keywords.

# Fields
- `groups`: the law of the individuals, by the group they are born in.
- `offspring`: the function that gives the offspring law from its mean, or the
  law itself.
- `moves`: the rates of moving to each group (rows) from each (columns).

# See also
- [`branching`](@ref): the constructor.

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

## `RecordGroups`

    RecordGroups

What [`group_records`](@ref) returns, for `logpdf`.

The type is public so that a fitting package can give grouped records a method
of its own.

# Fields
- `groups`: a tuple with a member for each concrete type of record. Its `rows`
  are the distinct records and `counts` how often each occurs. `windows` and
  `selected` hold what the records share, or `nothing`.
- `days`: the records of dates known to a day, or to a range of them, that are
  scored together, or `nothing`. They are not in `groups`.

See also: [`group_records`](@ref)

## `TruncatedBranching`


    TruncatedBranching

A [`Branching`](@ref) observed to a horizon, from
`truncated(b; on = :birth, upper)`.

# Fields
- `tree`: the tree law.
- `upper`: the observation horizon.

## `TruncatedTree`

A composed tree whose records are truncated on one event.

Built by `truncated(tree; on = event)`. Scoring a record divides the tree's
record likelihood by the probability that event `on` had happened by the
record's `obs_time`, given the record's origin, so a data set holding only
cases whose `on` event was seen by the cut-off is scored without bias. With
the reserved field `obs_window = δ`, the selection is instead that `on`
happened in `[obs_time - δ, obs_time]`. Every record needs an `obs_time`.

See also: [`reserved_record_fields`](@ref)

## `as_mixture`


Lower a [`Resolve`](@ref) node to a `Distributions.MixtureModel`.

Returns the `MixtureModel` over the outcome delays weighted by the branch
probabilities, the marginal time-to-resolution regardless of which outcome
occurs.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(1.5, 1.0), 0.3),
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

## `branching`


    branching(offspring, course, child; seeds = nothing)
    branching(offspring, child; seeds = nothing)
    branching(
        offspring, course, child;
        groups, start = 1, moves = nothing, sizes = nothing, seeds = nothing
    )
    branching(
        offspring, child;
        groups, start = 1, moves = nothing, sizes = nothing, seeds = nothing
    )

Build a [`Branching`](@ref) distribution over branching trees.

The name comes from the branching process.
Every other composer describes the events of one individual.
`branching` repeats such trees individual by individual: each potential child
that ends in `:birth` starts a new individual, with its own course and
children.
In an outbreak an individual is a case, a birth is an infection and a child's
delay is the generation time; for dividing cells a birth is a division.

Each individual draws `n ~ offspring` potential children.
Each potential child is resolved by the `child` tree, measured from its
parent's birth: its `:birth` outcome starts a new individual at that time, and
any other outcome blocks it.
A plain distribution as `child` is a child that is always born.
With [`during`](@ref) as `child`, children are born at a constant rate while
their parent is in one step of its course.
Each individual's own course is one draw of the `course` tree, measured from
its birth; the two-argument form has no course.

A child's trees read its parent's course through covariates named
`parent_<event>`, with [`varying`](@ref) leaves: the parent's event times from
the parent's birth for `child`, and from the child's birth for `course`.
A course that is a single delay is the event `course`.
A parent's event that did not happen is `Inf`.
One not seen by a record's `obs_time` is read as `Inf` by a cut-off at it,
`varying(Dirac; covariate = :parent_<event>, reference = Dirac(Inf))`, which
acts the same before `obs_time` whether the event comes later or never.
For any other read, `logpdf` averages the parent's score over when the event
happens past `obs_time`, jointly with every child and child's course that reads
it, plus the chance that it never happens.
It does so for one such event of a course that is a single delay, or a chain
whose earlier steps were seen; two such events, an event after a step not seen,
a race or split as the course, or an average inside another, are errors.
Any other covariate is an error.

Ancestors (individuals with no parent) arrive by `seeds`: one at time 0 by
default, at given times when `seeds` is a vector, or, when `seeds` is a
distribution, at the sums of independent gaps drawn from it, starting from
time 0.
A gap law with a `time` covariate (a [`varying`](@ref) leaf) is resolved at the
previous arrival, which gives a rate that changes over time.
`logpdf` scores the arrival gaps and the chance that no further ancestor had
arrived by `obs_time`.
A draw with a gap law needs a budget (`max_time`, `max_individuals` or
`max_generations`), since arrivals do not stop on their own.

With `groups`, each individual is in a group, such as an age band or a place.
`groups[i, j]` is for the potential children in group `i` of one individual in
group `j`, as for the `coupling` of a ComposableRecurrences `Recurrence`.
Each potential child's group is drawn from the shares of its parent's column.
`offspring`, `course` and `child` are each one law for every group, or a vector
with a law for each: `offspring[j]` and `child[j]` are for a parent in group
`j`, and `course[j]` for an individual in it.
How many children a parent has comes from one of two places:

- `offspring` is a function of the mean, such as `Poisson` or
  `R -> NegativeBinomial(k, k / (k + R))`: column `j` of `groups` holds expected
  numbers, and adds up to the mean for group `j`.
- `offspring` is a distribution, or a vector of them: it has its own mean, and
  each column of `groups` adds up to 1, or to that mean.

Groups can have names, with
`groups = (ward = (icu = 0.2, home = 0.8), icu = (ward = 1.0,))` for what each
gives to others; one not said is zero.
Laws for each group are then by name, as in `(ward = ..., icu = ...)`, and so
are `start`, `moves` (rates of leaving, `(ward = (icu = 0.1,),)`) and `sizes`.
A group that is only ever given to, such as `home`, has no children and needs
no law for them.
The groups of a drawn tree, and of a tree to score, are then names.

The offspring laws can be of different families.
Give them as a tuple when their parameters are fitted, so that the type of the
result is known.
A `course` or a `child` has the same shape and families in every group.
Every individual of a drawn tree has a `group`, and `logpdf` averages over each
one that is `missing`.
The average over a parent's event not seen by `obs_time` is not available with
groups.

With `moves` as well, individuals move between the groups at constant rates:
`moves[i, j]` is the rate of moving to group `i` from group `j`, and each column
adds up to zero, as `move_rates` of ComposableStructure gives.
A child's group comes from the column of the group its parent is in at that
birth.
A parent's mean number of potential children is the mean of the column totals
over where it goes, weighted by the density of the delay to a birth, and the
times of births are weighted in the same way.
The `group` of an individual is the one it is born in, and is the one that
`child` is for.
Each step of a `course` has the law of the group the individual is in when that
step starts.
`offspring` is one law, or one function of the mean, for every group.
Every individual of a drawn tree has `moves`, a vector of the `time` from its
birth and the `group` of each, and `logpdf` scores them.

What an individual does after `obs_time` then matters when the columns of
`groups` have different totals, so `logpdf` takes a tree with one of:

- columns of `groups` with the same total;
- births alone (`observed = :births`), with a `Poisson` offspring law;
- `moves_until`, the time that the moves in the record go up to, after which an
  individual stays where it is. A tree drawn with no end of follow-up has it.

Any other is an error, as are moves or groups that are `missing`.

With `sizes`, only so many can ever be born into each group, as when a case can
be infected once.
A potential child of group `i` is born with the chance `left / sizes[i]`, where
`left` is how many of the `sizes[i]` have not been born, and is not seen
otherwise.
An ancestor counts towards the size of its group.
`sizes[i]` is how many can be infected, and row `i` of `groups` is for a group
where all of them still can be.
With 30 of a group's 300 immune at the start, `sizes[i]` is 270, and row `i` is
0.9 times what it is with no immunity, as one contact in ten is with someone
immune.
A tree of such a law is a record of births alone (`observed = :births`), with
every group known.
`sizes` does not go with `moves`, nor with a forecast from `given`.
`lower` draws from a pool of each size, which is what a large group does on
average; the ancestors passed as `add` are drawn from it too.

The composer is the tree law only.
Right-censoring at an observation time is the tree record's `obs_time`, and
`truncated(b; on = :birth, upper = T)` is the law of a tree observed to `T`.

# Arguments
- `offspring`: a discrete distribution of potential children per individual, or,
  with `groups`, a function that gives one from its mean.
- `course`: a composed tree, or a plain distribution, for an individual's
  course.
- `child`: a [`compete`](@ref) or [`resolve`](@ref) node with a `:birth`
  outcome, a plain distribution of the time from the parent's birth, or
  [`during`](@ref) a step of the parent's course.
  With `groups`, each of these three can be a vector with one for each group,
  or a named tuple when the groups have names.
- `seeds`: `nothing`, a vector of ancestor times, or the distribution of the
  gap between ancestor arrivals.
- `groups`: a square matrix of how the potential children of one individual of
  each group (columns) are spread over the groups (rows), or the same by name.
- `start`: with `groups`, the group of an ancestor (default 1), or the chance of
  each group.
- `moves`: with `groups`, a square matrix of the rates of moving to each group
  (rows) from each (columns), or `nothing` when nobody moves.
- `sizes`: with `groups`, a vector of how many can ever be born into each, or
  `nothing` for no limit.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(0.8), Exponential(5.0))
tree = rand(MersenneTwister(1), b)
(length(tree.individuals) >= 1, isfinite(logpdf(b, tree)))

# output

(true, true)
```

Children and adults, whose delays differ:

```jldoctest
using ComposedDistributions, Distributions, Random

outbreak = branching(
    Poisson, [Gamma(2.0, 1.5), Gamma(2.0, 2.0)], Gamma(2.0, 2.5);
    groups = [1.0 0.3; 0.4 0.7], start = 1
)
tree = rand(Xoshiro(1), outbreak; max_time = 15.0)
(tree.individuals[1].group, isfinite(logpdf(outbreak, tree)))

# output

(1, true)
```

A patient who goes between a ward and an intensive care unit until they leave,
with a delay from each place.
Each stay is an individual with one child, the next stay:

```jldoctest
using ComposedDistributions, Distributions, Random

stays = branching(
    Bernoulli, (ward = Gamma(2.0, 3.0), icu = Gamma(3.0, 2.0));
    groups = (
        ward = (icu = 0.2, home = 0.7, died = 0.1),
        icu = (ward = 0.9, died = 0.1),
    ), start = :ward
)
patient = rand(Xoshiro(6), stays)
[stay.group for stay in patient.individuals]

# output

6-element Vector{Symbol}:
 :ward
 :icu
 :ward
 :icu
 :ward
 :home
```

A household of four, each infected at most once:

```jldoctest
using ComposedDistributions, Distributions, Random

contacts = [i == j ? 0.0 : 0.5 for i in 1:4, j in 1:4]
household = branching(
    Poisson, Gamma(2.0, 1.5); groups = contacts, sizes = ones(4)
)
tree = rand(Xoshiro(1), household)
(length(tree.individuals) <= 4, isfinite(logpdf(household, tree)))

# output

(true, true)
```

# See also
- [`Branching`](@ref): the distribution type.
- [`GroupedBranching`](@ref ComposedDistributions.GroupedBranching) and
  [`MovingBranching`](@ref ComposedDistributions.MovingBranching): the types
  with `groups` and with `moves`.
- [`open_individuals`](@ref ComposedDistributions.open_individuals):
  individuals whose children are not fully seen.

## `centred_pool_rows`


The centred pooled parameters' `(path, param, pool)` rows, in table order,
as a `Tuple`.

Collected from one `_ParamSink` walk (typically at
`to_logdensity` construction time) — the same zero-extra-work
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
rows = ComposedDistributions.centred_pool_rows(tree)
foreach(println, rows)

# output

((:north,), :alpha, pool(:region, Beta(2.0, 3.0)))
((:south,), :alpha, pool(:region, Beta(2.0, 3.0)))
```

# See also
- [`CentredPoolPrior`](@ref), [`pool_centred_logprior`](@ref)

## `chain_summary`


    chain_summary(tree)

The size, number of generations, duration and extinction of a branching
tree.

`size` is the number of individuals, `generations` the number of generations,
`duration` the time from the first birth to the last, and `extinct` is true
when no individual is open, so the tree ended on its own.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: chain_summary

individuals = (;
    id = 1:3, parent = [0, 1, 1], generation = [0, 1, 1],
    birth_time = [0.0, 4.0, 6.5], open = [false, false, false],
)
chain_summary((; individuals))

# output

(size = 3, generations = 2, duration = 6.5, extinct = true)
```

The share of trees that ended on their own is
`mean(t -> chain_summary(t).extinct, trees)`.

# See also
- [`offspring_counts`](@ref): the children of each individual.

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
  data-driven or computed names. An alternative may instead be
  `name => (dist, predicate)`, a predicate of the covariates (a `NamedTuple`)
  returning `true` when it applies; such alternatives are tried in order, and
  the last alternative is then a bare `name => dist` fallback.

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

# Severe for over-65s in the north, mild otherwise: the rule stays in the
# model, and a draw records the alternative it picked.
d = choose(
    :severe => (Gamma(4.0, 1.5), x -> x.age > 65 && x.region === :north),
    :mild => Gamma(2.0, 1.0); selector = :severity
)
instantiate(d; age = 72, region = :north) == Gamma(4.0, 1.5)

# output

true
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

## `closed_group`


    closed_group(pair, course, stay; returns = false, groups = nothing,
        moves = nothing, by_date = nothing, exits = (), by_type = nothing)

Build a [`ClosedGroup`](@ref ComposedDistributions.ClosedGroup) distribution
over the histories of a closed group seen from time 0 to its `obs_time`, in
which every event is seen.

Each person is caught, then goes through the timed stays of `course`.
`course` is a `sequential` tree of delays, and its names are the events that
end each stay, as everywhere in ComposedDistributions.
In

```julia
sequential(
    :infectious => Gamma(3.0, 1.0), :recovered => Gamma(2.0, 2.0),
    :waned => Gamma(5.0, 4.0)
)
```

a person caught at time 0 has a latent stay of `Gamma(3.0, 1.0)` that ends
when they become `:infectious`, an infectious stay of `Gamma(2.0, 2.0)` that
ends when they have `:recovered`, and an immune stay of `Gamma(5.0, 4.0)`
that ends when their immunity has `:waned`.
With `returns = true` the last stay ends with the person susceptible again,
so they can be caught again; with `returns = false`, the default, the course
happens once and the person stays as they are after its last event.
`stay` is the stay that passes it on, given as a [`during`](@ref) child, here
`during(:infectious)` for the infectious stay.
Being caught is the event `:birth`, as in the records of
[`branching`](@ref), so `during(:birth)` is the stay that starts when a person
is caught.
`during` says only when a person passes it on, and the stay is one stay of
the course.

`pair` is the contact interval of Kenah et al. (2008): the time from when
person `j` starts passing it on to when `j` would catch person `i`.
Its hazard is the rate per unit of time, such as per day, at which `j`
catches `i`.
With [`branching`](@ref), `during` takes a `Poisson` offspring law whose mean
is for a person whose stay is of average length; here there is no offspring
law and nothing is spread over an average stay.
It is counted only while `i` can be caught and `j` is passing it on, so nobody
is charged for contact while they cannot be caught, and its clock runs from
when `j` started passing it on, whatever happens to `i`.

With `groups`, each person is in a group, such as a place.
`groups[i, j]` multiplies the rate at which a person in group `j` catches one
in group `i`; the identity matrix is contact only within a group.
With `moves` as well, people move between groups at constant rates:
`moves[i, j]` is the rate of moving to group `i` from group `j`, and each
column adds up to zero, as for [`branching`](@ref).
A move does not restart a stay.

With `by_date = (; breaks, multipliers)`, every pair rate is multiplied by a
factor that changes with the date, such as for a lockdown or a school
holiday, as in `piecewise_effect` of ModifiedDistributions.
The factor is `multipliers[1]` before `breaks[1]`, `multipliers[k + 1]` from
`breaks[k]`, and the last one after the last break, so there is one more
multiplier than break.
Dates are on the same clock as the history, from time 0, while the contact
interval runs from when each person started passing it on:

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    by_date = (breaks = [20.0, 50.0], multipliers = [1.0, 0.3, 0.8])
)
```

is contact as usual up to day 20, at 0.3 of that from day 20 to day 50, and
at 0.8 of it after.

`exits` says how else a person stops being susceptible, and leaving that way
is final.
Each exit is a law by event, given as a named tuple or as `event => law`
pairs, with the law the time from when the person became susceptible to when
they would leave that way: from time 0 for someone susceptible at the start,
and from when their immunity wanes with `returns = true`.
The exits compete with being caught and with each other.
A person who leaves has that event, is not caught again and does not start
the course, so

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    exits = (; vaccinated = Exponential(60.0))
)
```

is a group in which susceptible people are vaccinated after a mean of 60
days, and a vaccinated person can no longer be caught.
An exit takes no factor by date or group.

`by_type` says how much more some people pass it on than others, for a
reason that is seen.
Each person has a type, a whole number from 1 given as `type` in their row
of `start`, which does not change.
With `by_type = (; passes_on)`, `passes_on[k]` multiplies the pair rate from
a person of type `k`, along with the factors by group and date, so

```julia
closed_group(
    Gamma(2.0, 2.0), course, during(:infectious);
    by_type = (; passes_on = [1.0, 4.0])
)
```

is a group in which people of type 2 pass it on at four times the rate of
people of type 1.
The type of each person is seen: a type that is not seen would mix over the
types each person could have, and the log of the summed hazards at each
catch would tie people together, so the score would no longer go pair by
pair.

A history is `(; start, events, obs_time)`:

- `start`: for each person, `(; state, group)` at time 0, and their `type`
  with `by_type`. `state` is `:susceptible`, `:birth`, an event of the course
  or an exit, the last one they had; a stay that is under way at time 0 is
  taken to start then.
- `events`: rows `(; time, id, event, group)`: the person `id`, numbered as
  the rows of `start`, has `event` at `time`. `event` is `:birth`, an event of
  the course, an exit or `:moved`, and `group` is the person's group after
  it.
- `obs_time`: the end of follow-up. A stay not seen to end by then counts up
  to it.

Times are continuous: someone is caught only by a person who started passing
it on strictly before.
Records in whole days have ties, such as someone caught on the day their only
source became infectious, and a tie of that kind is an error.
Place each event within its day so that their order is right, for example a
catch half a day after the start of the stay that passed it on, and the score
treats those as exact times.

`rand(rng, d; start, obs_time)` draws one.

The score is exact when everyone mixes as `groups` says. It is not a good
model when some people pass it on far more than others for reasons it does
not include; `by_type` includes a reason that is seen, but not one that is
not. Events that are not seen, and people caught from outside the
group, are errors.

# Arguments
- `pair`: the contact interval, a univariate distribution.
- `course`: the timed stays of a person's course, a `sequential` tree of
  delays.
- `stay`: the stay that passes it on, `during(from)` with `from` the event
  that starts it or `:birth`.

# Keyword Arguments
- `returns`: whether the last stay ends with the person susceptible again.
- `groups`: the factor on the pair rate to a person in group `i` from one in
  group `j`, or `nothing` for one group.
- `moves`: the rate of moving to group `i` from group `j`, or `nothing` when
  nobody moves.
- `by_date`: `(; breaks, multipliers)`, the factor on every pair rate by
  date, or `nothing` for none.
- `exits`: the other ways out of susceptible, or `()` for none. For a fit,
  give a named tuple of laws by event, such as
  `(; vaccinated = Exponential(θ))`, so that the names are in the law's type
  however it is passed. `event => law` pairs give the same law but may lose
  this, and Enzyme can then refuse the gradient with an error: a vector
  always loses it, and a pair or tuple can when passed on through another
  function.
- `by_type`: `(; passes_on)`, the factor on the pair rate from a person of
  each type, or `nothing` for none.

# Examples

```jldoctest
julia> using Distributions, Random

julia> course = sequential(
           :infectious => Gamma(3.0, 1.0), :recovered => Gamma(2.0, 2.0),
           :waned => Gamma(5.0, 4.0)
       );

julia> d = ComposedDistributions.closed_group(
           Exponential(2.0), course, during(:infectious); returns = true
       );

julia> start = [(state = i == 1 ? :infectious : :susceptible, group = 1)
           for i in 1:4];

julia> x = rand(Xoshiro(1), d; start, obs_time = 10.0);

julia> [(round(e.time; digits = 2), e.id, e.event) for e in x.events[1:3]]
3-element Vector{Tuple{Float64, Int64, Symbol}}:
 (2.65, 2, :birth)
 (3.15, 1, :recovered)
 (5.77, 2, :infectious)

julia> round(logpdf(d, x); digits = 3)
-14.828
```

Person 2 is caught at 2.65 by person 1, who then recovers, and becomes
infectious at 5.77.

# References
Kenah E, Lipsitch M, Robins JM (2008). Generation interval contraction and
epidemic data analysis. Mathematical Biosciences 213(1):71-79.

# See also
- [`branching`](@ref): the same contact interval with an open group, as a
  branching process.

## `cluster_share`


    cluster_share(trees; size)

The share of clusters with more than `size` individuals.

A cluster is an ancestor, whose parent is not an individual of the tree, with
all of its descendants.
One tree can hold several clusters, and a vector of trees pools the clusters
of all of them.
A cluster with open individuals counts at its size so far, so for a tree
still growing the share is a lower bound.
No trees, a tree with no individuals or a loop in `parent` is an error.

# Arguments
- `trees`: a branching tree, or a vector of them.

# Keyword Arguments
- `size`: the cluster size to exceed.

# Examples
```jldoctest
using ComposedDistributions
using ComposedDistributions: cluster_share

individuals = (;
    id = 1:6, parent = [0, 1, 1, 0, 0, 5], generation = [0, 1, 1, 0, 0, 1],
    birth_time = [0.0, 3, 4, 1, 2, 6], open = falses(6),
)
cluster_share((; individuals); size = 1)

# output

0.6666666666666666
```

# See also
- [`chain_summary`](@ref): the size and fate of one tree.

## `compete`


Build a [`Compete`](@ref) node, in which the first outcome to happen wins.

Each outcome is a name and a delay.
The chance of each outcome follows from the delays, and so does the time to it.
To give the chances instead use [`resolve`](@ref).

An outcome can be a chain of delays, such as a move to intensive care and then the stay there: the first steps race, the winner decides which chain is entered, and the rest of that chain follows.
For a race between whole chains, give the total time of each as one delay, as in `compete(:home => home, :out => convolved(icu, out))`.

# Arguments
- `outcomes`: two or more `name => delay` pairs, each giving the outcome
  name (a `Symbol`) and the delay to it if nothing else happened first.
  A single named tuple `(name = delay, …)` is the equivalent
  positional spelling for hand-written outcomes; use Pairs for data-driven or
  computed names. Literal names, in either spelling, stay in the node's type,
  so a function building the node infers its type; names computed at run time
  do not.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling for hand-written outcomes.
node = compete((death = Gamma(2.0, 3.0), recover = Gamma(3.0, 2.0)))
map(p -> round(p; digits = 6), probs(node))

# output

(death = 0.5248, recover = 0.4752)
```

```jldoctest
using ComposedDistributions, Distributions

# A patient goes home, or first gets worse and is in intensive care for a time.
stay = compete(
    :home => Gamma(2.0, 2.5),
    :worse => sequential(:icu => Gamma(2.0, 4.0), :discharge => Gamma(3.0, 2.0))
)
event_names(stay)

# output

(:origin, :home, :icu, :discharge)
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
  bare `UnivariateDistribution` is a leaf branch. A plain number is a fixed
  value, so `level = 1.5` is `level = Dirac(1.5)`.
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
- `support`: the range the parameter can take (a `:param` row), or `nothing`
  when it is not known (see [`param_supports`](@ref)) and on other rows.
- `prior`: the attached spec of an [`uncertain`](@ref) parameter (a `:param`
  row) — a distribution, a [`pool`](@ref)`(...)` group, or the
  [`no_prior`](@ref)`()` marker (free, with no prior) — or `nothing` for a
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
types, and a `Varying` leaf's `map` attribute, a combined delay's `method`
solver and a pooled parameter's [`pool`](@ref) spec are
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
 ComposedDistributions.Parallel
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
- `get_dist`: the peel a wrapped leaf's per-layer rows follow.

## `density_scale`

    density_scale(law)

The width over which the density of `law` changes, or `0.0` when it is not
known.

Grouped records of dates are scored faster when every delay has one (see
[`group_records`](@ref)).
It is known for a `Gamma`, `Exponential`, `Weibull`, `LogNormal`, `Normal` and
`Uniform`, for one of these that is truncated, shifted or scaled, and for a
mixture of any of them.
Any other law gives `0.0`, and its records are scored one at a time.

Add a method for a law of your own whose density is smooth between its ends and
its `density_breaks`, and is not infinite except at zero.
Its standard deviation will do for a law with one peak and no sharp start.

# Arguments
- `law`: the delay.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.density_scale(Normal(5.0, 2.0)),
ComposedDistributions.density_scale(Beta(2.0, 3.0))

# output

(2.0, 0.0)
```

See also: [`group_records`](@ref)

## `draw_priors`


    draw_priors([rng], d)

The same tree, or law of a tree, with a draw from its prior in place of each
parameter that has one.

Each prior is drawn once, however many places a [`shared`](@ref) leaf or a
[`pool`](@ref) puts it in.
`rand(draw_priors(tree), 100)` is then 100 people with the same parameters, as
in one study, where `rand(tree, 100)` is 100 people who each have their own.

# Arguments
- `rng`: a random number generator.
- `d`: a tree, a delay or a [`branching`](@ref) law.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: draw_priors

tree = @uncertain sequential(
    :onset_admit => Normal(mu ~ Normal(20.0, 5.0), sigma = 0.1),
    :admit_death => Gamma(2.0, 4.0)
)
study = draw_priors(Xoshiro(1), tree)
spread(x) = maximum(x.onset_admit) - minimum(x.onset_admit)
spread(rand(Xoshiro(2), study, 100)) < 1 < spread(rand(Xoshiro(2), tree, 100))

# output

true
```

See also: [`uncertain`](@ref), [`has_uncertain`](@ref)

## `during`


    during(from; until = nothing)

A `child` for [`branching`](@ref) that is born only while its parent is in one
step of its course.

The step starts at the event `from` of the parent's course and lasts to the
next event, or to `until`.
Births come at a constant rate within it, and the `offspring` law has to be
`Poisson`.
Its mean is the mean number of children of a person whose stay is of average
length.
The rate per day is that number over the average stay, so someone who stays
twice as long has twice as many on average.
With 4.8 days infectious on average, `Poisson(2.0)` is a rate of 2.0 / 4.8 a
day, and 4.0 children on average for someone infectious for 9.6 days:

```julia
person = sequential(:infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6))
branching(Poisson(2.0), person, during(:infectious))
```

The course is a [`sequential`](@ref) or [`parallel`](@ref) tree, and its events
are named as in [`event_names`](@ref).
`during(:birth)` starts at the start of the course.
A stay can end in a `resolve` or `compete` step, at whichever outcome happens.
`until` names such a step, and not one of its outcomes.
The steps of the stay have to be certain to end.

A tree of such a law is a record of births alone (`observed = :births`), as the
children still to come from someone whose stay has not ended are not known.
`logpdf` counts the stay up to `obs_time`, whether it ends after that or not.
`during` goes with `groups` and `sizes`, but not with `moves`, a forecast from
`given`, or `lower`.

# Arguments
- `from`: the event of the parent's course that starts the stay.

# Keyword Arguments
- `until`: the event that ends it, or the name of a `resolve` or `compete` step
  that does (default: the next event).

# Examples
An infectious person passes the infection on until they recover:

```jldoctest
using ComposedDistributions, Distributions, Random

person = sequential(
    :infectious => Gamma(2.0, 1.5), :recovered => Gamma(3.0, 1.6)
)
outbreak = branching(Poisson(2.0), person, during(:infectious))
tree = rand(Xoshiro(4), outbreak; max_time = 20.0)
(length(tree.individuals) > 1, isfinite(logpdf(outbreak, tree)))

# output

(true, true)
```

A yeast cell buds only while it is mature:

```jldoctest
using ComposedDistributions, Distributions, Random

cell = sequential(:mature => Gamma(4.0, 0.5), :old => Gamma(8.0, 2.0))
budding = branching(Poisson(9.0), cell, during(:mature))
tree = rand(Xoshiro(1), budding; max_time = 5.0)
isfinite(logpdf(budding, tree))

# output

true
```

# See also
- [`branching`](@ref): the law it is a part of.

## `elapsed_between`


Distribution of the time between two named events of a tree.

`elapsed_between(tree, from, to)` returns the law of the time from event `from`
to event `to` as a univariate distribution.
`elapsed_between(tree, to)` measures from the tree's first event.

When `from` comes before `to` on one path, the time is the sum of the delays
between them.
When they are on different branches of a [`Parallel`](@ref), it is the
difference of the two totals from the last event the branches share, and it can
be negative.
Delays before that shared event cancel, so they are left out.

It throws an `ArgumentError` when `to` is not after `from`, when either event is
an outcome of a branching node or follows one, and when the tree has
[`uncertain`](@ref) leaves, whose parameters should be set with [`update`](@ref)
first.

# Arguments
- `tree`: a [`Sequential`](@ref) or [`Parallel`](@ref) tree.
- `from`: the name of the event to measure from.
- `to`: the name of the event to measure to.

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

Between two branches: the time from report to death.

```jldoctest
using ComposedDistributions, Distributions

tree = compose((
    onset_report = Gamma(2.0, 1.0),
    onset_death = Gamma(4.0, 2.0)))

mean(elapsed_between(tree, :report, :death))

# output

6.0
```

# See also
- `ConvolvedDistributions.convolved` and [`difference`](@ref): the sum and the
  difference this returns.
- [`event_names`](@ref): the event names of the tree.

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

`event_names(d)` returns the tuple of event names in flat depth-first order: the
first event, then the event that each step ends in.
They are the fields of a record of event times.

A step names the event it ends in:
- `:onset_admit` runs from `:onset` to `:admit`
- any other name, such as `:report`, is the event itself
- a step with a default name, as in `sequential(a, b)`, ends in `:event_1`,
  `:event_2` and so on

The first event is `:origin`, unless a first step of the form `:onset_admit`
names it.
The steps of an inner tree are listed, and its own name is not.
Two steps that end in an event of one name are an error, because a record could
not tell them apart.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset_admit = LogNormal(1.5, 0.4),
    admit_death = Gamma(2.0, 1.0)))
event_names(tree)

# output

(:onset, :admit, :death)
```

```jldoctest
using ComposedDistributions, Distributions

tree = parallel(
    :report => LogNormal(1.0, 0.5),
    :path => sequential(:admit => LogNormal(1.5, 0.4), :death => Gamma(2.0, 1.0))
)
event_names(tree)

# output

(:origin, :report, :admit, :death)
```

# See also
- [`event_tree`](@ref): the *nested* tree of event names
- [`event`](@ref): fetch a child or subtree by name path
- [`composed_to_table`](@ref): the flat structural table

## `event_record`

Convert a drawn record of per-step values into an event-time record.

The result is keyed by [`event_names`](@ref): the origin at `origin` and each
later event at its absolute time. It is the record shape that
`logpdf(tree, record)` scores by event time, where an event may also be
`missing` or given as a window `<event>_lower`/`<event>_upper`.

The branches of a [`Parallel`](@ref) tree all start at the same event: the
origin, or the last event of a chain that ends in them.
A chain or branch ending in a [`Resolve`](@ref) or [`Compete`](@ref) node draws
a nested record for that node; each of its outcomes, or each step of an outcome
that is a chain, becomes an event, at its time if it occurred and `missing`
otherwise.

For a `Resolve` or `Compete` node by itself the times of its record are moved to
start at `origin`, and for one delay the result is the date of its event.

# Arguments
- `d`: the tree the draw came from: a chain of leaf delays that may end in a
  `Resolve`, a `Compete` or a `Parallel` tree, or a `Parallel` tree of such
  chains, leaf delays and `Resolve` or `Compete` nodes.
- `draw`: a drawn record of per-step values, as `rand(d)` returns.

# Keyword arguments
- `origin`: the time of the tree's first event (default `0.0`).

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
fired, which the next step of a chain starts from.
The result is keyed exactly like the input record and stays in unitless
distance from the origin.
[`event_increments`](@ref) is the inverse.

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

## `fill_events`


Fill an [`EventSkeleton`](@ref)'s holes with distributions and build the concrete
composed tree.

`fill_events(skeleton; name = fill, ...)` walks the skeleton, substitutes
each named hole with its fill, and lowers each structural node through the
matching verb: a `→`-chain becomes a [`Sequential`](@ref), a `&`-group a
[`Parallel`](@ref), and a `|`-group a fixed-probability [`Resolve`](@ref) or
a racing-hazard [`Compete`](@ref) decided by the fill value type.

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
using ComposedDistributions: fill_events

skeleton = @events begin
    onset → admission → (death | discharge)
end
tree = fill_events(skeleton;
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

## `flat_dimension`


The number of estimated parameters of a fittable object.

`flat_dimension(obj)` is the length of the flat parameter vector
[`reconstruct`](@ref)`(obj, x)` takes: one entry per scalar parameter that is
estimated rather than held fixed. An object that estimates nothing has flat
dimension 0.

This is a generic contract, not only the composed-tree case. This package
defines methods for composed distributions, for a plain distribution of a
standard family (`Normal`, `LogNormal`, `Gamma`, `Weibull`, `Exponential`,
`Beta`, `NegativeBinomial`, `Poisson` or `Uniform`, fitted on every one of its
parameters) and a `Truncated` of one of those families, for its own `shared`,
`uncertain` and `truncated(tree; on)` wrappers standing on their own, and, in
its CensoredDistributions extension, for a censored delay. A `Truncated` of
anything else, such as a truncated modifier or censored delay, has no method
by design. A package that fits other objects adds its own methods to this
function, keeping the same meaning.

# Arguments
- `obj`: the fittable object.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: flat_dimension, reconstruct

tree = compose((delay = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)),))
x = [3.0]
length(x) == flat_dimension(tree)

# output

true
```

# See also
- [`reconstruct`](@ref): rebuild the object from a vector of this length.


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
- [`reconstruct`](@ref): the rebuild this dimension sizes.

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
peels one `ConvolvedDistributions.get_dist` layer at a time to the inner free
delay. A wrapper type (censoring in CensoredDistributions, the modifiers in
ModifiedDistributions) defines `get_dist` on its own type and the peel follows
automatically. Pair with [`rewrap_leaf`](@ref), which rebuilds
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
[`rebuild_leaf`](@ref), `get_dist`'s peel, and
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

ComposedDistributions.from_table(ComposedDistributions.Sequential,
    (:onset, :admit), (Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (;))

# output

Sequential (2 steps)
├─ onset: Gamma(2.0, 1.0)
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`composed_to_table`](@ref): the table this reads.
- [`compose`](@ref): the front end that drives it.

## `group_records`

    group_records(tree, records)

The records sorted by which of their dates are missing, with repeats counted.

The result is only meant to be passed to `logpdf`.
`logpdf(tree, group_records(tree, records))` is the score of `records`, up to
rounding.
Sorting once, before a model is fitted, makes each score and gradient faster.
Records known to the day, or to a range of whole days, share most of their work,
so those gain most.
A tree that splits after an event other than its first, such as an admission
that leads to a test and to a death, scores records of dates only when they are
grouped.
It also lets every automatic differentiation backend take records that differ in
what is missing.
A record's `count` is how many people have it.
Each record is first measured from its first event
([`since_first_event`](@ref)), so the same delays on different dates are scored
once and counted twice.

# Arguments
- `tree`: the tree that scores the records.
- `records`: a vector of `NamedTuple` records, or a column table of them.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(
    :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
)
records = [
    (onset = 3.0, admit = 5.0, death = 6.5),
    (onset = 8.0, admit = 10.0, death = 11.5),
    (onset = 1.0, admit = missing, death = 4.0),
]
ComposedDistributions.group_records(tree, records)

# output

RecordGroups(3 records, 2 distinct, 2 patterns of missing dates)
```

See also: [`RecordGroups`](@ref), [`since_first_event`](@ref),
[`event_record`](@ref)


    group_records(b::Branching, trees)

The trees read and checked once, for `logpdf(b, groups)`.

`logpdf(b, group_records(b, trees))` is the sum of `logpdf(b, tree)` over
`trees`, up to rounding.
Reading each tree once, before a model is fitted, leaves each score and
gradient only the arithmetic of the law.
The times of a tree are data: a tree whose times are fitted is scored with
`logpdf(b, tree)` instead, and reading one here is an error.
Mooncake cannot tell data from a fitted time, so it does not follow
`group_records`: call it outside the differentiated function.
Trees of different types are kept in one group for each type, so every
automatic differentiation backend can take them.
The law's parameters may change between scores, but its structure (its
events, outcomes and covariates) must be that of `b`.

# Arguments
- `b`: the branching law whose structure reads the trees.
- `trees`: a vector of trees, each as `rand(b)` returns.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

b = branching(Poisson(0.8), Exponential(5.0))
trees = [rand(Xoshiro(s), b; max_individuals = 20) for s in 1:5]
groups = ComposedDistributions.group_records(b, trees)
logpdf(b, groups) ≈ sum(t -> logpdf(b, t), trees)

# output

true
```

# See also
- [`branching`](@ref), [`RecordGroups`](@ref)

## `has_uncertain`


Whether a composed distribution still contains an [`Uncertain`](@ref) leaf.

Scoring or summarising an `Uncertain` leaf is an error until it is collapsed
with [`update`](@ref)`(tree, params)`.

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

Scoring, summarising or sampling a `Varying` leaf is an error until the tree is
resolved with [`instantiate`](@ref).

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
has_varying(instantiate(tree; time = 5.0))  # resolved: false

# output

false
```

# See also
- [`instantiate`](@ref): resolve every varying leaf against a context.
- [`Varying`](@ref): the context-indexed leaf.
- [`has_uncertain`](@ref): the same guard for the latent (uncertain) case.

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


Resolve a composed tree (or a leaf) at named covariate values.

`instantiate(d; covariates...)` walks a composed distribution and returns the
same tree with every [`varying`](@ref) leaf replaced by its distribution at
the covariate it reads; a fixed leaf is returned unchanged, so a stationary
tree is untouched. The result is a fully concrete composer that scores,
samples and convolves exactly as a hand-built stationary tree would:
non-stationarity is resolved here, before those steps, so the convolution
layer receives a concrete kernel per covariate value.

`instantiate(d, ctx)` takes a prepared context instead, for an extension that
defines its own `AbstractContext`; `instantiate(d, nothing)` is a no-op.

# Arguments
- `d`: a composer, a leaf, or a `varying` leaf.

# Keyword Arguments
- `covariates...`: covariate `name = value` pairs, such as `time = 5.0` or
  `region = :north`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: event

chain = sequential(:onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    :admit_death => LogNormal(0.5, 0.4))
at_day5 = instantiate(chain; time = 5.0)  # concrete, stationary chain
event(at_day5, :onset_admit)              # the step's law at t = 5

# output

Gamma distribution
Parameters:
  α = 2.0
  θ = 1.5
```

# See also
- [`varying`](@ref): the covariate-indexed leaf.
- [`observed_distribution`](@ref): collapse the resolved chain to its kernel.

## `is_composable`


Whether a value is admissible as a composer child.

A leaf must *implement* the univariate `Distributions` interface (`params`,
`logpdf`, `rand`, `minimum`, `maximum`) but need not *subtype*
`UnivariateDistribution`, so this is a blacklist rather than a whitelist: only
the shapes the [`compose`](@ref) front ends already spend on something else are
rejected, and any other object composes with no method defined here. A `Real`
can be a one_of branch probability, so it is not a child itself; given as a step
it becomes a `Dirac`, a `Tuple`/`AbstractVector` is a chain to lower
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
first if that matters).

A wrapper whose fixed structure changes the moment has its own method.
`Truncated` and `Distributions.Censored` report the moment of the delay as
wrapped, and so does a modifier's `Affine` scale and shift.
The mean of `truncated(Normal(0, 1); lower = 0.0)` is `0.7979`, for example,
not the `0.0` of the delay inside.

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

The variance dual of [`leaf_mean`](@ref): that of the inner free delay by
default, and that of the delay as wrapped for a wrapper that changes it.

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


The covariate names [`required_covariates`](@ref)`(d)` lists that a data
source does not carry.

`missing_covariates(d, names)` returns the (possibly empty) vector of covariate
names required by `d` but absent from `names`, so a caller can validate a data
source up front — confirming every needed covariate column is present before
the first [`instantiate`](@ref) — rather than discovering a gap reactively,
one covariate at a time, mid-resolution. An extension that defines its own
`AbstractContext` can pass a context in place of `names`.

# Arguments
- `d`: the composed distribution, node, or leaf to inspect.
- `names`: the covariate names the data source carries (a tuple or vector of
  `Symbol`s), or a context.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = compose((onset = varying(t -> Gamma(2.0, 1.0 + 0.1t)),
    admit = LogNormal(0.5, 0.4)))
missing_covariates(tree, (:region,))

# output

1-element Vector{Symbol}:
 :time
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

## `no_event`


Mark a no-event (absorbing) outcome of a [`resolve`](@ref) node.

`resolve(:death => (delay, p), :recover => no_event())` says that the other
outcome is that nothing happens: it carries the remaining mass and writes no
event time.

# Examples
```jldoctest
using ComposedDistributions, Distributions

node = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => no_event())
probs(node)

# output

(death = 0.3, recover = 0.7)
```

# See also
- [`resolve`](@ref): the node the marker is an outcome of.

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

Gamma(alpha ~ no_prior(), theta = 1.0)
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

A row's structural label is the type itself, unless [`node_kind`](@ref) says
otherwise, and a wrapped leaf's layers are peeled through `get_dist`.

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
- `get_dist`: the peel a wrapper layer's own rows follow.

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

## `node_kind`


What the `node` column of [`composed_to_table`](@ref) holds for a node or leaf
(wrapper) layer: the type that [`from_table`](@ref) is called with to rebuild
it.

The default is the type without its parameters, so a `Gamma{Float64}` leaf gives
`Gamma`.
The values of the parameters are in rows of their own.
A type whose parameters hold what is needed to build it, such as the family that
a wrapper stands for, returns itself with those parameters kept, and has a
`from_table` method that reads them.

# Arguments
- `x`: the composer node or (possibly wrapped) leaf layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.node_kind(Gamma(2.0, 1.0))

# output

Gamma
```

# See also
- [`from_table`](@ref): rebuilds a component from this type.
- [`node_attributes`](@ref): fixed structure that is a value, not a type.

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

A chain step that may never fire (a [`Resolve`](@ref) with a no-event branch)
makes the total defective: its `cdf` rises to
[`occurrence_probability`](@ref)`(seq)`, the product of the steps' occurrence
probabilities, and the rest is mass that never arrives.
Ask `occurrence_probability(seq) < 1` to know this before collapsing.

A [`Parallel`](@ref) has several independent endpoints and so no single observed
scalar; it is not lowered here.

# Examples
```jldoctest
using ComposedDistributions, Distributions

seq = sequential(Gamma(2.0, 1.0), LogNormal(0.5, 0.4))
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

node = resolve(:death => (Gamma(1.5, 1.0), 0.3), :recover => no_event())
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

## `offspring_counts`


    offspring_counts(tree; open = true)

The number of children of each individual of a branching tree, in the order
of its `individuals`.

Children are counted from the `parent` of each individual, so a table traced
by hand needs no `n_children`.
An open individual counts the children seen so far, which can be fewer than
it will have.
With `open = false` open individuals are left out, so each count is complete.
A tree from `rand` marks an individual open when its children were not drawn
(`max_generations` or `max_individuals` stopped the tree) or when any of them
was not resolved by `obs_time`.
A table traced by hand must set `open` the same way.

The counts of the individuals that are not open give the tree's offspring
law, so the share of children from the individuals with the most is
`ConvolvedDistributions.top_share` of that law.
A tree whose closed individuals had no children has no total to share, which
`top_share` reports as an error.

# Arguments
- `tree`: a branching tree, with its `individuals` as rows or as a column
  table.

# Keyword Arguments
- `open`: whether to count individuals that are open.

# Examples
```jldoctest
using ComposedDistributions, ConvolvedDistributions, Distributions
using ComposedDistributions: offspring_counts

individuals = (;
    id = 1:6, parent = [0, 1, 1, 2, 2, 3], generation = [0, 1, 1, 2, 2, 2],
    birth_time = [0.0, 4.0, 5.0, 8.0, 9.0, 10.0],
    open = [false, false, false, true, true, true],
)
counts = offspring_counts((; individuals); open = false)
law = fit(DiscreteNonParametric, counts)
counts, ConvolvedDistributions.top_share(law; top = 1 / 3)

# output

([2, 2, 1], 0.4)
```

# See also
- [`chain_summary`](@ref): the size and fate of a tree.
- `ConvolvedDistributions.top_share` and
  `ConvolvedDistributions.top_fraction`: how unequally a law of counts, such
  as `fit(DiscreteNonParametric, offspring_counts(tree; open = false))`, is
  shared out.

## `open_individuals`


    open_individuals(tree)

The ids of the individuals in a drawn or observed branching tree whose
children are not fully seen: their children were not drawn, or some were not
resolved by the tree's `obs_time`.

# Arguments
- `tree`: a branching tree, `(; individuals, children, obs_time)`, from
  `rand` of a [`Branching`](@ref) or built from data.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random
using ComposedDistributions: open_individuals

b = branching(Poisson(0.5), Exponential(5.0))
tree = rand(MersenneTwister(2), b)
open_individuals(tree)

# output

Int64[]
```

# See also
- [`branching`](@ref)

## `outcome_time`


The law of the time to a named outcome, given that it happens.

For a [`Compete`](@ref) race this is the law of the winning time given that
cause `name` wins: the cause's sub-density `f_name(t) ∏_{k ≠ name} S_k(t)`
divided by its winning probability `probs(node)[name]`. In a transmission
model racing transmission against isolation, it is the realised generation
time: the transmission times that happen before isolation.

For a [`Resolve`](@ref) node it is the outcome's own delay, given that the
outcome happens: a defective delay (one that may not occur) is divided by its
occurrence probability.

For a [`Sequential`](@ref) or [`Parallel`](@ref) tree it is the time from the
tree's first event, so it adds the steps before the node.

The result is a `UnivariateDistribution` with `pdf`, `logpdf`, `cdf`, `ccdf`,
`quantile` and `rand`. A draw from a race resolves the race until `name` wins.
For an outcome that is a chain it is the time to the end of the chain, or to one of its events.
A [`NoEvent`](@ref) outcome has no time, so asking for it is an error.

# Arguments
- `node`: a [`Compete`](@ref) or [`Resolve`](@ref) node, or a tree with one.
- `name`: the outcome's name, or an event of an outcome that is a chain.

# Examples
```jldoctest
using ComposedDistributions, Distributions

race = compete(:transmit => Gamma(2.5, 2.0), :isolate => Gamma(3.0, 1.0))
gt = outcome_time(race, :transmit)
round(cdf(gt, Inf); digits = 6)

# output

1.0
```

The time from onset to death, for those who die:

```jldoctest
using ComposedDistributions, Distributions

pathway = sequential(
    :onset_admit => Gamma(2.0, 1.0),
    :admit_outcome => resolve(
        :death => (Gamma(3.0, 2.0), 0.2), :discharge => Gamma(4.0, 2.0)
    )
)
mean(outcome_time(pathway, :death))

# output

8.0
```

# See also
- `Distributions.probs`: the probability of each outcome.
- [`event`](@ref): an outcome's latent delay, before the race.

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

(:origin, :admit, :notif)
```

```jldoctest
using ComposedDistributions, Distributions

# The equivalent named tuple spelling.
d = parallel((admit = Gamma(2.0, 1.0), notif = LogNormal(1.0, 0.5)))
event_names(d)

# output

(:origin, :admit, :notif)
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
through `get_dist`.

A leaf type whose free parameters are not aligned with its own fields overrides
this explicitly, in step with [`leaf_ctor`](@ref): the two together fix the
coordinates that `composed_to_table`, `uncertain` and the flat codec work in. A
moment-parameterised wrapper naming a mean and a standard deviation, rather
than a shape and a scale, is the motivating case. The override returns a
constant tuple: names that depend on a value make `unflatten` and `reconstruct`
type-unstable.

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
- `get_dist`: the peel a wrapper's own names follow.

## `param_supports`


The range each parameter of a leaf distribution can take, matched to
`params(leaf)`.

`param_supports(leaf)` returns a tuple with a `(lower, upper)` pair for each
parameter. A parameter whose range is not known has `nothing` in its place.

The common `Distributions.jl` families have their ranges here. For any other
type each entry is `nothing`, so that code needing a bound can stop instead of
using a wrong one. Give a type its ranges with a method:

```julia
ComposedDistributions.param_supports(::MyDelay) = ((0.0, Inf), (-Inf, Inf))
```

A wrapper (`Truncated`, `Uncertain`, `Shared`, a censoring or modifier layer)
has the ranges of its inner leaf.

# Arguments
- the leaf distribution whose parameter ranges are read.

# Examples
```jldoctest
using ComposedDistributions, Distributions

ComposedDistributions.param_supports(LogNormal(1.5, 0.4))

# output

((-Inf, Inf), (0.0, Inf))
```

# See also
- [`param_names`](@ref): the names of the same parameters.
- [`composed_to_table`](@ref): lists each range in its `support` column.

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

Gamma(alpha ~ pool(:district, LogNormal(mu ~ Normal(0.0, 1.0), sigma ~ truncated(Normal(0.0, 1.0), 0.0, nothing))), theta = 1.0)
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

A draw of a tree draws the population once and then each member's parameter
from it, and a pooled leaf by itself has a population of its own.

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
probabilities are renormalised to sum to one, and a `Dirichlet` prior on them
keeps the weights that are left; a [`Choose`](@ref) alternative (and its rule) or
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

(:origin, :death, :disch)
```

# See also
- [`splice`](@ref): insert a before/after step at a node (the other topology edit)
- [`update`](@ref): replace a node or its values (keeps the shape)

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


Rebuild a fittable object from a flat vector of its estimated parameters.

`reconstruct(obj, x)` returns a new object with the same structure as `obj`,
with each estimated parameter taken from `x` in the object's parameter order
and every fixed parameter held at its value in `obj`. `x` has length
[`flat_dimension`](@ref)`(obj)`; when `obj` estimates nothing, `x` is empty and
`reconstruct(obj, x) == obj`. A fitting loop calls it once per evaluation to
score data against the object at `x`.

This is a generic contract, not only the composed-tree case. This package
defines methods for composed distributions, for a plain distribution of a
standard family (`Normal`, `LogNormal`, `Gamma`, `Weibull`, `Exponential`,
`Beta`, `NegativeBinomial`, `Poisson` or `Uniform`, fitted on every one of its
parameters) and a `Truncated` of one of those families, for its own `shared`,
`uncertain` and `truncated(tree; on)` wrappers standing on their own, and, in
its CensoredDistributions extension, for a censored delay. A `Truncated` of
anything else, such as a truncated modifier or censored delay, has no method
by design. A package that fits other objects adds its own methods to this
function, keeping the same meaning.

A method should keep each estimated field's type generic (`shape::S`, not
`shape::Float64`), because automatic differentiation passes its own number
types (a `ForwardDiff.Dual`, say) through `x`.

# Arguments
- `obj`: the fittable object whose structure is rebuilt.
- `x`: a flat vector of length [`flat_dimension`](@ref)`(obj)`.

# Examples
```jldoctest
using ComposedDistributions, Distributions
using ComposedDistributions: reconstruct

tree = compose((delay = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)),))
params(reconstruct(tree, [3.0]).components[1])

# output

(3.0, 1.0)
```

# See also
- [`flat_dimension`](@ref): the length `x` must have.


Rebuild a composed distribution straight from its estimated flat vector.

`reconstruct(d, x)` collapses `d` at the estimated parameters in `x`, holding
each fixed parameter at its template value. It is
`update(d, `[`unflatten`](@ref)`(d, x))` named as one verb, and is the
flat-vector primary a per-gradient hot path routes through
(DistributionsInference.jl's `to_logdensity` and
`to_turing`).

The type of the result follows from the types of `d` and `x`, so a fitting loop
that calls it on every evaluation stays type-stable.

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

- `count` (every record scorer; a whole number; default `1`): how many people
  have this record. Its score is multiplied by it.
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

(:count, :obs_time, :obs_window, :interval)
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

With two outcomes, the first probability may be a `Beta` prior, for a
probability to be estimated; the second outcome is then given as a bare delay.
With more, give every outcome as a bare delay and pass a `Dirichlet` prior as
`branch_probs`.
The node's own probabilities are then the means of the prior.

An outcome can also be a chain of delays, such as a stay on a ward that goes on to intensive care.
A record then has a time for each event of the chain (see [`event_names`](@ref)), and `logpdf` scores those that were seen.
Such a node has no single time, so it has no `mean` or `cdf`; `outcome_time(node, name)` gives the time to the end of one outcome.

A branch probability may be a function of a covariate, such as
`age -> 1 / (1 + exp(-(age - 60) / 10))`.
The node then depends on the `covariate` keyword's value: [`instantiate`](@ref)
evaluates the probabilities there and renormalises them to sum to one (a
residual outcome takes `1 - sum(others)`), with an error if they cannot be.
The covariate can be a label, such as an age group, as well as a number.
Until it is instantiated, `probs`, `mean`, `logpdf` and `rand` throw an error.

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
- `branch_probs`: a `Dirichlet` prior for the branch probabilities, with one
  weight per outcome (default `nothing`).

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

```jldoctest
using ComposedDistributions, Distributions

# One in five go on to intensive care.
stay = resolve(:home => (Gamma(2.0, 2.5), 0.8),
    :worse => sequential(:icu => Gamma(2.0, 1.0), :discharge => Gamma(3.0, 2.0)))
event_names(stay)

# output

(:origin, :home, :icu, :discharge)
```

```jldoctest
using ComposedDistributions, Distributions

# A prior for the probability of death.
node = resolve(:death => (Gamma(1.5, 1.0), Beta(3.0, 7.0)),
    :disch => Gamma(2.0, 1.5))
probs(node)

# output

(death = 0.3, disch = 0.7)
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

## `since_first_event`

    since_first_event(tree, record)

The record with its times measured from the tree's first event.

A tree's score of a record depends only on the time between events, so the
score does not change, up to rounding.
Two people with the same delays on different dates then have the same record,
which a caller can score once and count twice.

The first event's time is subtracted from every event, window bound and
`obs_time`.
Where the first event has only a window, the start of the window is subtracted.
Durations (`interval`, `obs_window`) and the `count` do not change.
A column table is shifted row by row, each row by its own first event.

A record is returned as it is where the shift could change its score or its
meaning:
- it is keyed by steps rather than events
- its first event is missing
- it has a field that is neither an event nor a
  [reserved field](@ref reserved_record_fields)
- the tree still has covariates to read ([`has_varying`](@ref))
- the tree is not built from `sequential`, `parallel`, `resolve` or `compete`,
  or a truncation of these

# Arguments
- `tree`: the tree that scores the record.
- `record`: a `NamedTuple` keyed by the tree's events, or a column table of
  such records.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(
    :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
)
record = (onset = 103.0, admit = 105.0, death = missing, obs_time = 110.0)
ComposedDistributions.since_first_event(tree, record)

# output

(onset = 0.0, admit = 2.0, death = missing, obs_time = 7.0)
```

See also: [`event_record`](@ref), [`event_names`](@ref)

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
- `reference`: a distribution of the same shape (default `below`).

# Examples
```julia
using ComposedDistributions, Distributions

sw = threshold(:x, 10.0; below = Gamma(2.0, 1.0), above = Gamma(2.0, 3.0))
instantiate(sw; x = 5.0)    # the `below` subtree
instantiate(sw; x = 15.0)   # the `above` subtree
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
consumer ([`composed_to_table`](@ref), [`update`](@ref) and the flat parameter
vector) treats the tied leaves as a single free parameter.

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
  edge         param     node       role       value  support      prior
  ───────────  ────────  ─────────  ─────────  ─────  ───────────  ─────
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
  sourced.src  mu        LogNormal  param      0.5    (-Inf, Inf)
  sourced.src  sigma     LogNormal  param      0.4    (0.0, Inf)
  sourced.inc            Shared     node
  sourced.inc  tag       Shared     attribute  inc
  sourced.inc            Gamma      node
```

# See also
- [`shared`](@ref): the leaf-local spelling of the same tie.
- [`event`](@ref), [`update`](@ref): share the path forms `tie` accepts.

## `transliterate_param_name`


Spell a parameter name in Latin letters.

Each Greek letter in `name` becomes its English spelling (`α` to `alpha`,
`θ` to `theta`); other characters pass through unchanged, and a plain ASCII
name is returned as it is. This is how the parameter table names a leaf's
parameters from its field names.

# Arguments
- `name`: a field or parameter name.

# Examples
```jldoctest
using ComposedDistributions

ComposedDistributions.transliterate_param_name(:α),
ComposedDistributions.transliterate_param_name(:μ_log)

# output

(:alpha, :mu_log)
```

## `uncertain`


Attach parameter uncertainty to a distribution: parameters that are themselves
distributions, nestable to any depth.

`uncertain` has three forms:

- `uncertain(template; kwargs...)` wraps a concrete `template` leaf so the named
  parameters are drawn from the given distributions rather than fixed. Each
  keyword is a parameter name of the template's free delay (as in
  [`composed_to_table`](@ref)'s `param` column); a distribution value makes that
  parameter uncertain, a `Real` value re-pins it to a new fixed value. A plain
  number is a template too, whose one parameter is `value`.
- `uncertain(Family, args...; kwargs...)` (a type, e.g. `Gamma`) takes every
  parameter once: by name, as `name = value` or `:name => value`, or in the
  order of the parameters that are not named. A distribution makes that
  parameter uncertain, a `Real` fixes it.
- `uncertain(f, args...; kwargs...)` calls a function that builds a leaf, such
  as a modifier. An argument `:name => prior` makes that parameter of the leaf
  uncertain, and is a value of the prior in the call.

[`@uncertain`](@ref) writes the last two as `Family(name ~ prior, ...)`.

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

Scoring the result, or asking for its `quantile` or moments, is an error until
it is resolved.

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
- `args...`: the arguments of the family or the function, with `:name => prior`
  for an uncertain parameter given by name.

# Keyword Arguments
- `kwargs...`: parameter name `=` spec pairs. A distribution spec makes the
  parameter uncertain; a `Real` re-pins the template's fixed value.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A literature-reported Gamma delay with an uncertain alpha.
u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
rand(u)

# A single number to estimate, as a leaf.
uncertain(1.5; value = Normal(1.5, 0.5))

# The family form: alpha uncertain, theta fixed at 1.0.
uncertain(Gamma; alpha = LogNormal(log(2.0), 0.2), theta = 1.0)

# Nested: the alpha's prior location is itself uncertain.
uncertain(Gamma(2.0, 1.0);
    alpha = uncertain(LogNormal(log(2.0), 0.2); mu = Normal(log(2.0), 0.1)))

# output

Gamma(alpha ~ LogNormal(mu ~ Normal(0.6931471805599453, 0.1), sigma = 0.2), theta = 1.0)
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
`no_prior()` per `Resolve`, no prior chosen. Numbers fix them, by outcome or in
order: `branch_probs = (death = 0.3, disch = 0.7)` or `[0.3, 0.7]`.

The numbers of a [`pool`](@ref)'s population are under the pool's name, at the
top: `update(tree, (district = (sigma = Exponential(0.1),),))`.
A name at the top that is not a branch, a shared tag or a pool of the tree is
an error.

DistributionsInference.jl fits a tree and reads the fitted chain back as a
NamedTuple that `update` takes.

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

## `validate_pool_groups`


Check that every leaf of each `pool` group declares the same population
distribution and parameterisation, throwing an `ArgumentError` on a mismatch.

Called once at [`composed_to_table`](@ref) construction time (typically at
`to_logdensity` construction), not per gradient evaluation.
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
├─ north: Gamma(alpha ~ pool(:region, Beta(2.0, 3.0)), theta = 1.0)
└─ south: Gamma(alpha ~ pool(:region, Beta(2.0, 3.0)), theta = 1.0)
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
time (typically at `to_logdensity` construction), not per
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
`covariate`. The `reference` distribution gives the leaf its parameters
and event names. It is never scored or drawn from. It defaults to `f(0.0)`,
which suits a `:time` covariate. Pass one for a covariate that is not a number.

# Arguments
- `f`: map from a covariate value to a `UnivariateDistribution`.

# Keyword Arguments
- `covariate`: the [`Context`](@ref) field name to read (default `:time`).
- `reference`: a distribution of the shape `f` gives (default `f(0.0)`).

# Examples
```jldoctest
using ComposedDistributions, Distributions

# An onset->admit delay whose mean shortens over calendar time.
d = varying(t -> Gamma(2.0, 1.0 + 0.1 * t); covariate = :time)
mean(instantiate(d; time = 5.0)) # the delay at t = 5

# output

3.0
```

To estimate the coefficients of `f`, build the tree from them inside the model,
so the map uses the values being fitted.

```jldoctest
using ComposedDistributions, Distributions

function loglik(slope)
    tree = sequential(
        :onset_admit => varying(t -> Gamma(2.0, exp(slope * t))),
        :admit_death => Gamma(1.5, 1.0)
    )
    return logpdf(instantiate(tree; time = 5.0), [2.0, 1.0])
end
round(loglik(0.1); digits = 3)

# output

-2.399
```

# See also
- [`Varying`](@ref): the leaf type.
- [`instantiate`](@ref): resolve against a context.
