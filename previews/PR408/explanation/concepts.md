# Concepts: composition verbs and primitives

A composed distribution is a multi-state event process: named events linked by delays, wired into a tree. This page maps the modelling concepts to the verbs that build them, so you can find the right primitive by intent before reading the worked examples in [Composing distributions](/tutorials/composing-distributions#composing-distributions).

## The layers

The package has four layers, each building on the one before.
- **Leaves** are any `Distributions.jl` `UnivariateDistribution`, used directly as the per-event delays. A leaf can also resolve later: a [`Varying`](/lib/public#ComposedDistributions.Varying) leaf maps an observed covariate to a distribution, and an [`Uncertain`](/lib/public#ComposedDistributions.Uncertain) leaf carries distribution-valued parameters.

- **Composers** wire named leaves into an event tree ([`compose`](/lib/public#ComposedDistributions.compose) and the five composers).

- **Combination and lowering** join or collapse whole delays (`convolved`, `difference`, [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution)).

- **Parameters and edits** read and reshape an assembled tree ([`params_table`](/lib/public#ComposedDistributions.params_table), [`build_priors`](/lib/public#ComposedDistributions.build_priors), [`update`](@ref), [`prune`](/lib/public#ComposedDistributions.prune), [`splice`](/lib/public#ComposedDistributions.splice)).

## The verb map

The verbs fall into five families, listed here as verb, what it does, and what it returns.

**Structural composition** wires named branches into a tree. Each of `sequential`, `parallel`, `resolve`, `compete` and `choose` names its children either as `name => dist` pairs or as one positional named tuple `(name = dist, …)`, and both spellings build the identical node. See the [Getting started](/tutorials/index#getting-started) walkthrough for a side-by-side example.

|         Verb |                                                                                       What it does |                                                            Returns |
| ------------:| --------------------------------------------------------------------------------------------------:| ------------------------------------------------------------------:|
|    `compose` |                                                  lowers a NamedTuple, table or matrix to the stack |                                                         a composer |
| `sequential` |                                                            a conjunctive chain, where steps add up |       [`Sequential`](/lib/public#ComposedDistributions.Sequential) |
|   `parallel` |                                                         independent branches off one shared origin |           [`Parallel`](/lib/public#ComposedDistributions.Parallel) |
|    `resolve` |                                                          one outcome occurs by a fixed probability |             [`Resolve`](/lib/public#ComposedDistributions.Resolve) |
|    `compete` |                                                             racing hazards, the first to fire wins |             [`Compete`](/lib/public#ComposedDistributions.Compete) |
|     `choose` |                                                                      a data field picks the branch |               [`Choose`](/lib/public#ComposedDistributions.Choose) |
|     `shared` |                                                tags a leaf as a tied parameter group at build time |                                                        a tied leaf |
|        `tie` |                                                ties leaves at named paths into one parameter group |                                                        a tied tree |
|    `@events` | a readable `→`/`\|`/`&` operator diagram of a topology, structure only, filled later with `update` | [`EventSkeleton`](/lib/public#ComposedDistributions.EventSkeleton) |

`@events` is worked through in [Event skeletons](/tutorials/event-skeletons#event-skeletons).

**Combination and lowering** joins or collapses whole delays.

|                    Verb |                             What it does |          Returns |
| -----------------------:| ----------------------------------------:| ----------------:|
|             `convolved` |                          the sum `X + Y` |      `Convolved` |
|            `difference` |                         the dual `X - Y` |     `Difference` |
|            `as_mixture` |        the mixture view of a one_of node | a `MixtureModel` |
| `observed_distribution` | collapses a chain to its convolved total | a convolved leaf |

**Parameters** read and prior the free parameters.

|                   Verb |                                                                                 What it does |                     Returns |
| ----------------------:| --------------------------------------------------------------------------------------------:| ---------------------------:|
|         `params_table` |                                                            the flat free-parameter inventory |           a Tables.jl table |
|         `build_priors` |                                               support-derived default priors from that table | a nested prior `NamedTuple` |
|        `default_prior` |                                                      the default prior for one parameter row |            a `Distribution` |
|         `param_priors` |                    `params_table` + `build_priors` in one call, for `uncertain(tree)` (bare) | a nested prior `NamedTuple` |
| `uncertain(tree, ...)` | promote one or more free parameters of an existing tree; bare `uncertain(tree)` promotes all |                      a tree |

See DistributionsInference.jl's [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) for how these feed the estimation pipeline.

**Reading and editing** inspect or reshape an assembled tree.

|                                   Verb |                             What it does |                  Returns |
| --------------------------------------:| ----------------------------------------:| ------------------------:|
| `event` / `event_names` / `event_tree` |    fetch a child or the record key names |    a node, leaf or names |
|                         `mean` / `var` |            the composed marginal moments | a number or `NamedTuple` |
|                               `update` | replaces parameter values or whole nodes |        a same-shape tree |
|                     `prune` / `splice` |                drops or inserts a branch |           an edited tree |

**Deferred leaves** hold a distribution that resolves later. `varying` and `uncertain` are the two cases of one idea: a leaf that is a _map to a distribution_ rather than a fixed distribution, delegating silently to a fallback until it is resolved. They differ only in what indexes the map — `varying` an **observed** covariate (time, stratum) resolved by `instantiate`, `uncertain` a **latent** parameter draw (with a prior) resolved by `rand` or collapsed by `update` — and they share one resolution walk, so a leaf can be both at once.

|                                  Verb |                                      What it does |           Returns |
| -------------------------------------:| -------------------------------------------------:| -----------------:|
| `varying` / `Context` / `instantiate` |              an observed covariate picks the leaf |   a resolved tree |
|                         `has_varying` |          whether any un-instantiated leaf remains |          a `Bool` |
|                           `uncertain` | distribution-valued parameters that act as priors | an uncertain leaf |
|                       `has_uncertain` |                whether any uncertain leaf remains |          a `Bool` |

The deferred-leaf verbs are worked through in [Multi-strata trees and parameter uncertainty](/tutorials/strata-uncertainty#strata-uncertainty).

## Concept to primitive

|                              Modelling concept |                                      Primitive |                                                     What it builds |
| ----------------------------------------------:| ----------------------------------------------:| ------------------------------------------------------------------:|
|                      Steps in series (a chain) | `sequential` / `compose` with a `Vector` value |       [`Sequential`](/lib/public#ComposedDistributions.Sequential) |
|                 Branches off one shared origin |     `parallel` / `compose` with a `NamedTuple` |           [`Parallel`](/lib/public#ComposedDistributions.Parallel) |
|               One outcome by fixed probability |                                      `resolve` |             [`Resolve`](/lib/public#ComposedDistributions.Resolve) |
|           Racing outcomes (first to fire wins) |                                      `compete` |             [`Compete`](/lib/public#ComposedDistributions.Compete) |
|             A data field selects the sub-model |                                       `choose` |               [`Choose`](/lib/public#ComposedDistributions.Choose) |
|                     Tie a leaf across branches |                               `shared` / `tie` |                                         one shared parameter group |
| A topology reused across pathogens or settings |            `@events` + `update(skeleton; ...)` | [`EventSkeleton`](/lib/public#ComposedDistributions.EventSkeleton) |
|                  Sum of two independent delays |                                    `convolved` |                                                        `Convolved` |
|                       Difference of two delays |                                   `difference` |                                                       `Difference` |
|                  Mixture view of a one_of node |                                   `as_mixture` |                                                   a `MixtureModel` |
|                  Collapse a chain to its total |                        `observed_distribution` |                                             the convolved marginal |
|                   The free-parameter inventory |                                 `params_table` |                                                  a Tables.jl table |
|                         Support-derived priors |                                 `build_priors` |                                        a nested prior `NamedTuple` |
|                 Read a child or descend a path |                                        `event` |                                                     a node or leaf |
|                      Flat / nested event names |                   `event_names` / `event_tree` |                                               the record key names |
|                  Replace values or whole nodes |                                       `update` |                                                  a same-shape tree |
|                        Drop or insert a branch |                             `prune` / `splice` |                                                     an edited tree |
|            A leaf that varies with a covariate |           `varying`, resolved by `instantiate` |             [`Varying`](/lib/public#ComposedDistributions.Varying) |
|              A leaf with parameter uncertainty |             `uncertain`, collapsed by `update` |         [`Uncertain`](/lib/public#ComposedDistributions.Uncertain) |
| Guard a fitting loop against unresolved leaves |                `has_varying` / `has_uncertain` |                                                           a `Bool` |

Read [Composing distributions](/tutorials/composing-distributions#composing-distributions) for each verb worked through end to end.
