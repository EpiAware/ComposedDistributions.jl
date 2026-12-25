# Concepts: composition verbs and primitives

A composed distribution is a multi-state event process: named events linked by delays, wired into a tree. The tables below go from a modelling concept to the verb that builds it. [Composing distributions](/tutorials/composing-distributions#composing-distributions) has worked examples.

## The layers

The package has four layers, each building on the one before.
- **Leaves** are any type implementing the `Distributions.jl` univariate interface, used directly as the per-event delays. A leaf can also resolve later: a [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf maps an observed covariate to a distribution, and an [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain) leaf carries distribution-valued parameters.

- **Composers** wire named leaves into an event tree ([`compose`](/lib/public#ComposedDistributions.compose) and the five composers).

- **Combination and lowering** join or collapse whole delays (`convolved`, `difference`, [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution)).

- **Parameters and edits** read and reshape an assembled tree ([`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table), [`update`](/lib/public#ComposedDistributions.update), [`prune`](/lib/public#ComposedDistributions.prune), [`splice`](/lib/public#ComposedDistributions.splice)).

## The verb map

The verbs fall into five families, listed here as verb, what it does, and what it returns.

**Structural composition** wires named branches into a tree. Each of `sequential`, `parallel`, `resolve`, `compete` and `choose` names its children either as `name => dist` pairs or as one positional named tuple `(name = dist, …)`, and both spellings build the identical node. See the [Getting started](/tutorials/index#getting-started) walkthrough for a side-by-side example.

|         Verb |                                                                                            What it does |                                                         Returns |
| ------------:| -------------------------------------------------------------------------------------------------------:| ---------------------------------------------------------------:|
|    `compose` |                                                       lowers a NamedTuple, table or matrix to the stack |                                                      a composer |
| `sequential` |                                                                 a conjunctive chain, where steps add up | [`Sequential`](/lib/internals#ComposedDistributions.Sequential) |
|   `parallel` |                                                              independent branches off one shared origin |     [`Parallel`](/lib/internals#ComposedDistributions.Parallel) |
|    `resolve` |                                                               one outcome occurs by a fixed probability |       [`Resolve`](/lib/internals#ComposedDistributions.Resolve) |
|    `compete` |                                                                  racing hazards, the first to fire wins |       [`Compete`](/lib/internals#ComposedDistributions.Compete) |
|     `choose` |                                                                           a data field picks the branch |         [`Choose`](/lib/internals#ComposedDistributions.Choose) |
|     `shared` |                                                     tags a leaf as a tied parameter group at build time |                                                     a tied leaf |
|        `tie` |                                                     ties leaves at named paths into one parameter group |                                                     a tied tree |
|    `@events` | a readable `→`/`\|`/`&` operator diagram of a topology, structure only, filled later with `fill_events` |          [`@events`](/lib/public#ComposedDistributions.@events) |

`@events` is worked through in [Event skeletons](/tutorials/event-skeletons#event-skeletons).

**Combination and lowering** joins or collapses whole delays.

|                    Verb |                             What it does |          Returns |
| -----------------------:| ----------------------------------------:| ----------------:|
|             `convolved` |                          the sum `X + Y` |      `Convolved` |
|            `difference` |                         the dual `X - Y` |     `Difference` |
|            `as_mixture` |        the mixture view of a one_of node | a `MixtureModel` |
| `observed_distribution` | collapses a chain to its convolved total | a convolved leaf |

**Parameters** read and prior the free parameters.

|                   Verb |                                                                                           What it does |           Returns |
| ----------------------:| ------------------------------------------------------------------------------------------------------:| -----------------:|
|    `composed_to_table` |               the full node/attribute/parameter inventory; filter `role == :param` for parameters only | a Tables.jl table |
| `uncertain(tree, ...)` | promote one or more free parameters of an existing tree; bare `uncertain(tree)` marks all `no_prior()` |            a tree |
|           `no_prior()` |                                            free, with no prior chosen — a spec value alongside a prior |          a marker |

See DistributionsInference.jl's [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) for how these feed the estimation pipeline.

**Reading and editing** inspect or reshape an assembled tree.

|                                   Verb |                             What it does |                  Returns |
| --------------------------------------:| ----------------------------------------:| ------------------------:|
| `event` / `event_names` / `event_tree` |    fetch a child or the record key names |    a node, leaf or names |
|                         `mean` / `var` |            the composed marginal moments | a number or `NamedTuple` |
|                               `update` | replaces parameter values or whole nodes |        a same-shape tree |
|                     `prune` / `splice` |                drops or inserts a branch |           an edited tree |

**Deferred leaves** hold a distribution that resolves later. `varying` and `uncertain` are the two cases of one idea: a leaf that is a _map to a distribution_ rather than a fixed distribution. Scoring or summarising one before it is resolved is an error. They differ only in what indexes the map. `varying` reads an **observed** covariate (time, stratum) and is resolved by `instantiate`. `uncertain` reads a **latent** parameter draw (with a prior) and is resolved by `rand` or collapsed by `update`. They share one resolution walk, so a leaf can be both at once.

|                      Verb |                                      What it does |           Returns |
| -------------------------:| -------------------------------------------------:| -----------------:|
| `varying` / `instantiate` |              an observed covariate picks the leaf |   a resolved tree |
|             `has_varying` |          whether any un-instantiated leaf remains |          a `Bool` |
|               `uncertain` | distribution-valued parameters that act as priors | an uncertain leaf |
|           `has_uncertain` |                whether any uncertain leaf remains |          a `Bool` |

The deferred-leaf verbs are worked through in [Multi-strata trees and parameter uncertainty](/tutorials/strata-uncertainty#strata-uncertainty).

## Concept to primitive

|                                    Modelling concept |                                      Primitive |                                                  What it builds |
| ----------------------------------------------------:| ----------------------------------------------:| ---------------------------------------------------------------:|
|                            Steps in series (a chain) | `sequential` / `compose` with a `Vector` value | [`Sequential`](/lib/internals#ComposedDistributions.Sequential) |
|                       Branches off one shared origin |     `parallel` / `compose` with a `NamedTuple` |     [`Parallel`](/lib/internals#ComposedDistributions.Parallel) |
|                     One outcome by fixed probability |                                      `resolve` |       [`Resolve`](/lib/internals#ComposedDistributions.Resolve) |
|                 Racing outcomes (first to fire wins) |                                      `compete` |       [`Compete`](/lib/internals#ComposedDistributions.Compete) |
|                   A data field selects the sub-model |                                       `choose` |         [`Choose`](/lib/internals#ComposedDistributions.Choose) |
|                           Tie a leaf across branches |                               `shared` / `tie` |                                      one shared parameter group |
|       A topology reused across pathogens or settings |       `@events` + `fill_events(skeleton; ...)` |          [`@events`](/lib/public#ComposedDistributions.@events) |
|                        Sum of two independent delays |                                    `convolved` |                                                     `Convolved` |
|                             Difference of two delays |                                   `difference` |                                                    `Difference` |
|                        Mixture view of a one_of node |                                   `as_mixture` |                                                a `MixtureModel` |
|                        Collapse a chain to its total |                        `observed_distribution` |                                          the convolved marginal |
| The full structural inventory (filter to parameters) |                            `composed_to_table` |                                               a Tables.jl table |
|                       Read a child or descend a path |                                        `event` |                                                  a node or leaf |
|                            Flat / nested event names |                   `event_names` / `event_tree` |                                            the record key names |
|                        Replace values or whole nodes |                                       `update` |                                               a same-shape tree |
|                              Drop or insert a branch |                             `prune` / `splice` |                                                  an edited tree |
|                  A leaf that varies with a covariate |           `varying`, resolved by `instantiate` |       [`Varying`](/lib/internals#ComposedDistributions.Varying) |
|                    A leaf with parameter uncertainty |             `uncertain`, collapsed by `update` |   [`Uncertain`](/lib/internals#ComposedDistributions.Uncertain) |
|                          Check for unresolved leaves |                `has_varying` / `has_uncertain` |                                                        a `Bool` |

Read [Composing distributions](/tutorials/composing-distributions#composing-distributions) for each verb worked through end to end.
