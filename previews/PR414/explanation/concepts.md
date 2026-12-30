# Concepts: composition verbs and primitives

A composed distribution is a multi-state event process: named events linked by delays, wired into a tree. The tables below go from a modelling concept to the verb that builds it. [Composing distributions](/tutorials/composing-distributions#composing-distributions) has worked examples.

## Building a tree

The leaves of a tree are any univariate distributions. These verbs join them. Each names its children as `name => dist` pairs or as one named tuple `(name = dist, …)`.

|                                             Modelling concept |                                                                                                                      Verb |                                                        What it gives |
| -------------------------------------------------------------:| -------------------------------------------------------------------------------------------------------------------------:| --------------------------------------------------------------------:|
|                                               Steps in series |                                                                                                              `sequential` |      [`Sequential`](/lib/internals#ComposedDistributions.Sequential) |
|                                  Branches that start together |                                                                                                                `parallel` |          [`Parallel`](/lib/internals#ComposedDistributions.Parallel) |
|                             One outcome, by fixed probability |                                                                                                                 `resolve` |            [`Resolve`](/lib/internals#ComposedDistributions.Resolve) |
|                     Racing outcomes, the first to happen wins |                                                                                                                 `compete` |            [`Compete`](/lib/internals#ComposedDistributions.Compete) |
|                             An outcome that is never an event |                                                                  [`no_event`](/lib/public#ComposedDistributions.no_event) |                                             an outcome for `resolve` |
|                                 A data field picks the branch |                                                                                                                  `choose` |              [`Choose`](/lib/internals#ComposedDistributions.Choose) |
|                      A step that starts from an earlier event |                                                              [`from_event`](/lib/public#ComposedDistributions.from_event) |                                             a leaf of a `sequential` |
|             Any of these, from a named tuple, table or matrix |                                                                    [`compose`](/lib/public#ComposedDistributions.compose) |                                                               a tree |
| A tree drawn as a diagram, with its delays or filled in later | [`@events`](/lib/public#ComposedDistributions.@events) and [`fill_events`](/lib/public#ComposedDistributions.fill_events) |                                                               a tree |
|                                  Cases that start other cases |                                                                [`branching`](/lib/public#ComposedDistributions.branching) | a [`Branching`](/lib/public#ComposedDistributions.Branching) process |

See [Drawing a tree](/tutorials/event-skeletons#event-skeletons), [Timing a delay from another event](/how-to/delays-from-another-event#delays-from-another-event) and [Branching trees](/tutorials/branching-trees#branching-trees).

## Records

`rand` on a tree draws the time each step takes, and `logpdf` scores a draw or a record of event times.

|                                                                                                                          Verb |                                           What it does |
| -----------------------------------------------------------------------------------------------------------------------------:| ------------------------------------------------------:|
|                                                              [`event_record`](/lib/public#ComposedDistributions.event_record) |              turns a draw into a record of event times |
|                                                                [`event_times`](/lib/public#ComposedDistributions.event_times) | turns a draw into the time of each step from the start |
| [`event_names`](/lib/public#ComposedDistributions.event_names) / [`event_tree`](/lib/public#ComposedDistributions.event_tree) |                        the event names, flat or nested |

See [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring).

## Times between events

|                                                                               Verb |                                             What it does |
| ----------------------------------------------------------------------------------:| --------------------------------------------------------:|
|             [`elapsed_between`](/lib/public#ComposedDistributions.elapsed_between) |            the law of the time from one event to another |
|                   [`outcome_time`](/lib/public#ComposedDistributions.outcome_time) | the law of the time to an outcome, for those who have it |
| [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution) |                         the law of a whole chain's total |
|                                                                     `mean` / `var` |                 the moments of each branch or of a chain |
|                                                         `convolved` / `difference` |                      the sum or difference of two delays |
|                       [`as_mixture`](/lib/public#ComposedDistributions.as_mixture) |                     a `resolve` node as a `MixtureModel` |

## Leaves that depend on something

|                                                           Verb |                                            What it does |
| --------------------------------------------------------------:| -------------------------------------------------------:|
|     [`uncertain`](/lib/public#ComposedDistributions.uncertain) |                        gives a parameter a distribution |
|       [`no_prior`](/lib/public#ComposedDistributions.no_prior) |     marks a parameter to be fitted with no prior chosen |
|               [`pool`](/lib/public#ComposedDistributions.pool) | draws a parameter of several leaves from one population |
|                                               `shared` / `tie` |                gives several leaves the same parameters |
|         [`varying`](/lib/public#ComposedDistributions.varying) |                       lets a leaf depend on a covariate |
| [`instantiate`](/lib/public#ComposedDistributions.instantiate) |                                     sets the covariates |

Setting the values comes before scoring: `update` for uncertain parameters and `instantiate` for covariates. [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain) and [`has_varying`](/lib/public#ComposedDistributions.has_varying) say whether any are left. See [Multi-strata trees and parameter uncertainty](/tutorials/strata-uncertainty#strata-uncertainty).

## Reading and editing a tree

|                                                                                                      Verb |                              What it does |
| ---------------------------------------------------------------------------------------------------------:| -----------------------------------------:|
|                                [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) | lists every node, attribute and parameter |
|                                                        [`event`](/lib/public#ComposedDistributions.event) |              gets a child by name or path |
|                                                      [`update`](/lib/public#ComposedDistributions.update) |  replaces parameter values or whole nodes |
| [`prune`](/lib/public#ComposedDistributions.prune) / [`splice`](/lib/public#ComposedDistributions.splice) |                 drops or inserts a branch |

DistributionsInference.jl's [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) fits a tree to data.
