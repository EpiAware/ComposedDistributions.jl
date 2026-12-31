# [Concepts: composition verbs and primitives](@id concepts)

A composed distribution is a multi-state event process: named events linked by delays, wired into a tree.
The tables below go from a modelling concept to the verb that builds it.
[Composing distributions](@ref composing-distributions) has worked examples.

## Building a tree

The leaves of a tree are any univariate distributions.
These verbs join them.
Each names its children as `name => dist` pairs or as one named tuple `(name = dist, …)`.

| Modelling concept | Verb | What it gives |
|---|---|---|
| Steps in series | `sequential` | [`Sequential`](@ref ComposedDistributions.Sequential) |
| Branches that start together | `parallel` | [`Parallel`](@ref ComposedDistributions.Parallel) |
| One outcome, by fixed probability | `resolve` | [`Resolve`](@ref ComposedDistributions.Resolve) |
| Racing outcomes, the first to happen wins | `compete` | [`Compete`](@ref ComposedDistributions.Compete) |
| An outcome that is never an event | [`no_event`](@ref) | an outcome for `resolve` |
| A data field picks the branch | `choose` | [`Choose`](@ref ComposedDistributions.Choose) |
| A step that starts from an earlier event | [`from_event`](@ref) | a leaf of a `sequential` |
| Any of these, from a named tuple, table or matrix | [`compose`](@ref) | a tree |
| A tree drawn as a diagram, with its delays or filled in later | [`@events`](@ref) and [`fill_events`](@ref ComposedDistributions.fill_events) | a tree |
| Cases that start other cases | [`branching`](@ref) | a [`Branching`](@ref) process |

See [Drawing a tree](@ref event-skeletons), [Timing a delay from another event](@ref delays-from-another-event) and [Branching trees](@ref branching-trees).

## Records

`rand` on a tree draws the time each step takes, and `logpdf` scores a draw or a record of event times.

| Verb | What it does |
|---|---|
| [`event_record`](@ref) | turns a draw into a record of event times |
| [`event_times`](@ref) | turns a draw into the time of each step from the start |
| [`event_names`](@ref) / [`event_tree`](@ref) | the event names, flat or nested |

See [Records, censoring and follow-up](@ref records-and-censoring).

## Times between events

| Verb | What it does |
|---|---|
| [`elapsed_between`](@ref) | the law of the time from one event to another |
| [`outcome_time`](@ref) | the law of the time to an outcome, for those who have it |
| [`observed_distribution`](@ref) | the law of a whole chain's total |
| `mean` / `var` | the moments of each branch or of a chain |
| `convolved` / `difference` | the sum or difference of two delays |
| [`as_mixture`](@ref) | a `resolve` node as a `MixtureModel` |

## Leaves that depend on something

| Verb | What it does |
|---|---|
| [`uncertain`](@ref) | gives a parameter a distribution |
| [`no_prior`](@ref) | marks a parameter to be fitted with no prior chosen |
| [`pool`](@ref ComposedDistributions.pool) | draws a parameter of several leaves from one population |
| `shared` / `tie` | gives several leaves the same parameters |
| [`varying`](@ref) | lets a leaf depend on a covariate |
| [`instantiate`](@ref) | sets the covariates |

Setting the values comes before scoring: `update` for uncertain parameters and `instantiate` for covariates.
[`has_uncertain`](@ref) and [`has_varying`](@ref) say whether any are left.
See [Multi-strata trees and parameter uncertainty](@ref strata-uncertainty).

## Reading and editing a tree

| Verb | What it does |
|---|---|
| [`composed_to_table`](@ref) | lists every node, attribute and parameter |
| [`event`](@ref ComposedDistributions.event) | gets a child by name or path |
| [`update`](@ref ComposedDistributions.update) | replaces parameter values or whole nodes |
| [`prune`](@ref ComposedDistributions.prune) / [`splice`](@ref ComposedDistributions.splice) | drops or inserts a branch |

DistributionsInference.jl's [composed-tree tutorial](https://distributionsinference.epiaware.org/dev/getting-started/tutorials/composed-distributions) fits a tree to data.
