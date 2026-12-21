# [Scope and boundary](@id scope-and-boundary)

A composed object describes the law of one record given its covariates.
It is stateless: it holds the delays, the outcome splits and the tree structure, and nothing about any particular record.
This page sets out where that layer stops and where a stateful consumer, such as a simulator or a fitting loop, takes over.

## What a composed object is

A composed object is a distribution over one record.
Given the covariates of that record, it scores a record with `logpdf` and draws one with `rand`.
The same object serves every record, so it can be built once and reused across a population.

## What it deliberately does not hold

A composed object carries:

- no mutable per-record state, such as which events a record has reached so far;
- no graph structure linking records, such as who infected whom or which records share a household;
- no ability to revise a draw that has already been resolved.

These belong to the consumer.
Putting them in the tree would make the tree describe one record at one moment, so it could no longer be shared, scored or differentiated as a single law.

## Resolve per record, at the moment of decision

A tree whose leaves vary with covariates is resolved for one record with [`instantiate`](@ref).
The consumer does this when it needs a decision for that record, and passes the covariates that hold at that moment.

```@example scope
using ComposedDistributions, Distributions, Random

tree = sequential(
    :onset_admit => varying(t -> Gamma(2.0, 1.0 + 0.02t)),
    :admit_death => LogNormal(0.5, 0.4)
)
required_covariates(tree)
```

The tree needs `time` before it can be used for a record.
A consumer keeps its own state and resolves the tree for each record in turn.

```@example scope
rng = MersenneTwister(1)
onsets = [3.0, 10.0, 30.0]
records = map(onsets) do onset
    law = instantiate(tree; time = onset)
    # The resolution guard: a leaf left unresolved would silently act as its
    # reference distribution.
    @assert !has_varying(law)
    rand(rng, law)
end
```

Each record is a draw from its own resolved law.
The list of onsets, the loop and any bookkeeping between records are the consumer's, not the tree's.
To score the records, resolve each one the same way and call `logpdf` on its law.

```@example scope
sum(zip(onsets, records)) do (onset, record)
    logpdf(instantiate(tree; time = onset), record)
end
```

## Where the grammar is covered

The composition verbs are shown working together in these pages:

- building a multi-step record as a named tree, and adding, replacing or removing a step by name: [Composing distributions](@ref composing-distributions);
- timing a step from an event other than its immediate predecessor: [Timing a delay from another event](@ref delays-from-another-event);
- reusing one declared topology by refilling it: [Event skeletons](@ref event-skeletons);
- mutually exclusive outcomes, contrasting the racing form, whose split follows from the hazards and cannot be set directly, with the fixed-probability form, whose split is stated and estimable: [Competing outcomes](@ref competing-outcomes);
- an outcome that may never occur, carried by a [`no_event`](@ref) branch, and its scoring when non-occurrence is only right-censored: [Competing outcomes](@ref competing-outcomes) and [Records, censoring and follow-up](@ref records-and-censoring);
- covariate variation applied to a whole outcome node, not only a leaf: [Time- and covariate-varying distributions](@ref varying-distributions).
