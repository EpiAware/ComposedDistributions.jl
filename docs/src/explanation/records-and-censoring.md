# [Records, censoring and follow-up](@id records-and-censoring)

A composed tree can score a record in which some event times are only known to a window, some are not recorded, and follow-up stops at a cut-off date.

## Two record shapes

A record keyed by a chain's steps (`onset_admit`, `admit_death`) gives each step's duration.
A record keyed by the tree's events (`onset`, `admit`, `death`, from [`event_names`](@ref)) gives each event's time.
A step named after one event, such as `:admit`, gives its name to both.
So a record of times must include the first event, as in `(origin = 0.0, admit = 2.0, death = 5.0)`.
Without it, `(admit = 2.0, death = 5.0)` is read as two durations.
Event times are what line lists record, so censoring, missing events and follow-up are all expressed on the event-time record.
[`event_record`](@ref) converts a step draw into an event-time record.

In a step-keyed record, a [`Resolve`](@ref ComposedDistributions.Resolve) or [`Compete`](@ref ComposedDistributions.Compete) node nested as a step or branch takes one slot.
A draw fills that slot with a nested record keyed by the node's outcomes: the outcome that occurred holds its time and the others are `missing`.
For example, `(contact = (transmit = missing, isolate = 1.29), onset = 3.73)`.
`logpdf` scores a nested record as the time and the outcome jointly.
A plain time in the slot, such as `(contact = 1.29, onset = 3.73)`, is scored marginal over the outcome.

## What each event field can say

Each event in an event-time record is one of three things.

- An exact time: `admit = 2.0`.
- A window: `admit_lower = 2.0, admit_upper = 3.0`, meaning the event happened in `[2, 3)`.
- `missing`: the event was not observed.

What `missing` says depends on where it is.

- Before an observed event, the event did happen, and the likelihood integrates over when.
- After the last observed event, in a record with `obs_time`, the event had not happened by then (see [below](@ref follow-up)).
- After the last observed event, in a record without `obs_time`, it says nothing.

An event known never to happen is expressed with `obs_time = Inf`.

The reserved field `interval` turns every exact time into a window of that width.
Daily data has `interval = 1`, so `admit = 2.0` means the admission happened on day 2, in `[2, 3)`.

Double interval censoring needs nothing extra: the origin event's window and the later event's window are both windows on event times.
A chain censors its observed event times, not its steps.
A step built with `primary_censored` or `double_interval_censored` has had its start censored already, so a record that gives that start as a window is an error.

A step can also take whole days only, as a `Poisson` does, or one fixed time, as a `Dirac` does.
The likelihood then sums over the values that end in the window.
A value on day 3 is in `[3, 4)` and not in `[2, 3)`.

## How a record is scored

The observed events (exact or windowed) anchor the likelihood.
Between two anchors, the steps act as one delay: when an intermediate event is missing, the steps on either side of it are convolved.
A windowed anchor's time is integrated over its window, and the first anchor's time is taken as uniform on its window.

For a [`Resolve`](@ref ComposedDistributions.Resolve) or [`Compete`](@ref ComposedDistributions.Compete) node, the observed outcome's delay links the origin to the outcome.
For a `Resolve`, that delay is scaled by the outcome's branch probability.
For a `Compete`, the delay is the cause's share of the race.
An observed non-occurrence (a [`no_event`](@ref) outcome) scores its probability alone.

Branches that start together, such as a report beside an admission that ends in death or discharge, share the first event.
Its time must be observed, exactly or by a window, and is integrated over once for all of them.
Each branch is a delay, a `Resolve` or `Compete` node, or a chain that may end in one.

A tree can also split after a later event, as when an admission leads to a test and to a death.
Dates of such a tree are scored once they are grouped, as [below](@ref many-records).

## [Many records](@id many-records)

`logpdf(tree, records)` adds up the scores of a vector of records or of a column table, whose rows may differ in what is missing.
A record that several people share can be given once with a `count`, as in `(onset = 0.0, admit = 2.0, count = 3)`.
Its score is then multiplied by three.

In a model you write yourself, call [`group_records`](@ref ComposedDistributions.group_records) on the data once, outside the model, and score what it returns.
It sorts the records by what is missing and counts repeats, so each score and gradient takes less time.

```julia
groups = ComposedDistributions.group_records(tree, records)
logpdf(tree, groups)    # as often as the sampler asks
```

Dates known to the day gain most, as records share the work for steps that take the same number of days.
Seven thousand people take a few milliseconds.

Grouped dates can come from a tree that splits after any of its events, and any date but the first can be missing.

```@example many-records
using ComposedDistributions, Distributions

tree = sequential(
    :onset_admit => LogNormal(1.5, 0.5),
    :after => parallel(:test => LogNormal(0.2, 0.6), :death => Gamma(3.0, 2.5))
)
records = [
    (onset = 0.0, admit = 4.0, test = 5.0, death = 11.0, interval = 1.0),
    (onset = 0.0, admit = missing, test = 3.0, death = 9.0, interval = 1.0),
]
logpdf(tree, ComposedDistributions.group_records(tree, records))
```

A tree that splits later is scored for:

- Dates in windows of one width, a whole number of them apart, with the first date seen.
- An `obs_time` that is not part of the way through the window of a date.
- Steps that are single delays with a density, not a `Resolve`, a `Compete` or a delay that takes whole days, such as a `Poisson`.
- Delays that are not negative and not much narrower than a window.
  A standard deviation of 0.2 days or more is enough for a step of a day or longer, with dates known to the day.
- Delays cut off or shifted by a whole number of windows, as at 8 days but not at 8.3.

Anything else is an error that names the record or the reason.
`truncated(tree; on = ...)` cannot be used with such a tree.
Other trees have none of these limits.

The score is right to within `1e-6` a record.
For a delay with a density that is very steep at zero, such as a `Gamma` with a shape of 0.1, it is right to within `5e-6`.

## [Follow-up: `obs_time`](@id follow-up)

`obs_time` is the date the record was assembled: its follow-up time `D`.
A bare `obs_time` means right censoring, not truncation.

- An event observed after `D` is an error, because nothing can be observed after follow-up ends.
- A record whose next event is missing had not seen that event by `D`.
  It scores the probability that the event had not happened by then: `1 - F(D - t)` for the step from the last observed event at time `t`.
  Only the next step's survival enters, because later events cannot happen before it.
- A `Resolve` or `Compete` with no outcome by `D` scores the probability that no outcome has occurred by then.
  For a `Resolve` that is `1 - Σ p_k F_k(D - t)`, which keeps a `no_event()` outcome's mass.
- Observed events are not conditioned on having been seen by `D`.

A record keyed by steps can carry `obs_time` too.
For a `parallel` record, each missing step scores `1 - F(D)` and each observed step scores its density.
For a `sequential` record, the steps before the first missing step are observed, and the first missing step scores `1 - F(D - t)`, where `t` is the sum of the observed steps.
Every step after the first missing one must also be missing.
A step that is a `Resolve` or `Compete` node is missing when none of its outcomes has a time, and then scores the probability that no outcome had occurred.
A record with a missing step between observed ones cannot be scored this way: use the event-time record, which handles gaps by convolution.

This keeps one proper likelihood for a record set that mixes resolved and unresolved records.
Conditioning every observed event on being seen by `D` and also scoring an at-risk term for unresolved records would count the follow-up twice.

Truncation, where only records whose event happened by `D` are in the data at all, is a different selection.
It is expressed with `truncated(tree; on = event)`, not with a bare `obs_time`.

## Truncation: `truncated(tree; on = event)`

`truncated(tree; on = :admit)` scores records drawn only from cases whose admission had happened by each record's `obs_time`.
Each record's likelihood is divided by the probability of that selection, given the record's own origin.
With `obs_window = δ`, the selection is that the admission happened in `[obs_time - δ, obs_time]` instead.
Every record must have an `obs_time`, an observed origin, and an observed selection event.

## Censoring or truncating a whole tree

`truncated`, `censored`, `primary_censored` and `interval_censored` act on a single observed time.
Applied to a tree, they act on the tree's own observed time when it has one.
For a [`Sequential`](@ref ComposedDistributions.Sequential) chain that is the total time from origin to the last event.
For a [`Resolve`](@ref ComposedDistributions.Resolve) or [`Compete`](@ref ComposedDistributions.Compete) it is the time the node resolves.
The result is an ordinary censored or truncated distribution of that time, so the outcome label and the intermediate events are not kept.
A tree that may end with no event gives a defective time, whose cdf tops out at the tree's occurrence probability.
Truncation conditions on the event happening within its bounds, and censoring places a never-occurring event beyond the upper bound.
A tree with an uncertain or varying leaf stays a tree until it is resolved with [`update`](@ref ComposedDistributions.update) or [`instantiate`](@ref).
Until then scoring it is an error, and a draw resolves the uncertain leaves afresh each time.
A tree with several endpoints, such as a [`Parallel`](@ref ComposedDistributions.Parallel), has no single observed time, and these verbs refuse it.
Censor its leaves instead, or score its records with `obs_time` and `truncated(tree; on = event)`.

## Laws that may not occur

A defective law occurs only with some probability `p < 1`: a [`no_event`](@ref) outcome, a gated or thinned delay, or a race cause that may never fire.
Its cdf tops out at `p`, so every at-risk term above keeps the never-occurs mass.
A tree draw leaves an event that did not occur `missing`, and in a chain every later event is `missing` with it.

## Unresolved leaves

An [`Uncertain`](@ref ComposedDistributions.Uncertain) leaf carries distributions for its parameters.
A [`Varying`](@ref ComposedDistributions.Varying) leaf depends on a covariate.
Scoring either, or asking for its `quantile` or moments, is an error until it is resolved, with `update(tree, unflatten(tree, θ))` for the first and `instantiate(tree; time = t)` for the second.
`rand` draws from an uncertain leaf's marginal, and refuses a varying one.

## Choices made here

- A bare `obs_time` means follow-up (right censoring); truncation needs `truncated(tree; on = …)`, with `obs_window` narrowing its selection to a window.
- A missing event after the last observed one, with `obs_time` set, means "had not happened by `obs_time`".
- Windows are written as `<event>_lower`/`<event>_upper` keys, with `interval` for a shared width.
- Censoring set on a leaf inside a tree is the default for that event, and a record's own window overrides it.
- A likelihood weight on a step that is integrated over (a windowed or missing intermediate event) is refused, because a power of a density inside an integral is not defined.
- Windowed intermediate events are integrated by quadrature, and closed-form cdf differences are used wherever no later event depends on the windowed time.

## See also

- [`reserved_record_fields`](@ref): every reserved record field and when it is read.
- [`event_record`](@ref): converting a draw into an event-time record.
- [Censoring every event of a tree](@ref censoring-every-event): a worked example scoring a line list.
