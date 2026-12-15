# [Timing a delay from another event](@id delays-from-another-event)

Each step of a tree is timed from the event before it.
Some delays run on another clock.
A case may self-isolate a few days after onset, or be quarantined after tracing, which is timed from infection.
The two race, but they start from different events.
This page shows how [`from_event`](@ref) times a delay from a named earlier event of the same record.

## The tree

Onset follows infection.
Isolation is a race between self-isolation, timed from onset, and quarantine after tracing, timed from infection.

```@example from-event
using ComposedDistributions, Distributions, Random

case = compose((
    infection_onset = LogNormal(1.5, 0.5),
    isolation = compete(
        :self => from_event(:onset, Exponential(2.0)),
        :traced => Gamma(4.0, 2.0),
    ),
))
event_names(case)
```

The anchor `:onset` is an event name.
The edge `infection_onset` ends at the event `onset`, so the race can read it.

## Drawing

`rand` draws onset first, then times self-isolation from it, so the race is decided on one clock.

```@example from-event
draw = rand(Xoshiro(1), case)
```

Each value is a delay from the step's own origin, as for any tree.
Here the isolation outcomes are delays from infection.
[`event_times`](@ref) turns the draw into times from infection.

```@example from-event
event_times(case, draw)
```

## Scoring

An event-keyed record scores the race from the observed onset.

```@example from-event
record = (infection = 0.0, onset = 4.0, self = 5.0, traced = missing)
logpdf(case, record)
```

Self-isolation one day after onset scores the exponential at one day.
Tracing had not happened by day 5, so it adds its survival there.
The outcome can also be a window, or neither can be seen by a follow-up time, as in [Censoring every event of a tree](@ref censoring-every-event).

## Limits

The anchor and the anchored delay's own origin must be observed exactly in the record.
A windowed or missing anchor, a record keyed by step and the anchored leaf's own `logpdf` throw an error.
Sharing an event across cases, such as an infector's onset, is not covered here.
