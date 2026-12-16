# Censoring every event of a tree

Line lists record each event of a case to a day, leave some events blank, and stop at the date they were assembled. This page shows how to score such records with one composed tree, keyed by event times. Every event can be exact, a window or missing, so double interval censoring, missing intermediate events and right censoring are all handled by the same record. See [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring) for what each record field means.

## The tree

A case is admitted after onset, then either dies or recovers, whichever happens first.

```julia
using ComposedDistributions, Distributions, Random

model(scale) = sequential(
    :onset_admit => Gamma(2.0, scale),
    :admit_out => compete(
        :death => Gamma(2.0, 4.0), :recover => Gamma(4.0, 2.0)
    ),
)
tree = model(1.5)
event_names(tree)
```

```ansi
(:onset, :admit, :death, :recover)
```

Each event of the tree is a field of its records, and the two outcomes of the race are events in their own right.

## Records from a line list

[`event_record`](/lib/public#ComposedDistributions.event_record) turns a draw into a record keyed by event times. The outcome that did not occur is `missing`.

```julia
rng = Xoshiro(42)
draws = [
    event_record(tree, rand(rng, tree); origin = 35 * rand(rng)) for _ in 1:100
]
first(draws)
```

```ansi
(onset = 21.471737875029547, admit = 25.830219015498926, death = 28.926096255652805, recover = missing)
```

A line list keeps the day of each event, so every time is floored and `interval = 1` reads each one as a window `[day, day + 1)`. The list was assembled on day 40, so events after that are not yet seen and `obs_time = 40` marks the follow-up. Every third case has no admission date.

```julia
D = 40.0
by_day(t) = t === missing ? missing : floor(t)
seen(t) = t === missing || t > D ? missing : t

function line_list(r, k)
    times = map(t -> by_day(seen(t)), r)
    times = k % 3 == 0 ? merge(times, (admit = missing,)) : times
    return merge(times, (interval = 1.0, obs_time = D))
end

records = [line_list(r, k) for (k, r) in enumerate(draws)]
records[1:4]
```

```ansi
4-element Vector{NamedTuple{(:onset, :admit, :death, :recover, :interval, :obs_time)}}:
 (onset = 21.0, admit = 25.0, death = 28.0, recover = missing, interval = 1.0, obs_time = 40.0)
 (onset = 9.0, admit = 13.0, death = missing, recover = 16.0, interval = 1.0, obs_time = 40.0)
 (onset = 2.0, admit = missing, death = 12.0, recover = missing, interval = 1.0, obs_time = 40.0)
 (onset = 30.0, admit = 35.0, death = 36.0, recover = missing, interval = 1.0, obs_time = 40.0)
```

The records now mix four shapes:
- every event known to a day;

- a missing admission, so onset and outcome are linked by the convolution of both steps;

- an admission but no outcome by day 40, which scores the probability the case was still in hospital;

- both the admission and the outcome missing.

## Scoring the records

`logpdf` scores each record by its own shape, and the sum is the log-likelihood of the line list.

```julia
loglik(scale) = sum(r -> logpdf(model(scale), r), records)
loglik(1.5)
```

```ansi
-432.80868528789676
```

Profiling the onset-to-admission scale peaks close to 1.5, the value the records were drawn with.

```julia
scales = 1.0:0.1:2.0
ll = loglik.(scales)
scales[argmax(ll)]
```

```ansi
1.6
```

The same function can be passed to an optimiser or a sampler. Each record shape compiles once, so a fit pays the compile cost only on its first evaluation.

## What a record costs

The cost of a record follows what it observes, not the size of the tree.
- An exact event scores a density.

- A window integrates its event over the window, with a closed form where one exists.

- A missing event convolves the steps either side of it into one delay.

- A follow-up time adds the survival of the next step.

Exact records cost about a microsecond. Records with daily windows on a chain of leaf delays cost tens of microseconds. A race outcome, such as death or recovery here, is integrated against its own density, so daily records ending in a race cost under a millisecond. The slowest records have two or more consecutive missing events between delays of different families, because their convolution has no closed form. The `Event records` benchmark group tracks these shapes.

## See also
- [Records, censoring and follow-up](/explanation/records-and-censoring#records-and-censoring): what each record field means.

- [`event_names`](/lib/public#ComposedDistributions.event_names) and [`event_record`](/lib/public#ComposedDistributions.event_record).
