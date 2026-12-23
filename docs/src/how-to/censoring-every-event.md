# [Censoring every event of a tree](@id censoring-every-event)

Line lists record each event of a case to a day, leave some events blank, and stop at the date they were assembled.
One composed tree scores such records: every event can be exact, a window or missing.
See [Records, censoring and follow-up](@ref records-and-censoring) for what each record field means.

## The tree

A case is admitted after onset, then either dies or recovers, whichever happens first.

```@example censoring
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

Each event of the tree is a field of its records, and the two outcomes of the race are events in their own right.

## Records from a line list

[`event_record`](@ref) turns a draw into a record keyed by event times.
The outcome that did not occur is `missing`.

```@example censoring
rng = Xoshiro(42)
draws = [
    event_record(tree, rand(rng, tree); origin = 40 * rand(rng)) for _ in 1:600
]
first(draws)
```

A line list keeps the day of each event, so every time is floored and `interval = 1` reads each one as a window `[day, day + 1)`.
The list was assembled on day 40, so events after that are not yet seen and `obs_time = 40` marks the follow-up.
A third of admission dates were never written down.

```@example censoring
D, lost = 40.0, 1 / 3
seen(t) = t === missing || t > D ? missing : floor(t)

function line_list(rng, r)
    times = map(seen, r)
    times = rand(rng) < lost ? merge(times, (admit = missing,)) : times
    return merge(times, (interval = 1.0, obs_time = D))
end

records = [line_list(rng, r) for r in draws]
first(records, 4)
```

`logpdf` scores each record by what it holds:

- every event known to a day: each step's delay, over the windows at both ends;
- an outcome but no admission: the two steps joined into one delay;
- an admission but no outcome: the probability that the case was still in hospital on day 40;
- neither: the probability that the case had **not been admitted** by day 40.

## Dates that were lost

The last shape is only right if a blank admission means that it had not happened.
Here it can also mean that the date was lost, and scoring those cases as not admitted makes the delay look longer than it is.

Such a case is a mix of the two.
With the share of dates lost, it was admitted at some time by day 40 and the date was lost, or it was not admitted yet.

```@example censoring
function with_lost_dates(tree, r)
    all(ismissing, (r.admit, r.death, r.recover)) || return logpdf(tree, r)
    window = (admit_lower = r.onset, admit_upper = D)
    admitted = logpdf(tree, merge(r, window))
    not_yet = logpdf(tree, r)
    return log(lost * exp(admitted) + exp(not_yet))
end
nothing # hide
```

```@example censoring
using CairoMakie

scales = 1.1:0.05:2.4
profile(score) = [sum(r -> score(model(s), r), records) for s in scales]
relative(ll) = ll .- maximum(ll)

fig = Figure(size = (600, 350))
ax = Axis(fig[1, 1]; xlabel = "mean days from onset to admission",
    ylabel = "log-likelihood below its peak", limits = (nothing, (-8, 0.5)))
lines!(ax, 2 .* scales, relative(profile(logpdf)); label = "blank is not admitted")
lines!(ax, 2 .* scales, relative(profile(with_lost_dates)); label = "blank may be lost")
vlines!(ax, [3.0]; color = :black, linestyle = :dash, label = "truth")
axislegend(ax; position = :rb)
fig
```

The share of dates lost is usually unknown.
Cases with an outcome were certainly admitted, so the share of them with no admission date estimates it.

## What a record costs

The cost of a record follows what it observes, not the size of the tree.

- An exact event scores a density.
- A window integrates its event over the window, with a closed form where one exists.
- A window that is wide beside the delays around it takes more points.
- A window may have `Inf` as its upper end, which means that only its lower end is known.
- A missing event convolves the steps either side of it into one delay.
- A follow-up time adds the survival of the next step.

The slowest records have two or more consecutive missing events between delays of different families, because their convolution has no closed form.

## See also

- [Records, censoring and follow-up](@ref records-and-censoring): what each record field means.
- [`event_names`](@ref) and [`event_record`](@ref).
