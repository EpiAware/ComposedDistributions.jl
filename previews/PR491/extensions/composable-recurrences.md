# ComposableRecurrences extension

`ComposedDistributionsComposableRecurrencesExt` is loaded automatically when ComposableRecurrences is available alongside ComposedDistributions.

## Scope

It lets a composed tree act as a ComposableRecurrences delay, and builds one `Convolution` per output event with `event_convolutions`. Load ComposableRecurrences to use it.

## Public API

ComposedDistributionsComposableRecurrencesExt.ComposedDistributionsComposableRecurrencesExt

```julia
ComposedDistributionsComposableRecurrencesExt
```

Makes composed trees work inside ComposableRecurrences (CR) operators.
- `ComposableRecurrences.delay_masses` on a tree, so a tree is a CR delay with a single output (its terminal event).

- `event_convolutions(tree; lags, width)`, one CR `Convolution` per output event.

Both compile the tree to CR tuple chains: each event's kernel is the tuple of delays from the root origin to it, so CR censors each link on the lag grid and convolves the links. A `Resolve` outcome adds a one-element link `[p]`, which scales the chain by the outcome probability. No convolution code lives here.

Leaves stay in the tuples, so CR dispatches to each leaf's own `delay_masses`: a wrapper leaf from another package (e.g. ModifiedDistributions' `thin`) takes part by giving its own type a method.
