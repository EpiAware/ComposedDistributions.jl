# [ComposableRecurrences extension](@id extension-composable-recurrences)

`ComposedDistributionsComposableRecurrencesExt` is loaded automatically when ComposableRecurrences is available alongside ComposedDistributions.

## Scope

It lets a composed tree act as a ComposableRecurrences delay, and builds one `Convolution` per output event with `event_convolutions`.
Load ComposableRecurrences to use it.

## Public API

```@autodocs
Modules = [Base.get_extension(ComposedDistributions, :ComposedDistributionsComposableRecurrencesExt)]
```
