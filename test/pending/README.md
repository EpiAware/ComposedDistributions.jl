# Pending acceptance tests

Files here end in `.jl.pending`, so TestItemRunner does not discover them.
They are not skipped tests: they are the acceptance suite for the
ComposableRecurrences extension (#396, design in #409), written against its
proposed API.
The PR that adds `ComposedDistributionsComposableRecurrencesExt` renames each
file to `.jl`, moves it under `test/composers/`, and adds the extension's test
dependencies, which activates it.

- `recurrence.jl.pending`: the `recur_seam` test and the renewal-convolution
  scenario that #403 removed with `convolve_series`, ported to
  `ComposableRecurrences.delay_masses` and `event_convolutions`.
