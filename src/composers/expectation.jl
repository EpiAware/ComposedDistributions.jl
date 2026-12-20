# The internal seam behind `LoweredDistributions.lower(tree, Expectation)`.
# `ComposedDistributionsComposableRecurrencesExt` adds the method that
# compiles a tree into one ComposableRecurrences `Convolution` per output
# event; `ComposedDistributionsLoweredDistributionsExt` calls it from `lower`.
# Keeping the generic here lets the two extensions meet without either
# loading the other.
function _event_convolutions end
