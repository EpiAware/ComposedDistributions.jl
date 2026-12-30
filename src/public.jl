# Public API declarations (public but not exported).

# `update`: the tree-edit / value-replace / uncertain-collapse verb (see the
# umbrella docstring on `function update end` in `composers/introspection.jl`).
# `public`, not `export`ed: several ecosystem packages (and plenty outside it)
# have their own `update`-shaped verb, and exporting a name this generic risks
# an ambiguous-binding clash when two packages both export a same-named
# generic function.
public update

# Short, generic verbs that would clash with other packages' exports on
# `using`: call them qualified (`ComposedDistributions.event`) or import them
# by name. `event` fetches a child or descends a path; `inspect` prints a
# tree in detail; `prune` drops a branch and `splice` inserts a step; `tie`
# ties a leaf across branches; `pool` partially pools a parameter.
public event, inspect, prune, splice, tie, pool

# `draw_priors` puts a draw in place of each prior.
public draw_priors

# `fill_events(skeleton; name = dist, ...)` fills the holes of an `@events`
# skeleton and builds the concrete tree.
public fill_events

# The composer node-extension contract (see
# `docs/src/developer/extending.md`, "Writing a new composer node"): a new
# node implements `node_children` / `node_rebuild` / `component_names`, which
# alone is enough to compose, table, `update` and (given the codec's
# type-parameter layout convention) flatten/fit, and gets
# `has_varying`/`has_uncertain` for free over its own children; a node with
# novel combination semantics (not a plain concatenation of its children, e.g.
# a disjunction or a mixture) additionally overrides `child_nleaves` /
# `child_logpdf` / `child_rand!`, which otherwise default generically off
# `node_children`. A node subtyping `AbstractComposedDistribution` composes as
# a named child of the built-ins with no registration once these are defined.
# A new leaf wrapper implements `free_leaf` / `rewrap_leaf`.
public child_nleaves, child_logpdf, child_rand!

# The composer child-admission gate. A leaf needs no method here: any object
# implementing the univariate Distributions interface (`params` / `logpdf` /
# `rand` / `minimum` / `maximum`) composes without subtyping
# `UnivariateDistribution`, and only the shapes the `compose` front ends already
# spend on something else (a branch probability, a chain to lower, a row label)
# are rejected. `public` so a leaf that genuinely subtypes one of those -- a
# `Number`-backed leaf, say -- can opt back in with one method rather than
# reaching for an internal name.
public is_composable

# The type-domain companion to `is_composable`: the `ValueSupport` a leaf's
# draws take, which fixes the parameter an `Uncertain` leaf reports on its own
# supertype. Defaulted off `Base.eltype`, so a duck-typed leaf needs no method
# unless it wants a support its element type does not imply.
public value_support
public free_leaf, rewrap_leaf, component_names
public node_children, node_rebuild

# The published leaf protocol a downstream leaf-wrapper package (censoring in
# CensoredDistributions, the modifiers in ModifiedDistributions) extends
# alongside `free_leaf`/`rewrap_leaf`. `uncertain_specs` routes a leaf's
# attached specs (priors, `pool(...)`, `no_prior()`) through to
# `composed_to_table`; `leaf_detail_lines` routes a leaf's `inspect` rendering;
# `shared_tag` sees a shared tie through a wrapper; `leaf_param_names` names a
# leaf's estimable parameters; `leaf_mean`/`leaf_var` give a leaf's per-moment
# values; and `extra_leaf_params`/`set_extra_leaf_params` carry any
# modifier-owned free parameters (the thinning factor is the first instance).
# A leaf-wrapper package that extends only `free_leaf`/`rewrap_leaf` but not
# these silently drops an attached spec on a wrapped leaf (`composed_to_table`
# then treats it as fixed). See `docs/src/developer/extending.md`.
public uncertain_specs, leaf_detail_lines, shared_tag, leaf_param_names
public leaf_mean, leaf_var, extra_leaf_params, set_extra_leaf_params

# `Pool`'s group name and non-centred flag live in type parameters (like
# `Shared`'s tag); `pool_group`/`pool_noncentred` are the accessors, mirroring
# `shared_tag` above.
public pool_group, pool_noncentred

# The centred-pooling extra-prior surface: DistributionsInference.jl's
# `extra_logprior` for a composed tree scores a centred-pooled parameter's
# population-dependent term by calling these three directly. `CentredPoolPrior`
# is the marker `parameter_rows` pattern-matches on to translate a
# centred-pooled row's prior to `nothing`; `centred_pool_rows` collects the
# rows carrying that marker; `pool_centred_logprior` scores them against the
# unflattened parameter tree.
public CentredPoolPrior, centred_pool_rows, pool_centred_logprior

# The pooling gate surface: DistributionsInference.jl's fit-protocol
# extension calls `validate_pool_groups` and `validate_tree_names` directly
# to gate a composed tree once at `to_logdensity` construction,
# before `composed_to_table` walks it per gradient evaluation.
# `validate_pool_groups` checks every leaf of a pool group agrees on
# population and parameterisation; `validate_tree_names` checks that no pool
# group, shared tag, or top-level edge name collides with one from another of
# those three roles.
public validate_tree
public validate_pool_groups, validate_tree_names

# The parameter-coordinate contract. A leaf's free parameters are named by
# `param_names` and rebuilt by `leaf_ctor`; together they fix the coordinates
# `composed_to_table`, `uncertain` and the flat codec work in. A leaf
# whose free parameters are its native constructor arguments needs neither. A
# leaf that reports different parameters — a moment-parameterised wrapper naming
# a mean and a standard deviation rather than a shape and a scale — overrides
# both, so a prior lands on the moment rather than on the native parameter that
# only implies it.
public param_names, param_supports, leaf_ctor

# The reconstruction/tie-identity split: `_update_leaf` (the
# value-tuple rebuild `update`, `reconstruct` and `uncertain`'s pinning path
# all route through) calls `rebuild_leaf`, an ordinary method with no
# constructor-identity contract; `tie` groups leaves by `leaf_signature`
# instead, which is where the egal-stability contract actually belongs. A
# non-native leaf overrides `rebuild_leaf` (and usually `leaf_signature`)
# rather than `leaf_ctor`, so it never needs a callable-struct constructor
# just to satisfy `tie`.
public rebuild_leaf, leaf_signature

# The table round trip's reconstruction half (`compose(table)`, the inverse
# of `composed_to_table`): one generic, three arities — leaf from values,
# wrapper layer around a rebuilt inner, node around rebuilt children — each
# the type-dispatched counterpart of an instance hook (`rebuild_leaf`,
# `get_dist`'s peel, `node_rebuild`), because when a table is read there is
# no instance yet, only the type its `node` column carries. Dispatching on
# the type is what lets the round trip work with no name-to-type registry.
# The leaf and node arities are defaulted so the extension cost does not
# move; the wrapper arity is not, a wrapper's fixed structure being its own.
public from_table

# The composer abstract-type hierarchy. `AbstractComposedDistribution` is the
# root the composer nodes subtype; `AbstractMultiChild` groups the positional
# multi-child composers (`Sequential` / `Parallel`); `AbstractOneOf` is the
# univariate one_of arm (`Resolve` / `Compete`). Downstream extension packages
# dispatch on these.
public AbstractComposedDistribution, AbstractMultiChild, AbstractOneOf

# The reusable interface-conformance harness (`TestUtils.test_interface` and
# the per-family `test_*` checks).
public TestUtils

# The Turing-free core codec: the flat-vector <-> nested-NamedTuple bijection
# (`flat_dimension`/`flatten`/`unflatten`), and the fused flat-vector ->
# rebuilt-distribution primary (`reconstruct`). No
# LogDensityProblems/DynamicPPL dependency here or anywhere in this
# package: DistributionsInference.jl hosts the PPL-facing
# log-density/extensions (`to_logdensity` and
# `to_turing`) generically over this core via the fit protocol
# (`parameter_rows`/`reconstruct`).
public flat_dimension, flatten, unflatten, reconstruct

# What a composer node or leaf (wrapper) type defines to control its own
# `composed_to_table` rows: the fixed, non-parameter structure it carries, and,
# for a type whose parameters say how to build it, what its `node` label is. A
# wrapped leaf's layers are peeled through `get_dist`. `node_rebuild` (the
# round-trip half, `public` above alongside `node_children`) is part of the
# node-extension contract.
public node_attributes, node_kind

# The labelled-draw reader DistributionsInference.jl uses to score a record:
# a composer's positional value vector from a `NamedTuple` matched by name.
public named_value_vector

# The one_of branch-density hook: a wrapper whose `logpdf` is not the density
# of its `cdf` (a likelihood weight) returns the density underneath, so a race
# or mixture's model quantities stay a proper density.
public branch_logdensity

# The record-truncation wrapper `truncated(tree; on = event)` returns.
public TruncatedTree

# The common covariate-activation constructor: one subtree below a cutoff and
# another above it, built on `varying`.
public threshold

# The anchored-leaf type behind `from_event`.
public FromEvent

# Spell a parameter name in Latin letters, as the parameter table does, so
# packages that name parameters the same way share one rule.
public transliterate_param_name

# Types an extension dispatches on: a custom covariate context subtypes
# `AbstractContext`, and a fitting package checks a parameter's spec for the
# `NoPrior` marker. Users build both through verbs (`instantiate(tree; ...)`,
# `no_prior()`).
public AbstractContext, NoPrior

# The individuals of a branching tree whose children are not fully seen, the
# tree variate, and the law of a tree observed to a horizon.
public open_individuals, BranchingTree, TruncatedBranching, GroupedBranching,
    MovingBranching

# Summaries of observed branching trees: children per individual, the size and
# fate of a tree, and the share of clusters above a size.
public offspring_counts, chain_summary, cluster_share

# A closed group in which every event is seen, scored by pairs of people: its
# constructor, the law and its variate.
public closed_group, ClosedGroup, GroupHistory

# A record with its times measured from its first event, so that records of the
# same delays on different dates are equal.
public since_first_event
# Records sorted so that a fit scores them one type at a time, for a fitting
# package or a hand-written model to call once.
public group_records, RecordGroups, density_scale
