@doc raw"""
    ComposedDistributions

Join the delays between events, such as symptom onset, admission and death, into
one distribution that you can simulate from and fit to data. Any univariate
distribution from `Distributions.jl` works as a delay. Compose delays into
chains ([`Sequential`](@ref)), independent branches ([`Parallel`](@ref)), fixed-probability or racing one_of
outcomes ([`Resolve`](@ref) / [`Compete`](@ref)) and data-selected disjunctions
([`Choose`](@ref)); the [`compose`](@ref) front-end lowers a NamedTuple, a
Tables.jl table, or a nested matrix to the same stack. Read the structure with
[`composed_to_table`](@ref) / [`event_names`](@ref) / [`event`](@ref), and edit
the tree with [`update`](@ref) / [`prune`](@ref) / [`splice`](@ref). Attach
parameter uncertainty with [`uncertain`](@ref) (parameters that are themselves
distributions, or the [`no_prior`](@ref) marker for a parameter that is free
with no prior chosen yet, nestable): `rand` draws the marginal, and
[`update`](@ref) collapses an uncertain leaf to its concrete template. Prior
selection itself belongs to DistributionsInference.jl, not this package (see
[`no_prior`](@ref)).

Hard-deps `ConvolvedDistributions` (a chain collapses to a convolved total via
[`observed_distribution`](@ref)) and extends its `difference` generic
for composed tree types; its own convolution/quadrature surface
(`convolved`, `integrate`/`gl_integrate`, the solver-method types) is reached
with a separate `using ConvolvedDistributions`, not re-exported here. No
censoring: this is the generic composition layer.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# A two-step delay chain, then its structural table.
tree = compose((onset_admit = [Gamma(2.0, 1.0), LogNormal(0.5, 0.4)],))
composed_to_table(tree)

# output

composed table (8 rows)
  edge                param  node        role   value  support      prior
  ──────────────────  ─────  ──────────  ─────  ─────  ───────────  ─────
                             Parallel    node
  onset_admit                Sequential  node
  onset_admit.step_1         Gamma       node
  onset_admit.step_1  alpha  Gamma       param  2.0    (0.0, Inf)
  onset_admit.step_1  theta  Gamma       param  1.0    (0.0, Inf)
  onset_admit.step_2         LogNormal   node
  onset_admit.step_2  mu     LogNormal   param  0.5    (-Inf, Inf)
  onset_admit.step_2  sigma  LogNormal   param  0.4    (0.0, Inf)
```
"""
module ComposedDistributions

# `Random` is bound so a method signature naming `Random.AbstractRNG` reads
# back in this module (the docs build checks each documented signature).
using Random: Random, AbstractRNG, default_rng, randexp

# Functions extended with new methods.
import Distributions: params, insupport, pdf, logpdf, cdf, logcdf,
    ccdf, logccdf, quantile, mean, var, std, sampler, probs
import Base: minimum, maximum

# Types, constructors, and helpers used without method extension.
using Distributions: Distributions, UnivariateDistribution, Distribution,
    median, Continuous, Discrete, Multivariate, Univariate,
    VariateForm, ValueSupport, MixtureModel, Truncated,
    components, truncated, censored, Dirac, Uniform, Exponential, Gamma,
    LogNormal, Normal, Weibull

using LogExpFunctions: log1mexp, logaddexp, logsubexp
using FastGaussQuadrature: gausslegendre

import Tables
using PrecompileTools: @compile_workload, @setup_workload

# The convolution and quadrature names this package extends or uses. They are
# not re-exported: a user loads ConvolvedDistributions for them.
using ConvolvedDistributions: ConvolvedDistributions, convolved, logmass,
    Difference, difference,
    GaussLegendre, integrate, Convolved

# A leaf made of other delays: a sum, a difference, a product or a ratio.
const _PairLeaf{X, Y} = Union{
    Difference{X, Y}, ConvolvedDistributions.Product{X, Y},
    ConvolvedDistributions.Ratio{X, Y},
}
const _CompositeLeaf = Union{Convolved, _PairLeaf}

# AD-safe survival helpers, owned by EpiAwareADTools.
# `logccdf_ad_safe` is called by the racing-hazard node and both it and
# `ccdf_ad_safe` are extended for `Compete` (the methods are defined
# fully-qualified in Compete.jl, so the module name is imported too).
import EpiAwareADTools: map_params
using EpiAwareADTools: EpiAwareADTools, ccdf_ad_safe, cdf_ad_safe,
    Constant, forward_differentiated, logccdf_ad_safe, logcdf_ad_safe,
    logpdf_ad_safe, pdf_ad_safe, primal, truncated_ad_safe
# Shared distribution vocabulary owned by ConvolvedDistributions, so every
# EpiAware package extends one function rather than exporting its own.
import ConvolvedDistributions: density_breaks, get_dist, occurrence_probability

# Docstring-template helpers, imported here (centralised) and used by the
# `@template` blocks in src/docstrings.jl.
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS, TYPEDEF,
    TYPEDFIELDS, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

# The composer abstract-type hierarchy (`AbstractComposedDistribution` /
# `AbstractMultiChild`). Before the composers, which subtype it.
include("interface.jl")

# --- exports ---------------------------------------------------------------

# Generic composers and front-end constructors. The verbs are the API: the
# node and wrapper types they build are internal. `resolve(...)` builds the
# fixed-probability mixture `Resolve`; `compete(...)` builds the racing-hazard
# `Compete`. `no_event()` marks an absorbing no-event branch;
# `Distributions.probs` (extended, not re-exported) reads the per-outcome
# split of either node and `occurrence_probability` its sum (the any-event
# probability).
export no_event, sequential, parallel, compete, resolve,
    compose, as_mixture, occurrence_probability

# Data-selected disjunction (case selector over independent alternatives).
export choose

# Shared-parameter tie: tie a leaf across branches by name so the prior/params
# interface treats its occurrences as one free parameter.
export shared

# Timing a leaf from a named earlier event.
export from_event

# A distribution over branching trees: offspring, course and child.
export branching, Branching, during

# Parameter uncertainty: a leaf whose parameters are themselves distributions
# (nestable). `rand` draws the marginal; `update(tree, params)` collapses an
# uncertain leaf to its concrete template. `has_uncertain` flags a tree that
# still holds one.
export uncertain, has_uncertain, @uncertain

# The "free, no prior yet" spec marker: `no_prior()` marks a parameter
# estimated without choosing a prior for it (prior choice is
# DistributionsInference.jl's job, not this package's). Bare `uncertain(tree)`
# applies it to every currently-fixed free parameter.
export no_prior

# Event-skeleton topology: `@events` declares an event tree's structure (named
# holes joined by → / | / & operators) with no distributions attached;
# `fill_events(skeleton; name = dist, ...)` fills the holes and builds the
# concrete composed tree through the existing verbs (a `|` node becomes a
# `Resolve` or `Compete` decided by the fill value type).
export @events

# Partial pooling: a parameter drawn, across the leaves of a group, from one
# shared population distribution whose free parameters are the estimated
# hyperparameters. `pool(:group, population)` is a spec inside `uncertain`; a
# location-scale population lowers non-centred (hyperparameters + one
# `Normal(0, 1)` latent per member), a general population is scored centred. The
# middle of the pooling spectrum between `shared`/`tie` (complete) and
# independent `uncertain` (none). `pool` is public, not exported (see
# `public.jl`).

# Context-indexed (non-stationary) leaves: a `Varying` leaf varies with a
# covariate (time, strata, ...); `instantiate(tree; covariates...)` resolves a
# tree against named covariates to a concrete stationary tree.
# `required_covariates` / `required_parameters` / `missing_covariates` let a
# caller validate a data source's columns up front instead of discovering a
# gap reactively.
export varying, instantiate,
    has_varying, required_covariates, required_parameters, missing_covariates

# Introspection: the flat parameter table and name introspection.
# `event_names` is the flat per-event name tuple; `event_tree` the nested tree
# of event names. `event`, `inspect` and `update` are `public`, not exported
# (see `public.jl`).
export composed_to_table, event_names, event_tree, reserved_record_fields

# Record transforms: `event_times` maps a drawn record of per-step increments
# to absolute positions from the origin; `event_increments` is the inverse.
export event_times, event_increments, event_record

export observed_distribution, outcome_time

# Distribution-level elapsed distance between two named events of a chain.
export elapsed_between

# --- includes --------------------------------------------------------------

# The `NoPrior`/`no_prior()` spec marker: first, before every composer type,
# so `Resolve.jl`'s `branch_prob_prior` and every later file can dispatch on
# it directly.
include("composers/no_prior.jl")
# The number type a record's score is kept in, shared by the one_of nodes, the
# named outputs and `branching`.
include("composers/score_type.jl")
include("composers/chosen_again.jl")
include("composers/Sequential.jl")
include("composers/Parallel.jl")
# The branch-density hook both one_of nodes form their model quantities from.
include("composers/branch_density.jl")
include("composers/Resolve.jl")
# Racing-hazard one_of node (the `min`-of-delays dual of convolve). After
# Resolve since it builds on `AbstractOneOf` / the `_n_branches` /
# `_is_no_event` helpers.
include("composers/Compete.jl")
# Numeric inverse cdf for the one_of family (`Resolve` / `Compete`), by
# bracketed bisection on their marginal `cdf`. After Compete.jl so both
# concrete nodes and their `cdf` / `minimum` / `maximum` methods exist.
include("composers/one_of_quantile.jl")
include("composers/Choose.jl")
# Shared nesting machinery, defined once all composer types exist.
include("composers/nesting.jl")
include("composers/equality.jl")
include("composers/compose.jl")
include("composers/introspection.jl")
# Structural edits (`update` node replace / `prune` / `splice`): after
# introspection so it reuses `node_rebuild`, `component_names`, `_split_edge`
# and the `update` value method.
include("composers/structural_edits.jl")
# Event-skeleton topology + the `@events` macro, filled by `fill_events`.
# After the composer verbs (`sequential` / `parallel` / `resolve` /
# `compete`) it lowers to. The macro file loads after the spec types it
# references.
include("composers/events.jl")
include("composers/events_macro.jl")
# Shared (name-tagged tied leaf): after introspection so it can extend
# `free_leaf`/`rewrap_leaf`, and after the structural edits (reuses `_edit_at`).
include("composers/Shared.jl")
# Uncertain (distribution-valued parameters): after introspection (extends
# `free_leaf` / `rewrap_leaf` / `uncertain_specs`, reuses `_update_leaf` /
# `node_rebuild`) and Shared (forwards `shared_tag` / `uncertain_specs` through
# the tag wrapper).
include("composers/Uncertain.jl")
# The `@uncertain` syntax front-end over the positional `uncertain` family
# form: pure `Expr` rewriting, so it loads right after the constructor it emits.
include("composers/uncertain_macro.jl")
# Partial pooling (a parameter pooled, across a group of leaves, through one
# estimated population). After Uncertain (a `Pool` rides an uncertain leaf's
# specs) and introspection (it reuses `node_children`/`_split_edge`/`_join_path`
# /`_update_leaf` and the `_walk_rows!` / `_update` leaf hooks).
include("composers/Pool.jl")
# Context-indexed leaves + the `instantiate` resolution seam. After every
# composer type exists (it rebuilds Sequential/Parallel/Choose/Resolve/Compete/
# Shared against a context) and after introspection (it extends free_leaf/
# rewrap_leaf/shared_tag for the Varying leaf).
include("composers/varying.jl")
include("composers/covariate_probs.jl")
# `Censored` (Distributions.jl's `censored(...)` wrapper) leaf-protocol parity
# with `Truncated`, plus the tree-level truncated/censored guard. After
# introspection.jl (extends free_leaf/rewrap_leaf/uncertain_specs/
# extra_leaf_params/set_extra_leaf_params), Shared.jl (shared_tag), Uncertain.jl
# (the `Uncertain` type, and the censored-pushes-inside method set) and
# varying.jl (has_varying), which it extends.
include("composers/wrapped_leaves.jl")
# The generated type-domain flat <-> nested codec (`unflatten`/`flatten`/
# `flat_dimension`/`reconstruct`). After every composer/wrapper
# type (Sequential/Parallel/Choose/Resolve/Compete/Uncertain/Shared/Pool) and
# varying.jl (`has_varying`, for the `_reject_unseen_specs` guard).
include("composers/codec_gen.jl")
include("composers/tree_events.jl")
# Collapse a chain to its observed convolved total. After the composers.
include("composers/observed.jl")
# ConvolvedDistributions interop (vector convolution, difference, composite
# leaves): after observed.jl (the collapse), introspection.jl (the
# composed_to_table / update walks it extends to see through a composite leaf)
# and Uncertain.jl
# (it extends `has_uncertain` for a composite carrying an uncertain component).
include("composers/convolved_interop.jl")
# compose(table): the round-trip reader for a `composed_to_table` table. Last
# of the composer files it walks — every node, leaf-wrapper and composite type
# it rebuilds, and the `update(d, table)` writer it finishes with, must exist
# first.
include("composers/table_compose.jl")
# Distribution-level elapsed-distance accessors over a named chain: after
# observed.jl (`_observed_leaves`), introspection.jl (`event_names`) and the
# `convolved` re-export, whose public verbs it reads.
include("composers/event_intervals.jl")
# The law of an outcome time given the outcome: after the walk above.
include("composers/outcome_time.jl")
# The internal series seam behind `lower(tree, Expectation)` (generic only;
# the methods are in the ComposableRecurrences and LoweredDistributions
# extensions).
include("composers/expectation.jl")
# Per-edge delay moments: after the composers it walks and observed.jl.
include("composers/composed_moments.jl")
# Labelled NamedTuple outputs + the generic realisation seam. Last: wraps the
# composers' vector-valued draws by name.
include("composers/named_outputs.jl")
# Batch record sampler + scorer (`rand(d, n)` -> Tables.jl column table that
# scores back through `logpdf`): after named_outputs (reuses
# `_named_composer_rand` / `_value_names` and the NamedTuple `logpdf`).
include("composers/batch_records.jl")
# Record transform between per-step increments and absolute positions
# (`event_times` / `event_increments`): after named_outputs (reuses
# `_value_names` / `_join_value_path`) and the composer verbs.
include("composers/event_times.jl")
include("composers/event_records.jl")
include("composers/event_mesh.jl")
include("composers/point_steps.jl")
include("composers/race_masses.jl")
include("composers/outcome_records.jl")
include("composers/truncated_records.jl")
include("composers/record_groups.jl")
include("composers/open_records.jl")
include("composers/complete_records.jl")
include("composers/shared_windows.jl")
include("composers/from_event.jl")
include("composers/date_plan.jl")
include("composers/map_params.jl")
# Branching processes, in their own folder so that they can stand alone: the
# tree law, its draws and its scores.
include("branching/types.jl")
include("branching/groups.jl")
include("branching/sizes.jl")
include("branching/moves.jl")
include("branching/courses.jl")
include("branching/during.jl")
include("branching/rand.jl")
include("branching/logpdf.jl")
include("branching/truncated.jl")
include("branching/summaries.jl")
include("closed_group/types.jl")
include("closed_group/logpdf.jl")
include("closed_group/rand.jl")
# The births of a child that reads one of its parent's events, averaged over it.
include("composers/parent_average.jl")
# `flat_dimension` / `reconstruct` for a plain or truncated distribution and
# for this package's wrappers standing on their own. After every wrapper type.
include("composers/fit_codec.jl")

# The reusable interface-conformance harness (`TestUtils.test_interface` and
# friends). Last: it uses the whole public surface defined above.
include("TestUtils.jl")

# Public API - functions that are part of the public interface but not exported.
include("public.jl")

include("precompile.jl")

end # module ComposedDistributions
