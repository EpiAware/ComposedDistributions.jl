# # [Event skeletons: reusable topologies with `@events`](@id event-skeletons)
#
# ## Introduction
#
# The composers in [Composing distributions](@ref composing-distributions) build
# one tree in one call: name each branch, wire it, and its distributions are
# baked in on the spot.
# That is fine for a single fit, but a natural-history topology is often shared:
# the same onset-admission-outcome pathway describes several pathogens, or the
# same reporting structure repeats across regions, each time with different
# delay parameters.
# Rebuilding the nested `sequential`/`resolve` calls for every variant
# duplicates the topology and buries it inside the distribution literals.
#
# [`@events`](@ref) separates the two: write the topology once as a readable
# operator diagram, a skeleton with named holes and no
# distributions, then fill the holes with [`fill_events`](@ref ComposedDistributions.fill_events) as many times as
# there are settings.
# This tutorial builds a hospital pathway skeleton and fills it several ways:
# two pathogens, a racing-hazard outcome, a parallel branch, a nested outcome
# path, a delay tied across branches, a literature-uncertain delay, and a
# region-varying delay.
# It then edits a filled tree and bulk-updates it from its parameter table.
# It builds on [Composing distributions](@ref composing-distributions) and
# [Competing outcomes](@ref competing-outcomes).

using ComposedDistributions
using ComposedDistributions: event, prune, splice
using ComposedDistributions: update, fill_events
using Distributions
using Random

# ## The operator diagram
#
# A hospital pathway: onset, then an admission delay, then a death-or-discharge
# split.
# `→` (`\to`) chains events, and `|` marks the outcome split; the whole diagram
# is the topology, no distributions yet.

skeleton = @events begin
    onset → admission → (death | discharge)
end

# `@events` lowers this straight to a skeleton: a bare
# identifier becomes a named hole (the fill key), and `show` renders it back as
# the same operator diagram.

skeleton

# ## Filling the skeleton
#
# [`fill_events`](@ref ComposedDistributions.fill_events)`(skeleton; name = fill, ...)` substitutes every hole and
# builds the concrete tree through the ordinary composer verbs: the `→` chain
# becomes a [`Sequential`](@ref ComposedDistributions.Sequential) and the `|` group a [`Resolve`](@ref ComposedDistributions.Resolve) or
# [`Compete`](@ref ComposedDistributions.Compete), decided by the fill value type (see
# [Competing outcomes](@ref competing-outcomes)).
# Filling `death` with a `(dist, prob)` tuple and leaving `discharge` bare — the
# residual form used in [Composing distributions](@ref composing-distributions)
# — makes this a fixed-probability `Resolve`, the death probability the
# case-fatality ratio.

cfr = 0.12

pathogen_a = fill_events(
    skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), cfr),
    discharge = Gamma(2.0, 1.5)
)

# The tree prints as the sequential-of-resolve it built; the nested one_of step
# is auto-named from its branches (`death_or_discharge`), so a fill names only
# the branch holes, never the group.

pathogen_a

# It is a distribution like any composed tree: `rand` simulates a record, and
# `logpdf` scores one straight back.

record = rand(Xoshiro(1), pathogen_a)

logpdf(pathogen_a, record)

# [`event`](@ref ComposedDistributions.event) reaches the resolve node by its auto-name to read the outcome
# split directly.

outcome = event(pathogen_a, :death_or_discharge)

probs(outcome)

# ## Reusing the skeleton across settings
#
# The point of separating topology from fill: the same `skeleton` builds a
# second pathogen's tree with no change to the diagram, only the numbers.

pathogen_b = fill_events(
    skeleton;
    onset = Gamma(2.3, 0.9),
    admission = LogNormal(0.7, 0.3),
    death = (Gamma(1.7, 1.1), 0.28),
    discharge = Gamma(2.2, 1.3)
)

(pathogen_a = mean(pathogen_a), pathogen_b = mean(pathogen_b))

# Every fill still goes through the same validation: an unfilled hole is
# rejected and named in the error, so a copy-pasted fill missing a branch fails
# loudly rather than silently building a half-specified tree.

incomplete = try
    fill_events(skeleton; onset = Gamma(2.0, 1.0), admission = LogNormal(0.5, 0.4))
    nothing
catch err
    err
end

sprint(showerror, incomplete)

# ## A racing-hazard fill
#
# The same `|` group becomes a [`Compete`](@ref ComposedDistributions.Compete) instead when every branch is
# filled with a bare distribution, no probabilities: the split then follows
# from which cause-specific delay fires first, not a fixed rate.

racing = fill_events(
    skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = Gamma(1.5, 1.0),
    discharge = Gamma(2.0, 1.5)
)

event(racing, :death_or_discharge)

# ## Parallel branches
#
# `&` runs branches off one shared origin instead of chaining them; a
# notification delay alongside the admission delay is one more hole, not a
# nested tree written by hand.

parallel_skeleton = @events begin
    onset → (admission & notification)
end

parallel_tree = fill_events(
    parallel_skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    notification = Gamma(1.0, 1.0)
)

parallel_tree

# The parallel group is auto-named the same way, joining its branch names with
# `_and_`, so `event` reaches into it by that name.

event(parallel_tree, :admission_and_notification, :notification)

# ## Nesting a chain inside an outcome
#
# An outcome is not always a single leaf: a death arm might itself run through
# an intensive-care step first.
# A parenthesised `→` chain nests straight inside a `|` branch, so the topology
# stays one diagram.

nested_skeleton = @events begin
    onset → admission → ((icu → death) | discharge)
end

# A branch that is itself a multi-step chain has no single probability to carry,
# so the fill can only read it as a racing hazard.
# A `|` group with any nested chain builds a [`Compete`](@ref ComposedDistributions.Compete), and the death
# arm contributes its own icu and death steps.

nested_tree = fill_events(
    nested_skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    icu = Gamma(1.2, 1.0),
    death = Gamma(1.5, 1.0),
    discharge = Gamma(2.0, 1.5)
)

event(nested_tree, :death_or_discharge, :death)

# ## Tying a delay across branches
#
# When two branches share one delay parameter, fill both holes with a
# [`shared`](@ref) leaf carrying the same tag.
# The two occurrences are then treated as one free parameter:
# [`composed_to_table`](@ref)'s `:param` rows list the `delay` group once
# rather than once per branch.

tied = fill_events(
    parallel_skeleton;
    onset = Gamma(2.0, 1.0),
    admission = shared(:delay, Gamma(1.0, 1.0)),
    notification = shared(:delay, Gamma(1.0, 1.0))
)

composed_to_table(tied)

# ## An uncertain fill
#
# A fill value is any valid leaf, not only a plain distribution: an
# [`@uncertain`](@ref) leaf carries literature uncertainty on a parameter, and
# it fills a hole exactly like a bare distribution.
# Here the onset delay's shape is uncertain rather than fixed at `2.0`.

uncertain_tree = fill_events(
    skeleton;
    onset = (@uncertain Gamma(Normal(2.0, 0.3), 1.0)),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), cfr),
    discharge = Gamma(2.0, 1.5)
)

has_uncertain(uncertain_tree)

# [`composed_to_table`](@ref) carries the attached prior on its `prior`
# column, same as any other uncertain leaf; nothing about `@events` changes
# how the estimation surface reads it.

composed_to_table(uncertain_tree)

# ## A region-varying fill
#
# A delay that changes with a covariate fills a hole with a [`varying`](@ref)
# leaf: a map from the covariate level to a distribution, plus a reference used
# until the tree is resolved.

regional = varying(
    region -> region == :south ? Gamma(2.4, 1.0) : Gamma(2.0, 1.0);
    covariate = :region, reference = Gamma(2.0, 1.0)
)

varying_tree = fill_events(
    skeleton;
    onset = regional,
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), cfr),
    discharge = Gamma(2.0, 1.5)
)

has_varying(varying_tree)

# [`instantiate`](@ref) resolves the tree at a named covariate value, looking
# the covariate up and swapping in the level's distribution.

south = instantiate(varying_tree; region = :south)

event(south, :onset)

# ## Editing a filled tree
#
# A filled skeleton is an ordinary composed tree, so the topology edits apply to
# it directly.
# Reuse a skeleton for the common case, then adjust the one tree that differs
# rather than writing a new diagram.
# The [`splice`](@ref ComposedDistributions.splice) verb inserts a step around a
# node, here a reporting delay after admission.

with_report = splice(
    pathogen_a, :admission;
    after = :admission_report => Gamma(1.0, 2.0)
)

event(with_report, :admission, :admission_report)

# [`update`](@ref ComposedDistributions.update)`(tree, path => node)` replaces a node in place, keeping the
# shape; here it retunes the admission delay.

retuned = update(pathogen_a, :admission => LogNormal(0.7, 0.3))

event(retuned, :admission)

# [`prune`](@ref ComposedDistributions.prune) drops an outcome and renormalises the remaining branch
# probabilities.
# A `Resolve` keeps at least two outcomes, so pruning needs a three-way split to
# drop from.

triage_skeleton = @events begin
    onset → admission → (death | discharge | transfer)
end

triage = fill_events(
    triage_skeleton;
    onset = Gamma(2.0, 1.0),
    admission = LogNormal(0.5, 0.4),
    death = (Gamma(1.5, 1.0), 0.12),
    discharge = (Gamma(2.0, 1.5), 0.68),
    transfer = (Gamma(1.0, 1.0), 0.2)
)

dropped = prune(triage, :death_or_discharge_or_transfer, :transfer)

probs(event(dropped, :death_or_discharge_or_transfer))

# ## Bulk edits through the parameter table
#
# [`composed_to_table`](@ref) is a Tables.jl table, and
# [`update`](@ref ComposedDistributions.update)`(tree, table)` folds one
# back in.
# Its `:node`/`:attribute` rows are filtered out first, so the table is a
# round-trip edit surface: read it, change a `value` (or a whole column, in a
# `DataFrame` or a spreadsheet), and apply it in one call.
# Re-applying the unchanged table is a no-op.

tbl = composed_to_table(pathogen_a)

update(pathogen_a, tbl) == pathogen_a

# Editing the `value` column and folding the table back sets the matching
# parameters, here bumping the onset alpha to `3.0`.

onset_alpha = findfirst(
    i -> tbl.role[i] == :param && tbl.edge[i] == :onset &&
        tbl.param[i] == :alpha,
    eachindex(tbl.edge)
)
tbl.value[onset_alpha] = 3.0

bumped = update(pathogen_a, tbl)

event(bumped, :onset)

# ## Summary
#
# - [`@events`](@ref) lowers a `→`/`|`/`&` operator diagram to a skeleton:
#   names and structure, no distributions.
# - [`fill_events`](@ref ComposedDistributions.fill_events), called as
#   `fill_events(skeleton; name = fill, ...)`, fills every hole and builds the
#   concrete tree through the ordinary composer verbs, validating that every
#   hole is filled and every fill key names a hole.
# - The `|` group becomes a [`Resolve`](@ref ComposedDistributions.Resolve) or a [`Compete`](@ref ComposedDistributions.Compete) depending
#   on whether the fill values carry probabilities; a branch that is itself a
#   nested chain has no probability to carry, so it forces a `Compete`.
# - A fill value is any valid leaf: a plain distribution, a [`shared`](@ref)
#   leaf, an [`@uncertain`](@ref) leaf, a [`varying`](@ref) leaf, or a
#   pre-built subtree.
#   One skeleton is reused across pathogens, regions or scenarios by filling
#   it differently each time.
# - A filled skeleton is an ordinary composed tree, so
#   [`splice`](@ref ComposedDistributions.splice),
#   [`prune`](@ref ComposedDistributions.prune) and
#   [`update`](@ref ComposedDistributions.update) edit it, and
#   [`composed_to_table`](@ref) with `update(tree, table)` is a round-trip
#   bulk-edit surface.
# - A group's auto-name (`_or_` for one_of, `_and_` for parallel) is
#   structural; a fill names only the branch holes, never the group.
#
# ## Where next
#
# - [Composing distributions](@ref composing-distributions) is the full verb
#   walkthrough behind the tree `update` builds.
# - [Competing outcomes](@ref competing-outcomes) works through `resolve` versus
#   `compete` in depth.
# - [Concepts](@ref concepts) maps every verb, including `update`, to the layer
#   it belongs to.
