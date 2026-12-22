# [Extending ComposedDistributions](@id extending)

This page is the reference for what makes a type a _valid_ participant in composition: a leaf, a leaf wrapper, or a composer node.
It states the exact method contract the package relies on for each role, what each role costs to implement, and what today's contract does and does not yet cover.

The reusable interface-conformance suite `ComposedDistributions.TestUtils` checks these contracts over every built-in shape and the worked examples on this page, and the package runs it in `test/interfaces.jl`, so the prose here and the tests stay in sync.

## Node types

The composer nodes share one supertype, `AbstractComposedDistribution{F, S}`.
The named-child composers and the univariate one_of family sit under it; a leaf or leaf wrapper is any type implementing the `Distributions.jl` univariate interface (see "Adding a leaf: nothing" below), under no composer supertype of its own.
The node types are internal: users build them with the verbs, and extension code refers to them as `ComposedDistributions.Sequential` and so on.

| Type | Built by | Role |
|---|---|---|
| `AbstractComposedDistribution{F, S}` | | root: named children combine into an event tree |
| `AbstractMultiChild{S}` | | positional multi-child composers, tree-walked together |
| `Sequential` | `sequential` | named steps in series (a chain) |
| `Parallel` | `parallel` | named branches off one shared origin (fan-out) |
| `Choose` | `choose` | data-selected disjoint alternatives (a sibling of `AbstractMultiChild`, not a member) |
| `AbstractOneOf` | | one univariate time-to-event marginal |
| `Resolve` | `resolve` | a fixed-probability mixture |
| `Compete` | `compete` | racing hazards (soonest cause fires) |
| `Shared` | `shared` | a tied leaf (one free parameter across branches); plain univariate leaf, no composer supertype |
| any type implementing the `Distributions.jl` univariate interface | | a leaf, or the base of a leaf wrapper |

`AbstractComposedDistribution` is parametric on variate form `F` (`Univariate` / `Multivariate`), so one supertype spans the univariate one_of members and the multivariate event-tree composers while preserving `Distribution{F, S}`.
Downstream extension packages (CensoredDistributions and its siblings) dispatch on these supertypes, so the names and shape match the shared contract; `TestUtils.test_abstract_membership` pins the membership down as a test, so a type filed under the wrong supertype fails.

## Adding a leaf: nothing

Any type conforming to the `Distributions.jl` univariate interface is a valid leaf with no `ComposedDistributions` method of its own.
Conformance here means implementing `Distributions.params`, `logpdf`, `rand`, and `minimum`/`maximum`: methods `Distributions.jl` itself requires of a univariate distribution, not a `ComposedDistributions`-specific hook.
`composed_to_table`'s `support` column reads `minimum`/`maximum` directly, so a leaf missing either composes and scores but cannot table.
It composes, ties, gets wrapped in `uncertain`, and scores through the flat codec, unchanged.
Its estimable parameter names come from its own type, so a named parameter table row needs no method either; see [Parameter names](@ref parameter-names) below for the one case that does.

Subtyping `UnivariateDistribution` remains the recommended shape for a leaf: `Distributions.jl`'s own `truncated`/`censored`, and anything else dispatching on that supertype, require it.
A leaf that only implements the interface above, without subtyping, still composes, tables, scores, flattens and fits.
It is the escape hatch for a type that cannot subtype, but it cannot be wrapped by `Distributions.jl`'s own `truncated`/`censored`.

```@example extending
using ComposedDistributions, Distributions
using ComposedDistributions: event

leaf = Gamma(2.0, 1.0)
tree = compose((onset = leaf, admit = LogNormal(0.5, 0.4)))
composed_to_table(tree)
```

The leaf needed no method of its own to appear in the table with its parameters.

A user-defined type makes the same claim concrete.
`Zilch` below is not a `Distributions.jl` built-in, and implements exactly those interface methods, no more.

```@example extending
using Random
using ComposedDistributions.TestUtils: test_node_interface

struct Zilch <: ContinuousUnivariateDistribution
    m::Float64
    s::Float64
end
Distributions.params(d::Zilch) = (d.m, d.s)
Distributions.logpdf(d::Zilch, x::Real) = logpdf(Normal(d.m, d.s), x)
Base.rand(rng::AbstractRNG, d::Zilch) = rand(rng, Normal(d.m, d.s))
Base.minimum(d::Zilch) = -Inf
Base.maximum(d::Zilch) = Inf

ComposedDistributions.param_names(Zilch(1.0, 2.0))
```

`param_names` derives `(:m, :s)` from `Zilch`'s own fields, with no method of its own (see [Parameter names](@ref parameter-names) below).
It composes, tables, scores and samples, and takes an attached prior through `uncertain`, all with no `ComposedDistributions` method:

```@example extending
zilch_tree = compose((onset = Zilch(1.0, 2.0), admit = LogNormal(0.5, 0.4)))
composed_to_table(zilch_tree)
```

`Zilch`'s two parameters appear in the table under the names `param_names` derived.

```@example extending
uncertain_zilch = compose((onset = uncertain(
    Zilch(1.0, 2.0); m = Normal(0.0, 1.0)),))
ComposedDistributions.flat_dimension(uncertain_zilch)
```

The prior on `m` gives the tree one estimated dimension.

```@example extending
test_node_interface(Zilch(1.0, 2.0); name = "Zilch")
nothing # hide
```

The conformance suite passes, so `Zilch` meets the leaf interface with no further methods.

## Adding a leaf wrapper

A leaf wrapper carries fixed structure (censoring bounds, a shared tie, an attached prior) around an inner base distribution.
A wrapper costs exactly two methods.
`ConvolvedDistributions.get_dist` peels one layer to the inner distribution and `rewrap_leaf` rebuilds the wrapper around a new one; everything below them is optional, with a default that is correct for a wrapper carrying *nothing extra* through.
Defining `get_dist` without `rewrap_leaf` is refused with an error naming the missing method, because rebuilding such a wrapper would otherwise drop the structure it carries and leave every later `logpdf` and `rand` wrong with no warning.
A wrapper that does carry something through and does not override the matching hook loses it silently, which is the reason [`TestUtils.test_leaf_protocol_completeness`](@ref ComposedDistributions.TestUtils.test_leaf_protocol_completeness) below exists.

The two required methods:

| Method | Role |
|---|---|
| `ConvolvedDistributions.get_dist` | peel one wrapper layer to the inner distribution |
| [`rewrap_leaf`](@ref ComposedDistributions.rewrap_leaf) | rebuild the wrapper around a new inner delay |

Everything else is optional, and each default is correct for a wrapper that carries nothing of that kind.
Override one only when the wrapper does.

| Optional method | Role | Default when unimplemented |
|---|---|---|
| [`free_leaf`](@ref ComposedDistributions.free_leaf) | peel to the innermost free delay | recursion through `get_dist` |
| [`node_attributes`](@ref ComposedDistributions.node_attributes) | the layer's own fixed, non-parameter structure | `(;)` (none) |
| [`param_names`](@ref ComposedDistributions.param_names) | the inner delay's native parameter names | positional (`:param_1`, ...) |
| [`leaf_param_names`](@ref ComposedDistributions.leaf_param_names) | the estimable names, native then extra | `param_names` alone |
| [`leaf_ctor`](@ref ComposedDistributions.leaf_ctor) | the constructor that rebuilds the inner delay | the type's own constructor |
| [`uncertain_specs`](@ref ComposedDistributions.uncertain_specs) | attached priors, or `nothing` when fixed | `nothing` (fixed) |
| [`shared_tag`](@ref ComposedDistributions.shared_tag) | the shared tie tag, or `nothing` | `nothing` (untied) |
| [`leaf_mean`](@ref ComposedDistributions.leaf_mean), [`leaf_var`](@ref ComposedDistributions.leaf_var) | per-leaf moments | the inner free delay's moment |
| [`extra_leaf_params`](@ref ComposedDistributions.extra_leaf_params) | modifier-owned free parameters and supports | `(;)` (none) |
| [`set_extra_leaf_params`](@ref ComposedDistributions.set_extra_leaf_params) | rebuild with new extra values | identity |
| [`leaf_detail_lines`](@ref ComposedDistributions.leaf_detail_lines) | `inspect` rendering lines | the type's own `show` |

The peel and rebuild pair is the base of the protocol.
`get_dist` peels a single layer, and the read-through hooks (`free_leaf`, `shared_tag`, `uncertain_specs`, `extra_leaf_params`) recurse through it, so one method covers all of them.
The peel stops when `get_dist` returns a value of the wrapper's own type, so store the inner distribution in a field typed by a type parameter (`dist::D`), as every built-in wrapper does.
A `get_dist` that returns a vector belongs to a distribution with several components, such as a `Convolved`, and is treated as a leaf.
The check is then made from the types alone, so the peel compiles to field reads with no runtime test.
The `free_leaf` hook reaches the inner free delay whose parameters are the leaf's free parameters, and `rewrap_leaf` re-applies the fixed structure around a rebuilt delay.
A plain leaf is its own inner distribution and `rewrap_leaf` returns the new inner delay, so the identity holds without a method.
The `composed_to_table` function folds the same peel into the wrapper layers it lists, one `:node` row each, so a wrapper appears in the table with no further method.

A worked example with a plain leaf, where every peel is the identity and the extra map is empty.

```@example extending
using ComposedDistributions, Distributions

leaf = Gamma(2.0, 1.0)
(free = ComposedDistributions.free_leaf(leaf),
    names = ComposedDistributions.leaf_param_names(leaf),
    specs = ComposedDistributions.uncertain_specs(leaf),
    tag = ComposedDistributions.shared_tag(leaf),
    mean = ComposedDistributions.leaf_mean(leaf),
    extras = ComposedDistributions.extra_leaf_params(leaf))
```

A truncated leaf peels its fixed structure to the inner delay, so the parameter table lists only the inner free parameters.
Its `leaf_mean` reports the truncated moment (not the inner delay's), because `Truncated` overrides it.
Distributions.jl has a closed-form truncated mean for `truncated(Normal(0.0, 1.0); lower = 0.0)`, so the difference from the untruncated `Normal(0.0, 1.0)` mean (`0.0`) is visible below.
A family such as `Gamma` has no closed-form truncated moment, so there `leaf_mean` falls back to the untruncated one and the two would look the same.

```@example extending
tr = truncated(Normal(0.0, 1.0); lower = 0.0)
inner = ComposedDistributions.free_leaf(tr)
rebuilt = ComposedDistributions.rewrap_leaf(tr, Normal(1.0, 2.0))
(inner = inner, rebuilt = rebuilt,
    mean = ComposedDistributions.leaf_mean(tr))
```

The inner delay is untruncated, the rebuilt leaf keeps the truncation, and the mean is the truncated one.

### Steps

1. Implement `get_dist` and `rewrap_leaf` so the wrapper peels one layer to its inner distribution and rebuilds around a new inner delay.
   A tie or an attached prior under the wrapper then reaches the table with no further method, since the read-through hooks follow the same peel.
2. Add a `node_attributes` method when the wrapper carries fixed structure worth showing, as a truncation bound or a censoring window does.
   Each entry becomes one `:attribute` row of `composed_to_table`.
3. Override `leaf_mean` and `leaf_var` only when the wrapper's transform changes the moment, as an affine scale and shift does, or as `Truncated` and `Distributions.Censored` do.
   The built-in overrides in `composed_moments.jl` show the fallback rule when the underlying family has no closed form.
4. Implement `extra_leaf_params` and `set_extra_leaf_params` only when the wrapper owns a free parameter beyond the inner delay's native ones.
5. Add a `leaf_detail_lines` method when the wrapper's raw struct dump would clutter an `inspect` tree.
6. Add an `instantiate(w, ctx)` method that rebuilds the wrapper around `instantiate(get_dist(w), ctx)` when the wrapper can hold a [`Varying`](@ref ComposedDistributions.Varying) leaf.
   The default returns a leaf unchanged, so without it a varying delay under the wrapper is never resolved.
7. Add a `ComposableRecurrences.delay_masses(w, lags; width = 1)` method, in your package's ComposableRecurrences extension, when the wrapper's masses on a grid are not those of censoring its own `cdf` (a series scaling, say).
   A tree's kernels then use those masses in a chain or a `Resolve` outcome.
   A `Compete` rejects a cause whose own masses differ from its censored `cdf`, because the race reads only its causes' cdfs.
8. Run [`TestUtils.test_leaf_protocol_completeness`](@ref ComposedDistributions.TestUtils.test_leaf_protocol_completeness) over a wrapper constructor built from steps 1-4: it names the specific step you skipped.

Every method here dispatches on an instance.
The flat-vector codec (`flat_dimension`, `unflatten`, `flatten`, `reconstruct`) reads the same instance-level hooks at call time, so there is no separate type-level table to keep in step and no registration step.

## [Parameter names](@id parameter-names)

`param_names(leaf)` derives its answer from the leaf's own type, with no method required for the common case.
The names are the first `N` fieldnames of `typeof(free_leaf(leaf))`, transliterated (Greek letters to their English spelling), where `N` is the arity of `params(leaf)`.
This works whenever a family's fields line up 1:1 with its `params`, in order, which is true of every Distributions.jl-conforming family whose author declared its fields in `params` order.
That is the common case, and the reason a plain leaf costs nothing for names too.
A leaf whose fields fall short of `N`, or whose declared field type at some slot disagrees with the matching `params` slot, or whose transliterated names collide, falls back to positional `:param_1, :param_2, ...` rather than guessing.

A leaf type whose fields do not line up with its `params`, in order, overrides `param_names` explicitly, in step with `leaf_ctor`.
The motivating case is a moment-parameterised wrapper naming a mean and a standard deviation rather than a shape and a scale.
The `uncertain(...)` call checks the alignment at construction time for any leaf whose derivation used the fieldname branch, restricted to `Real`-valued parameter slots.
When a field's value does not match its corresponding `params` slot, it throws naming [`param_names`](@ref ComposedDistributions.param_names) and [`leaf_ctor`](@ref ComposedDistributions.leaf_ctor) as the fix.
The conformance tests `TestUtils.test_interface`/`test_node_interface` run the same check over every real leaf of a tree, so a conformance run catches the mismatch too.

A leaf's `params` must be type-stable: the derivation reads `typeof(params(leaf))`, so a type-unstable `params` widens every codec return type built from that leaf.

```@example extending
using ComposedDistributions, Distributions

struct MomentLeaf{D} <: ContinuousUnivariateDistribution
    vals::Tuple{Float64, Float64}
end
Distributions.params(d::MomentLeaf) = d.vals
ComposedDistributions.param_names(::MomentLeaf) = (:mean, :sd)
function ComposedDistributions.leaf_ctor(::MomentLeaf{D}) where {D}
    return (vals...) -> MomentLeaf{D}((vals[1], vals[2]))
end

ComposedDistributions.leaf_param_names(MomentLeaf{LogNormal}((8.0, 2.0)))
```

The names come from the `param_names` override, not from the fields.

## [Writing a new composer node](@id new-composer-node)

A node combines named children into a bigger structure: a table row, a slice of the flat estimated-parameter vector, a slice of the flat event vector.
Two methods carry the whole contract, reached by the qualified name (`public`, not exported):

- [`node_children`](@ref ComposedDistributions.node_children)`(node)` returns the node's children as a `Tuple`, positionally matching [`component_names`](@ref ComposedDistributions.component_names);
- [`node_rebuild`](@ref ComposedDistributions.node_rebuild)`(node, children)` rebuilds a node of the same type and own fixed structure around a new children tuple.

[`component_names`](@ref ComposedDistributions.component_names) needs no method: it is derived from the node's first type parameter, the same place the codec below already requires the names to live, so declaring them once serves both.
A node holding its names elsewhere overrides it, and one with no such parameter gets an error naming the fix rather than a guess.

Those two are all a plain node needs.
`composed_to_table`, nested `params`, `update`, [`has_varying`](@ref) and [`has_uncertain`](@ref) all walk them generically, dispatching against the public `AbstractComposedDistribution` root rather than a closed list of the built-in types, so a node needs no registration.

A realisation of a composed tree is also one flat vector of leaf values laid out depth-first, and each node reads and writes only its own contiguous slice by an offset.
Three further methods carry that walk:

- `child_nleaves(node)` returns a positive `Int`, the flat-slot count (one per leaf below the node);
- `child_logpdf(node, x, offset, n)` returns a finite scalar over the node's `n`-wide slice `x[offset + 1 : offset + n]`, independent of the surrounding padding;
- `child_rand!(out, offset, rng, node)` fills exactly that slice in place and returns `nothing`, leaving the padding either side untouched.

They default generically off `node_children` for a *concatenating* node, one whose realisation is just its children's laid end to end, exactly `Sequential`/`Parallel`'s own semantics.
A node with different combination semantics (a disjunction like `Choose`, a mixture) overrides the three directly.

A univariate leaf is the base case for that walk: it occupies one slot (`child_nleaves == 1`), `child_rand!` writes its single draw, and `child_logpdf` scores `x[offset + 1]`.
Any type implementing the `Distributions.jl` univariate interface is therefore a valid leaf with no package-specific hooks, as the leaf section above says.
Its estimable parameter names are derived from its own fields (see [Parameter names](@ref parameter-names)); a leaf whose fields do not line up with its `params`, in order, is the one case that needs a method of its own.

Add [`node_attributes`](@ref ComposedDistributions.node_attributes) when the node carries fixed structure that is not a free parameter, as a `Choose`'s selector is; its `node` label and its children's rows need no method of their own.

### Codec (flatten/unflatten/fit) support

A tree's estimated-parameter codec ([`flat_dimension`](@ref ComposedDistributions.flat_dimension)/[`flatten`](@ref ComposedDistributions.flatten)/[`unflatten`](@ref ComposedDistributions.unflatten)/[`reconstruct`](@ref ComposedDistributions.reconstruct), the primitive a sampler-driven fit routes through) is generated once per distinct tree *type*, from a compile-time walk over that type alone.
It uses no `Dict` and no per-call tree walk, so the reverse-mode AD backends differentiate through it (see the module banner on `src/composers/codec_gen.jl`).
That compile-time walk cannot call `node_children`/`component_names`, or any other method a downstream package defines.
A `@generated` function calling a method that a *different*, downstream package supplies is a Julia world-age hazard.
A two-package test reproduces a `MethodError: ... world age` even after both packages are fully loaded.
By contrast, `node_children` itself is an ordinary *runtime* dispatch, called from the code the generator emits rather than from the generator itself.
It carries no such risk, which is exactly why it is fine to require but a compile-time equivalent is not.

So a node wanting codec support declares its own child names (matching `component_names`) and its children's types (matching `node_children`'s return type) as its **first two type parameters**, in that order.
That is the shape `Sequential`/`Parallel`/`Choose`/`Compete` already use.
A node subtyping `AbstractComposedDistribution` without that shape gets a clear, actionable `ArgumentError` naming the type the first time the codec is asked to walk it, never a silent miscount.

### Steps

1. Subtype `AbstractComposedDistribution{F, S}`, with your own child names and children's types as the first two type parameters if you want codec support (see above).
2. Implement `node_children` and `node_rebuild`.
3. Override the three `child_*` methods only if the node's combination semantics are not a plain concatenation.
4. Implement `node_attributes` if the node carries fixed structure that is not a free parameter.
5. Verify against the suite ([`TestUtils.test_node_interface`](@ref ComposedDistributions.TestUtils.test_node_interface) covers the node contract; run it, don't just read the list above).

```@example extending
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils: test_node_interface
import ComposedDistributions: node_children, node_rebuild,
                              AbstractComposedDistribution
using ComposedDistributions: component_names

# A minimal node combining two named branches side by side. `names` and the
# children's types as the first two type parameters (mirroring
# `Sequential`/`Parallel`) is what lets the codec below read the tree's
# layout with no method call of its own.
struct Both{names, C <: Tuple} <:
       AbstractComposedDistribution{Multivariate, Continuous}
    children::C
    function Both{names}(children::C) where {names, C <: Tuple}
        length(names) == length(children) ||
            throw(ArgumentError("names/children length mismatch"))
        new{names, C}(children)
    end
end
Both(children::C, names::NTuple{N, Symbol}) where {N, C <: Tuple} =
    Both{names}(children)

node_children(d::Both) = d.children
node_rebuild(d::Both, children::Tuple) = Both(children, component_names(d))
# No `component_names` method: it derives from `Both`'s first type parameter.
nothing # hide
```

That is the whole contract.
The hooks `child_nleaves`/`child_logpdf`/`child_rand!` are not overridden, so they fall back to the generic concatenating-node default, and the conformance suite passes:

```@example extending
node = Both((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (:first, :second))
test_node_interface(node)
nothing # hide
```

The suite passes with only the two node-contract methods defined.

It composes, tables, flattens and fits, with no further method.
It works nested as a child of a built-in composer, or built directly with an `uncertain` leaf of its own:

```@example extending
both = Both((uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
        Gamma(1.5, 1.0)), (:leg, :tail))
tbl = composed_to_table(both)  # one estimated row, for the uncertain leg
(node = tbl.node[1], estimated_rows = count(!isnothing, tbl.prior))
```

The table names `Both` as the node and lists one estimated row.

```@example extending
# `Both` nests like any built-in composer node.
tree = sequential(:branch => both, :tail2 => Gamma(1.0, 1.0))
ComposedDistributions.flat_dimension(tree)  # 1: only the leg is uncertain
```

Nesting `Both` in a built-in composer keeps the single estimated dimension.

```@example extending
# reconstruct/update is the fit primitive: collapse at an estimated draw.
fitted = ComposedDistributions.reconstruct(tree, [4.0])
node_children(node_children(fitted)[1])[1]  # the leg, collapsed at x[1] = 4.0
```

The uncertain leg is now a concrete `Gamma` with shape 4.

### What this does not (yet) cover

`component_names`, `composed_to_table` and `node_attributes` are generic over any node satisfying the contract above, and so is the codec once the node carries the type-parameter layout.
The *named event* surface is not.
`rand(tree)` returning a labelled `NamedTuple`, `logpdf(tree, nt::NamedTuple)`, and `event_names`/`event_tree`/`event` are exercised only over the five built-in node kinds.
So are top-level `rand`/`logpdf`/moments when the node is a standalone root.
A downstream node's own event naming and root-level sampling are open questions, not part of this contract.
A node with exactly one flat slot (occupying a single named position, like the one_of family) is unaffected by this gap.

## The one_of-outcome family: `AbstractOneOf`

The two one_of-outcome nodes share the supertype `AbstractOneOf`: [`Resolve`](@ref ComposedDistributions.Resolve) (the fixed-probability mixture, cause and timing independent) and [`Compete`](@ref ComposedDistributions.Compete) (racing hazards, with the winning probability derived from the hazards).
`AbstractOneOf` subtypes `AbstractComposedDistribution{Univariate, Continuous}`, so the one_of family is the univariate arm of the composer hierarchy.
Both are univariate marginals, so each occupies a single flat slot and satisfies the node contract through the univariate-leaf base case, and is not subject to the "what this does not yet cover" gap above.

A valid member subtypes `AbstractOneOf`, stores its outcome `names`, and implements the standard univariate interface (`logpdf`, `rand`, and the moments it can compute) so the marginal is a proper distribution.

```@example extending
using ComposedDistributions, Distributions

r = resolve(:death => (Gamma(1.5, 1.0), 0.3), :disch => (Gamma(2.0, 1.5), 0.7))
c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
(r isa ComposedDistributions.AbstractOneOf, c isa ComposedDistributions.AbstractOneOf)
```

Both nodes are members of the one_of family.

### A custom delay as a `Compete` cause

A cause of a [`Compete`](@ref ComposedDistributions.Compete) can be any univariate delay, including a custom leaf or wrapper type.
A defective cause follows the ecosystem convention that ConvolvedDistributions owns: its `cdf` and `pdf` are already scaled by its occurrence probability `p`, so `cdf(d, Inf) == p`.
The race uses each cause's survival `1 - cdf` and density as they are, so it is defective too, with occurrence probability `1 - ∏ (1 - p_k)`.
Such a type provides these methods on top of the univariate interface:

| Method | Role |
|---|---|
| `occurrence_probability` (from ConvolvedDistributions) | the mass `cdf` reaches; `1.0` by default |
| `rand` returning `missing` | a draw where a defective cause does not fire |
| `quantile` up to `p` | the race's quadrature windows ask for `quantile(d, q * p)` |
| `EpiAwareADTools.primal_distribution` | the same delay rebuilt from AD-stripped parameters |

`primal_distribution` is needed because censoring a race on a grid (for example with CensoredDistributions 0.3, which is built on ConvolvedDistributions) rebuilds each cause from its AD-stripped parameters.
The default reads `params` and calls the type's constructor, so a type whose `params` do not match its constructor defines its own method.
ModifiedDistributions' `thin` and `gate` follow this convention: each is a defective law whose `cdf` tops out at its occurrence probability, so either is a race cause.

### A branch whose `logpdf` is not its density

A [`Resolve`](@ref ComposedDistributions.Resolve) mixture and a [`Compete`](@ref ComposedDistributions.Compete) race form their model quantities (marginal density, `cdf`, `quantile`, `probs` and the cause kernels behind `lower(tree, Expectation)`) from each branch's density, read through [`ComposedDistributions.branch_logdensity`](@ref).
The default is the branch's own `logpdf`.
A wrapper whose `logpdf` is not the density of its `cdf`, such as a likelihood weight, adds a `branch_logdensity` method returning the density underneath, so the model quantities ignore the weight.
The record likelihood of an observed outcome, `logpdf(node, record)`, still uses the branch's own `logpdf`, so a weight there still weights that record.
An outcome a record does not observe is marginalised with the model density.
A weight meant for the whole node belongs on the node instead.

## The introspection contract

A composed tree exposes its structure through name introspection.
`component_names`, `composed_to_table` and `node_attributes` are generic over any node satisfying the node contract above; `event_names`/`event_tree`/`event` are, for now, exercised only over the five built-in node kinds.

- `component_names(node)` — the `Tuple` of immediate child names;
- [`composed_to_table`](@ref) — the full node/attribute/parameter inventory (one row per composer node, leaf wrapper layer, fixed-structure attribute and free parameter); a composed distribution is itself a Tables.jl source over this table.
  Filter its `role` column to `:param` for the free-parameter-only rows;
- [`node_attributes`](@ref ComposedDistributions.node_attributes) — a node or leaf layer's own fixed, non-parameter structure, one `:attribute` row each.
  This is the only method a downstream type defines to control its rows in that table: the `node` column holds the type itself, and a wrapped leaf's layers are peeled through `get_dist`;
- over the built-ins: [`event_names`](@ref) (the flat per-event name tuple, one entry per leaf edge plus the origin), [`event_tree`](@ref) (the same names nested) and [`event`](@ref ComposedDistributions.event) (fetch a child or descend a name path).

### Reading a table back

`compose(table)` is the inverse of `composed_to_table`: it rebuilds a tree from the rows, so `compose(composed_to_table(d)) == d`.
It works by dispatching on the table's `node` column, which holds the type itself rather than the type's name, so there is no name-to-type registry for a downstream package to register with.

One generic, [`from_table`](@ref ComposedDistributions.from_table), says how a type rebuilds itself.
It has three arities, one per role, and two of them are defaulted so the extension cost does not move:

- [`from_table`](@ref ComposedDistributions.from_table)`(::Type{T}, values)` rebuilds a leaf.
  The default is `T(values...)`, right for any Distributions.jl family whose `params` are its constructor arguments, so **a leaf still costs zero methods**.
  A leaf whose free parameters are not its constructor arguments (one overriding `param_names`/`rebuild_leaf`) needs a method; the default detects that case and throws rather than building a wrong leaf silently.
- [`from_table`](@ref ComposedDistributions.from_table)`(::Type{T}, names, children, attrs)` rebuilds a composer node.
  The default is `T(children, names)`, the shape `Sequential`, `Parallel` and the `Both` example above already use.
  So **a node built that way still costs only the two methods of the node contract**.
  A node whose constructor takes something else needs a method; `Choose`, `Compete` and `Resolve` each have one.
- [`from_table`](@ref ComposedDistributions.from_table)`(::Type{T}, inner, attrs)` re-applies a leaf-wrapper layer.
  This one has **no default**: a wrapper's fixed structure is its own, so a wrapper type needs a method here to round-trip.
  It receives back exactly what that layer's `node_attributes` reported.
  An `uncertain` layer needs none, because its specs ride the `prior` column.

Anything without an applicable method throws, naming the type and the method to define, rather than losing structure quietly.

```@example extending
tbl = composed_to_table(both)
compose(tbl) == both
```

The table round-trips to an equal node.

```@example extending
using ComposedDistributions, Distributions
import ComposedDistributions: component_names

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
(names = component_names(tree), onset = event(tree, :onset_admit))
```

`component_names` lists the steps, and `event` fetches one by name.

## Conformance suite reference

The reusable suite lives in the `ComposedDistributions.TestUtils` submodule.
It holds these checks:

- `test_interface` runs the public checklist over the fixture set.
- `test_node_interface` runs the node-extension checklist, including the `flat_dimension` invariant (`test_estimation_dimension`).
  The codec's estimated-parameter count must match `composed_to_table`'s estimated-row count, so a node that silently drops an uncertain leaf from the codec fails the suite instead of shipping green.
- `test_composed_interface` wraps both and asserts the `AbstractComposedDistribution` membership.
- `test_abstract_membership` asserts the whole hierarchy.
- `test_leaf_protocol_completeness` catches a wrapper that silently drops what it wraps.
- `test_sampling_consistency` catches `rand` and `logpdf`/`cdf` silently describing different distributions.

Drop the same suite into your own tests to verify a custom leaf, wrapper, or composer conforms, and run it after adding a type to a family.

The functions `test_node_interface` and `test_interface` check two different bars.
The first, `test_node_interface`, checks only what `ComposedDistributions` itself requires of a leaf or node: `child_nleaves`, `child_rand!`, `child_logpdf`, and the `flat_dimension` invariant above.
The second, `test_interface`, runs the fuller public checklist over the fixture set.
For a leaf called with `univariate = true` it also calls `mean`, `var`, `std` and `cdf` (in `TestUtils.jl`'s `_check_moments_and_rand` and `_check_cdf`): real `Distributions.jl` surface that `ComposedDistributions` never calls on a leaf itself.
Run `test_node_interface` to verify a custom leaf or node satisfies what this package needs.
Run `test_interface` too when the leaf is also meant to behave as a fully featured standalone `Distributions.jl` distribution.

```@docs
ComposedDistributions.TestUtils
ComposedDistributions.TestUtils.test_interface
ComposedDistributions.TestUtils.test_composed_interface
ComposedDistributions.TestUtils.test_node_interface
ComposedDistributions.TestUtils.test_estimation_dimension
ComposedDistributions.TestUtils.test_abstract_membership
ComposedDistributions.TestUtils.test_rejects_invalid
ComposedDistributions.TestUtils.test_leaf_protocol_completeness
ComposedDistributions.TestUtils.test_sampling_consistency
ComposedDistributions.TestUtils.test_ad_safety
ComposedDistributions.TestUtils.test_registry_coverage
ComposedDistributions.TestUtils.registry_types
ComposedDistributions.TestUtils.example_fixtures
```
