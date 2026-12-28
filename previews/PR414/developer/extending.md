# Extending ComposedDistributions

A type takes part in composition as a leaf, a leaf wrapper or a composer node. This page lists the methods each role needs.

The reusable interface-conformance suite `ComposedDistributions.TestUtils` checks these contracts over every built-in shape and the worked examples on this page, and the package runs it in `test/interfaces.jl`.

## Node types

The composer nodes share one supertype, `AbstractComposedDistribution{F, S}`. The named-child composers and the univariate one_of family sit under it; a leaf or leaf wrapper is any type implementing the `Distributions.jl` univariate interface (see "Adding a leaf: nothing" below), under no composer supertype of its own. The node types are internal: users build them with the verbs, and extension code refers to them as `ComposedDistributions.Sequential` and so on.

|                                                              Type |     Built by |                                                                                           Role |
| -----------------------------------------------------------------:| ------------:| ----------------------------------------------------------------------------------------------:|
|                              `AbstractComposedDistribution{F, S}` |              |                                                root: named children combine into an event tree |
|                                           `AbstractMultiChild{S}` |              |                                         positional multi-child composers, tree-walked together |
|                                                      `Sequential` | `sequential` |                                                                named steps in series (a chain) |
|                                                        `Parallel` |   `parallel` |                                                 named branches off one shared origin (fan-out) |
|                                                          `Choose` |     `choose` |          data-selected disjoint alternatives (a sibling of `AbstractMultiChild`, not a member) |
|                                                   `AbstractOneOf` |              |                                                          one univariate time-to-event marginal |
|                                                         `Resolve` |    `resolve` |                                                                    a fixed-probability mixture |
|                                                         `Compete` |    `compete` |                                                           racing hazards (soonest cause fires) |
|                                                          `Shared` |     `shared` | a tied leaf (one free parameter across branches); plain univariate leaf, no composer supertype |
| any type implementing the `Distributions.jl` univariate interface |              |                                                          a leaf, or the base of a leaf wrapper |

`AbstractComposedDistribution` is parametric on variate form `F` (`Univariate` / `Multivariate`), so one supertype spans the univariate one_of members and the multivariate event-tree composers while preserving `Distribution{F, S}`. Downstream extension packages (CensoredDistributions and its siblings) dispatch on these supertypes, so the names and shape match the shared contract; `TestUtils.test_abstract_membership` pins the membership down as a test, so a type filed under the wrong supertype fails.

## Adding a leaf: nothing

Any type conforming to the `Distributions.jl` univariate interface is a valid leaf with no `ComposedDistributions` method of its own. Conformance here means implementing `Distributions.params`, `logpdf`, `rand`, and `minimum`/`maximum`: methods `Distributions.jl` itself requires of a univariate distribution, not a `ComposedDistributions`-specific hook. It composes, ties, gets wrapped in `uncertain`, and scores through the flat codec, unchanged. Its estimable parameter names come from its own type, so a named parameter table row needs no method either; see [Parameter names](/developer/extending#parameter-names) below for the one case that does.

Subtyping `UnivariateDistribution` remains the recommended shape for a leaf: `Distributions.jl`'s own `truncated`/`censored`, and anything else dispatching on that supertype, require it. A leaf that only implements the interface above, without subtyping, still composes, tables, scores, flattens and fits. It is the escape hatch for a type that cannot subtype, but it cannot be wrapped by `Distributions.jl`'s own `truncated`/`censored`.

```julia
using ComposedDistributions, Distributions
using ComposedDistributions: event

leaf = Gamma(2.0, 1.0)
tree = compose((onset = leaf, admit = LogNormal(0.5, 0.4)))
composed_to_table(tree)
```

```ansi
composed table (7 rows)
  edge   param  node       role   value  support      prior
  ─────  ─────  ─────────  ─────  ─────  ───────────  ─────
                Parallel   node                            
  onset         Gamma      node                            
  onset  alpha  Gamma      param  2.0    (0.0, Inf)        
  onset  theta  Gamma      param  1.0    (0.0, Inf)        
  admit         LogNormal  node                            
  admit  mu     LogNormal  param  0.5    (-Inf, Inf)       
  admit  sigma  LogNormal  param  0.4    (0.0, Inf)        
```

The leaf needed no method of its own to appear in the table with its parameters.

A user-defined type makes the same claim concrete. `Zilch` below is not a `Distributions.jl` built-in, and implements exactly those interface methods, no more.

```julia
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

```ansi
(:m, :s)
```

`param_names` derives `(:m, :s)` from `Zilch`'s own fields, with no method of its own (see [Parameter names](/developer/extending#parameter-names) below). It composes, tables, scores and samples, and takes an attached prior through `uncertain`, all with no `ComposedDistributions` method:

```julia
zilch_tree = compose((onset = Zilch(1.0, 2.0), admit = LogNormal(0.5, 0.4)))
composed_to_table(zilch_tree)
```

```ansi
composed table (7 rows)
  edge   param  node       role   value  support      prior
  ─────  ─────  ─────────  ─────  ─────  ───────────  ─────
                Parallel   node                            
  onset         Zilch      node                            
  onset  m      Zilch      param  1.0                      
  onset  s      Zilch      param  2.0                      
  admit         LogNormal  node                            
  admit  mu     LogNormal  param  0.5    (-Inf, Inf)       
  admit  sigma  LogNormal  param  0.4    (0.0, Inf)        
```

`Zilch`'s two parameters appear in the table under the names `param_names` derived.

```julia
uncertain_zilch = compose((onset = uncertain(
    Zilch(1.0, 2.0); m = Normal(0.0, 1.0)),))
ComposedDistributions.flat_dimension(uncertain_zilch)
```

```ansi
1
```

The prior on `m` gives the tree one estimated dimension.

```julia
test_node_interface(Zilch(1.0, 2.0); name = "Zilch")
```

```ansi
[0m[1mTest Summary:         | [22m[32m[1mPass  [22m[39m[36m[1mTotal  [22m[39m[0m[1mTime[22m
node interface: Zilch | [32m   8  [39m[36m    8  [39m[0m0.0s
```

The conformance suite passes, so `Zilch` meets the leaf interface with no further methods.

## Adding a leaf wrapper

A leaf wrapper carries fixed structure (censoring bounds, a shared tie, an attached prior) around an inner base distribution. A wrapper costs exactly two methods. `ConvolvedDistributions.get_dist` peels one layer to the inner distribution and `rewrap_leaf` rebuilds the wrapper around a new one; everything below them is optional, with a default that is correct for a wrapper carrying _nothing extra_ through. Defining `get_dist` without `rewrap_leaf` is refused with an error naming the missing method, because rebuilding such a wrapper would otherwise drop the structure it carries and leave every later `logpdf` and `rand` wrong with no warning. A wrapper that does carry something through and does not override the matching hook loses it silently, which is the reason [`TestUtils.test_leaf_protocol_completeness`](/developer/extending#ComposedDistributions.TestUtils.test_leaf_protocol_completeness) below exists.

The two required methods:

|                                                         Method |                                             Role |
| --------------------------------------------------------------:| ------------------------------------------------:|
|                              `ConvolvedDistributions.get_dist` | peel one wrapper layer to the inner distribution |
| [`rewrap_leaf`](/lib/public#ComposedDistributions.rewrap_leaf) |     rebuild the wrapper around a new inner delay |

Everything else is optional, and each default is correct for a wrapper that carries nothing of that kind. Override one only when the wrapper does.

|                                                                                                      Optional method |                                           Role |                               Default when unimplemented |
| --------------------------------------------------------------------------------------------------------------------:| ----------------------------------------------:| --------------------------------------------------------:|
|                                                           [`free_leaf`](/lib/public#ComposedDistributions.free_leaf) |               peel to the innermost free delay |                             recursion through `get_dist` |
|                                               [`node_attributes`](/lib/public#ComposedDistributions.node_attributes) | the layer's own fixed, non-parameter structure |                                             `(;)` (none) |
|                                                           [`node_kind`](/lib/public#ComposedDistributions.node_kind) |       the type the table's `node` column holds |                          the type without its parameters |
|                                                       [`param_names`](/lib/public#ComposedDistributions.param_names) |       the inner delay's native parameter names |                             positional (`:param_1`, ...) |
|                                                 [`param_supports`](/lib/public#ComposedDistributions.param_supports) |             the range of each native parameter | unknown (`nothing`), so code that needs a bound can stop |
|                                             [`leaf_param_names`](/lib/public#ComposedDistributions.leaf_param_names) |         the estimable names, native then extra |                                      `param_names` alone |
|                                                           [`leaf_ctor`](/lib/public#ComposedDistributions.leaf_ctor) |  the constructor that rebuilds the inner delay |                               the type's own constructor |
|                                               [`uncertain_specs`](/lib/public#ComposedDistributions.uncertain_specs) |       attached priors, or `nothing` when fixed |                                        `nothing` (fixed) |
|                                                         [`shared_tag`](/lib/public#ComposedDistributions.shared_tag) |               the shared tie tag, or `nothing` |                                       `nothing` (untied) |
| [`leaf_mean`](/lib/public#ComposedDistributions.leaf_mean), [`leaf_var`](/lib/public#ComposedDistributions.leaf_var) |                               per-leaf moments |                            the inner free delay's moment |
|                                           [`extra_leaf_params`](/lib/public#ComposedDistributions.extra_leaf_params) |    modifier-owned free parameters and supports |                                             `(;)` (none) |
|                                   [`set_extra_leaf_params`](/lib/public#ComposedDistributions.set_extra_leaf_params) |                  rebuild with new extra values |                                                 identity |
|                                           [`leaf_detail_lines`](/lib/public#ComposedDistributions.leaf_detail_lines) |                      `inspect` rendering lines |                                    the type's own `show` |

The peel and rebuild pair is the base of the protocol. `get_dist` peels a single layer, and the read-through hooks (`free_leaf`, `shared_tag`, `uncertain_specs`, `extra_leaf_params`) recurse through it, so one method covers all of them. The peel stops when `get_dist` returns a value of the wrapper's own type, so store the inner distribution in a field typed by a type parameter (`dist::D`), as every built-in wrapper does. A `get_dist` that returns a vector belongs to a distribution with several components, such as a `Convolved`, and is treated as a leaf. The check is then made from the types alone, so the peel compiles to field reads with no runtime test. The `free_leaf` hook reaches the inner free delay whose parameters are the leaf's free parameters, and `rewrap_leaf` re-applies the fixed structure around a rebuilt delay. A plain leaf is its own inner distribution and `rewrap_leaf` returns the new inner delay, so the identity holds without a method. The `composed_to_table` function folds the same peel into the wrapper layers it lists, one `:node` row each, so a wrapper appears in the table with no further method.

A worked example with a plain leaf, where every peel is the identity and the extra map is empty.

```julia
using ComposedDistributions, Distributions

leaf = Gamma(2.0, 1.0)
(free = ComposedDistributions.free_leaf(leaf),
    names = ComposedDistributions.leaf_param_names(leaf),
    specs = ComposedDistributions.uncertain_specs(leaf),
    tag = ComposedDistributions.shared_tag(leaf),
    mean = ComposedDistributions.leaf_mean(leaf),
    extras = ComposedDistributions.extra_leaf_params(leaf))
```

```ansi
(free = Gamma(2.0, 1.0), names = (:alpha, :theta), specs = nothing, tag = nothing, mean = 2.0, extras = NamedTuple())
```

A truncated leaf peels its fixed structure to the inner delay, so the parameter table lists only the inner free parameters. Its `leaf_mean` reports the truncated moment (not the inner delay's), because `Truncated` overrides it.

```julia
tr = truncated(Normal(0.0, 1.0); lower = 0.0)
inner = ComposedDistributions.free_leaf(tr)
rebuilt = ComposedDistributions.rewrap_leaf(tr, Normal(1.0, 2.0))
(inner = inner, rebuilt = rebuilt,
    mean = ComposedDistributions.leaf_mean(tr))
```

```ansi
(inner = Normal(0.0, 1.0), rebuilt = truncated(Normal(1.0, 2.0), 0.0, nothing), mean = 0.7978845608027303)
```

The inner delay is untruncated, the rebuilt leaf keeps the truncation, and the mean is the truncated one.

### Steps
1. Implement `get_dist` and `rewrap_leaf` so the wrapper peels one layer to its inner distribution and rebuilds around a new inner delay. A tie or an attached prior under the wrapper then reaches the table with no further method, since the read-through hooks follow the same peel.

2. Add a `node_attributes` method when the wrapper carries fixed structure worth showing, as a truncation bound or a censoring window does. Each entry becomes one `:attribute` row of `composed_to_table`.

3. Override `leaf_mean` and `leaf_var` only when the wrapper's transform changes the moment, as an affine scale and shift does, or as `Truncated` and `Distributions.Censored` do.

4. Implement `extra_leaf_params` and `set_extra_leaf_params` only when the wrapper owns a free parameter beyond the inner delay's native ones.

5. Add a `leaf_detail_lines` method when the wrapper's raw struct dump would clutter an `inspect` tree.

6. Add an `instantiate(w, ctx)` method that rebuilds the wrapper around `instantiate(get_dist(w), ctx)` when the wrapper can hold a [`Varying`](/lib/internals#ComposedDistributions.Varying) leaf. The default returns a leaf unchanged, so without it a varying delay under the wrapper is never resolved.

7. Add a `ComposableRecurrences.delay_masses(w, lags; width = 1)` method, in your package's ComposableRecurrences extension, when the wrapper's masses on a grid are not those of censoring its own `cdf` (a series scaling, say). A tree's kernels then use those masses in a chain or a `Resolve` outcome. A `Compete` rejects a cause whose own masses differ from its censored `cdf`, because the race reads only its causes' cdfs.

8. Run [`TestUtils.test_leaf_protocol_completeness`](/developer/extending#ComposedDistributions.TestUtils.test_leaf_protocol_completeness) over a wrapper constructor built from steps 1-4: it names the specific step you skipped.

Every method here dispatches on an instance. The flat-vector codec (`flat_dimension`, `unflatten`, `flatten`, `reconstruct`) reads the same instance-level hooks at call time, so there is no separate type-level table to keep in step and no registration step.

## Parameter names

`param_names(leaf)` derives its answer from the leaf's own type, with no method required for the common case. The names are the first `N` fieldnames of `typeof(free_leaf(leaf))`, transliterated (Greek letters to their English spelling), where `N` is the arity of `params(leaf)`. This works whenever a family's fields line up 1:1 with its `params`, in order, which is true of every Distributions.jl-conforming family whose author declared its fields in `params` order. That is the common case, and the reason a plain leaf costs nothing for names too. A leaf whose fields fall short of `N`, or whose declared field type at some slot disagrees with the matching `params` slot, or whose transliterated names collide, falls back to positional `:param_1, :param_2, ...` rather than guessing.

A leaf type whose fields do not line up with its `params`, in order, overrides `param_names` explicitly, in step with `leaf_ctor`. The motivating case is a moment-parameterised wrapper naming a mean and a standard deviation rather than a shape and a scale. The `uncertain(...)` call checks the alignment at construction time for any leaf whose derivation used the fieldname branch, restricted to `Real`-valued parameter slots. When a field's value does not match its corresponding `params` slot, it throws naming [`param_names`](/lib/public#ComposedDistributions.param_names) and [`leaf_ctor`](/lib/public#ComposedDistributions.leaf_ctor) as the fix. The conformance tests `TestUtils.test_interface`/`test_node_interface` run the same check over every real leaf of a tree, so a conformance run catches the mismatch too.

A leaf's `params` must be type-stable: the derivation reads `typeof(params(leaf))`, so a type-unstable `params` widens every codec return type built from that leaf.

```julia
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

```ansi
(:mean, :sd)
```

The names come from the `param_names` override, not from the fields.

[`param_supports`](/lib/public#ComposedDistributions.param_supports) gives the range of each of these parameters. A new type has no known ranges, and code that needs one, such as the transform of a centred pool, can then stop with an error. Define it when the parameters are bounded:

```julia
ComposedDistributions.param_supports(::MomentLeaf) = ((0.0, Inf), (0.0, Inf))
```

## Writing a new composer node

A node combines named children into a bigger structure: a table row, a slice of the flat estimated-parameter vector, a slice of the flat event vector. Two methods carry the whole contract, reached by the qualified name (`public`, not exported):
- [`node_children`](/lib/public#ComposedDistributions.node_children)`(node)` returns the node's children as a `Tuple`, positionally matching [`component_names`](/lib/public#ComposedDistributions.component_names);

- [`node_rebuild`](/lib/public#ComposedDistributions.node_rebuild)`(node, children)` rebuilds a node of the same type and own fixed structure around a new children tuple.

[`component_names`](/lib/public#ComposedDistributions.component_names) needs no method: it is derived from the node's first type parameter, the same place the codec below already requires the names to live, so declaring them once serves both. A node holding its names elsewhere overrides it, and one with no such parameter gets an error naming the fix rather than a guess.

Those two are all a plain node needs. `composed_to_table`, nested `params`, `update`, [`has_varying`](/lib/public#ComposedDistributions.has_varying) and [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain) all walk them generically, dispatching against the public `AbstractComposedDistribution` root rather than a closed list of the built-in types, so a node needs no registration.

A realisation of a composed tree is also one flat vector of leaf values laid out depth-first, and each node reads and writes only its own contiguous slice by an offset. Three further methods carry that walk:
- `child_nleaves(node)` returns a positive `Int`, the flat-slot count (one per leaf below the node);

- `child_logpdf(node, x, offset, n)` returns a finite scalar over the node's `n`-wide slice `x[offset + 1 : offset + n]`, independent of the surrounding padding;

- `child_rand!(out, offset, rng, node)` fills exactly that slice in place and returns `nothing`, leaving the padding either side untouched.

They default generically off `node_children` for a _concatenating_ node, one whose realisation is just its children's laid end to end, exactly `Sequential`/`Parallel`'s own semantics. A node with different combination semantics (a disjunction like `Choose`, a mixture) overrides the three directly.

A univariate leaf is the base case for that walk: it occupies one slot (`child_nleaves == 1`), `child_rand!` writes its single draw, and `child_logpdf` scores `x[offset + 1]`. Any type implementing the `Distributions.jl` univariate interface is therefore a valid leaf with no package-specific hooks, as the leaf section above says. Its estimable parameter names are derived from its own fields (see [Parameter names](/developer/extending#parameter-names)); a leaf whose fields do not line up with its `params`, in order, is the one case that needs a method of its own.

Add [`node_attributes`](/lib/public#ComposedDistributions.node_attributes) when the node carries fixed structure that is not a free parameter, as a `Choose`'s selector is; its `node` label and its children's rows need no method of their own.

### Codec (flatten/unflatten/fit) support

A tree's estimated-parameter codec ([`flat_dimension`](/lib/public#ComposedDistributions.flat_dimension)/[`flatten`](/lib/public#ComposedDistributions.flatten)/[`unflatten`](/lib/public#ComposedDistributions.unflatten)/[`reconstruct`](/lib/public#ComposedDistributions.reconstruct), the primitive a sampler-driven fit routes through) is generated once per distinct tree _type_, from a compile-time walk over that type alone. The reverse-mode AD backends differentiate through it. That compile-time walk cannot call a method that another package defines, so it reads what it needs from the node's type.

So a node wanting codec support declares its own child names (matching `component_names`) and its children's types (matching `node_children`'s return type) as its **first two type parameters**, in that order. That is the shape `Sequential`/`Parallel`/`Choose`/`Compete` already use. A node subtyping `AbstractComposedDistribution` without that shape raises an `ArgumentError` naming the type.

### Steps
1. Subtype `AbstractComposedDistribution{F, S}`, with your own child names and children's types as the first two type parameters if you want codec support (see above).

2. Implement `node_children` and `node_rebuild`.

3. Override the three `child_*` methods only if the node's combination semantics are not a plain concatenation.

4. Implement `node_attributes` if the node carries fixed structure that is not a free parameter.

5. Verify against the suite ([`TestUtils.test_node_interface`](/developer/extending#ComposedDistributions.TestUtils.test_node_interface) covers the node contract).

```julia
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
```

That is the whole contract. The hooks `child_nleaves`/`child_logpdf`/`child_rand!` are not overridden, so they fall back to the generic concatenating-node default, and the conformance suite passes:

```julia
node = Both((Gamma(2.0, 1.0), LogNormal(0.5, 0.4)), (:first, :second))
test_node_interface(node)
```

```ansi
[0m[1mTest Summary:        | [22m[32m[1mPass  [22m[39m[36m[1mTotal  [22m[39m[0m[1mTime[22m
node interface: Both | [32m   9  [39m[36m    9  [39m[0m0.0s
```

The suite passes with only the two node-contract methods defined.

It composes, tables, flattens and fits, with no further method. It works nested as a child of a built-in composer, or built directly with an `uncertain` leaf of its own:

```julia
both = Both((uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2)),
        Gamma(1.5, 1.0)), (:leg, :tail))
tbl = composed_to_table(both)  # one estimated row, for the uncertain leg
(node = tbl.node[1], estimated_rows = count(!isnothing, tbl.prior))
```

```ansi
(node = Main.Both, estimated_rows = 1)
```

The table names `Both` as the node and lists one estimated row.

```julia
# `Both` nests like any built-in composer node.
tree = sequential(:branch => both, :tail2 => Gamma(1.0, 1.0))
ComposedDistributions.flat_dimension(tree)  # 1: only the leg is uncertain
```

```ansi
1
```

Nesting `Both` in a built-in composer keeps the single estimated dimension.

```julia
# reconstruct/update is the fit primitive: collapse at an estimated draw.
fitted = ComposedDistributions.reconstruct(tree, [4.0])
node_children(node_children(fitted)[1])[1]  # the leg, collapsed at x[1] = 4.0
```

```ansi
Gamma distribution
Parameters:
  α = 4.0
  θ = 1.0
```

The uncertain leg is now a concrete `Gamma` with shape 4.

### What this does not cover

`component_names`, `composed_to_table` and `node_attributes` are generic over any node satisfying the contract above, and so is the codec once the node carries the type-parameter layout. The _named event_ surface is not. `rand(tree)` returning a labelled `NamedTuple`, `logpdf(tree, nt::NamedTuple)`, and `event_names`/`event_tree`/`event` are exercised only over the five built-in node kinds. So are top-level `rand`/`logpdf`/moments when the node is a standalone root. A new node defines its own methods for those it needs. A node with exactly one flat slot (occupying a single named position, like the one_of family) is unaffected by this gap.

## The one_of-outcome family: `AbstractOneOf`

The two one_of-outcome nodes share the supertype `AbstractOneOf`: [`Resolve`](/lib/internals#ComposedDistributions.Resolve) (the fixed-probability mixture, cause and timing independent) and [`Compete`](/lib/internals#ComposedDistributions.Compete) (racing hazards, with the winning probability derived from the hazards). `AbstractOneOf` subtypes `AbstractComposedDistribution{Univariate, Continuous}`, so the one_of family is the univariate arm of the composer hierarchy. Both are univariate marginals, so each occupies a single flat slot and satisfies the node contract through the univariate-leaf base case, and is not subject to the "what this does not yet cover" gap above.

A valid member subtypes `AbstractOneOf`, stores its outcome `names`, and implements the standard univariate interface (`logpdf`, `rand`, and the moments it can compute) so the marginal is a proper distribution.

```julia
using ComposedDistributions, Distributions

r = resolve(:death => (Gamma(1.5, 1.0), 0.3), :disch => (Gamma(2.0, 1.5), 0.7))
c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
(r isa ComposedDistributions.AbstractOneOf, c isa ComposedDistributions.AbstractOneOf)
```

```ansi
(true, true)
```

Both nodes are members of the one_of family.

### A custom delay as a `Compete` cause

A cause of a [`Compete`](/lib/internals#ComposedDistributions.Compete) can be any univariate delay, including a custom leaf or wrapper type. A defective cause follows the ecosystem convention that ConvolvedDistributions owns: its `cdf` and `pdf` are already scaled by its occurrence probability `p`, so `cdf(d, Inf) == p`. The race uses each cause's survival `1 - cdf` and density as they are, so it is defective too, with occurrence probability `1 - ∏ (1 - p_k)`. Such a type provides these methods on top of the univariate interface:

|                                                 Method |                                                                                 Role |
| ------------------------------------------------------:| ------------------------------------------------------------------------------------:|
| `occurrence_probability` (from ConvolvedDistributions) |                                             the mass `cdf` reaches; `1.0` by default |
|                             `rand` returning `missing` |                                         a draw where a defective cause does not fire |
|                                   `quantile` up to `p` |                           the race's quadrature windows ask for `quantile(d, q * p)` |
|         `density_breaks` (from ConvolvedDistributions) | the times at which the density jumps, other than its first and last; none by default |
|                     `EpiAwareADTools.map_params(g, d)` |                            the same delay with `g` applied to each of its parameters |

`map_params` is needed because censoring a race on a grid, for example with CensoredDistributions, rebuilds each cause from plain parameters. The default reads `params` and calls the type's constructor, so a type whose `params` do not match its constructor defines its own method. ModifiedDistributions' `thin` and `gate` follow this convention: each is a defective law whose `cdf` tops out at its occurrence probability, so either is a race cause.

### A branch whose `logpdf` is not its density

A [`Resolve`](/lib/internals#ComposedDistributions.Resolve) mixture and a [`Compete`](/lib/internals#ComposedDistributions.Compete) race form their model quantities (marginal density, `cdf`, `quantile`, `probs` and the cause kernels behind `lower(tree, Expectation)`) from each branch's density, read through [`ComposedDistributions.branch_logdensity`](/lib/public#ComposedDistributions.branch_logdensity). The default is the branch's own `logpdf`. A wrapper whose `logpdf` is not the density of its `cdf`, such as a likelihood weight, adds a `branch_logdensity` method returning the density underneath, so the model quantities ignore the weight. The record likelihood of an observed outcome, `logpdf(node, record)`, still uses the branch's own `logpdf`, so a weight there still weights that record. An outcome a record does not observe is marginalised with the model density. A weight meant for the whole node belongs on the node instead.

## The introspection contract

A composed tree exposes its structure through name introspection. `component_names`, `composed_to_table` and `node_attributes` are generic over any node satisfying the node contract above; `event_names`/`event_tree`/`event` cover the five built-in node kinds.
- `component_names(node)` — the `Tuple` of immediate child names;

- [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table) — the full node/attribute/parameter inventory (one row per composer node, leaf wrapper layer, fixed-structure attribute and free parameter); a composed distribution is itself a Tables.jl source over this table. Filter its `role` column to `:param` for the free-parameter-only rows;

- [`node_attributes`](/lib/public#ComposedDistributions.node_attributes) — a node or leaf layer's own fixed, non-parameter structure, one `:attribute` row each. A wrapped leaf's layers are peeled through `get_dist`;

- [`node_kind`](/lib/public#ComposedDistributions.node_kind) — the type in the `node` column, without its parameters unless a method keeps them;

- over the built-ins: [`event_names`](/lib/public#ComposedDistributions.event_names) (the flat per-event name tuple, one entry per leaf edge plus the origin), [`event_tree`](/lib/public#ComposedDistributions.event_tree) (the same names nested) and [`event`](/lib/public#ComposedDistributions.event) (fetch a child or descend a name path).

### Reading a table back

`compose(table)` is the inverse of `composed_to_table`: it rebuilds a tree from the rows, so `compose(composed_to_table(d)) == d`. It works by dispatching on the table's `node` column, which holds the type itself rather than the type's name, so there is no name-to-type registry for a downstream package to register with.

One generic, [`from_table`](/lib/public#ComposedDistributions.from_table), says how a type rebuilds itself. It has three arities, one per role, and two of them are defaulted so the extension cost does not move:
- [`from_table`](/lib/public#ComposedDistributions.from_table)`(::Type{T}, values)` rebuilds a leaf. The default is `T(values...)`, right for any Distributions.jl family whose `params` are its constructor arguments, so **a leaf still costs zero methods**. A leaf whose free parameters are not its constructor arguments (one overriding `param_names`/`rebuild_leaf`) needs a method; the default detects that case and throws rather than building a wrong leaf silently. A leaf that holds its family in a type parameter keeps it with a [`node_kind`](/lib/public#ComposedDistributions.node_kind) method, `node_kind(::MyLeaf{D}) where {D} = MyLeaf{D}`, and reads it back in `from_table(::Type{<:MyLeaf{D}}, values) where {D}`.

- [`from_table`](/lib/public#ComposedDistributions.from_table)`(::Type{T}, names, children, attrs)` rebuilds a composer node. The default is `T(children, names)`, the shape `Sequential`, `Parallel` and the `Both` example above already use. So **a node built that way still costs only the two methods of the node contract**. A node whose constructor takes something else needs a method; `Choose`, `Compete` and `Resolve` each have one.

- [`from_table`](/lib/public#ComposedDistributions.from_table)`(::Type{T}, inner, attrs)` re-applies a leaf-wrapper layer. This one has **no default**: a wrapper's fixed structure is its own, so a wrapper type needs a method here to round-trip. It receives back exactly what that layer's `node_attributes` reported. An `uncertain` layer needs none, because its specs ride the `prior` column.

Anything without an applicable method throws, naming the type and the method to define, rather than losing structure quietly.

```julia
tbl = composed_to_table(both)
compose(tbl) == both
```

```ansi
true
```

The table round-trips to an equal node.

```julia
using ComposedDistributions, Distributions
import ComposedDistributions: component_names

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
(names = component_names(tree), onset = event(tree, :onset_admit))
```

```ansi
(names = (:onset_admit, :admit_death), onset = Gamma(2.0, 1.0))
```

`component_names` lists the steps, and `event` fetches one by name.

## Conformance suite reference

The reusable suite lives in the `ComposedDistributions.TestUtils` submodule. It holds these checks:
- `test_interface` runs the public checklist over the fixture set.

- `test_node_interface` runs the node-extension checklist, including the `flat_dimension` invariant (`test_estimation_dimension`). The codec's estimated-parameter count must match `composed_to_table`'s estimated-row count, so a node that drops an uncertain leaf from the codec fails.

- `test_composed_interface` wraps both and asserts the `AbstractComposedDistribution` membership.

- `test_abstract_membership` asserts the whole hierarchy.

- `test_leaf_protocol_completeness` catches a wrapper that silently drops what it wraps.

- `test_sampling_consistency` catches `rand` and `logpdf`/`cdf` silently describing different distributions.

Drop the same suite into your own tests to verify a custom leaf, wrapper, or composer conforms, and run it after adding a type to a family.

The functions `test_node_interface` and `test_interface` check two different bars. The first, `test_node_interface`, checks only what `ComposedDistributions` itself requires of a leaf or node: `child_nleaves`, `child_rand!`, `child_logpdf`, and the `flat_dimension` invariant above. The second, `test_interface`, runs the fuller public checklist over the fixture set. For a leaf called with `univariate = true` it also calls `mean`, `var`, `std` and `cdf` (in `TestUtils.jl`'s `_check_moments_and_rand` and `_check_cdf`): real `Distributions.jl` surface that `ComposedDistributions` never calls on a leaf itself. Run `test_node_interface` to verify a custom leaf or node satisfies what this package needs. Run `test_interface` too when the leaf is also meant to behave as a fully featured standalone `Distributions.jl` distribution.

ComposedDistributions.TestUtils

```julia
ComposedDistributions.TestUtils
```

Public interface-conformance harness for the composers.

`TestUtils.test_interface(d)` runs one interface checklist over a composed distribution (or a bare leaf), so a downstream author writing a new leaf or composer can drop it into their own `@testset` to verify conformance against the package's public interface. `test_node_interface(node)` is the companion check for a new composer node, asserting its `child_nleaves` / `child_logpdf` / `child_rand!` methods round-trip on a flat event vector and its [`ComposedDistributions.flat_dimension`](/lib/public#ComposedDistributions.flat_dimension) matches its own table. [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface), [`example_fixtures`](/developer/extending#ComposedDistributions.TestUtils.example_fixtures), [`test_rejects_invalid`](/developer/extending#ComposedDistributions.TestUtils.test_rejects_invalid), [`test_node_interface`](/developer/extending#ComposedDistributions.TestUtils.test_node_interface), [`test_estimation_dimension`](/developer/extending#ComposedDistributions.TestUtils.test_estimation_dimension), [`test_composed_interface`](/developer/extending#ComposedDistributions.TestUtils.test_composed_interface) and [`test_abstract_membership`](/developer/extending#ComposedDistributions.TestUtils.test_abstract_membership) are exported from this submodule.

The harness is dependency-light — `Test` (a stdlib), `Tables`, and the package's own public surface — and each check returns its `@testset` result so a caller can assert on it. The package runs the same checklist over its fixture set in `test/interfaces.jl` (see [`example_fixtures`](/developer/extending#ComposedDistributions.TestUtils.example_fixtures)).

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils

tree = compose((onset_admit = Gamma(2.0, 1.0),
    admit_death = LogNormal(0.5, 0.4)))
TestUtils.test_interface(tree)
nothing # hide
```

---

**Exports**
- [`example_fixtures`](/developer/extending#ComposedDistributions.TestUtils.example_fixtures)

- [`registry_types`](/developer/extending#ComposedDistributions.TestUtils.registry_types)

- [`test_abstract_membership`](/developer/extending#ComposedDistributions.TestUtils.test_abstract_membership)

- [`test_ad_safety`](/developer/extending#ComposedDistributions.TestUtils.test_ad_safety)

- [`test_composed_interface`](/developer/extending#ComposedDistributions.TestUtils.test_composed_interface)

- [`test_estimation_dimension`](/developer/extending#ComposedDistributions.TestUtils.test_estimation_dimension)

- [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface)

- [`test_leaf_protocol_completeness`](/developer/extending#ComposedDistributions.TestUtils.test_leaf_protocol_completeness)

- [`test_node_interface`](/developer/extending#ComposedDistributions.TestUtils.test_node_interface)

- [`test_registry_coverage`](/developer/extending#ComposedDistributions.TestUtils.test_registry_coverage)

- [`test_rejects_invalid`](/developer/extending#ComposedDistributions.TestUtils.test_rejects_invalid)

- [`test_sampling_consistency`](/developer/extending#ComposedDistributions.TestUtils.test_sampling_consistency)

---

**Imports**
- `Base`

ComposedDistributions.TestUtils.test_interface

Run the public interface-conformance checklist over a composed distribution.

`test_interface(d; name)` runs one `@testset` of interface assertions against `d` (a composed distribution or a bare leaf), so a downstream author writing a new leaf / composer can verify conformance by dropping it into their own tests.

The checklist asserts, where applicable to the node's shape:
- a `rand(d)` realisation is a scalar (univariate) or a labelled NamedTuple (multivariate composer);

- the overall `mean` / `var` / `std` are shaped as the fixture's `overall` declares (a scalar for a univariate-collapsible node, a per-endpoint NamedTuple for a `Parallel`);

- `logpdf` is finite on the supplied in-support `draw`;

- a univariate `cdf` is monotone and in `[0, 1]`;

- `params` works and `composed_to_table` is a Tables.jl table (`Tables.istable(composed_to_table(d))`);

- `event_names` (flat) and `event_tree` agree in leaf count;

- `event(d, path...)` round-trips the supplied known path;

- `observed_distribution` collapses a chain to a univariate scalar.

Pass the fixture metadata (an [`example_fixtures`](/developer/extending#ComposedDistributions.TestUtils.example_fixtures) entry, or the keyword arguments directly) so the harness knows the in-support `draw`, a known `event` `path`, a `Choose` `kind`, and the `overall` moment shape. Returns the `@testset` object.

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils: test_interface

d = compose((onset_admit = Gamma(2.0, 1.0), admit_death = LogNormal(0.5, 0.4)))
test_interface(d; draw = [1.5, 0.8], path = (:onset_admit,),
    overall = :vector, has_endpoint = false)
```

ComposedDistributions.TestUtils.test_composed_interface

Assert a composed distribution satisfies the `AbstractComposedDistribution` contract.

`test_composed_interface(node; kwargs...)` checks `node` subtypes `AbstractComposedDistribution`, exposes `component_names`, and passes both the node-extension checklist ([`test_node_interface`](/developer/extending#ComposedDistributions.TestUtils.test_node_interface)) and the public interface checklist ([`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface); pass the same fixture keyword arguments). Returns the `@testset` object.

ComposedDistributions.TestUtils.test_node_interface

Assert a composer node satisfies the public node-extension contract.

`test_node_interface(node)` checks that `node`'s `child_nleaves` / `child_logpdf` / `child_rand!` (whether the node's own methods or the generic defaults derived from [`ComposedDistributions.node_children`](/lib/public#ComposedDistributions.node_children)) round-trip on a flat event vector, the same way the composers walk one, and that its estimated-parameter dimension agrees with its own table (see below). It asserts that
- `child_nleaves(node)` is a positive `Int`;

- `child_rand!` fills exactly the node's `offset + 1 : offset + n` slot, leaving any padding either side untouched;

- `child_logpdf(node, x, offset, n)` is a finite scalar on that drawn vector and does not depend on the surrounding padding;

- [`ComposedDistributions.flat_dimension`](/lib/public#ComposedDistributions.flat_dimension)`(node)` matches [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table)`(node)`'s estimated-row count (see [`test_estimation_dimension`](/developer/extending#ComposedDistributions.TestUtils.test_estimation_dimension)) — a node that silently drops an uncertain leaf from the flat-vector codec instead of raising a loud error fails here, rather than passing with a smaller `flat_dimension` than the table reports.

Pass `offset` and `pad` to place the node inside a wider vector, and `rng` for a reproducible draw. Returns the `@testset` object.

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils: test_node_interface

node = compose((onset_admit = Gamma(2.0, 1.0), admit_death = LogNormal(0.5, 0.4)))
test_node_interface(node)
```

ComposedDistributions.TestUtils.test_estimation_dimension

Assert a composed distribution's estimated-parameter dimension matches its table.

`test_estimation_dimension(d)` checks that [`ComposedDistributions.flat_dimension`](/lib/public#ComposedDistributions.flat_dimension)`(d)` equals the number of [`composed_to_table`](/lib/public#ComposedDistributions.composed_to_table)`(d)` rows carrying an attached prior (an [`ComposedDistributions.uncertain`](/lib/public#ComposedDistributions.uncertain) spec, or a `Resolve`'s uncertain `branch_probs`) — the flat-vector codec and the table walk must agree on how many free parameters a tree has. A composer node that silently drops an uncertain leaf from the codec (reporting a smaller `flat_dimension` than the table's estimated-row count, rather than raising a loud error for a layout it cannot handle) fails here: [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface) and [`test_node_interface`](/developer/extending#ComposedDistributions.TestUtils.test_node_interface) both call this, so this is normally exercised through them rather than called directly. Skipped for a bare leaf (`flat_dimension` is defined only over `AbstractComposedDistribution`). Returns the `@testset` object.

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils: test_estimation_dimension

tree = compose((onset_admit = uncertain(Gamma(2.0, 1.0);
    alpha = LogNormal(log(2.0), 0.2)), admit_death = LogNormal(0.5, 0.4)))
test_estimation_dimension(tree)
```

ComposedDistributions.TestUtils.test_abstract_membership

Assert the built-in composer types subtype the right family supertype.

`test_abstract_membership()` is the meta-test that the abstract hierarchy stays consistent: every composer node subtypes `AbstractComposedDistribution`, the two positional multi-child composers (`Sequential` / `Parallel`) subtype `AbstractMultiChild`, and the one_of family (`Resolve` / `Compete`) subtypes `AbstractOneOf`. `Choose` is a sibling, not a multi-child node. A type filed under the wrong family fails here. Returns the `@testset` object.

ComposedDistributions.TestUtils.test_rejects_invalid

Assert each composer rejects invalid construction in its inner constructor.

`test_rejects_invalid()` checks that the standard composers validate their structural invariants on every construction path, so a malformed node errors at build time rather than later: `Sequential` needs at least one component, `Resolve` at least two outcomes with branch probabilities in `[0, 1]`, and `Choose` at least two alternatives with unique names. Returns the `@testset` object.

ComposedDistributions.TestUtils.test_leaf_protocol_completeness

Assert a leaf-wrapper constructor implements the optional leaf-protocol hooks its wrapped content needs to stay visible.

`test_leaf_protocol_completeness(wrap; leaf, prior, param, tag)` builds an [`uncertain`](/lib/public#ComposedDistributions.uncertain)-attached leaf and a [`shared`](/lib/public#ComposedDistributions.shared)-tagged leaf, applies the caller's wrapper constructor `wrap` (a one-argument function taking a `UnivariateDistribution` and returning the wrapped leaf) to each, and checks that what went in comes back out through the public leaf-protocol surface:
- [`free_leaf`](/lib/public#ComposedDistributions.free_leaf)/[`rewrap_leaf`](/lib/public#ComposedDistributions.rewrap_leaf) peel to and rebuild around the native leaf (the two mandatory hooks; every wrapper needs these regardless of what else it carries);

- the attached `prior` on `param` survives into `wrap(...)`'s [`uncertain_specs`](/lib/public#ComposedDistributions.uncertain_specs) and `composed_to_table`'s `prior` column, and [`has_uncertain`](/lib/public#ComposedDistributions.has_uncertain) is `true` (needs `uncertain_specs`; the headline case: a wrapper implementing only `free_leaf`/`rewrap_leaf` silently reports the parameter as fixed);

- the `tag` survives into `wrap(...)`'s [`shared_tag`](/lib/public#ComposedDistributions.shared_tag) (needs `shared_tag`);

- [`leaf_mean`](/lib/public#ComposedDistributions.leaf_mean)/[`leaf_var`](/lib/public#ComposedDistributions.leaf_var) stay finite through the wrapper (needs an override only when the wrapper's own structure changes the moment — see the leaf-protocol guide).

Each failure names the specific hook to define on the wrapper's own type, not just that the check failed. A wrapper that owns its own free parameter beyond the inner leaf's native ones (`extra_leaf_params`/`set_extra_leaf_params`) is not covered here — round-trip that pair directly in the wrapper's own tests, the way the package's own `Pool`/`Varying` extras are tested. Returns the `@testset` object.

**Arguments**
- `wrap`: a one-argument function, `UnivariateDistribution -> leaf wrapper`.

**Examples**

```julia
using ComposedDistributions, Distributions
using ComposedDistributions.TestUtils: test_leaf_protocol_completeness

# `truncated` is a built-in leaf wrapper implementing the full protocol.
test_leaf_protocol_completeness(d -> truncated(d; upper = 10.0))
```

ComposedDistributions.TestUtils.test_sampling_consistency

Assert a univariate-collapsible distribution's `rand` and `logpdf`/`cdf` describe the same distribution.

`test_sampling_consistency(d; nsamples, rng, cdf_tol_factor, moment_se)` draws `nsamples` realisations of `d` (a bare leaf, [`Resolve`](/lib/internals#ComposedDistributions.Resolve)/[`Compete`](/lib/internals#ComposedDistributions.Compete) directly — both draw a scalar marginal — or any other composer's [`observed_distribution`](/lib/public#ComposedDistributions.observed_distribution), since a `Sequential`/`Parallel` itself draws a labelled `NamedTuple`, not a scalar) and checks that the empirical distribution agrees with the analytic one `logpdf`/`cdf` describe:
- the empirical CDF stays within a Kolmogorov band of the analytic `cdf` at a grid of quantiles (`cdf_tol_factor / sqrt(nsamples)`, `cdf_tol_factor = 1.36` is the two-sided 95% band);

- the empirical mean and variance stay within `moment_se` Monte Carlo standard errors of `mean(d)` / `var(d)`.

This catches a `rand` and `logpdf`/`cdf` that silently diverge — a class of bug interface conformance alone (shape and finiteness only) cannot see. `rng` is fixed by default so the check is reproducible, not a flaky statistical test; widen `cdf_tol_factor`/`moment_se` rather than reseeding if a true (not corrupted) fixture is marginal. Returns the `@testset` object.

**Arguments**
- `d`: the univariate-collapsible distribution to check (`rand(d)` a scalar).

**Examples**

```julia
using ComposedDistributions, Distributions, Random
using ComposedDistributions.TestUtils: test_sampling_consistency

test_sampling_consistency(Gamma(2.0, 1.0); rng = Xoshiro(1))
```

ComposedDistributions.TestUtils.test_ad_safety

Assert a parameterised log density differentiates under an injected AD backend.

`test_ad_safety(f, θ; ad_gradient, name)` evaluates `ad_gradient(f, θ)` (e.g. `ForwardDiff.gradient`) on a closure `f(θ::Vector) -> Real` reconstructing a distribution from its parameter vector and returning a scalar log density, and asserts the gradient is finite. Returns the `@testset` object.

ComposedDistributions.TestUtils.test_registry_coverage

Assert the fixture registry covers every public composer type.

`test_registry_coverage(fixtures = example_fixtures())` checks that every type in [`registry_types`](/developer/extending#ComposedDistributions.TestUtils.registry_types) appears (possibly nested) in at least one fixture, so a new public composer type added without a `test_interface` fixture fails here. The walk descends composer children. Returns the `@testset` object.

ComposedDistributions.TestUtils.registry_types

The public composer types the fixture registry must cover.

`registry_types()` returns the `Vector` of the package's own public composer types that [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface) is expected to exercise. [`test_registry_coverage`](/developer/extending#ComposedDistributions.TestUtils.test_registry_coverage) asserts every entry appears in at least one [`example_fixtures`](/developer/extending#ComposedDistributions.TestUtils.example_fixtures) fixture, so a new public composer type added without a fixture fails.

ComposedDistributions.TestUtils.example_fixtures

The example fixture set over every composer shape, for [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface).

Returns a `Vector` of [`test_interface`](/developer/extending#ComposedDistributions.TestUtils.test_interface)-ready fixtures covering the composer shapes (`Sequential`, `Parallel`, `Resolve`, `Compete`, `choose`), a bare leaf, a nested mix, and a deep-nesting matrix (a `Sequential` of `Parallel`, a `Choose` of `Sequential`s). [`test_registry_coverage`](/developer/extending#ComposedDistributions.TestUtils.test_registry_coverage) asserts these cover every public composer type. The package runs the conformance checklist over these in `test/interfaces.jl`; a downstream author can read them as worked examples of the metadata `test_interface` expects (a `draw`, an `event` `path`, the `overall` moment shape, an `ad` probe).
