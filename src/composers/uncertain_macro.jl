# The `@uncertain` macro: `name ~ prior` among the arguments of a call marks
# that parameter as unknown. The call `f(args...; keywords...)` becomes
# `uncertain(f, args...; keywords...)`, with `:name => prior` for each `~`, and
# nothing else changes. What a name means is settled there, not here.

_is_tilde(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 3 &&
    ex.args[1] === :~
_has_tilde(ex) = ex isa Expr && !(ex.head in (:quote, :macrocall)) &&
    (_is_tilde(ex) || any(_has_tilde, ex.args))

const _TILDE_EXAMPLE = "`Gamma(alpha ~ Normal(0.7, 0.2), theta = 1.0)`"

# `name ~ prior` as the argument `:name => prior`.
function _tilde_pair(ex)
    name, prior = ex.args[2], ex.args[3]
    name isa Symbol || error(
        "@uncertain: `~` follows the name of a parameter, as in " *
            "$_TILDE_EXAMPLE; got `$ex`"
    )
    return Expr(:call, :(=>), QuoteNode(name), _mark_priors(prior))
end

function _mark_priors(ex)
    (ex isa Expr && !(ex.head in (:quote, :macrocall))) || return ex
    _is_tilde(ex) && error(
        "@uncertain: `~` marks a parameter inside a call, as in " *
            "$_TILDE_EXAMPLE; got `$ex`"
    )
    ex.head === :call || return Expr(ex.head, map(_mark_priors, ex.args)...)
    # The arguments, with those after a `;` last.
    args, keywords = Any[], Any[]
    for a in ex.args[2:end]
        if a isa Expr && a.head === :parameters
            append!(keywords, a.args)
        else
            push!(args, a)
        end
    end
    any(_is_tilde, args) || any(_is_tilde, keywords) ||
        return Expr(:call, map(_mark_priors, ex.args)...)
    append!(args, filter(_is_tilde, keywords))
    keywords = [
        filter(!_is_tilde, keywords); filter(_is_keyword, args)
    ]
    given = [
        _is_tilde(a) ? _tilde_pair(a) : _mark_priors(a)
            for a in args if !_is_keyword(a)
    ]
    return Expr(
        :call, uncertain,
        Expr(:parameters, map(_mark_priors, keywords)...),
        _mark_priors(ex.args[1]), given...
    )
end
_is_keyword(a) = a isa Expr && a.head === :kw

@doc """

Mark the unknown parameters of a distribution, each with its prior.

`name ~ prior` among the arguments of a call says that the parameter `name` is
unknown and has that prior.
Everything else in the expression is left as it is, so it can be one
distribution or a whole tree.

- The other arguments are fixed. Each is given by name, or in the order of the
  parameters that are not named.
- It works for any distribution, for a name such as `Distributions.Gamma`, and
  for a function that builds a leaf, such as the modifiers of
  ModifiedDistributions, by the names [`composed_to_table`](@ref) gives.
- A prior can have unknown parameters itself.

`f(name ~ prior, other)` is [`uncertain`](@ref)`(f, :name => prior, other)`,
which does the same for names that are not known until the code runs.

With a block as well, `@uncertain pathway begin ... end` gives the events of a
[`Pathway`](@ref) their delays and returns the tree.

- `onset = Gamma(2.0, 1.0)` is the delay of an event.
  Inside it `name ~ prior` marks an unknown parameter, as above.
- `death.share = 0.3` is the chance of an outcome, and
  `death.share ~ Beta(3, 7)` is the prior of one that is unknown.
  The last outcome of a split needs none, as it takes the rest.

It is `uncertain(pathway; onset = ..., share = (; death = ...))`.

# Arguments
- `expr`: an expression that builds a distribution or a tree.
- `pathway`: what [`@events`](@ref) draws.
- `block`: a line for each delay and share.

# Examples
```jldoctest
using ComposedDistributions, Distributions

# `alpha` is unknown, `theta` is fixed.
@uncertain Gamma(alpha ~ Normal(0.7, 0.2), theta = 1.0)

# One leaf of a tree.
@uncertain sequential(
    :onset => Gamma(alpha ~ LogNormal(0.7, 0.2), 1.0),
    :admit => LogNormal(0.5, 0.4)
)

# output

Sequential (2 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
└─ admit: LogNormal(0.5, 0.4)
```

```jldoctest
using ComposedDistributions, Distributions

pathway = @events infection --> onset --> (death | discharge)
@uncertain pathway begin
    onset = Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
    death = Gamma(1.5, 1.0)
    death.share ~ Beta(3, 7)
    discharge = Gamma(2.0, 1.5)
end

# output

Sequential (2 steps)
├─ onset: Gamma(alpha ~ LogNormal(0.7, 0.2), theta = 1.0)
└─ death_or_discharge: Resolve (2 outcomes, p ~ Beta(3.0, 7.0))
   ├─ death (p): Gamma(1.5, 1.0)
   └─ discharge (1 - p): Gamma(2.0, 1.5)
```

# See also
- [`uncertain`](@ref): the function this expands to.
- [`@events`](@ref): draws the events that a block gives delays to.
"""
macro uncertain(expr)
    _has_tilde(expr) || error(
        "@uncertain: no parameter is marked as unknown in `$expr`; write " *
            "`name ~ prior` for each, as in $_TILDE_EXAMPLE"
    )
    return esc(_mark_priors(expr))
end
macro uncertain(pathway, block)
    return esc(_filled_in(pathway, block))
end

# The lines of a block as keywords of `uncertain`: `name = value` by itself, and
# `name.word = value`, or `~` for a prior, in the keyword `word`.
function _filled_in(pathway, block)
    keywords, words = Any[], Dict{Symbol, Vector{Any}}()
    lines = Meta.isexpr(block, :block) ? block.args : Any[block]
    for line in filter(l -> !(l isa LineNumberNode), lines)
        known = Meta.isexpr(line, :(=), 2)
        known || _is_tilde(line) || _throw_not_a_line(line)
        name, value = known ? line.args : line.args[2:3]
        if name isa Symbol
            known || error(
                "@uncertain: a delay is given by `=`, as in " *
                    "`$name = Gamma(2.0, 1.0)`; `~` marks a parameter " *
                    "inside it, or a share. Got `$line`"
            )
            push!(keywords, Expr(:kw, name, _mark_priors(value)))
        elseif Meta.isexpr(name, :., 2) && name.args[1] isa Symbol &&
                name.args[2] isa QuoteNode
            of, word = name.args[1], name.args[2].value
            given = get!(() -> Any[], words, word)
            push!(given, Expr(:kw, of, _mark_priors(value)))
        else
            _throw_not_a_line(line)
        end
    end
    for (word, given) in words
        shares = Expr(:tuple, Expr(:parameters, given...))
        push!(keywords, Expr(:kw, word, shares))
    end
    names = map(k -> k.args[1], keywords)
    allunique(names) && all(allunique ∘ _names_of, values(words)) ||
        error("@uncertain: something is given on more than one line")
    return Expr(:call, uncertain, Expr(:parameters, keywords...), pathway)
end
_names_of(given) = map(k -> k.args[1], given)
_throw_not_a_line(line) = error(
    "@uncertain: a line is a delay, `onset = Gamma(2.0, 1.0)`, or a share, " *
        "`death.share = 0.3` or `death.share ~ Beta(3, 7)`; got `$line`"
)
