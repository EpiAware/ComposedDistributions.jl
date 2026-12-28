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

# Arguments
- `expr`: an expression that builds a distribution or a tree.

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
├─ onset: uncertain(Gamma(1.0, 1.0); alpha = LogNormal(0.7, 0.2))
└─ admit: LogNormal(0.5, 0.4)
```

# See also
- [`uncertain`](@ref): the function this expands to.
- [`@events`](@ref): the same `~` inside a diagram of a tree.
"""
macro uncertain(expr)
    _has_tilde(expr) || error(
        "@uncertain: no parameter is marked as unknown in `$expr`; write " *
            "`name ~ prior` for each, as in $_TILDE_EXAMPLE"
    )
    return esc(_mark_priors(expr))
end
