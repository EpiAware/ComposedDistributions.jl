# ============================================================================
# Batch record sampling and scoring for the multi-child composers
# ============================================================================
#
# `rand(d, n)` draws `n` independent labelled records and stacks them into a
# Tables.jl COLUMN table (a `NamedTuple` of vectors), one column per emitted
# leaf value, keyed by the VALUE-name layout `_value_names(d)` — the same layout
# a single `rand(d)` draw and `logpdf(d, ::NamedTuple)` already use. So the
# simulate/score round trip `logpdf(d, rand(d, n))` holds by construction.
#
# The column layout is per-composer, matching each composer's own single-record
# convention: `Sequential`/`Parallel` records are value-name keyed, a standalone
# one_of record is event-name keyed (`rand(::AbstractOneOf, n)`, below).
# That mirrors their single-record conventions differing, not a new split. Reach
# the event-name view of the schema through [`event_names`](@ref) /
# [`event_tree`](@ref); convert a drawn record's per-step increments to absolute
# positions with [`event_times`](@ref).

@doc """

    rand([rng], tree, n)

Draw `n` people, as a column table with a row for each.

Each has parameters of their own where a parameter has a prior.
For `n` people with the same ones use [`draw_priors`](@ref) first,
`rand(draw_priors(tree), n)`.
"""
function Base.rand(rng::AbstractRNG, d::Union{Sequential, Parallel}, n::Int)
    return Tables.columntable([_named_composer_rand(rng, d) for _ in 1:n])
end
function Base.rand(d::Union{Sequential, Parallel}, n::Int)
    return rand(default_rng(), d, n)
end

@doc """

Log density of a batch of labelled records, summed over the batch.

A `Vector` of `NamedTuple` records (e.g. `[rand(d) for _ in 1:n]`) scores each
record through the single-record [`logpdf`](@ref)`(d, ::NamedTuple)` value-name
path and sums. The `AbstractVector{<:NamedTuple}` element type is disjoint from
the flat single-record `logpdf(d, ::AbstractVector{<:Real})` method, so a
scalar-valued record vector is never mistaken for a batch (and vice versa). The
concrete `Sequential`/`Parallel` methods (rather than a `Union`) keep this
strictly more specific than the flat per-type methods, so dispatch is
unambiguous. A column table (as `rand(d, n)` returns) is scored by the
`NamedTuple` method's table branch.

See also: `rand`, [`event_names`](@ref)
"""
function logpdf(d::Sequential, x::AbstractVector{<:NamedTuple})
    return _sum_records(d, x)
end
function logpdf(d::Parallel, x::AbstractVector{<:NamedTuple})
    return _sum_records(d, x)
end

@doc """

Log density of a batch of [`Choose`](@ref) records, summed over the batch.

A kind-less `rand(d, n)` returns a `Vector` of self-describing records rather
than a column table (the drawn alternative varies row to row, so there is no one
column layout), and each record scores through the selector-reading
[`logpdf`](@ref)`(d, ::NamedTuple)` path. Passing `kind` instead hands the whole
vector to the named alternative's own batch `logpdf`.

# Arguments
- `d`: the [`Choose`](@ref) node to score under.
- `x`: a vector of records, as a kind-less `rand(d, n)` returns.
- `kind`: name of the active alternative, when the records were drawn with an
  explicit selection. Defaults to reading each record's selector field.

# Examples
```jldoctest
using ComposedDistributions, Distributions, Random

d = choose(:short => Gamma(2.0, 1.0), :long => Gamma(5.0, 1.0))
logpdf(d, rand(Xoshiro(1), d, 4))

# output

-7.008792454665993
```

See also: `rand`, [`Choose`](@ref)
"""
function logpdf(
        d::Choose, x::AbstractVector{<:NamedTuple};
        kind::Union{Symbol, Nothing} = nothing
    )
    kind === nothing || return logpdf(_pick(d, kind), x)
    return _sum_records(d, x)
end

# Independent count draw of a standalone one_of node (`Resolve`/`Compete`): a
# vector of records (the univariate count form Distributions cannot build,
# since a record is a `NamedTuple`, not the scalar `eltype`). This is the
# event-name-keyed batch convention (see the module note above), unlike the
# `Sequential`/`Parallel` column table.
function Base.rand(rng::AbstractRNG, c::AbstractOneOf, n::Int)
    return [rand(rng, c) for _ in 1:n]
end
