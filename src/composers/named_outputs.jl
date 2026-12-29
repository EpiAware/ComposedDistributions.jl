# --- generic realisation ----------------------------------------------------

@doc raw"""
    _composer_rand(rng, d)

The vector-valued realisation of a composer: the generic per-leaf-value draw
(one value per leaf, a nested composer contributing its own sub-vector). A
`Resolve` child collapses to its marginal time-to-resolution (its univariate
`rand`), a `Choose` child to its first alternative. Composed distributions
score this flat, vector-valued representation (consumed by `logpdf`/AD); the
labelled outputs below (`_named_composer_rand`, `mean`/`var`/`std` of a
`Parallel`) wrap it by name for users.
"""
function _composer_rand(rng::AbstractRNG, d::Union{Sequential, Parallel})
    return _composite_rand(
        rng, d.components, float(eltype(d)); chain = d isa Sequential
    )
end

# Sample an outcome index from the branch probabilities by inverse-CDF (a single
# uniform draw), so no `Categorical` dependency is pulled in. The last outcome
# absorbs any rounding so an index is always returned.
function _sample_branch(rng::AbstractRNG, probs)
    u = rand(rng)
    c = zero(float(eltype(probs)))
    @inbounds for i in 1:(length(probs) - 1)
        c += probs[i]
        u <= c && return i
    end
    return length(probs)
end

# --- the wrap boundary ------------------------------------------------------

# Mooncake's whole-program rule derivation needs a rule for the branch below
# even though it is never taken on the passing path; interpolating
# `collect(names)` recurses into Base's `show`/string-indexing machinery,
# which it has no rule for. Hoisted into its own `@noinline` function (see
# `codec_gen.jl`'s analogous helpers) and shielded from Mooncake in the
# `ComposedDistributionsMooncakeExt` extension.
@noinline function _throw_as_named_dimmismatch(names, v)
    throw(
        DimensionMismatch(
            "labelled output has $(length(v)) values but $(length(names)) " *
                "names $(collect(names))"
        )
    )
end

# Wrap a vector-valued output `v` into a `NamedTuple` keyed by `names`. The
# lengths must agree (an internal invariant; a mismatch is a bug in the name
# derivation). A result that is already a `NamedTuple` passes through unchanged.
function _as_named(names::Tuple, v::AbstractVector)
    length(names) == length(v) || _throw_as_named_dimmismatch(names, v)
    return NamedTuple{names}(ntuple(i -> v[i], Val(length(names))))
end
_as_named(::Tuple, v::NamedTuple) = v

# Label a top-level composer realisation: the flat per-value vector wrapped by
# the composer's per-value leaf names.
function _named_composer_rand(rng::AbstractRNG, given)
    d = _with_drawn_priors(rng, given)
    d isa Union{Sequential, Parallel} && _has_anchor(d) &&
        return _anchored_record_rand(rng, d)
    d isa Union{Sequential, Parallel} && _has_one_of_slot(d) &&
        return _outcome_record_rand(rng, d)
    return _as_named(_output_names(d), _composer_rand(rng, d))
end

# The output names matching the per-value vector of `rand(d)`: the per-value
# leaf names (one name per leaf value, no latent origin).
_output_names(d::Union{Sequential, Parallel}) = _value_names(d)

# Per-value leaf names of a composer, in the same depth-first layout as the
# generic `_composite_rand`: one name per leaf value, a nested composer
# recursing into its children, a leaf / `Resolve` named by its component name.
# Names from nested levels are joined into a single dotted-underscore path
# (`:r1_step_1`) so a positional default repeated across nesting levels still
# yields unique NamedTuple keys (a leaf at the top level keeps its bare name).
# Read from the tree's type only (see `_value_names`).
function _value_names_of(::Type{T}) where {T}
    out = Symbol[]
    for (name, C) in zip(_node_names(T), _child_types(T))
        _append_value_names!(out, (name,), C)
    end
    return Tuple(out)
end

function _append_value_names!(
        out, path::Tuple, ::Type{C}
    ) where {C <: Union{Sequential, Parallel}}
    for (name, D) in zip(_node_names(C), _child_types(C))
        _append_value_names!(out, (path..., name), D)
    end
    return out
end
function _append_value_names!(out, path::Tuple, ::Type)
    push!(out, _join_value_path(path))
    return out
end

# Join a value-name path into one `Symbol`: a single-level path keeps its bare
# name (`:a`); a nested path joins with `_` (`:r1_step_1`). This is the
# underscored ("_" separator) event/value namespace, distinct from the dotted
# ("." separator) parameter-path namespace (`_join_path` in introspection.jl).
function _join_value_path(path::Tuple)
    return length(path) == 1 ? path[1] :
        Symbol(join(string.(path), "_"))
end

# Generated, so that a tree's names are a constant to every compiler: Enzyme's
# can otherwise lose them, and with them the type of a score.
@generated function _value_names(::T) where {T <: Union{Sequential, Parallel}}
    return _value_names_of(T)
end

# --- per-endpoint names of a Parallel (the multivariate marginal) -----------
#
# `_endpoint_names(d)` is the tuple of names for the per-endpoint moment vector
# `mean(d::Parallel)` / `var` / `std` produces. It mirrors the
# `_endpoint_moment_vector` walk exactly: one name per collapsed branch
# endpoint, in branch order, a nested `Parallel` flattening its own endpoints
# in. A `Sequential` / `Resolve` / leaf branch collapses to its single endpoint
# and is named by its branch (component) name.

function _endpoint_names(d::Parallel)
    out = Symbol[]
    names = component_names(d)
    for i in eachindex(d.components)
        _append_endpoint_names!(out, names[i], d.components[i])
    end
    return Tuple(out)
end

# A nested `Parallel` branch flattens its own endpoint names in (under the
# nested branch names), mirroring `_endpoint_moments`.
function _append_endpoint_names!(out, ::Symbol, branch::Parallel)
    bnames = component_names(branch)
    for i in eachindex(branch.components)
        _append_endpoint_names!(out, bnames[i], branch.components[i])
    end
    return out
end
# Every other branch (a `Sequential` / `Resolve` / leaf) collapses to one
# endpoint, named by its branch name.
function _append_endpoint_names!(out, name::Symbol, ::Any)
    push!(out, name)
    return out
end

# --- NamedTuple input to logpdf ---------------------------------------------
#
# `logpdf` scores the vector-valued representation; a labelled `NamedTuple` draw
# (as `rand(d)` returns) is accepted and converted to the scored vector by name
# first, so a self-labelling draw round-trips straight back through
# `logpdf(d, rand(d))`. Field order does not matter; the names do. `missing` in
# a field means that value was not observed (the ecosystem-wide convention,
# matching the outcome-node record, see `Resolve`/`Compete`'s `logpdf(::,
# ::NamedTuple)`); the vector this builds is always `Missing`-admitting, even
# for an all-observed draw, so one `logpdf` method is selected regardless of
# which fields happen to be present.

function logpdf(d::Union{Sequential, Parallel}, x::NamedTuple)
    # A column table (a `NamedTuple` of vectors, as `rand(d, n)` returns) is a
    # multi-record source: sum the per-record scorer over its rows. A single
    # labelled draw (scalar fields) scores below. Mirrors `Choose`'s table path.
    Tables.istable(x) && return _sum_rows(d, x)
    haskey(x, :count) && return _counted_logpdf(d, x)
    _has_open_field(typeof(x)) && return _settled_logpdf(d, x)
    E = Val(_flat_event_names(d))
    V = Val(_value_names(d))
    d isa Sequential && return _sequential_record_logpdf(d, E, V, x)
    return _parallel_record_logpdf(d, E, V, x)
end

# A field typed `Union{Missing, Float64}`, as in a table row or a vector of
# draws, leaves which events were observed unknown until run time. The record is
# rebuilt with the type of each value and then scored, because Enzyme's forward
# mode returns a wrong gradient, without an error, when the scorer itself
# branches on such a field. The rebuilt values are data to Enzyme, so a time
# that is itself fitted is an error there.
Base.@assume_effects :foldable function _has_open_field(
        ::Type{<:NamedTuple{K, T}}
    ) where {K, T}
    return any(fieldtypes(T)) do F
        !isconcretetype(F) || F <: NamedTuple && _has_open_field(F)
    end
end
_settle(v) = v
_settle(x::NamedTuple{K}) where {K} = NamedTuple{K}(map(_settle, values(x)))
# Both are inlined because Mooncake cannot pass such a record to a function.
@inline function _settled_logpdf(d, x::NamedTuple)
    checked = _data_term(x)
    return checked + _data_logpdf(d, x)
end
@inline function _data_logpdf(d, x::NamedTuple)
    T = _score_type(Tuple{typeof(d), typeof(x)})
    return convert(T, logpdf(d, _settle(x)))::T
end

# Score each row of a column table. Whether one is fitted is asked of the
# columns, because Enzyme cannot tell once a row is taken out of them.
function _sum_rows(d, cols::NamedTuple)
    rows = Tables.namedtupleiterator(cols)
    _has_open_field(_row_type(typeof(cols))) ||
        return _sum_records(d, rows)
    checked = _data_term(values(cols)...)
    return checked + _sum_settled(d, rows)
end

# The scores of records, added up. A record's type may only be known at run
# time, so the total takes its type from the law and the rows: Enzyme's forward
# mode can be wrong, without an error, for a score whose type is not known.
# Its reverse mode fails on `sum` over records of several types.
# It also fails on a `const` global of records when the loop is inlined.
_sum_records(d, rows) = _sum_scores(logpdf, d, rows)
_sum_settled(d, rows) = _sum_scores(_data_logpdf, d, rows)
@noinline function _sum_scores(score::F, d, rows) where {F}
    T = promote_type(_score_type(typeof(d)), _score_type(eltype(rows)))
    total = zero(T)
    for r in rows
        total += _score_term(T, score(d, r))
    end
    return total
end

# The type of a row of a column table.
Base.@assume_effects :foldable function _row_type(
        ::Type{NamedTuple{K, T}}
    ) where {K, T}
    return NamedTuple{K, Tuple{map(eltype, fieldtypes(T))...}}
end

# Zero, or an error when Enzyme is differentiating one of `xs`. It is added to
# the score, because Enzyme takes what the score does not use as constant.
function _data_term(xs...)
    fitted = _fitted(xs...)
    iszero(fitted) || throw(
        ArgumentError(
            "Enzyme cannot differentiate a time in a field that may also be " *
                "`missing`; if the time is fitted, give each field of the " *
                "record a plain type, and if it is data, build the records " *
                "outside the differentiated function"
        )
    )
    return fitted
end

# Zero, unless Enzyme is differentiating one of `xs`, which only it can tell
# (see the EnzymeCore extension): then 1, or 2 with runtime activity on. The
# barrier stops Julia dropping the call.
@noinline _fitted(xs...) = Base.compilerbarrier(:const, 0.0)

# A term of the score in its type `T`, for records whose type is only known at
# run time. `T` comes from the law, so it is `Float64` when only a record holds
# a parameter.
_score_term(::Type{T}, x) where {T} = _as_score(T, x)::T
_as_score(::Type{T}, x) where {T} = convert(T, x)
_as_score(::Type{Float64}, x) = _data_float(x)

# A time read from such a record, or a score of one, as a `Float64`.
_data_float(x::Union{AbstractFloat, Integer, Rational}) = Float64(x)
function _data_float(x::Real)
    throw(
        ArgumentError(
            "a fitted time in a branching tree, or among records that " *
                "differ in type, cannot be followed by ForwardDiff or " *
                "ReverseDiff; got a $(nameof(typeof(x)))"
        )
    )
end

@doc raw"""

The positional value vector of a `Sequential` or `Parallel` composer from a
labelled draw.

Matches the fields of `x` to the composer's value layout by name, so the
fields may come in any order, and returns a `Vector{Union{Missing, Float64}}`
in the order the composer's positional `logpdf` expects. A `missing` field
passes through unchanged. A field that is not a value of the composer, or a
value with no field, is an `ArgumentError`.

# Arguments
- `d`: the `Sequential` or `Parallel` composer.
- `x`: a labelled draw, as `rand(d)` returns.

# Examples
```jldoctest
using ComposedDistributions, Distributions

chain = sequential(:a_b => Gamma(2.0, 1.0), :b_c => Gamma(1.0, 1.0))
ComposedDistributions.named_value_vector(chain, (b_c = 1.0, a_b = 2.5))

# output

2-element Vector{Union{Missing, Float64}}:
 2.5
 1.0
```
"""
function named_value_vector(d::Union{Sequential, Parallel}, x::NamedTuple)
    vnames = _value_names(d)
    for k in keys(x)
        k in vnames || throw(
            ArgumentError(
                "draw field $(repr(k)) is not a value of this composer; " *
                    "expected $(collect(vnames)) (reordering is allowed; " *
                    "names are not)"
            )
        )
    end
    out = Vector{Union{Missing, Float64}}(undef, length(vnames))
    for (i, name) in enumerate(vnames)
        haskey(x, name) || throw(
            ArgumentError(
                "draw is missing required value $(repr(name)); expected " *
                    "$(collect(vnames))"
            )
        )
        v = x[name]
        out[i] = v === missing ? missing : Float64(v)
    end
    return out
end
