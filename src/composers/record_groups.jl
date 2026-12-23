# Records sorted by which of their fields are missing, so that a fit scores
# records of one type at a time.

# `groups` is a tuple of `(; rows, counts)`: distinct records of one concrete
# type and how often each occurs. Each keeps its own type in the tuple.
struct RecordGroups{G <: Tuple}
    groups::G
end

@doc raw"""
    group_records(tree, records)

The records sorted by which of their dates are missing, with repeats counted.

`logpdf(tree, group_records(tree, records))` is the score of `records`, up to
rounding.
Sorting once, before a model is fitted, makes each score and gradient faster.
It also lets every automatic differentiation backend take records that differ in
what is missing.
Each record is first measured from its first event
([`since_first_event`](@ref)), so the same delays on different dates are scored
once and counted twice.

# Arguments
- `tree`: the tree that scores the records.
- `records`: a vector of `NamedTuple` records, or a column table of them.

# Examples
```jldoctest
using ComposedDistributions, Distributions

tree = sequential(
    :onset_admit => Gamma(2.0, 1.0), :admit_death => LogNormal(0.5, 0.4)
)
records = [
    (onset = 3.0, admit = 5.0, death = 6.5),
    (onset = 8.0, admit = 10.0, death = 11.5),
    (onset = 1.0, admit = missing, death = 4.0),
]
ComposedDistributions.group_records(tree, records)

# output

RecordGroups(3 records, 2 distinct, 2 patterns of missing dates)
```

See also: [`since_first_event`](@ref), [`event_record`](@ref)
"""
function group_records(tree, records::AbstractVector{<:NamedTuple})
    counts = Dict{NamedTuple, Int}()
    distinct = NamedTuple[]
    for record in records
        row = _settle(since_first_event(tree, record))
        haskey(counts, row) || push!(distinct, row)
        counts[row] = get(counts, row, 0) + 1
    end
    types = unique(map(typeof, distinct))
    groups = map(types) do T
        rows = T[row for row in distinct if row isa T]
        return (; rows, counts = [counts[row] for row in rows])
    end
    return RecordGroups(Tuple(groups))
end
function group_records(tree, table::NamedTuple)
    return group_records(tree, collect(Tables.namedtupleiterator(table)))
end

function Base.show(io::IO, g::RecordGroups)
    total = sum(group -> sum(group.counts), g.groups; init = 0)
    distinct = sum(group -> length(group.rows), g.groups; init = 0)
    return print(
        io, "RecordGroups(", total, " records, ", distinct, " distinct, ",
        length(g.groups), " patterns of missing dates)"
    )
end

const _RecordScored = Union{
    Sequential, Parallel, AbstractOneOf, Choose, TruncatedTree,
}
function logpdf(tree::_RecordScored, records::RecordGroups)
    return _sum_groups(_score_type(typeof(tree)), tree, records.groups)
end
_sum_groups(::Type{T}, tree, ::Tuple{}) where {T} = zero(T)
function _sum_groups(::Type{T}, tree, groups::Tuple) where {T}
    (; rows, counts) = first(groups)
    total = _sum_groups(T, tree, Base.tail(groups))
    for i in eachindex(rows)
        total += counts[i] * logpdf(tree, rows[i])
    end
    return total
end
