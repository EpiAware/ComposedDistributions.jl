# Records sorted by which of their fields are missing, so that a fit scores
# records of one type at a time.

@doc raw"""
    RecordGroups

What [`group_records`](@ref) returns, for `logpdf`.

The type is public so that a fitting package can give grouped records a method
of its own.

# Fields
- `groups`: a tuple with a member for each concrete type of record. Its `rows`
  are the distinct records and `counts` how often each occurs. `windows` and
  `selected` hold what the records share, or `nothing`.
- `days`: the records of dates known to a day, or to a range of them, that are
  scored together, or `nothing`. They are not in `groups`.

See also: [`group_records`](@ref)
"""
struct RecordGroups{G <: Tuple, D}
    groups::G
    days::D
end
RecordGroups(groups) = RecordGroups(groups, nothing)

@doc raw"""
    group_records(tree, records)

The records sorted by which of their dates are missing, with repeats counted.

The result is only meant to be passed to `logpdf`.
`logpdf(tree, group_records(tree, records))` is the score of `records`, up to
rounding.
Sorting once, before a model is fitted, makes each score and gradient faster.
Records known to the day, or to a range of whole days, share most of their work,
so those gain most.
A tree that splits after an event other than its first, such as an admission
that leads to a test and to a death, scores records of dates only when they are
grouped.
It also lets every automatic differentiation backend take records that differ in
what is missing.
A record's `count` is how many people have it.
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

See also: [`RecordGroups`](@ref), [`since_first_event`](@ref),
[`event_record`](@ref)
"""
function group_records(tree, records::AbstractVector{<:NamedTuple})
    all_times = Int[_count_of(record) for record in records]
    rows, times = records[all_times .> 0], all_times[all_times .> 0]
    found = _day_records(tree, rows, times)
    found !== nothing && _takes_plan(found) ||
        return RecordGroups(_typed_groups(tree, rows, times))
    held = found.held
    others = _typed_groups(tree, rows[held], times[held])
    rest = _typed_groups(tree, rows[.!held], times[.!held])
    return RecordGroups(rest, _planned_records(found, others))
end

# There are three ways to score grouped records. This is where one is chosen.
#
# - Windows (`shared_windows.jl`), for a tree of one step. Each distinct time
#   between the two dates is one cdf, so 7,000 people take 0.002 ms, and a plan
#   takes 0.2 ms.
# - A plan (`date_plan.jl`), for a tree of more steps whose dates are known to
#   a day or to a range of them. Its cost is mostly in the distinct distances
#   between dates, which soon stop growing with the number of records.
# - One record at a time (`event_records.jl`), for the rest: exact times,
#   outcomes, truncated trees, and few records.
#
# A plan is used from `_PLANNED_RECORDS` distinct records. A gradient in reverse
# is then 2 to 6 times faster, and the lead grows from there. A score, or a
# gradient in ForwardDiff, can be up to 0.5 ms slower until there are about 40
# records, or 200 for a chain of two steps.
#
# A plan still passes its records on, one at a time, when a law is one that its
# points do not resolve (`_is_resolved`), such as one much narrower than a day.
const _PLANNED_RECORDS = 20
_takes_plan(found) = length(found.records) >= _PLANNED_RECORDS &&
    length(first(found.records).first) > 2

# A member for each type of record, as `RecordGroups` describes.
function _typed_groups(tree, records, times)
    people = Dict{NamedTuple, Int}()
    distinct = NamedTuple[]
    for (record, n) in zip(records, times)
        row = _settle(since_first_event(tree, _without_count(record)))
        haskey(people, row) || push!(distinct, row)
        people[row] = get(people, row, 0) + n
    end
    counts = Int[people[row] for row in distinct]
    groups = map(unique(map(typeof, distinct))) do T
        members = findall(row -> row isa T, distinct)
        rows, times = T[distinct[i] for i in members], counts[members]
        windows = _shared_windows(tree, rows, times)
        selected = windows === nothing ?
            _shared_selections(tree, rows, times) : nothing
        return (; rows, counts = times, windows, selected)
    end
    return Tuple(groups)
end
function group_records(tree, table::NamedTuple)
    return group_records(tree, collect(Tables.namedtupleiterator(table)))
end

function Base.show(io::IO, g::RecordGroups)
    total = sum(group -> sum(group.counts), g.groups; init = 0)
    distinct = sum(group -> length(group.rows), g.groups; init = 0)
    patterns = length(g.groups)
    if g.days !== nothing
        total += g.days.n_people
        distinct += g.days.n_distinct
        patterns += g.days.n_patterns
    end
    return print(
        io, "RecordGroups(", total, " records, ", distinct, " distinct, ",
        patterns, " patterns of missing dates)"
    )
end

const _RecordScored = Union{
    Sequential, Parallel, AbstractOneOf, Choose, TruncatedTree,
}
function logpdf(tree::_RecordScored, records::RecordGroups)
    (; groups, days) = records
    days === nothing || return isempty(groups) ? _sum_days(tree, days) :
        _sum_days(tree, days) + _sum_groups(tree, groups)
    isempty(groups) && return 0.0
    return _sum_groups(tree, groups)
end
# One step for a reverse pass, which would otherwise be compiled for each
# pattern of missing dates. It works out a first derivative only, so inside
# another derivative each record is scored as usual.
function _sum_groups(tree, groups::Tuple)
    T = _score_type(typeof(tree))
    T <: AbstractFloat || return _sum_groups_as(T, tree, groups)
    _takes_one_step(tree, groups) || return _follow_groups(tree, groups)
    return forward_differentiated(_score_groups, tree, Constant(groups))
end
# The step takes time for each number of the tree, 12 of them at once. With more
# than two lots, or with nothing to integrate over, Enzyme is faster without it.
_takes_one_step(tree, groups) =
    sizeof(typeof(tree)) <= 24 * sizeof(Float64) && !_all_seen(groups)
# Mooncake is faster with the step here too (see its extension).
_follow_groups(tree, groups) = _sum_each(tree, groups)
_all_seen(groups::Tuple) = false
_all_seen(groups::Tuple{Any}) = _has_exact_dates(eltype(only(groups).rows))
_has_exact_dates(::Type{R}) where {R <: NamedTuple} =
    !(:interval in fieldnames(R)) && !(Missing in fieldtypes(R))
_sum_groups_as(::Type{T}, tree, groups) where {T} = _sum_each(tree, groups)
function _score_groups(tree, groups)
    # The type is given, as what a group holds may only be known at run time.
    T = _score_type(typeof(tree))
    return convert(T, _sum_each(tree, groups))::T
end
# Nothing here starts from a zero: Enzyme's forward mode gives an error, or a
# wrong gradient without one, when a constant is added to the score.
_sum_each(tree, groups::Tuple{Any}) = _sum_group(tree, only(groups))
function _sum_each(tree, groups::Tuple)
    return _sum_group(tree, first(groups)) + _sum_each(tree, Base.tail(groups))
end
function _sum_group(tree, group)
    if group.windows !== nothing
        # Each on its own: Enzyme's forward mode fails on them held together.
        (; width, edges, upper, lower, counts) = group.windows
        return _chosen_again(
            _score_windows, _only_step(tree), width, edges, upper, lower, counts
        )
    end
    group.selected === nothing || return _sum_selected(tree, group)
    return _sum_counted(row -> logpdf(tree, row), group.rows, group.counts)
end
function _sum_selected(t::TruncatedTree{on}, group) where {on}
    E = Val(_flat_event_names(t.tree))
    records = _sum_counted(
        row -> _record_loglik(t.tree, E, row), group.rows, group.counts
    )
    selections = _sum_counted(group.selected.rows, group.selected.counts) do row
        _selection_logprob(t.tree, E, Val(on), row)
    end
    return records - selections
end
function _sum_counted(score::F, rows, counts) where {F}
    total = _n_times(counts[1], score(rows[1]))
    for i in 2:length(rows)
        total += _n_times(counts[i], score(rows[i]))
    end
    return total
end
# Without the product for a record that cannot happen, whose derivative would be
# zero times `-Inf`.
function _n_times(n, score)
    _break_value(score) == -Inf || return n * score
    # The chance of a selection is taken off, with a count below zero.
    return n < 0 ? -score : score
end
