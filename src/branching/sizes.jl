# --- branching with groups of a fixed size ------------------------------------
#
# A birth into a group happens with the chance that the place it takes is still
# free: the number not yet born into the group over its size. Each potential
# child meets that chance on its own, given who was born and when, so its chance
# of being born is that of its time weighted by what was left at that time.

_check_sizes(::Nothing, n) = nothing
function _check_sizes(sizes, n)
    sizes isa AbstractVector{<:Real} && length(sizes) == n &&
        all(s -> 0 < _break_value(s) < Inf, sizes) || throw(
        ArgumentError(
            "`sizes` is a vector of how many can be born into each of the " *
                "$n groups, each more than zero; got $sizes"
        )
    )
    return collect(float.(sizes))
end
_is_sized(b) = false
_is_sized(b::GroupedBranching) = b.sizes !== nothing

# The chance that a birth into a group of `size` finds a place after `born`.
_room(size, born::Int) =
    _break_value(size) > born ? (size - born) / size : zero(size)

# Zero where there is room, and otherwise impossible.
_log_any(room) = _break_value(room) > 0 ? zero(room) : oftype(room, -Inf)

# Whether a birth into group `g` finds no place. An ancestor always takes one.
_is_refused(rng, b, g, groups, from) = false
function _is_refused(rng, b::GroupedBranching, g, groups, from)
    _is_sized(b) || return false
    room = _room(b.sizes[g], count(==(g), groups))
    from == 0 || return rand(rng) >= room
    room > 0 || throw(
        ArgumentError(
            "group $g has a size of $(b.sizes[g]), and no place for " *
                "another ancestor"
        )
    )
    return false
end

# The rows in the order of birth, for a law with sizes.
_by_birth!(order, b, groups, individuals, index) = order
function _by_birth!(order, b::GroupedBranching, groups, individuals, index)
    _is_sized(b) || return order
    0 in groups && throw(
        ArgumentError(
            "a tree of a law with `sizes` needs the group of every " *
                "individual, as each takes a place in one"
        )
    )
    born = [_data_float(c.birth_time) for c in individuals]
    sort!(order; by = i -> born[i])
    latest = fill(NaN, length(b.laws))
    for i in order
        latest[groups[i]] == born[i] && index.parents[i] != 0 && throw(
            ArgumentError(
                "two births into group $(groups[i]) are at $(born[i]). With " *
                    "`sizes` which came first matters, so give times that " *
                    "differ"
            )
        )
        latest[groups[i]] = born[i]
    end
    return order
end

function _sized_logpdf(
        ::Type{T}, b, table, index, who, births::Val
    ) where {T}
    births isa Val{true} || _throw_not_births()
    (; laws, sizes) = b
    n, shares = length(laws), _group_shares(b)
    courses = zeros(T, n, _tree_size(table))
    _add_courses!(courses, T, laws, table, who, nothing, Val(1))
    total = _score_term(T, _seeds_logpdf(first(laws).seeds, table, index))
    # What each birth, in turn, takes from the chance of a birth into its group.
    taken, born = zeros(T, _tree_size(table)), zeros(Int, n)
    for k in 1:_tree_size(table)
        i = _in_order(who, k)
        g, p = _first_group(who, i), _parent(who, i)
        room = _score_term(T, _chosen_again(_room, sizes[g], born[g]))
        born[g] += 1
        taken[k] = room -
            _score_term(T, _chosen_again(_room, sizes[g], born[g]))
        from = p == 0 ? n + 1 : _first_group(who, p)
        total += courses[g, i] +
            _chosen_again(_log_chance_of, _score_term(T, shares[g, from]))
        # An ancestor always takes a place, if there is one.
        total += p == 0 ? _chosen_again(_log_any, room) :
            _chosen_again(_log_chance_of, room)
    end
    left = T[
        _score_term(T, _chosen_again(_room, sizes[g], born[g])) for g in 1:n
    ]
    for k in 1:_tree_size(table)
        i = _in_order(who, k)
        _is_followed(index, i) || continue
        total += _sized_children(
            T, laws[_first_group(who, i)], shares, taken, left, table, index,
            who, k, i
        )
    end
    return total
end
@noinline function _throw_not_births()
    throw(
        ArgumentError(
            "`branching` with `sizes` scores a record of births alone, " *
                "`observed = :births`, as a potential child that found no " *
                "place is not seen"
        )
    )
end

# The children of individual `i`, the `k`-th to be born. The chance that a
# potential child is born by the end is that with the places left at the end,
# and what each later birth took for the time before it.
@noinline function _sized_children(
        ::Type{T}, law, shares, taken, left, table, index, who, k::Int, i::Int
    ) where {T}
    child = _instantiate_at(law.child, _child_covariates(table, i))
    birth, own = _birth_law(child), _first_group(who, i)
    by_end = _score_term(T, _born_by(birth, _horizon(table, i)))
    chance = zero(T)
    for g in eachindex(left)
        chance += _score_term(T, shares[g, own] * left[g] * by_end)
    end
    for l in (k + 1):_tree_size(table)
        j = _in_order(who, l)
        share = shares[_first_group(who, j), own]
        age = _birth_time(table, j) - _birth_time(table, i)
        chance += _score_term(T, share * taken[l] * _born_by(birth, age))
    end
    n = _n_child_rows(index, i)
    total = _score_term(T, _thinned_count_logweight(law.offspring, n, chance))
    for c in 1:n
        t = _child_time(table, _child_row(index, i, c))
        total += _score_term(T, _safe_step_logpdf(birth, t))
    end
    return total
end
