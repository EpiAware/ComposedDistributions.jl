# --- scoring a tree -----------------------------------------------------------

@doc """

    logpdf(b::Branching, tree)

The log-likelihood of an observed branching tree, right-censored at its
`obs_time`.

Each individual contributes its course, scored with the course tree
instantiated at its parent's course, and, when its children are known
(`n_children` not `missing`), the offspring term and one term per potential
child.
A potential child resolved by `obs_time` scores its outcome at its time; one
not resolved scores the probability that no outcome had happened by then.
A course step not seen by `obs_time` scores its survival, as for any Composed
record.
A parent's course event not seen enters its children's trees as `Inf`.

Individual ids can be any distinct values, and the rows can be in any order.
An individual's `n_children` is the number of its rows in `children`, or
`missing` when its children were not followed.
Then only its course is scored, and the individual says nothing about births.
An individual that was followed and had no potential children has
`n_children = 0`.
A tree that contradicts itself is an error: a birth time that its child row
does not give, an outcome the child does not have, or ancestors that `seeds`
does not allow.

# See also
- [`branching`](@ref)
"""
function logpdf(b::Branching, record::NamedTuple)
    T = _score_type(typeof(b))
    (; individuals, children, obs_time) = record
    fitted = _fitted(individuals, children, obs_time)
    fitted > 1 && throw(
        ArgumentError(
            "Enzyme cannot differentiate a fitted time in a branching " *
                "tree with runtime activity on; turn it off, or, if the tree " *
                "is data, build it outside the differentiated function"
        )
    )
    index = _tree_index(b, record)
    births = Val(_observed(record) === :births)
    # Two calls rather than one on either table, so that Enzyme knows whether
    # the table is data.
    score = iszero(fitted) ?
        _tree_logpdf(T, b, _data_table(b, record, index), index, births) :
        _tree_logpdf(T, b, _tree_table(b, record, index), index, births)
    return _score_term(T, score)
end

function _tree_logpdf(
        ::Type{T}, b::Branching, table, index, births::Val
    ) where {T}
    total = _score_term(T, _seeds_logpdf(b.seeds, table, index))
    for i in eachindex(table.birth)
        course = _instantiate_at(b.course, table.course_covariates[i])
        horizon = table.horizon[i]
        total += _course_logpdf(T, course, table.courses[i], horizon)
        index.followed[i] || continue
        child = _instantiate_at(b.child, table.child_covariates[i])
        total += _children_logpdf(
            T, b.offspring, child, table.times, index, i, horizon, births
        )
    end
    return total
end

# An individual's potential children: the offspring count and each child.
function _children_logpdf(
        ::Type{T}, offspring, child, times, index, i::Int, horizon,
        ::Val{false}
    ) where {T}
    rows = index.children[i]
    total = _score_term(T, logpdf(offspring, length(rows)))
    for j in rows
        term = _child_logpdf(child, index.outcomes[j], times[j], horizon)
        total += _score_term(T, term)
    end
    return total
end

# An individual's children when only births are seen: the density of each
# birth and the chance of its count of births by the tree's `obs_time`. With
# `n` potential children, each born by then with probability `p`, `m` labelled
# births have weight `n! / (n - m)!` and the rest none by then, so the count
# term is `Σ_n P(n) n! / (n - m)! (1 - p)^(n - m)`.
function _children_logpdf(
        ::Type{T}, offspring, child, times, index, i::Int, horizon,
        ::Val{true}
    ) where {T}
    rows = index.children[i]
    law = _birth_law(child)
    total = _score_term(
        T, _thinned_count_logweight(
            offspring, length(rows), _born_by(law, horizon)
        )
    )
    for j in rows
        total += _score_term(T, logpdf(law, times[j]))
    end
    return total
end
# The chance of having been born by `h`.
_born_by(law, h) = isinf(h) ? occurrence_probability(law) :
    cdf_ad_safe(law, h)

# An individual's course, or its survival to `obs_time` when none of it was
# seen.
function _course_logpdf(::Type{T}, law, course, horizon) where {T}
    law === nothing && return zero(T)
    course === missing && return _score_term(T, logccdf_ad_safe(law, horizon))
    return _score_term(T, logpdf(law, course))
end

# A potential child that had outcome `k` at `time` or, when `k` is zero, no
# outcome by `horizon`, each from its parent's birth.
function _child_logpdf(c::AbstractOneOf, k::Int, time, horizon)
    _is_nonterminal(c) && _nonterminal_marginal_error("logpdf")
    return _one_of_times_logpdf(c, k, 0.0, time, horizon)
end
function _child_logpdf(c, k::Int, time, horizon)
    return k == 0 ? logccdf_ad_safe(c, horizon) : logpdf(c, time)
end

# --- reading a tree's data ----------------------------------------------------
#
# A row's type is only known at run time, because a field not seen is
# `missing`. So the rows are read once, into columns whose types are known.

# The times of a tree: those of each individual, with what its trees read from
# the course of its parent and from its own, and the time of each potential
# child from its parent's birth. It is one pointer, which Enzyme can follow as
# constant.
mutable struct _TreeTable{C, P, K}
    const obs_time::Float64
    const birth::Vector{Float64}
    const horizon::Vector{Float64}
    const courses::Vector{C}
    const course_covariates::Vector{P}
    const child_covariates::Vector{K}
    const times::Vector{Float64}
end
function _tree_table(b::Branching, tree, index)
    events = b.parent_events
    return _tree_table(b.course, events.course, events.child, tree, index)
end
function _tree_table(
        law, course_events::NamedTuple, child_events::NamedTuple, tree, index
    )
    (; individuals, children, obs_time) = tree
    birth = Float64[_data_float(c.birth_time) for c in individuals]
    horizon = Float64[_data_float(obs_time - t) for t in birth]
    times = [_course_times(law, c.course) for c in individuals]
    course_covariates = map(eachindex(individuals)) do i
        k = index.parents[i]
        k == 0 ? _covariates_at(course_events, NamedTuple(), 0.0) :
            _covariates_at(course_events, times[k], birth[i] - birth[k])
    end
    return _TreeTable(
        _data_float(obs_time), birth, horizon,
        [_with_horizon(c.course, h) for (c, h) in zip(individuals, horizon)],
        course_covariates,
        [_covariates_at(child_events, t, 0.0) for t in times],
        Float64[_data_float(_slot_time(c.time)) for c in children]
    )
end
# The same for a tree that is data, which is how Enzyme is told so.
_data_table(b::Branching, tree, index) = _tree_table(b, tree, index)

_with_horizon(course, horizon) = course
_with_horizon(course::NamedTuple, horizon) =
    merge(course, (obs_time = horizon,))

# Each individual's child rows, as one vector and where each individual's
# rows start in it, so that a tree's index is a few vectors rather than one
# per individual. `rows[i]` is a view of individual `i`'s rows, in order.
struct _ChildRows
    rows::Vector{Int}
    starts::Vector{Int}
end
Base.getindex(c::_ChildRows, i::Int) =
    view(c.rows, c.starts[i]:(c.starts[i + 1] - 1))
function _child_rows(parent_rows::Vector{Int}, n::Int)
    starts = zeros(Int, n + 1)
    starts[1] = 1
    for i in parent_rows
        starts[i + 1] += 1
    end
    cumsum!(starts, starts)
    next = starts[1:n]
    rows = Vector{Int}(undef, length(parent_rows))
    for (j, i) in enumerate(parent_rows)
        rows[next[i]] = j
        next[i] += 1
    end
    return _ChildRows(rows, starts)
end


# Where each individual's parent is among the rows (`0` for an ancestor) and
# which rows of `children` are its own, whether its children were followed,
# and which outcome each potential child had (`0` for none seen). It is found
# once for the whole tree, which is checked on the way.
struct _TreeIndex
    parents::Vector{Int}
    children::_ChildRows
    followed::Vector{Bool}
    outcomes::Vector{Int}
end

function _tree_index(b::Branching, tree)
    (; individuals, children, obs_time) = tree
    row_of = _rows_by_id([c.id for c in individuals])
    parents = Int[
        c.parent isa Missing ? 0 :
            _row(row_of, c.parent, "the parent of individual ", c.id)
            for c in individuals
    ]
    parent_rows = Vector{Int}(undef, length(children))
    born_of = zeros(Int, length(individuals))
    for (j, c) in enumerate(children)
        i = _row(row_of, c.parent, "the parent of child row ", j)
        parent_rows[j] = i
        _check_child(b.child, c, individuals[i], obs_time)
        c.child isa Missing && continue
        child = _row(row_of, c.child, "the child of child row ", j)
        born_of[child] == 0 ||
            _throw_tree("individual $(c.child) was born of two child rows")
        born_of[child] = j
        _check_birth(individuals[child], parents[child], c, individuals[i], i)
    end
    mine = _child_rows(parent_rows, length(individuals))
    for (i, c) in enumerate(individuals)
        n, rows = c.n_children, length(mine[i])
        rows == (n isa Missing ? 0 : n) || _throw_tree(
            "individual $(c.id) has $rows child rows and `n_children` $n, " *
                "which is the number of its rows, or `missing` when its " *
                "children were not followed"
        )
        k = parents[i]
        k == 0 || born_of[i] > 0 || individuals[k].n_children isa Missing ||
            _throw_tree("no child row gives birth to individual $(c.id)")
    end
    ancestors = [c for (c, k) in zip(individuals, parents) if k == 0]
    _check_seeds(b.seeds, ancestors, obs_time)
    followed = Bool[!(c.n_children isa Missing) for c in individuals]
    names = _child_outcomes(b.child)
    outcomes = Int[
        something(findfirst(n -> n === c.outcome, names), 0) for c in children
    ]
    return _TreeIndex(parents, mine, followed, outcomes)
end

# The row of each individual by its id. Ids that number the rows are their own
# lookup, as in a tree from `rand`.
function _rows_by_id(ids)
    isequal(ids, eachindex(ids)) && return ids
    row_of = Dict{eltype(ids), Int}()
    for (i, id) in enumerate(ids)
        haskey(row_of, id) && _throw_tree("two individuals have the id $id")
        row_of[id] = i
    end
    return row_of
end
function _row(row_of, id, what, whose)::Int
    row = get(row_of, id, 0)
    row == 0 &&
        _throw_tree("$what$whose is $id, who is not among the individuals")
    return row
end

# Times are compared with room for the rounding of a sum.
_no_later(a, b) = _break_value(a) <= _break_value(b) + _time_slack(b)
_same_time(a, b) = _no_later(a, b) && _no_later(b, a)
_time_slack(t) = isfinite(_break_value(t)) ?
    1.0e-9 * max(1.0, abs(_break_value(t))) : 0.0

function _check_child(law, c, parent, obs_time)
    (c.time isa Missing) == (c.outcome isa Missing) || _throw_tree(
        "a child of individual $(c.parent) has a time or an outcome but not " *
            "both"
    )
    c.time isa Missing && return nothing
    c.outcome in _child_outcomes(law) || _throw_tree(
        "a child of individual $(c.parent) has outcome $(repr(c.outcome)); " *
            "the outcomes of a child are $(_child_outcomes(law))"
    )
    _no_later(parent.birth_time + c.time, obs_time) || _throw_tree(
        "a child of individual $(c.parent) is seen at " *
            "$(parent.birth_time + c.time), after obs_time $obs_time"
    )
    return nothing
end
_child_outcomes(law) = (:birth,)
_child_outcomes(law::AbstractOneOf) = component_names(law)

function _check_birth(child, row::Int, c, parent, i::Int)
    c.outcome === :birth || _throw_tree(
        "individual $(child.id) is the child of a row whose outcome is not " *
            "`:birth`"
    )
    row == i || _throw_tree(
        "individual $(child.id) has parent $(child.parent), and a child " *
            "row of individual $(parent.id) gives birth to it"
    )
    _same_time(child.birth_time, parent.birth_time + c.time) ||
        _throw_tree(
        "individual $(child.id) was born at $(child.birth_time), and its " *
            "child row says $(parent.birth_time + c.time)"
    )
    return nothing
end

# The ancestors the law allows: one, those at the given times, or any number
# for a gap law.
_check_seeds(::UnivariateDistribution, ancestors, obs_time) = nothing
function _check_seeds(::Nothing, ancestors, obs_time)
    length(ancestors) == 1 || _throw_tree(
        "it has $(length(ancestors)) ancestors (no parent), and " *
            "`branching` without `seeds` starts from one"
    )
    return nothing
end
function _check_seeds(seeds::AbstractVector, ancestors, obs_time)
    due = sort!([t for t in seeds if _no_later(t, obs_time)])
    seen = sort!([_break_value(c.birth_time) for c in ancestors])
    length(due) == length(seen) && all(map(_same_time, seen, due)) ||
        _throw_tree(
        "its ancestors are born at $seen, and `seeds` by obs_time are $due"
    )
    return nothing
end

@noinline function _throw_tree(what)
    throw(ArgumentError("the branching tree contradicts itself: $what"))
end

# The sub-law of a potential child's `:birth` outcome: its density is that of
# being born at `t`, and its cdf rises to the chance of ever being born.
_birth_law(c) = c
function _birth_law(c::AbstractOneOf)
    i = findfirst(==(:birth), component_names(c))
    i === nothing && throw(
        ArgumentError(
            "a branching child needs a `:birth` outcome; got " *
                "$(component_names(c))"
        )
    )
    return _outcome_sublaw(c, Val(i))
end

# `log Σ_n P(n) n! / (n - m)! q^(n - m)` with `q = 1 - p`: the offspring law's
# `m`-th factorial moment generating function at `q`.
function _thinned_count_logweight(
        offspring::Distributions.Poisson, m::Int, p
    )
    λ = mean(offspring)
    return m * log(λ) - λ * p
end
function _thinned_count_logweight(
        offspring::Distributions.NegativeBinomial, m::Int, p
    )
    r, s = params(offspring)
    rising = sum(k -> log(r + k), 0:(m - 1); init = zero(log(r)))
    return rising + m * log1p(-s) + r * log(s) -
        (r + m) * log(s + (1 - s) * p)
end
function _thinned_count_logweight(offspring, m::Int, p)
    logff = 0.0
    for k in 1:m
        logff += log(k)
    end
    acc = logpdf(offspring, m) + logff
    # With `p` at one, every potential child has been born, so there are `m`.
    p < 1 || return acc
    logq = log1p(-p)
    top = min(_count_cutoff(offspring), _last_count(offspring))
    n = m
    while n < _last_count(offspring)
        n += 1
        logff += log(n) - log(n - m)
        term = logpdf(offspring, n) + logff + (n - m) * logq
        acc = logaddexp(acc, term)
        n > top && _is_negligible(term, acc) && break
    end
    return acc
end
function _last_count(offspring)
    hi = maximum(offspring)
    return isfinite(hi) ? Int(hi) : typemax(Int)
end
_is_negligible(term, acc) = _break_value(term) < _break_value(acc) - 40

# A count past which the offspring law has little mass, before which the count
# sum does not stop. Like a quadrature node count, it is chosen from the
# parameters and carries no derivative.
function _count_cutoff(offspring)
    law = EpiAwareADTools.primal_distribution(offspring)
    return Int(_break_value(quantile(law, 1 - 1.0e-12)))
end

# The arrival term of the ancestors: none for a fixed start, and for a gap law
# the density of each gap from time 0 and the chance that no further ancestor
# had arrived by `obs_time`.
_seeds_logpdf(::Union{Nothing, AbstractVector}, table, index) = 0.0
function _seeds_logpdf(seeds::UnivariateDistribution, table, index)
    prev = 0.0
    total = 0.0
    for t in _seed_times(table.birth, index)
        total += logpdf(_gap_law(seeds, prev), t - prev)
        prev = t
    end
    gap = _gap_law(seeds, prev)
    return total + logccdf_ad_safe(gap, table.obs_time - prev)
end

# The birth times of the ancestors, in order.
function _seed_times(birth, index)
    return sort(birth[findall(iszero, index.parents)])
end
