@doc raw"""
    ComposedDistributionsMooncakeExt

Shields `_split_edge` (the flat-vector codec's `Symbol` path-splitter,
`unflatten`/`flatten`'s unconditional hot-path call) and the codec's
`DimensionMismatch`-throwing helpers (`_throw_unflatten_dimmismatch`,
`_throw_as_named_dimmismatch`, `_throw_logpdf_dimmismatch`) with
`@zero_derivative`, both forward and reverse. `_split_edge` calls
`Base.split`, which lowers to `findnext` over the `Symbol`'s string form; the
`DimensionMismatch` helpers interpolate their arguments into an error message
via `show`. Both
recurse into Base's UTF-8 string-indexing continuation machinery, for which
Mooncake's whole-program rule derivation has no rule (a `sub_ptr`
pointer-arithmetic intrinsic): `_split_edge` unconditionally, on every
`unflatten`/`flatten` call regardless of AD, and the message helpers only
when their guard branch throws, but Mooncake still derives a rule for every
reachable branch whether it is taken or not. `_split_edge`'s result never
carries a tangent (`Symbol` inputs and outputs), and the message helpers
always throw (a constant `Union{}` result), so a zero-derivative primitive
is sound for each.

The `LogExpFunctions.xlogy`/`xlog1py` Mooncake primitives (forward and reverse)
come from EpiAwareADTools' `EpiAwareADToolsLogExpFunctionsMooncakeExt`, not
this extension; this package's hard dependencies on EpiAwareADTools and
LogExpFunctions trigger it as soon as Mooncake loads. Hosting them there
avoids a duplicate registration clash with DistributionsInference, and they
are needed until Mooncake ships its own rule. The trigger this
package supplies is the non-centred `pool`, whose reconstruction can land a
stratum's shape on exactly `1.0`, where Mooncake's derived rule returns the
wrong gradient.
"""
module ComposedDistributionsMooncakeExt

using ComposedDistributions: _split_edge, _flat_event_names, _value_names,
    _check_flat_chain, _check_parallel_branches, Sequential, Parallel, Compete,
    _hazard_bounds, _hazard_panel_breaks, _hazard_starts, _has_edge,
    _hazard_marginal_bound, _law_scale, _is_steep,
    _cut_window, _panel_edges, _narrow_cuts, _own_points, _starts_as_power,
    _any_ends_as_power, _deep_quantile, _deep_start,
    _peak, _event_breaks, _event_days, _moving_points,
    _recorded_outcome, _recorded_outcomes, _recorded_times, _score_type,
    _settle, _data_term, _tree_index, _parent_events, _ParentEvents,
    _TreePaths, _read_paths, _stays, _last_stay, _stay_group, _stay_start,
    _stay_end, _seen_until, _group_at,
    _TreeGroups, _tree_groups, _first_group, _last_group, _parent, _in_order,
    _TreeTable, _TreeIndex, _ChildRows, _DataTable, _trees_as_data,
    _tree_size, _horizon, _course_group_size, _course_group_index,
    _course_group_record, _course_covariates,
    _child_covariates, _child_time, _obs_time, _is_followed, _outcome,
    _n_child_rows, _child_row, _seed_times, _CountTally, _family,
    _has_families, _folded_children, _birth_time, _event_breaks_after,
    _Family,
    _tally_size, _tally_count, _tally_times, _count_tally, _open_table,
    _rows_table,
    _elapsed_paths,
    AbstractOneOf, _follow_groups, _score_groups,
    _throw_unflatten_dimmismatch,
    _throw_as_named_dimmismatch,
    _throw_logpdf_dimmismatch, _count_cutoff, _points_end, _days_of,
    _is_resolved, _run_plan, _plan_gradient, _DatePlan
using Distributions: DiscreteUnivariateDistribution
using EpiAwareADTools: Constant, forward_differentiated
using Mooncake: Mooncake

# The codec's string-machinery shields (see the module docstring).
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_split_edge), Symbol}

# A race's quadrature window and panel breaks are points on the time axis
# chosen from its causes' quantiles and supports. They carry no derivative here;
# one that sits where a density jumps takes it back in `_follow_edge`.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_hazard_bounds), Compete,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_hazard_marginal_bound), Compete,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_hazard_starts), Compete,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_has_edge), Any, Any}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_days_of), Tuple, Compete, Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_hazard_panel_breaks), Compete, Float64, Float64,
}

# So are the panels of a windowed or hidden event, whose edges take a delay's
# derivative back in `_panel_nodes`.
for f in (
        _law_scale, _is_steep, _deep_quantile, _deep_start,
        _peak, _narrow_cuts, _event_breaks, _event_days,
    )
    @eval Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof($f), Any}
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_cut_window), Any, Any, Tuple,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_panel_edges), Any, Any, Tuple, Any, Bool,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_own_points), Any, Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_moving_points), Any, Any, Any, Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_starts_as_power), Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_any_ends_as_power), Any, Any,
}

# Where a transmission tree's count sum stops is chosen from the offspring
# law's quantile, like a node count; it carries no derivative.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_count_cutoff), DiscreteUnivariateDistribution,
}

# So is where a count that races a cause stops summing its masses.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_points_end), Any}

# Where a tree's rows are is an index.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_tree_index), Any, Any,
}
# Which events a tree's covariates are the times of is read from their names.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_parent_events), Any, Any,
}
Mooncake.tangent_type(::Type{_ParentEvents}) = Mooncake.NoTangent
# A tree's index holds only where its rows are, which carries no derivative.
Mooncake.tangent_type(::Type{_TreeIndex}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:_Family}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{_ChildRows}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{_CountTally}) = Mooncake.NoTangent
for f in (_is_followed, _outcome, _n_child_rows, _family, _folded_children)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _TreeIndex, Int,
    }
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_child_row), _TreeIndex, Int, Int,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_has_families), _TreeIndex,
}
# The groups of a tree's individuals are data.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_tree_groups), Any, Any, Any,
}
Mooncake.tangent_type(::Type{_TreeGroups}) = Mooncake.NoTangent
for f in (_parent, _in_order, _first_group)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _TreeGroups, Int,
    }
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_last_group), _TreeGroups, Int, Int,
}
# So is where they move.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_read_paths), Any, Any, Any,
}
Mooncake.tangent_type(::Type{_TreePaths}) = Mooncake.NoTangent
for f in (_stays, _last_stay, _stay_group, _stay_start, _seen_until)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _TreePaths, Int,
    }
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_stay_end), _TreePaths, Int, Int,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_group_at), _TreePaths, Int, Float64,
}
# Following grouped records takes Mooncake longer than one step for them all,
# whatever is in them.
Mooncake.@mooncake_overlay _follow_groups(tree, groups) =
    forward_differentiated(_score_groups, tree, Constant(groups))
# Where the panels past a time go only chooses where to look.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_event_breaks_after), Any, Float64,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_count_tally), Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_tally_size), _CountTally,
}
for f in (_tally_count, _tally_times)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _CountTally, Int,
    }
end

# The rows of a drawn tree, and a table read from them, are data, and the
# scorer reads such a table one number at a time through these. A table read
# from rows a user built is followed, so that a fitted time has its derivative.
const _RowsTable = _TreeTable{<:Any, <:Any, <:Any, true}
Mooncake.tangent_type(::Type{<:_DataTable}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:_RowsTable}) = Mooncake.NoTangent
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_rows_table), Any, Any, Any, Any, Any,
}
for f in (_tree_size, _obs_time)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(f), _RowsTable}
end
for f in (
        _horizon, _birth_time, _course_covariates, _child_covariates,
        _child_time,
    )
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _RowsTable, Int,
    }
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_course_group_size), _RowsTable, Val,
}
for f in (_course_group_index, _course_group_record)
    Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
        typeof(f), _RowsTable, Val, Int,
    }
end
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_seed_times), _RowsTable, _TreeIndex,
}

# Mooncake cannot follow a vector of rows with a field of type
# `Union{Missing, Float64}`, so a table a user built with one is an error.
@noinline function _throw_open_rows()
    throw(
        ArgumentError(
            "Mooncake cannot follow a tree whose rows a user built with a " *
                "time field that may be `missing`: for a tree that is data, " *
                "read it with `group_records`; for fitted times, keep them " *
                "in a field that is never `missing`"
        )
    )
end
Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{
    typeof(_open_table), Any, Any, Any, Any, Any,
}
Mooncake.rrule!!(::Mooncake.CoDual{typeof(_open_table)}, ::Vararg{Any, 5}) =
    _throw_open_rows()
Mooncake.frule!!(::Mooncake.Dual{typeof(_open_table)}, ::Vararg{Any, 5}) =
    _throw_open_rows()

# Mooncake cannot tell trees that are data from trees with a fitted time, so
# it refuses to follow `group_records`, which reads them as data.
@noinline function _throw_traced_group_records()
    throw(
        ArgumentError(
            "Mooncake cannot follow `group_records`, which reads the times " *
                "of trees as data: call it outside the differentiated " *
                "function, or score a tree with a fitted time with " *
                "`logpdf(b, tree)`"
        )
    )
end
Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{
    typeof(_trees_as_data), Any,
}
function Mooncake.rrule!!(
        ::Mooncake.CoDual{typeof(_trees_as_data)}, ::Mooncake.CoDual
    )
    return _throw_traced_group_records()
end
function Mooncake.frule!!(
        ::Mooncake.Dual{typeof(_trees_as_data)}, ::Mooncake.Dual
    )
    return _throw_traced_group_records()
end

# A tree's event and value names are built from its edge names with string
# work; they carry no derivative, and the record scorer reads them before it
# moves them into the type domain.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_flat_event_names), Union{Sequential, Parallel},
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_value_names), Union{Sequential, Parallel},
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_check_parallel_branches), Parallel, Symbol,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_check_flat_chain), Sequential,
}

# Which delays lie between two events is found by their names.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_elapsed_paths), Type, Symbol, Symbol,
}

# Which outcome a record saw is an index, and its checks build messages.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_recorded_outcome), AbstractOneOf, Tuple, NamedTuple,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_recorded_outcomes), AbstractOneOf, Tuple, Any,
}

# A number type is read off the types of the law and the record.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_score_type), Type}

# A record whose fields may be `missing`, alone or in a vector, is always data:
# Mooncake cannot build one from a parameter.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_settle), NamedTuple}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_data_term), Vararg}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_recorded_times), Type, Val, AbstractVector,
}

Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_throw_unflatten_dimmismatch), Any, Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_throw_as_named_dimmismatch), Any, Any,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_throw_logpdf_dimmismatch), Any, Any, Any,
}

# Whether a law is scored from a plan is read from its support.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_is_resolved), Any, Any,
}

# The score of a plan, whose gradient is worked out by `_plan_gradient`.
const _StepValues = Tuple{Vararg{Vector{Float64}}}
Mooncake.@is_primitive(
    Mooncake.DefaultCtx, Mooncake.ReverseMode,
    Tuple{typeof(_run_plan), _StepValues, _DatePlan}
)
function Mooncake.rrule!!(
        ::Mooncake.CoDual{typeof(_run_plan)},
        values::Mooncake.CoDual{<:_StepValues},
        plan::Mooncake.CoDual{_DatePlan}
    )
    total, slopes = _plan_gradient(
        Mooncake.primal(values), Mooncake.primal(plan)
    )
    back = Mooncake.tangent(values)
    no_change = Mooncake.zero_rdata(Mooncake.primal(plan))
    function run_plan_pullback(dy::Float64)
        foreach((b, slope) -> b .+= dy .* slope, back, slopes)
        return Mooncake.NoRData(), Mooncake.NoRData(), no_change
    end
    return Mooncake.zero_fcodual(total), run_plan_pullback
end

end # module
