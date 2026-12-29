# --- parent covariates --------------------------------------------------------

# Event times of an individual's course from its birth, keyed as its record is.
# A nested outcome record contributes the time of the outcome that occurred. A
# course that is a single delay is the event `course`. A step not seen, or not
# occurred, is `Inf`.
_course_times(::Nothing, ::Nothing) = NamedTuple()
function _course_times(law::Union{Sequential, Parallel}, draw::NamedTuple)
    names = _value_names(law)
    slots = map(n -> _open_or_time(getproperty(draw, n)), names)
    times, _, _ = _walk_times(+, +, law, slots, 0.0)
    return NamedTuple{names}(map(_slot_end, _tree_leaves(law), times))
end
# A step not seen, or that never happens, as `Inf`, which later steps add to.
_open_or_time(x::Real) = float(x)
_open_or_time(::Missing) = Inf
_open_or_time(x::NamedTuple) = _any_real(x) ? x : Inf
_any_real(x::NamedTuple) = any(v -> v isa Real, values(x))
# The time of a slot: that of the last event of the outcome that happened, and
# `Inf` for a chain that has not ended.
_slot_end(step, t::Real) = t
_slot_end(step, t::NamedTuple) =
    _has_ended(step, t) ? _occurred(values(t)) : Inf
function _course_times(law, draw::NamedTuple)
    return map(_slot_time, draw)
end
_course_times(law, draw::Real) = (course = float(draw),)
_course_times(law, ::Missing) = (course = Inf,)

_slot_time(x::Real) = float(x)
_slot_time(::Missing) = Inf
function _slot_time(x::NamedTuple)
    for v in values(x)
        v isa Real && return float(v)
    end
    return Inf
end

# The covariates for the parent `events` a tree reads, from its parent's course:
# `parent_<event>` is the time of that event from the origin of `tree`, `shift`
# after the parent's birth. One the course does not supply (an ancestor has no
# parent) is `Inf`: that event never happened.
function _covariates_at(events::NamedTuple, times::NamedTuple, shift)
    ks, vs = keys(times), values(times)
    return map(e -> _data_float(_time_of(ks, vs, e) - shift), events)
end

# The time of event `e`, or `Inf` when it is not among them, by recursion: a
# run-time name looked up in the NamedTuple itself boxes it.
_time_of(::Tuple{}, ::Tuple{}, e) = Inf
function _time_of(ks::Tuple, vs::Tuple, e)
    first(ks) === e && return first(vs)
    return _time_of(Base.tail(ks), Base.tail(vs), e)
end

# The events of a course that a child's trees can read, as `_course_times`
# names them.
_course_events(::Nothing) = ()
_course_events(law::Union{Sequential, Parallel}) = _value_names(law)
_course_events(law::AbstractOneOf) = component_names(law)
_course_events(law::Varying) = _course_events(law.reference)
_course_events(law) = (:course,)

# The parent's event that each covariate of a tree is the time of. The one place
# that says which covariates a child or a course can read, so that any other
# is an error and not an event that never happened.
_parent_events(::Nothing, course) = NamedTuple()
function _parent_events(tree, course)
    events = _course_events(course)
    names = Tuple(keys(required_covariates(tree)))
    return NamedTuple{names}(map(n -> _parent_event(n, events), names))
end
function _parent_event(name::Symbol, events)
    i = findfirst(e -> Symbol(:parent_, e) === name, events)
    i === nothing && _throw_not_parent(name, events)
    return events[i]
end
@noinline function _throw_not_parent(name, events)
    known = isempty(events) ? "none, as there is no course" :
        join(map(e -> repr(Symbol(:parent_, e)), events), ", ")
    throw(
        ArgumentError(
            "a child or a course of `branching` cannot read the covariate " *
                "$(repr(name)); it can read the times of its parent's " *
                "events: $known"
        )
    )
end

# The covariates of `tree` that it reads other than as a cut-off at the time
# they give, `varying(Dirac; ...)`. Before `obs_time` such a cut-off acts the
# same whether its event comes after `obs_time` or never, so it is exact to
# read an event not seen as one that never happens. Any other read is not.
function _open_reads(tree)
    acc = Symbol[]
    _open_reads!(acc, tree, false)
    return Tuple(unique(acc))
end
function _open_reads!(acc, d::Union{Sequential, Parallel}, wrapped)
    foreach(c -> _open_reads!(acc, c, wrapped), d.components)
    return nothing
end
function _open_reads!(acc, d::Choose, wrapped)
    push!(acc, d.selector)
    foreach(a -> _open_reads!(acc, a, wrapped), d.alternatives)
    return nothing
end
function _open_reads!(acc, c::AbstractOneOf, wrapped)
    foreach(d -> _open_reads!(acc, d, wrapped), c.delays)
    return nothing
end
function _open_reads!(acc, d::Varying, wrapped)
    (wrapped || d.f !== Distributions.Dirac) && push!(acc, d.covariate)
    return nothing
end
# A cut-off that is truncated or censored is no longer a plain cut-off.
_open_reads!(acc, d::Truncated, wrapped) =
    _open_reads!(acc, d.untruncated, true)
_open_reads!(acc, d::Distributions.Censored, wrapped) =
    _open_reads!(acc, d.uncensored, true)
_open_reads!(acc, d::Shared, wrapped) = _open_reads!(acc, d.dist, wrapped)
_open_reads!(acc, ::Any, wrapped) = nothing

# The covariates among `events` that `tree` reads openly.
_open_parent_reads(::Nothing, ::NamedTuple) = ()
function _open_parent_reads(tree, events::NamedTuple)
    isempty(events) && return ()
    return Tuple(n for n in _open_reads(tree) if haskey(events, n))
end

# Which events of an individual's course were not seen by `horizon` (the
# observation time from its birth), keyed as `_course_times` keys them. A
# step not seen hides the steps after it; an outcome of a race or a split is
# not seen only when none of its outcomes was.
function _unseen_events(law, course, horizon)
    unseen = map(isnan ∘ _break_value, _open_times(law, course))
    return isinf(horizon) ? map(_ -> false, unseen) : unseen
end
_open_times(::Nothing, ::Nothing) = NamedTuple()
function _open_times(law::Union{Sequential, Parallel}, draw::NamedTuple)
    names = _value_names(law)
    slots = map(n -> getproperty(draw, n), names)
    steps = map(_open_step, _tree_leaves(law), slots)
    times, _, _ = _walk_times(+, +, law, steps, 0.0)
    return NamedTuple{names}(times)
end
_open_times(law::Varying, draw::NamedTuple) =
    _open_times(law.reference, draw)
function _open_times(law::AbstractOneOf, draw::NamedTuple)
    slots = map(_open_slot, draw)
    _any_seen(component_names(law), draw) || return slots
    return map(t -> isnan(_break_value(t)) ? Inf : t, slots)
end
# Whether any outcome among `names` was seen; other fields, as `origin`, are
# not outcomes.
_any_seen(::Tuple{}, draw) = false
function _any_seen(names::Tuple, draw)
    n = first(names)
    seen = haskey(draw, n) && !isnan(_break_value(_open_slot(draw[n])))
    return seen || _any_seen(Base.tail(names), draw)
end
_open_times(law, draw::NamedTuple) = map(_open_slot, draw)
_open_times(law, draw::Real) = (course = float(draw),)
_open_times(law, ::Missing) = (course = NaN,)

# A step that has only begun, as a chain entered and not ended, is not seen.
_open_step(step, v) = _is_part_way(step, v) ? NaN : _open_slot(v)
# The time of a slot of a course record, or `NaN` when it was not seen.
_open_slot(x::Real) = float(x)
_open_slot(::Missing) = NaN
_open_slot(x::NamedTuple) = coalesce(_occurred(values(x)), NaN)

function _instantiate_at(tree, covs::NamedTuple)
    return isempty(covs) ? tree : instantiate(tree; covs...)
end
# An individual's course and one potential child of it, from the course of
# the parent, with the parent events the law found when it was built.
function _course_at(b, times::NamedTuple, shift)
    covs = _covariates_at(b.parent_events.course, times, shift)
    return _instantiate_at(b.course, covs)
end
function _child_at(b, times::NamedTuple, shift)
    return _instantiate_at(
        b.child, _covariates_at(b.parent_events.child, times, shift)
    )
end

# --- one potential child ------------------------------------------------------

# Draw a potential child's outcome and its time from the parent's birth.
# One that never happens is an outcome at `Inf`.
function _draw_child(rng::AbstractRNG, c::AbstractOneOf)
    outcome, time = rand(rng, c; outcome = true)
    return (outcome, time isa Missing ? Inf : time)
end
function _draw_child(rng::AbstractRNG, c)
    time = rand(rng, c)
    return (:birth, time isa Missing ? Inf : float(time))
end

# --- one individual's course --------------------------------------------------

_draw_course(::AbstractRNG, ::Nothing) = nothing
_draw_course(rng::AbstractRNG, law) = rand(rng, law)

# Hide the steps of a drawn course not seen by `horizon` (the observation time
# from the individual's birth).
_censor_course(::Nothing, ::Nothing, horizon) = nothing
function _censor_course(
        law::Union{Sequential, Parallel}, draw::NamedTuple, horizon
    )
    names = _value_names(law)
    slots = map(n -> _open_or_time(getproperty(draw, n)), names)
    times, _, _ = _walk_times(+, +, law, slots, 0.0)
    return map(
        (v, t) -> _hide_after(v, t, horizon), draw, NamedTuple{names}(times)
    )
end
_hide_after(v, t::Real, horizon) = t > horizon ? _hide(v) : v
_hide_after(v::NamedTuple, t::NamedTuple, horizon) =
    map((v, t) -> t === missing || t > horizon ? missing : v, v, t)
function _censor_course(law, draw::NamedTuple, horizon)
    return map(v -> _slot_time(v) > horizon ? _hide(v) : v, draw)
end
_censor_course(law, draw::Real, horizon) = draw > horizon ? missing : draw
_censor_course(law, ::Missing, horizon) = missing

_hide(::Real) = missing
_hide(::Missing) = missing
_hide(x::NamedTuple) = map(_ -> missing, x)
