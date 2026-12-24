# --- parent covariates --------------------------------------------------------

# Event times of an individual's course from its birth, keyed by step: a
# chain's step ends at the sum of the steps so far, every other node's step
# from the origin. A nested outcome record contributes the time of the outcome
# that occurred. A course that is a single delay is the event `course`. A step
# not seen, or not occurred, is `Inf`.
_course_times(::Nothing, ::Nothing) = NamedTuple()
function _course_times(law::Sequential, draw::NamedTuple)
    names = component_names(law)
    steps = map(n -> _slot_time(getproperty(draw, n)), names)
    return NamedTuple{names}(_cumulative(0.0, steps))
end
function _course_times(law, draw::NamedTuple)
    return map(_slot_time, draw)
end
_course_times(law, draw::Real) = (course = float(draw),)
_course_times(law, ::Missing) = (course = Inf,)

_cumulative(t, ::Tuple{}) = ()
function _cumulative(t, steps::Tuple)
    next = t + first(steps)
    return (next, _cumulative(next, Base.tail(steps))...)
end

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
_course_events(law::Sequential) = component_names(law)
_course_events(law::Parallel) = _value_names(law)
_course_events(law::AbstractOneOf) = component_names(law)
_course_events(law::Varying) = _course_events(law.reference)
_course_events(law) = (:course,)

# The parent's event that each covariate of a tree is the time of. The one place
# that says which covariates a child or a course can read, so that any other
# is an error and not an event that never happened.
_parent_events(::Nothing, events) = NamedTuple()
function _parent_events(tree, events)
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
# from the individual's birth): a chain hides every step from the first one
# that ends after it, any other node each step that ends after it.
_censor_course(::Nothing, ::Nothing, horizon) = nothing
function _censor_course(law::Sequential, draw::NamedTuple, horizon)
    times = _course_times(law, draw)
    cut = false
    vals = map(keys(draw), values(draw)) do n, v
        cut = cut || getproperty(times, n) > horizon
        return cut ? _hide(v) : v
    end
    return NamedTuple{keys(draw)}(vals)
end
function _censor_course(law, draw::NamedTuple, horizon)
    return map(v -> _slot_time(v) > horizon ? _hide(v) : v, draw)
end
_censor_course(law, draw::Real, horizon) = draw > horizon ? missing : draw
_censor_course(law, ::Missing, horizon) = missing

_hide(::Real) = missing
_hide(::Missing) = missing
_hide(x::NamedTuple) = map(_ -> missing, x)
