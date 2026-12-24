# The birth kernel of a child that reads one event of its parent: the average
# of the child's kernel over the time `c` of that event.
#
#   k_l = ∫ tri_l(t) [ ∫ g(c) f(t | c) dc + q f(t | never) ] dt
#
# `f(t | c)` is the density of a birth at `t`, `g` the density of the event and
# `q` the chance that it never happens. `tri_l` spreads the start evenly over
# its lag. Every lag shares one set of times `c`, and causes that do not read
# the event are worked out once for each `t`.
#
# Run with `julia --project=test/ad prototypes/parent_average.jl`.

using ComposedDistributions, Distributions, LinearAlgebra
using ComposedDistributions: pdf_ad_safe, logccdf_ad_safe
import CensoredDistributions, ComposableRecurrences
using LoweredDistributions: lower, Expectation

# A cause of the child that reads the event: a map from its time to a law.
struct Reads{F}
    law::F
end

# Gauss-Legendre nodes and weights on [0, 1], with barycentric weights.
function legendre(n)
    e = eigen(SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i in 1:(n - 1)]))
    x = (e.values .+ 1) ./ 2
    β = [prod(1 / (x[j] - x[k]) for k in 1:n if k != j) for j in 1:n]
    return (; x, w = e.vectors[1, :] .^ 2, β)
end

# The breaks between panels of `c`, from plain parameter values.
function panel_breaks(g)
    qs = (0.002, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 0.9999, 1 - 1.0e-9)
    return [0.0; [quantile(g, q) for q in qs]]
end

part(name, d, t) =
    name === :birth ? pdf_ad_safe(d, t) : exp(logccdf_ad_safe(d, t))
# A birth at the event itself would need a term of its own.
part(name, d::Dirac, t) = d.value > t ? one(t + d.value) : zero(t + d.value)

# The product over the causes that do not read the event, and over those that
# do.
unread(::Tuple{}, ::Tuple{}, t) = 1.0
function unread(names, laws, t)
    d = first(laws)
    p = d isa Reads ? 1.0 : part(first(names), d, t)
    return p * unread(Base.tail(names), Base.tail(laws), t)
end
read_at(::Tuple{}, ::Tuple{}, c, t) = 1.0
function read_at(names, laws, c, t)
    d = first(laws)
    p = d isa Reads ? part(first(names), d.law(c), t) : 1.0
    return p * read_at(Base.tail(names), Base.tail(laws), c, t)
end

function parent_average(
        names, laws, g, lags, width; never = 0.0, breaks = panel_breaks(g),
        times = legendre(4), events = legendre(8)
    )
    n, panels = length(events.x), length(breaks) - 1
    node(p, i) = breaks[p] + (breaks[p + 1] - breaks[p]) * events.x[i]
    gs = [pdf_ad_safe(g, node(p, i)) for i in 1:n, p in 1:panels]
    T = promote_type(
        eltype(gs), typeof(unread(names, laws, 1.5)),
        typeof(read_at(names, laws, 1.0, 1.5))
    )
    kernel = zeros(T, lags)
    for j in 0:(lags - 1), a in eachindex(times.x)
        t = (j + times.x[a]) * width
        f = never > 0 ? never * read_at(names, laws, Inf, t) : zero(T)
        for p in 1:panels
            lo, hi = breaks[p], breaks[p + 1]
            if lo < t < hi
                # The child can change at `c = t`, so the panel is split there.
                for (from, to) in ((lo, t), (t, hi)), i in 1:n
                    c = from + (to - from) * events.x[i]
                    z = (c - lo) / (hi - lo)
                    f += (to - from) * events.w[i] * between(gs, p, z, events) *
                        read_at(names, laws, c, t)
                end
            else
                for i in 1:n
                    f += (hi - lo) * events.w[i] * gs[i, p] *
                        read_at(names, laws, node(p, i), t)
                end
            end
        end
        mass = f * unread(names, laws, t) * times.w[a] * width
        kernel[j + 1] += mass * (1 - times.x[a])
        j + 2 <= lags && (kernel[j + 2] += mass * times.x[a])
    end
    return kernel
end

# `g` between its nodes on panel `p`, by interpolation, as `g` can be costly.
function between(gs, p, z, rule)
    top, bottom = zero(eltype(gs)), 0.0
    for q in eachindex(rule.x)
        r = rule.β[q] / (z - rule.x[q])
        top += r * gs[q, p]
        bottom += r
    end
    return top / bottom
end

if abspath(PROGRAM_FILE) == @__FILE__
    # A child blocked at the event has the kernel of a race, which is exact.
    G = Gamma(2.0, 2.0)
    for event in (Gamma(3.0, 1.5), LogNormal(1.5, 0.5), Exponential(4.0))
        race = lower(
            compete(:birth => G, :blocked => event), Expectation;
            max_delay = 39, cutoff = nothing
        ).birth.kernel
        k = parent_average(
            (:birth, :blocked), (G, Reads(c -> Dirac(c))), event, 40, 1.0
        )
        println(event, ": largest error ", maximum(abs, k .- race))
    end
end
