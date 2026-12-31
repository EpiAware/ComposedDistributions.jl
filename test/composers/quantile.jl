# Numeric `Distributions.quantile` for the composers with no closed form.
#
# `Resolve` / `Compete` invert their own marginal `cdf` by bracketed bisection
# in `src/composers/one_of_quantile.jl` -- no solver, no extension -- and so
# does a `Sequential` chain, with the cdf of its total.

@testitem "Resolve/Compete quantile needs no solver stack" begin
    # A fresh subprocess, not a check in this (shared, single-process)
    # TestItemRunner session: another testitem's `using Optimization,
    # OptimizationOptimJL` leaves those loaded for the rest of the process
    # regardless of ordering, so only an isolated process can show that the
    # one_of quantile answers with nothing but ComposedDistributions and
    # Distributions present: the inversion must not reach for a solver.
    script = """
    using ComposedDistributions, Distributions
    r = resolve(:death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7))
    c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    s = sequential(:onset => Gamma(2.0, 1.0), :death => LogNormal(0.5, 0.4))
    for d in (r, c, s)
        q = quantile(d, 0.5)
        isfinite(q) || error("expected a finite quantile, got \$q")
        total = d === s ? observed_distribution(d) : d
        abs(cdf(total, q) - 0.5) < 1e-8 || error("quantile did not invert cdf")
    end
    isdefined(Main, :Optimization) && error("the solver stack was loaded")
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    @test success(cmd)
end

@testitem "Resolve quantile inverts cdf" begin
    using Distributions

    # Independent brute-force reference: plain bisection written out here, so
    # this checks the result rather than the package's own machinery agreeing
    # with itself. Gamma/LogNormal outcomes have unbounded support, so the
    # upper bracket is a wide moment-based window rather than `maximum(d)`
    # (which is `Inf`).
    function bisect_quantile(d, p::Real; tol = 1.0e-12)
        flo = float(minimum(d))
        fhi = float(mean(d) + 50 * std(d))
        for _ in 1:200
            (fhi - flo) < tol && break
            mid = (flo + fhi) / 2
            cdf(d, mid) < p ? (flo = mid) : (fhi = mid)
        end
        return (flo + fhi) / 2
    end

    r = resolve(
        :death => Gamma(1.5, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.3, disch = 0.7)
    )
    for p in (0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999)
        q = quantile(r, p)
        # The bisection resolves to floating-point precision, so both the
        # round trip and the agreement with the reference are pinned far
        # tighter than the 1e-3 the solver-backed inversion could hold.
        @test cdf(r, q) ≈ p atol = 1.0e-10
        @test q ≈ bisect_quantile(r, p) rtol = 1.0e-8
    end

    # Boundary shortcuts return the support ends exactly.
    @test quantile(r, 0.0) == minimum(r)
    @test quantile(r, 1.0) == maximum(r)
    @test_throws ArgumentError quantile(r, -0.1)
    @test_throws ArgumentError quantile(r, 1.1)
    @test_throws ArgumentError quantile(r, NaN)
end

@testitem "Compete quantile inverts cdf" begin
    using Distributions

    function bisect_quantile(d, p::Real; tol = 1.0e-12)
        flo = float(minimum(d))
        fhi = float(mean(d) + 50 * std(d))
        for _ in 1:200
            (fhi - flo) < tol && break
            mid = (flo + fhi) / 2
            cdf(d, mid) < p ? (flo = mid) : (fhi = mid)
        end
        return (flo + fhi) / 2
    end

    c = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 2.0))
    for p in (0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999)
        q = quantile(c, p)
        @test cdf(c, q) ≈ p atol = 1.0e-10
        @test q ≈ bisect_quantile(c, p) rtol = 1.0e-8
    end

    @test quantile(c, 0.0) == minimum(c)
    @test quantile(c, 1.0) == maximum(c)
    @test_throws ArgumentError quantile(c, -0.1)
    @test_throws ArgumentError quantile(c, 1.1)
    @test_throws ArgumentError quantile(c, NaN)
end

@testitem "quantile brackets a cause with no finite mean" begin
    using Distributions

    # `mean(Cauchy())` is `NaN` (no finite mean) and a shape<=1 `Pareto`'s is
    # `Inf`, so a mean-seeded solve would hand its optimiser a non-finite
    # starting point. The bracketed inversion never asks for a mean: it grows
    # a finite bracket from the support by doubling.
    r = resolve(
        :death => Cauchy(0.0, 1.0), :disch => Gamma(2.0, 1.5);
        share = (death = 0.5, disch = 0.5)
    )
    c = compete(:death => Cauchy(0.0, 1.0), :recover => Gamma(2.0, 1.5))
    heavy = compete(:heavy => Pareto(0.5, 1.0), :b => Gamma(3.0, 2.0))

    @test isnan(mean(Cauchy(0.0, 1.0)))
    @test !isfinite(mean(Pareto(0.5, 1.0)))

    for d in (r, c, heavy)
        # The support is doubly unbounded for the Cauchy nodes, so the
        # bracket has to be grown from the support.
        for p in (0.01, 0.1, 0.5, 0.9, 0.99)
            q = quantile(d, p)
            @test isfinite(q)
            @test cdf(d, q) ≈ p atol = 1.0e-9
        end
    end
end

@testitem "quantile: bounded support, defective node, monotonicity" begin
    using Distributions

    # A bounded support needs no bracket growth at all: both ends come
    # straight from the node.
    b = resolve(
        :a => Uniform(0.0, 1.0), :b => Uniform(0.5, 2.0);
        share = (a = 0.5, b = 0.5)
    )
    @test minimum(b) == 0.0
    @test maximum(b) == 2.0
    for p in (0.1, 0.5, 0.9)
        @test cdf(b, quantile(b, p)) ≈ p atol = 1.0e-10
    end

    # A defective race: each cause fires with probability 1/2 and never
    # otherwise, so the joint survival flattens at 1/4 and the marginal cdf
    # tops out at 3/4. Any `p` above that ceiling has no finite solution, and
    # the answer is the support ceiling rather than whatever the last bracket
    # point happened to be.
    struct HalfFiring <: ContinuousUnivariateDistribution end
    Base.minimum(::HalfFiring) = 0.0
    Base.maximum(::HalfFiring) = Inf
    Distributions.logccdf(::HalfFiring, t::Real) = t <= 0 ? 0.0 :
        log(0.5 + 0.5 * exp(-t))
    Distributions.ccdf(d::HalfFiring, t::Real) = exp(logccdf(d, t))
    Distributions.cdf(d::HalfFiring, t::Real) = -expm1(logccdf(d, t))

    defective = compete(:a => HalfFiring(), :b => HalfFiring())
    @test cdf(defective, 1.0e6) ≈ 0.75
    @test cdf(defective, quantile(defective, 0.5)) ≈ 0.5 atol = 1.0e-10
    @test quantile(defective, 0.9) == maximum(defective)

    # The inverse of a monotone cdf is monotone: a solver could return a
    # locally-converged point that breaks this, a bracketed root find cannot.
    c = compete(:death => Gamma(2.0, 3.0), :recover => LogNormal(0.5, 0.4))
    ps = 0.05:0.05:0.95
    qs = [quantile(c, p) for p in ps]
    @test issorted(qs)
    @test all(isfinite, qs)
end

@testitem "Sequential quantile: a leaf's own, or the inverse of the cdf" begin
    using Distributions

    # A one-step chain collapses to its bare leaf (`observed_distribution`
    # returns it unwrapped), so this is exact with no solver involved.
    one_step = sequential(:onset => Gamma(2.0, 1.0))
    @test quantile(one_step, 0.3) == quantile(Gamma(2.0, 1.0), 0.3)

    chain = sequential(
        :onset_admit => Gamma(2.0, 1.0),
        :admit_death => LogNormal(0.5, 0.4)
    )
    total = observed_distribution(chain)
    for p in (0.1, 0.5, 0.9)
        q = quantile(chain, p)
        @test cdf(total, q) ≈ p atol = 1.0e-12
    end
    @test quantile(chain, 0.0) == 0.0
    @test quantile(chain, 1.0) == Inf
end

@testitem "quantiles carry the derivative of the inverse cdf" begin
    using Distributions, ForwardDiff
    using ComposedDistributions: outcome_time

    race(a) = compete(:x => Gamma(a, 1.5), :y => LogNormal(1.0, 0.5))
    laws = (
        race, a -> outcome_time(race(a), :x),
        a -> resolve(
            :x => Gamma(a, 1.5), :y => Gamma(3.0); share = (x = 0.3, y = 0.7)
        ),
        a -> sequential(:x => Gamma(a, 1.5), :y => race(a)),
    )
    for law in laws
        q(θ) = quantile(law(θ[1]), θ[2])
        θ, h = [2.0, 0.4], 1.0e-5
        slopes = [
            (q(θ + e) - q(θ - e)) / 2h for e in ([h, 0.0], [0.0, h])
        ]
        @test ForwardDiff.gradient(q, θ) ≈ slopes rtol = 1.0e-5
    end
    # An end of the support does not move with the parameters here.
    @test ForwardDiff.derivative(a -> quantile(race(a), 0.0), 2.0) == 0.0
end

@testitem "Compete: window/panel breaks use a composite cause's quantile" begin
    using Distributions
    using Optimization, OptimizationOptimJL
    using ConvolvedDistributions: GaussLegendre, integrate

    # Same composite-cause fixture as the moment-fallback test in
    # composers.jl ("Compete: quadrature window survives a composite/heavy
    # cause"), which pins the *fallback* path's probs to 1e-6 against a
    # 65536-node reference. With the solver stack loaded here, `composite` (a
    # bare `Convolved`) answers `quantile`, so
    # `_component_quad_window`/`_cause_panel_breaks` take the quantile-ladder
    # branch instead of the `mean + 10*std` fallback that sibling test
    # exercises; the split stays at least as accurate.
    composite = observed_distribution(
        sequential(
            Gamma(2.0, 1.0),
            LogNormal(0.5, 0.4)
        )
    )
    bad = compete(:composite => composite, :b => Gamma(3.0, 2.0))

    # The composite cause answers quantile directly once the solver stack is
    # loaded (a MethodError without it), so the panel-break ladder does not
    # fall back to the moment-based window for it.
    @test isfinite(quantile(composite, 0.9999))

    p_quantile_path = probs(bad)

    function reference_probs(c, hi; n = 65536)
        rule = GaussLegendre(; n = n)
        names = ComposedDistributions.component_names(c)
        vals = ntuple(length(names)) do j
            integrate(
                rule,
                t -> exp(ComposedDistributions._hazard_cause_logpdf(c, j, t)),
                0.0, hi
            )
        end
        return NamedTuple{names}(vals)
    end
    ref = reference_probs(bad, ComposedDistributions._hazard_quad_window(bad))

    # The same 1e-6 tolerance the sibling non-solver test pins the moment-
    # window fallback's own accuracy to, against the same independent
    # reference: the quantile-driven path agrees with it for sanity.
    @test p_quantile_path.composite ≈ ref.composite atol = 1.0e-6
    @test p_quantile_path.b ≈ ref.b atol = 1.0e-6
end

@testitem "a quantile at a point mass" begin
    using ComposedDistributions, Distributions, ForwardDiff

    rest = Exponential(5.0)
    capped = censored(Gamma(2.0, 1.3); lower = 1.0, upper = 4.0)
    dies = resolve(:d => Dirac(2.0), :r => rest; share = (d = 0.5, r = 0.5))
    laws = (
        dies, compete(:d => Dirac(3.0), :r => rest),
        compete(:d => capped, :r => rest),
        resolve(:d => capped, :r => rest; share = (d = 0.6, r = 0.4)),
        resolve(
            :d => Poisson(3.0), :r => Poisson(6.0); share = (d = 0.4, r = 0.6)
        ),
        resolve(:d => Poisson(3.0), :r => rest; share = (d = 0.4, r = 0.6)),
        outcome_time(compete(:d => capped, :r => rest), :d),
        sequential(:a => capped, :b => rest),
    )
    for law in laws
        total = law isa ComposedDistributions.Sequential ?
            observed_distribution(law) : law
        # Levels just below and just above each jump, and between them.
        jumps = [
            cdf(total, t + s * 1.0e-9) for t in 0:10 for s in (-1, 1)
        ]
        levels = filter(
            p -> 0.001 < p < 0.999,
            [0.02:0.02:0.98; jumps .- 1.0e-4; jumps .+ 1.0e-4]
        )
        for p in levels
            q = quantile(law, p)
            # The smallest time by which the event has happened with
            # probability `p`.
            @test cdf(total, q + 1.0e-7) >= p - 1.0e-9
            @test cdf(total, q - 1.0e-7) <= p + 1.0e-9
        end
    end
    @test quantile(dies, 0.45) ≈ 2.0 rtol = 1.0e-14
    @test quantile(laws[3], 0.2) ≈ 1.0 rtol = 1.0e-14
    @test quantile(laws[3], 0.95) ≈ 4.0 rtol = 1.0e-14

    # The quantile there moves only with the point mass.
    at(θ) = quantile(
        resolve(
            :d => Dirac(θ[1]), :r => rest; share = (d = θ[2], r = 1 - θ[2])
        ), θ[3]
    )
    @test ForwardDiff.gradient(at, [2.0, 0.5, 0.45]) == [1.0, 0.0, 0.0]
    top(θ) = quantile(
        compete(
            :d => censored(Gamma(2.0, θ[1]); lower = 1.0, upper = θ[2]),
            :r => rest
        ), 0.95
    )
    @test ForwardDiff.gradient(top, [1.3, 4.0]) == [0.0, 1.0]
end
