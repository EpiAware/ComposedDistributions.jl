# `EpiAwareADTools.primal_distribution` on composed nodes and leaf wrappers:
# quadrature in ConvolvedDistributions (and so CensoredDistributions' primary
# censoring) evaluates on an AD-stripped copy, which the generic `params`
# rebuild cannot produce for a node or wrapper.

@testitem "primal_distribution: composed nodes and wrappers round-trip" begin
    using ComposedDistributions, Distributions
    using EpiAwareADTools: primal_distribution

    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => NoEvent())
    c = compete(:a => Gamma(2.0, 1.0), :b => LogNormal(0.5, 0.4))
    s = sequential(:x => Gamma(2.0, 1.0), :y => LogNormal(0.5, 0.4))
    p = parallel(:x => Gamma(2.0, 1.0), :y => r)
    u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 0.2))
    for d in (r, c, s, p, u, NoEvent())
        @test primal_distribution(d) == d
    end
end

@testitem "primal_distribution: strips dual numbers from a Resolve" begin
    using ComposedDistributions, Distributions, ForwardDiff
    using EpiAwareADTools: primal_distribution

    θ = ForwardDiff.Dual{Nothing}(2.0, 1.0)
    q = ForwardDiff.Dual{Nothing}(0.3, 1.0)
    r = resolve(:death => (Gamma(θ, 3.0), q), :recover => NoEvent())
    pr = primal_distribution(r)
    @test eltype(pr.branch_probs) === Float64
    @test params(pr.delays[1]) === (2.0, 3.0)
    @test pr == resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => NoEvent())
end

@testitem "primal_distribution: a primary-censored Resolve/Compete marginal" begin
    using ComposedDistributions, Distributions, CensoredDistributions
    using ForwardDiff

    # Value against direct quadrature of the primary window.
    r = resolve(:death => (Gamma(2.0, 3.0), 0.3), :recover => NoEvent())
    pc = primary_censored(r, Uniform(0.0, 1.0))
    x = 4.5
    window_mass = cdf(Gamma(2.0, 3.0), x) - cdf(Gamma(2.0, 3.0), x - 1.0)
    @test exp(logpdf(pc, x)) ≈ 0.3 * window_mass rtol = 1.0e-6

    # Gradients through the Resolve's delay parameter and branch probability
    # agree with central finite differences.
    f(θ) = logpdf(
        primary_censored(
            resolve(
                :death => (Gamma(θ[1], 3.0), θ[2]), :recover => NoEvent()
            ),
            Uniform(0.0, 1.0)
        ),
        x
    )
    θ0 = [2.0, 0.3]
    h = 1.0e-6
    fd = [
        (f(θ0 .+ h .* (1:2 .== i)) - f(θ0 .- h .* (1:2 .== i))) / (2h)
            for i in 1:2
    ]
    @test ForwardDiff.gradient(f, θ0) ≈ fd rtol = 1.0e-6

    g(θ) = logpdf(
        primary_censored(
            compete(:a => Gamma(θ[1], 1.0), :b => LogNormal(0.5, 0.4)),
            Uniform(0.0, 1.0)
        ),
        1.5
    )
    gd = (g([2.0 + h]) - g([2.0 - h])) / (2h)
    @test only(ForwardDiff.gradient(g, [2.0])) ≈ gd rtol = 1.0e-5
end
