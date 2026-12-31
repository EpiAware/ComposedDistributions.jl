@doc raw"""
    ADFixtures

Shared AD gradient scenarios and backend metadata for ComposedDistributions.
Used by `test/ad/runtests.jl`. One category:

`:marginal` covers the composed `logpdf` of a `Sequential` chain, a `Resolve`
mixture marginal (differentiating through a covariate share), a
`Compete` racing-hazard marginal (differentiating through the survival
product), a `Resolve` whose share simplex is uncertain
(differentiating through the stick-breaking reconstruction), a partially pooled
parameter (differentiating through the non-centred `exp(mu + tau*z)`
reconstruction), a `Choose` scored at a selected alternative (differentiating
through the picked branch's own `logpdf`), a `Censored` leaf
(differentiating through Distributions.jl's censored `logpdf`/`logcdf`), and two
`unflatten`/`update` codec scenarios scored with a hand-written likelihood (a
`shared` tag's gradient accumulation, and a `Truncated`-wrapped uncertain
leaf's wrapper registry).

Scenarios that differentiate the `to_logdensity`/`logdensity`
layer itself, including the `:latent` category, live in
DistributionsInference.jl with the rest of the inference layer. The two codec
scenarios live here: they test this package's own `unflatten`/`update`.

All scenarios run across the ForwardDiff / ReverseDiff / Enzyme / Mooncake
backend matrix. The reference is computed with `ForwardDiff` and matched by the
reverse backends to ~1e-6.
"""
module ADFixtures

# `__precompile__(false)` skips the precompile cache so the Mooncake / Enzyme
# load chain does not break the package build on CI.
__precompile__(false)

using ComposedDistributions
using ComposedDistributions: centred_pool_rows, event, group_records,
    pool_centred_logprior, pool, reconstruct, unflatten, update
using Distributions: Bernoulli, Dirac, Dirichlet, Exponential, Gamma, LogNormal,
    MixtureModel, NegativeBinomial, Normal, Poisson, Weibull, Uniform,
    cdf, logpdf, mean, probs, quantile, truncated, censored, var
using ConvolvedDistributions: convolved, product
using ModifiedDistributions: affine, gate
using Random: Xoshiro
using ADTypes: ADTypes, AutoForwardDiff, AutoReverseDiff, AutoMooncake,
    AutoMooncakeForward, AutoEnzyme
using DifferentiationInterface: DifferentiationInterface, Constant
import DifferentiationInterfaceTest as DIT
import ForwardDiff, ReverseDiff, Mooncake, Enzyme
const HOSPITAL_STAY = @events onset --> admit --> (home | (icu --> out))
# The lowering of a tree to ComposableRecurrences operators, with the default
# double interval censoring of each link.
using ComposableRecurrences: ComposableRecurrences
using LoweredDistributions: lower, Expectation
import CensoredDistributions

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios

# A closed group with every number fitted that passes its keywords on, as a
# user's model would. It is defined here rather than inside `scenarios`,
# where the call to a local function with keywords was dynamic and Enzyme
# refused it.
_forwarded_closed_group(θ; kwargs...) = ComposedDistributions.closed_group(
    Gamma(θ[1], θ[2]),
    sequential(
        :infectious => Gamma(θ[3], θ[4]), :recovered => Gamma(θ[5], θ[6]),
        :waned => Gamma(θ[7], θ[8])
    ), during(:infectious);
    returns = true, groups = [θ[9] θ[10]; θ[11] θ[12]],
    moves = [-θ[13] θ[14]; θ[13] -θ[14]], kwargs...
)

function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

@doc raw"""
    backends()

AD backends tested, as `(; name, backend)` named tuples. The `name` is what
`test/ad/scenarios.jl` selects by tag.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (
            name = "Mooncake reverse",
            backend = AutoMooncake(config = nothing),
        ),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
        (
            name = "Enzyme reverse",
            backend = AutoEnzyme(mode = Enzyme.Reverse),
        ),
        (
            name = "Enzyme forward",
            backend = AutoEnzyme(mode = Enzyme.Forward),
        ),
    ]
end

@doc raw"""
The scenarios the docs benchmark page times, one for each kind of tree. The
gradient tests run them all.
"""
function benchmark_scenario_names()
    return [
        "Sequential Gamma+LogNormal logpdf",
        "Resolve mixture marginal logpdf",
        "Compete racing-hazard marginal logpdf",
        "Choose selected-branch logpdf",
        "Parallel step-keyed record logpdf",
        "Chain event-time record, missing intermediate",
        "Branching transmission tree logpdf",
        "Censored leaf marginal logpdf",
    ]
end

"Scenario names broken on every backend."
broken_scenario_names() = String[]

"Per-backend broken scenario names (`Dict{String, Set{String}}`)."
function backend_broken_scenarios()
    return Dict{String, Set{String}}()
end

"Per-backend scenario names too unstable to run at all."
backend_skip_scenarios() = Dict{String, Set{String}}()

# A tree for each day, by a trend in one delay and a scale in the other that
# falls with the day. Both are a fitted number and a range of whole days, which
# Base makes from fractions when the number is a simple one, such as 0.05.
function trending_delays(θ)
    centres = θ[1] .+ θ[2] .* (1:12)
    spreads = (1:12) ./ θ[3]
    return sum(1:12) do day
        tree = sequential(
            :onset_admit => LogNormal(centres[day], 0.5),
            :admit_death => Gamma(2.0, spreads[day])
        )
        logpdf(tree, [2.5, 3.0])
    end
end

@doc raw"""
    scenarios(; with_reference::Bool = false, category::Symbol = :marginal)

The AD gradient scenarios. Each is a `DIT.Scenario{:gradient, :out}` whose
`res1` carries a ForwardDiff reference when `with_reference = true`. `category`
selects the group: `:marginal` is the only one, returning the composed-`logpdf`
and `unflatten`/`update` codec scenarios. Any other value throws.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    if category !== :marginal
        throw(
            ArgumentError(
                "unknown scenario category $(repr(category)); " *
                    "`:marginal` is the only category (the `:latent` group " *
                    "lives in DistributionsInference.jl)"
            )
        )
    end

    obs = [0.5, 1.2, 2.5, 3.8, 5.1]

    out = DIT.Scenario{:gradient, :out}[]

    function _push!(name, f, θ₀, contexts)
        # A local that shares its name with one of this function's is boxed, and
        # Enzyme then gives a zero gradient with no error.
        Core.Box in fieldtypes(typeof(f)) &&
            error("the scenario \"$name\" captures a reassigned variable")
        res1 = with_reference ? _reference(f, θ₀, contexts) : nothing
        prep_args = (; x = θ₀, contexts = contexts)
        return push!(
            out,
            res1 === nothing ?
                DIT.Scenario{:gradient, :out}(
                    f, θ₀, contexts...; prep_args = prep_args, name = name
                ) :
                DIT.Scenario{:gradient, :out}(
                    f, θ₀, contexts...;
                    res1 = res1, prep_args = prep_args, name = name
                )
        )
    end

    # Sequential chain: the composed value `logpdf` is a sum over the flat leaf
    # slices, so the gradient flows through each step's own `logpdf`. Score the
    # two-value vectors `[obs_i, 1.0]` (the second step held constant) so the
    # differentiated parameters land on the first (Gamma) step.
    # The vectors are built once, outside the objective: allocating them inside
    # `sum` crashes Enzyme forward in its GC (an Enzyme bug, not ours).
    step_values = permutedims(hcat(obs, ones(length(obs))))
    _push!(
        "Sequential Gamma+LogNormal logpdf",
        (θ, steps) -> sum(
            x -> logpdf(
                sequential(
                    :a => Gamma(θ[1], θ[2]),
                    :b => LogNormal(0.5, 0.4)
                ), x
            ), eachcol(steps)
        ),
        [2.0, 1.0], (Constant(step_values),)
    )

    # Resolve mixture marginal: the share is a covariate quantity
    # (`θ[3]`), so the gradient must flow through the AD-safe `_one_of_logmix`
    # reduction (not `float.(share)`). The two delays' shapes and the
    # share are all differentiated.
    _push!(
        "Resolve mixture marginal logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                resolve(
                    :death => Gamma(θ[1], 1.0), :disch => Gamma(θ[2], 1.5);
                    share = (death = θ[3], disch = 1 - θ[3])
                ), x
            ), obs
        ),
        [1.5, 2.0, 0.3], (Constant(obs),)
    )

    # Defective Resolve marginal: a no-event branch makes the scalar density a
    # sub-density, so the gradient reaches the occurring branch's shape and the
    # occurrence probability through the same `_one_of_logmix` reduction.
    _push!(
        "Resolve defective marginal logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                resolve(
                    :death => Gamma(θ[1], 1.0), :none => no_event();
                    share = (; death = θ[2])
                ), x
            ), obs
        ),
        [1.5, 0.3], (Constant(obs),)
    )

    # A chain with a step that may never fire collapses to a defective
    # convolved total, whose cdf carries the step's occurrence probability.
    _push!(
        "Sequential defective collapse cdf",
        (θ, x) -> cdf(
            observed_distribution(
                sequential(
                    :a => LogNormal(0.5, 0.4),
                    :b => resolve(
                        :fire => Gamma(θ[1], 1.0), :none => no_event();
                        share = (; fire = θ[2])
                    )
                )
            ), x
        ),
        [2.0, 0.7], (Constant(4.0),)
    )

    # A transmission tree observed to day 4: offspring, case course and
    # contact terms, with the parent's isolation blocking its contacts
    # through a `parent_isolation` covariate. The tree is data.
    transmission_tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 3, open = false,
                course = (onset = 1.0, isolation = 2.0),
            ),
            (
                id = 2, parent = 1, generation = 1, birth_time = 2.0,
                n_children = 1, open = true,
                course = (onset = 1.5, isolation = missing),
            ),
            (
                id = 3, parent = 1, generation = 1, birth_time = 2.5,
                n_children = 0, open = false,
                course = (onset = missing, isolation = missing),
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
            (parent = 1, child = 3, outcome = :birth, time = 2.5),
            (parent = 1, child = missing, outcome = :isolate, time = 3.0),
            (
                parent = 2, child = missing, outcome = missing,
                time = missing,
            ),
        ],
        obs_time = 4.0,
    )
    _push!(
        "Branching transmission tree logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson(θ[1]),
                sequential(
                    :onset => LogNormal(θ[3], 0.5),
                    :isolation => Exponential(2.0)
                ),
                compete(
                    :birth => Exponential(θ[2]),
                    :isolate => varying(
                        Dirac; covariate = :parent_isolation,
                        reference = Dirac(Inf)
                    )
                )
            ), tree
        ),
        [3.0, 5.0, 1.5], (Constant(transmission_tree),)
    )

    # An outbreak seen to its end, so with an infinite follow-up.
    ended = (; open = false, course = (onset = 1.0, isolation = 2.0))
    finished_tree = (
        individuals = [
            (;
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 2, ended...,
            ),
            (;
                id = 2, parent = 1, generation = 1, birth_time = 1.7,
                n_children = 0, ended...,
            ),
            (;
                id = 3, parent = 1, generation = 1, birth_time = 2.4,
                n_children = 0, ended...,
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 1.7),
            (parent = 1, child = 3, outcome = :birth, time = 2.4),
        ],
        obs_time = Inf,
    )
    _push!(
        "Branching tree of a finished outbreak logpdf",
        (θ, tree) -> begin
            stay = sequential(
                :onset => LogNormal(θ[1], 0.5), :isolation => Exponential(θ[2])
            )
            leaving = compete(
                :birth => Exponential(θ[3]), :cured => Gamma(2.0, 4.0)
            )
            return logpdf(branching(Poisson(2.0), stay, leaving), tree) +
                logpdf(branching(Poisson(2.0), stay, Exponential(θ[3])), tree)
        end,
        [1.5, 2.0, 5.0], (Constant(finished_tree),)
    )

    # The same outbreak when only infections are seen: each case's count of
    # infections by day 4 is scored through the negative binomial's factorial
    # moment generating function, at the share of contacts the isolation
    # blocker lets infect by then.
    infections_tree = (
        individuals = map(transmission_tree.individuals, (2, 0, 0)) do c, n
            merge(c, (n_children = n,))
        end,
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 2.0),
            (parent = 1, child = 3, outcome = :birth, time = 2.5),
        ],
        obs_time = 4.0, observed = :births,
    )
    # A course that ends in a race, seen and not yet seen.
    ended_case(id, parent, time, onset, out, n) = (;
        id, parent, generation = id - 1, birth_time = time,
        n_children = n, open = false, course = (; onset, out),
    )
    ended_tree = (
        individuals = [
            ended_case(
                1, missing, 0.0, 2.0, (death = missing, recover = 3.0), 1
            ),
            ended_case(
                2, 1, 4.0, 1.5, (death = missing, recover = missing), 0
            ),
        ],
        children = [
            (parent = 1, child = 2, outcome = :birth, time = 4.0),
        ],
        obs_time = 9.0,
    )
    _push!(
        "Branching tree whose courses end in a race logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson(1.5), sequential(
                    :onset => LogNormal(θ[1], 0.5), :out => compete(
                        :death => Gamma(3.0, θ[2]), :recover => Gamma(2.0, θ[3])
                    )
                ), Exponential(θ[4])
            ), tree
        ),
        [1.5, 3.0, 2.0, 5.0], (Constant(ended_tree),)
    )
    _push!(
        "Branching infections-only tree logpdf",
        (θ, tree) -> logpdf(
            branching(
                NegativeBinomial(θ[1], 0.4),
                sequential(
                    :onset => LogNormal(1.5, 0.5),
                    :isolation => Exponential(2.0)
                ),
                compete(
                    :birth => Exponential(θ[2]),
                    :isolate => varying(
                        Dirac; covariate = :parent_isolation,
                        reference = Dirac(Inf)
                    )
                )
            ), tree
        ),
        [2.0, 5.0], (Constant(infections_tree),)
    )

    # Groups whose numbers, chances and delays are fitted, with a third of the
    # individuals in a group that is not known.
    mixed_law(θ) = branching(
        R -> NegativeBinomial(θ[1], θ[1] / (θ[1] + R)),
        [Gamma(2.0, θ[2] * g) for g in 1:2],
        [Gamma(2.0, θ[3] + g) for g in 1:2];
        groups = [θ[4] θ[5]; 0.4 0.7], start = [θ[6], 1 - θ[6]]
    )
    mixed_at = [0.8, 1.0, 2.0, 1.0, 0.3, 0.6]
    # The first drawn tree that is not a few cases alone.
    mixed_tree = first(
        tree for tree in (
                rand(Xoshiro(s), mixed_law(mixed_at); max_individuals = 15)
                for s in 1:100
            ) if length(tree.individuals) >= 10
    )
    hidden_tree = merge(
        mixed_tree, (
            individuals = ComposedDistributions._DataTable(
                [
                    i % 3 == 0 ? merge(c, (group = missing,)) : c
                        for (i, c) in enumerate(mixed_tree.individuals)
                ]
            ),
        )
    )
    _push!(
        "Branching with groups logpdf",
        (θ, tree) -> logpdf(mixed_law(θ), tree), mixed_at,
        (Constant(hidden_tree),)
    )
    # Groups by name: stays that go back to where they were, with fitted chances
    # and delays. The chances from the ward add up to just over one here, by
    # rounding.
    loop_at = [3.0, 2.0, 0.399998, 0.2]
    loop_law(θ) = branching(
        Bernoulli, (ward = Gamma(2.0, θ[1]), icu = Gamma(3.0, θ[2]));
        groups = (
            ward = (icu = θ[3], home = 0.9 - θ[3], died = 0.1),
            icu = (ward = 1 - θ[4], died = θ[4]),
        ), start = :ward
    )
    _push!(
        "Branching with groups by name logpdf",
        (θ, tree) -> logpdf(loop_law(θ), tree), loop_at,
        (
            Constant(
                first(
                    tree for tree in (
                            rand(Xoshiro(s), loop_law(loop_at))
                            for s in 1:100
                        ) if length(tree.individuals) >= 5
                )
            ),
        )
    )
    # A cause that cannot happen before a fitted time: a race that starts at a
    # date not seen, and the time to any outcome before then.
    late_cause(θ) = Gamma(2.0, θ[1]) + θ[2]
    _push!(
        "Compete after a hidden date, a shifted cause, logpdf",
        θ -> logpdf(
            sequential(
                :a_b => LogNormal(θ[3], 0.6),
                :o => compete(:x => late_cause(θ), :y => Gamma(2.0, 2.5))
            ), (a = 0.0, b = missing, x = 4.0, y = missing)
        ), [1.2, 0.5, 0.5], ()
    )
    _push!(
        "Any outcome before a shifted one can happen, logpdf",
        θ -> logpdf(
            compete(:x => late_cause(θ), :y => Gamma(2.0, θ[3])), 0.3
        ) + logpdf(
            resolve(
                :x => late_cause(θ), :y => Gamma(2.0, θ[3]);
                share = (; x = θ[4])
            ), 0.3
        ), [1.2, 0.5, 2.5, 0.3], ()
    )

    # A law for each group: two families of offspring, and delays of their own.
    _push!(
        "Branching with groups, a law for each, logpdf",
        (θ, tree) -> logpdf(
            branching(
                (
                    NegativeBinomial(θ[1], θ[1] / (θ[1] + θ[2])),
                    Poisson(θ[3]),
                ), [Gamma(2.0, θ[4]), Gamma(2.0, 2.0)],
                [Gamma(2.0, 2.5), Gamma(θ[5], 2.0)];
                groups = [0.7 0.3; 0.3 0.7], start = [0.6, 0.4]
            ), tree
        ),
        [0.8, 1.2, 0.9, 1.5, 2.0], (Constant(hidden_tree),)
    )
    # The other numbers of the laws and the matrix are fixed.
    _push!(
        "Branching with groups, some fixed, logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson,
                [Gamma(2.0, 1.5), Gamma(2.0, θ[1])], Gamma(2.0, 2.5);
                groups = [1.0 θ[2]; 0.4 0.7], start = [0.6, 0.4]
            ), tree
        ),
        [2.0, 0.3], (Constant(hidden_tree),)
    )
    # A child whose timing, or whose outcomes, come from a function of its
    # parent's course, in a tree where every course was seen.
    follows(θ) = varying(
        onset -> Normal(onset + θ[3], θ[4]); covariate = :parent_course
    )
    follows_in_groups(θ) = branching(
        Poisson, LogNormal(θ[1], θ[2]), follows(θ);
        groups = [θ[5] 0.3; 0.4 0.7], start = 1
    )
    stops_after(θ) = branching(
        Poisson(1.2), LogNormal(θ[1], θ[2]), varying(
            onset -> compete(
                :birth => Gamma(2.0, θ[3]),
                :stop => Exponential(θ[4] + min(onset, 20.0))
            ); covariate = :parent_course
        )
    )
    # The first drawn tree of 8 to 15 individuals.
    drawn_from(law) = first(
        tree for tree in (
                rand(Xoshiro(s), law; max_time = 200.0) for s in 1:500
            ) if 8 <= length(tree.individuals) <= 15
    )
    follows_at, stops_at = [1.0, 0.5, 0.2, 1.5, 0.6], [1.0, 0.5, 1.5, 2.0]
    _push!(
        "Branching with groups, timing from the onset, logpdf",
        (θ, tree) -> logpdf(follows_in_groups(θ), tree), follows_at,
        (Constant(drawn_from(follows_in_groups(follows_at))),)
    )
    _push!(
        "Branching with a race from a function of the onset logpdf",
        (θ, tree) -> logpdf(stops_after(θ), tree), stops_at,
        (Constant(drawn_from(stops_after(stops_at))),)
    )
    # Fitted numbers as leaves: a cut-off that a delay races, first and last
    # among the causes, and values read back from a tree.
    _push!(
        "Plain numbers as leaves logpdf",
        (θ, obs) -> begin
            early = compete(:stop => θ[1], :event => Gamma(θ[2], 1.5))
            late = compete(:event => Gamma(θ[2], 1.5), :stop => θ[3])
            parts = compose(
                (level = θ[1], gap = Gamma(θ[2], 1.0), spread = θ[3])
            )
            level, spread = event(parts, :level), event(parts, :spread)
            return log(probs(early).event) + log(probs(late).event) +
                sum(x -> logpdf(Normal(level.value, spread.value), x), obs) +
                logpdf(event(parts, :gap), obs[1])
        end, [2.5, 2.0, 4.0], (Constant([3.0, 4.5, 6.0]),)
    )
    # The second group infects nobody in the first, which one of a missing group
    # did, so that person was in the first.
    barred_row(id, parent, birth_time, n_children, group) = (;
        id, parent, birth_time, course = missing, n_children, group,
    )
    barred_tree = (;
        individuals = [
            barred_row(1, missing, 0.0, 1, 1),
            barred_row(2, 1, 3.0, 1, missing), barred_row(3, 2, 5.0, 0, 1),
        ],
        children = [
            (; parent = 1, child = 2, outcome = :birth, time = 3.0),
            (; parent = 2, child = 3, outcome = :birth, time = 2.0),
        ],
        obs_time = Inf,
    )
    _push!(
        "Branching with groups, one barred, logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson, Gamma(2.0, θ[3]);
                groups = [exp(θ[1]) 0.0; 0.4 exp(θ[2])]
            ), tree
        ), [0.1, 0.2, 2.5], (Constant(barred_tree),)
    )
    _push!(
        "Branching with groups read once logpdf, births",
        (θ, groups) -> logpdf(mixed_law(θ), groups), mixed_at,
        (
            Constant(
                group_records(
                    mixed_law(mixed_at), [
                        rand(
                            Xoshiro(s), mixed_law(mixed_at);
                            max_individuals = 12, observed = :births
                        ) for s in 1:6
                    ]
                )
            ),
        )
    )

    # Groups that individuals move between, with every rate fitted: a whole
    # tree, whose totals differ, and births alone.
    moving_rates(θ) = [-θ[1] θ[2]; θ[1] -θ[2]]
    moving_law(θ) = branching(
        R -> NegativeBinomial(0.7, 0.7 / (0.7 + R)), Gamma(θ[3], 1.5),
        compete(:birth => Gamma(2.0, θ[4]), :stop => Gamma(3.0, 2.0));
        groups = [θ[5] θ[6]; 0.5 0.3], moves = moving_rates(θ)
    )
    moving_at = [0.3, 0.1, 2.0, 1.8, 1.0, 0.2]
    _push!(
        "Branching with moves logpdf",
        (θ, tree) -> logpdf(moving_law(θ), tree), moving_at,
        (
            Constant(
                rand(Xoshiro(2), moving_law(moving_at); max_generations = 2)
            ),
        )
    )
    # A group that infects nobody, which someone is in for life, in each kind of
    # record.
    quiet(offspring, θ) = branching(
        offspring, Gamma(θ[3], 1.5),
        compete(:birth => Gamma(2.0, θ[4]), :stop => Gamma(3.0, 2.0));
        groups = [θ[5] 0.0; θ[6] 0.0], moves = moving_rates(θ),
        start = [0.6, 0.4]
    )
    uneven(R) = NegativeBinomial(0.7, 0.7 / (0.7 + R))
    quiet_at = [0.3, 0.001, 2.0, 1.8, 1.2, 0.8]
    function stays(law; draw...)
        trees = (rand(Xoshiro(s), law; draw...) for s in 1:500)
        return first(
            t for t in trees if 4 <= length(t.individuals) <= 12 &&
                any(c -> c.group == 2 && isempty(c.moves), t.individuals)
        )
    end
    quiet_trees = (
        stays(quiet(uneven, quiet_at); max_generations = 2),
        stays(
            quiet(uneven, quiet_at); max_generations = 2, observed = :births
        ),
        stays(quiet(Poisson, quiet_at); max_time = 9.0, observed = :births),
        stays(quiet(Poisson, quiet_at); max_generations = 2),
    )
    _push!(
        "Branching with moves, a group that infects nobody, logpdf",
        (θ, trees) -> logpdf(quiet(uneven, θ), trees[1]) +
            logpdf(quiet(uneven, θ), trees[2]) +
            logpdf(quiet(Poisson, θ), trees[3]) +
            logpdf(quiet(Poisson, θ), trees[4]),
        quiet_at, (Constant(quiet_trees),)
    )
    # The same with nobody moving.
    quiet_still(offspring, θ) = branching(
        offspring, Gamma(θ[1], 1.5), Gamma(2.0, θ[2]);
        groups = [θ[3] 0.0; θ[4] 0.0], start = [0.6, 0.4]
    )
    still_row(id, parent, birth_time, n_children, group) =
        (; id, parent, birth_time, n_children, course = 1.0, group)
    still_tree = (;
        individuals = [
            still_row(1, missing, 0.0, 1, 1), still_row(2, 1, 3.0, 0, 2),
        ],
        children = [(parent = 1, child = 2, outcome = :birth, time = 3.0)],
        obs_time = 9.0,
    )
    still_births = merge(still_tree, (observed = :births,))
    _push!(
        "Branching with groups, one that infects nobody, logpdf",
        (θ, tree, births) -> logpdf(quiet_still(uneven, θ), tree) +
            logpdf(quiet_still(uneven, θ), births) +
            logpdf(quiet_still(Poisson, θ), tree) +
            logpdf(quiet_still(Poisson, θ), births),
        [2.0, 1.8, 1.2, 0.8], (Constant(still_tree), Constant(still_births))
    )
    # Totals that are alike at this point and not elsewhere.
    alike_at = [0.3, 0.1, 2.0, 1.8, 1.0, 1.2]
    _push!(
        "Branching with moves, totals alike at first, logpdf",
        (θ, tree) -> logpdf(moving_law(θ), tree), alike_at,
        (
            Constant(
                rand(Xoshiro(2), moving_law(alike_at); max_generations = 2)
            ),
        )
    )
    # A law for each group, where a step of the course has the law of the group
    # it starts in.
    moving_laws(θ) = branching(
        NegativeBinomial(0.7, θ[5]), [
            sequential(:onset => Gamma(2.0, θ[1]), :report => Gamma(m, θ[2]))
                for m in (1.0, 3.0)
        ], [Gamma(2.0, θ[3]), Gamma(3.0, θ[4])];
        groups = [θ[6] 0.3; 1 - θ[6] 0.7], moves = [-0.3 0.1; 0.3 -0.1]
    )
    moving_laws_at = [1.5, 1.0, 2.0, 1.0, 0.35, 0.6]
    _push!(
        "Branching with moves, a law for each, logpdf",
        (θ, tree) -> logpdf(moving_laws(θ), tree), moving_laws_at,
        (
            Constant(
                first(
                    t for t in (
                            rand(
                                Xoshiro(s), moving_laws(moving_laws_at);
                                max_time = 12.0
                            )
                            for s in 1:500
                        ) if 8 <= length(t.individuals) <= 15
                )
            ),
        )
    )
    # Groups that run out.
    closing(θ) = branching(
        R -> NegativeBinomial(θ[1], θ[1] / (θ[1] + R)), Gamma(θ[2], 1.5),
        compete(:birth => Gamma(2.0, θ[3]), :stop => Gamma(3.0, 2.0));
        groups = [θ[4] θ[5]; 0.9 1.4], sizes = [θ[6], 8.0]
    )
    closing_at = [0.7, 2.0, 1.8, 1.5, 0.8, 6.5]
    _push!(
        "Branching with groups of a fixed size logpdf",
        (θ, tree) -> logpdf(closing(θ), tree), closing_at,
        (
            Constant(
                first(
                    t for t in (
                            rand(
                                Xoshiro(s), closing(closing_at);
                                max_time = 12.0
                            )
                            for s in 1:500
                        ) if 8 <= length(t.individuals)
                )
            ),
        )
    )
    # Births while a parent is in one step of its course, which a race ends,
    # and the same with groups that run out.
    lasting(θ) = branching(
        Poisson(θ[1]), sequential(
            :infectious => Gamma(2.0, θ[2]),
            :leave => compete(
                :hospital => Gamma(2.0, θ[4]), :well => Gamma(θ[3], 1.6)
            )
        ), during(:infectious)
    )
    lasting_groups(θ) = branching(
        Poisson, sequential(:well => Gamma(θ[2], 1.5)), during(:birth);
        groups = [θ[1] θ[3]; 0.9 1.4], sizes = [θ[4], 8.0]
    )
    for (what, lasts, lasts_at) in (
            ("one step", lasting, [2.5, 1.5, 3.0, 4.0]),
            (
                "one step, with groups that run out", lasting_groups, [
                    1.5, 2.0, 0.8, 6.5,
                ],
            ),
        )
        lasted = first(
            t for t in (
                    rand(Xoshiro(s), lasts(lasts_at); max_time = 9.0)
                    for s in 1:500
                ) if 6 <= length(t.individuals) <= 15
        )
        _push!(
            "Branching during " * what * " logpdf",
            (θ, tree) -> logpdf(lasts(θ), tree), lasts_at, (Constant(lasted),)
        )
    end
    moving_births(θ) = branching(
        Poisson, Gamma(θ[3], 1.5), Gamma(2.0, θ[4]);
        groups = [θ[5] θ[6]; 0.5 0.3], moves = moving_rates(θ)
    )
    _push!(
        "Branching with moves read once logpdf, births",
        (θ, groups) -> logpdf(moving_births(θ), groups), moving_at,
        (
            Constant(
                group_records(
                    moving_births(moving_at), [
                        rand(
                            Xoshiro(s), moving_births(moving_at);
                            max_time = 9.0, observed = :births
                        ) for s in 1:6
                    ]
                )
            ),
        )
    )

    # Drawn outbreaks of several sizes, a case alone among them, read once with
    # `group_records` so that each score only does the law's arithmetic. A
    # compiled tape is replayed at other parameters, so the trees, being data,
    # must not change with them.
    isolating(θ) = branching(
        NegativeBinomial(θ[1], 0.4),
        sequential(
            :onset => LogNormal(1.5, 0.5), :isolation => Exponential(θ[3])
        ),
        compete(
            :birth => LogNormal(θ[2], 0.5),
            :isolate => varying(
                Dirac; covariate = :parent_isolation,
                reference = Dirac(Inf)
            )
        )
    )
    drawn_law = isolating([1.5, 1.6, 2.0])
    for observed in (:children, :births)
        trees = [
            rand(Xoshiro(s), drawn_law; max_individuals = 12, observed)
                for s in 1:12
        ]
        _push!(
            "Branching drawn trees read once logpdf, $observed",
            (θ, groups) -> logpdf(isolating(θ), groups),
            [1.5, 1.6, 2.0],
            (Constant(group_records(drawn_law, trees)),)
        )
        # The same trees scored one at a time. Their rows have fields that may
        # be `missing`, as every drawn tree's have.
        _push!(
            "Branching drawn trees logpdf, $observed",
            (θ, trees) -> sum(t -> logpdf(isolating(θ), t), trees),
            [1.5, 1.6, 2.0], (Constant(trees),)
        )
    end
    # The same trees and law with every number fitted, drawn at those numbers.
    isolating_all(θ) = branching(
        NegativeBinomial(θ[1], θ[4]),
        sequential(
            :onset => LogNormal(θ[5], θ[6]), :isolation => Exponential(θ[3])
        ),
        compete(
            :birth => LogNormal(θ[2], θ[7]),
            :isolate => varying(
                Dirac; covariate = :parent_isolation,
                reference = Dirac(Inf)
            )
        )
    )
    iso_all_at = [1.5, 1.6, 2.0, 0.4, 1.5, 0.5, 0.5]
    drawn_all = isolating_all(iso_all_at)
    for observed in (:children, :births)
        all_trees = [
            rand(Xoshiro(s), drawn_all; max_individuals = 12, observed)
                for s in 1:12
        ]
        _push!(
            "Branching drawn trees read once, every number fitted, " *
                "logpdf, $observed",
            (θ, groups) -> logpdf(isolating_all(θ), groups), iso_all_at,
            (Constant(group_records(drawn_all, all_trees)),)
        )
        _push!(
            "Branching drawn trees, every number fitted, logpdf, $observed",
            (θ, trees) -> sum(t -> logpdf(isolating_all(θ), t), trees),
            iso_all_at, (Constant(all_trees),)
        )
    end
    # Births on whole days that race a cause, seen to day 6: the chance of a
    # birth by then sums the count's masses, as the count has no density.
    day_births(θ) = branching(
        Poisson(θ[1]),
        compete(:birth => Poisson(θ[2]), :clear => Gamma(θ[3], θ[4]))
    )
    day_at = [1.5, 2.0, 2.0, 1.5]
    day_trees = [
        rand(Xoshiro(s), day_births(day_at); max_time = 6.0, observed = :births)
            for s in 1:12
    ]
    _push!(
        "Branching births on whole days that race a cause, every number " *
            "fitted, logpdf",
        (θ, trees) -> sum(t -> logpdf(day_births(θ), t), trees), day_at,
        (Constant(day_trees),)
    )
    _push!(
        "Branching births on whole days that race a cause, some fixed, logpdf",
        (θ, trees) -> sum(
            t -> logpdf(day_births([1.5, θ[1], 2.0, θ[2]]), t), trees
        ),
        [2.0, 1.5], (Constant(day_trees),)
    )
    # The same with the birth a delay that races a count: the count is still
    # waiting until the day after its value.
    raced_births(θ) = branching(
        Poisson(θ[1]),
        compete(:birth => Gamma(θ[2], θ[3]), :clear => Poisson(θ[4]))
    )
    raced_at = [1.5, 2.0, 1.0, 3.0]
    raced_trees = [
        rand(
            Xoshiro(s), raced_births(raced_at); max_time = 10.0,
            observed = :births
        )
            for s in 1:12
    ]
    _push!(
        "Branching births that race a count, every number fitted, logpdf",
        (θ, trees) -> sum(t -> logpdf(raced_births(θ), t), trees), raced_at,
        (Constant(raced_trees),)
    )
    _push!(
        "Branching births that race a count, some fixed, logpdf",
        (θ, trees) -> sum(
            t -> logpdf(raced_births([1.5, θ[1], 1.0, θ[2]]), t), trees
        ),
        [2.0, 3.0], (Constant(raced_trees),)
    )

    # An outbreak cut off at day 40, in which a course ends after the cut-off,
    # so it is not seen. Mooncake once could not score such a tree.
    cut_law(θ) = branching(
        NegativeBinomial(0.5, 0.5 / (0.5 + θ[1])), LogNormal(1.5, 0.5),
        Gamma(2.5, θ[2])
    )
    cut_draws = (
        rand(Xoshiro(s), cut_law([1.2, 2.0]); max_time = 40) for s in 1:200
    )
    cut_tree = first(
        t for t in cut_draws if any(c -> c.course isa Missing, t.individuals)
    )
    _push!(
        "Branching outbreak cut off with an unseen course logpdf",
        (θ, tree) -> logpdf(cut_law(θ), tree), [1.2, 2.0],
        (Constant(cut_tree),)
    )
    # The same outbreak with every number fitted.
    cut_all(θ) = branching(
        NegativeBinomial(θ[3], θ[3] / (θ[3] + θ[1])), LogNormal(θ[4], θ[5]),
        Gamma(θ[6], θ[2])
    )
    cut_all_at = [1.2, 2.0, 0.5, 1.5, 0.5, 2.5]
    cut_all_tree = first(
        t for t in (
                rand(Xoshiro(s), cut_all(cut_all_at); max_time = 40)
                for s in 1:200
            ) if any(c -> c.course isa Missing, t.individuals)
    )
    _push!(
        "Branching outbreak cut off with an unseen course, every number " *
            "fitted, logpdf",
        (θ, tree) -> logpdf(cut_all(θ), tree), cut_all_at,
        (Constant(cut_all_tree),)
    )

    # A birth before the parent's onset, which is not seen. Its density starts
    # at a time that moves with the onset, and is infinite there.
    early_law(θ) = branching(
        Poisson(1.0), LogNormal(θ[1], θ[2]),
        compete(
            :birth => varying(
                onset -> Gamma(θ[3], θ[4]) + (onset - 3.0);
                covariate = :parent_course, reference = Dirac(Inf)
            ),
            :stop => Exponential(9.0)
        )
    )
    early_tree = (;
        individuals = [
            (;
                id = 1, parent = missing, birth_time = 0.0, course = missing,
                n_children = 1,
            ),
            (;
                id = 2, parent = 1, birth_time = 2.0, course = missing,
                n_children = missing,
            ),
        ],
        children = [(; parent = 1, child = 2, outcome = :birth, time = 2.0)],
        obs_time = 3.0,
    )
    _push!(
        "Branching birth before an unseen onset logpdf",
        (θ, tree) -> logpdf(early_law(θ), tree), [1.5, 0.5, 0.2, 1.5],
        (Constant(early_tree),)
    )
    # The same with no fitted number in the function of the onset.
    _push!(
        "Branching birth before an unseen fitted onset logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson(θ[3]), LogNormal(θ[1], θ[2]),
                compete(
                    :birth => varying(
                        onset -> Gamma(0.2, 1.5) + (onset - 3.0);
                        covariate = :parent_course, reference = Dirac(Inf)
                    ),
                    :stop => Exponential(9.0)
                )
            ), tree
        ), [1.5, 0.5, 1.0], (Constant(early_tree),)
    )

    # A finished outbreak where only infections are seen, and one whose second
    # generation was not followed for contacts, with delays that reach each
    # backend through their AD-safe tails.
    function pair_tree(; followed, obs_time)
        plain = (open = false, course = nothing)
        return (
            individuals = [
                (
                    id = 1, parent = missing, generation = 0,
                    birth_time = 0.0, n_children = 1, plain...,
                ),
                (
                    id = 2, parent = 1, generation = 1, birth_time = 2.0,
                    n_children = followed ? 0 : missing, plain...,
                ),
            ],
            children = [
                (parent = 1, child = 2, outcome = :birth, time = 2.0),
            ],
            obs_time = obs_time, observed = :births,
        )
    end
    pair_trees = (
        pair_tree(; followed = true, obs_time = Inf),
        pair_tree(; followed = false, obs_time = 6.0),
        pair_tree(; followed = true, obs_time = 250.0),
    )
    for (name, offspring) in (
            "Poisson" => θ -> Poisson(θ[1]),
            "NegativeBinomial" => θ -> NegativeBinomial(θ[1], 0.4),
        )
        _push!(
            "Branching infections of a followed outbreak logpdf, $name",
            (θ, trees) -> sum(
                tree -> logpdf(
                    branching(offspring(θ), Gamma(θ[2], θ[3])), tree
                ), trees
            ),
            [0.8, 2.0, 1.5], (Constant(pair_trees),)
        )
    end
    # A plain Gamma contact, one of them still to be resolved.
    waiting_tree = (
        individuals = [
            merge(first(pair_trees[1].individuals), (n_children = 2,)),
            last(pair_trees[1].individuals),
        ],
        children = [
            pair_trees[1].children[1],
            (
                parent = 1, child = missing, outcome = missing,
                time = missing,
            ),
        ],
        obs_time = 6.0,
    )
    _push!(
        "Branching tree with a plain Gamma contact and seed gap logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson(θ[1]), Gamma(θ[2], 1.5); seeds = Gamma(θ[3], 4.0)
            ), tree
        ),
        [0.8, 2.0, 1.5],
        (
            Constant(
                merge(
                    waiting_tree, (
                        individuals = map(
                            c -> merge(
                                c, (birth_time = c.birth_time + 1.0,)
                            ),
                            waiting_tree.individuals
                        ),
                    )
                )
            ),
        )
    )

    # Index cases arriving with exponential gaps: two arrive by day 6, one of
    # them infects a third case, and no more arrive by then.
    seeded_tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 1.0,
                n_children = 1, open = false, course = nothing,
            ),
            (
                id = 2, parent = missing, generation = 0, birth_time = 3.5,
                n_children = 0, open = false, course = nothing,
            ),
            (
                id = 3, parent = 1, generation = 1, birth_time = 3.0,
                n_children = 0, open = false, course = nothing,
            ),
        ],
        children = [
            (parent = 1, child = 3, outcome = :birth, time = 2.0),
        ],
        obs_time = 6.0,
    )
    _push!(
        "Branching seeded arrivals logpdf",
        (θ, tree) -> logpdf(
            branching(
                Poisson(θ[1]), Exponential(θ[2]); seeds = Exponential(θ[3])
            ), tree
        ),
        [0.8, 5.0, 2.0], (Constant(seeded_tree),)
    )

    # Fixed numbers held beside fitted ones: ancestor times, the chances of a
    # split and one step of the course.
    fixed_tree = (
        individuals = [
            (
                id = 1, parent = missing, generation = 0, birth_time = 0.0,
                n_children = 1, open = false,
                course = (onset = 1.2, close = (stay = 2.0, leave = missing)),
            ),
            (
                id = 2, parent = missing, generation = 0, birth_time = 1.5,
                n_children = missing, open = true,
                course = (
                    onset = 2.1, close = (stay = missing, leave = missing),
                ),
            ),
            (
                id = 3, parent = 1, generation = 1, birth_time = 3.0,
                n_children = missing, open = true,
                course = (onset = missing, close = missing),
            ),
        ],
        children = [
            (parent = 1, child = 3, outcome = :birth, time = 3.0),
        ],
        obs_time = 6.0,
    )
    function beside(θ, tree)
        b = branching(
            Poisson(θ[1]),
            sequential(
                :onset => Gamma(2.0, θ[2]),
                :close => resolve(
                    :stay => Exponential(2.0), :leave => Exponential(3.0);
                    share = (stay = 0.7, leave = 0.3)
                )
            ),
            resolve(
                :birth => Gamma(2.0, θ[3]), :none => Exponential(4.0);
                share = (birth = 0.6, none = 0.4)
            );
            seeds = [0.0, 1.5]
        )
        return logpdf(b, tree) +
            logpdf(truncated(b; on = :birth, upper = 6.0), tree)
    end
    _push!(
        "Branching with fixed numbers beside fitted ones logpdf",
        beside, [1.2, 1.5, 2.0], (Constant(fixed_tree),)
    )

    # A closed group in which every event is seen, scored by pairs: a contact
    # interval by time since infection, waning immunity, two groups that meet
    # a little and moves, every number fitted: the contact law, each stay's
    # law, every entry of the group matrix and both rates of moving.
    closed(θ) = ComposedDistributions.closed_group(
        Gamma(θ[1], θ[2]),
        sequential(
            :infectious => Gamma(θ[3], θ[4]),
            :recovered => Gamma(θ[5], θ[6]),
            :waned => Gamma(θ[7], θ[8])
        ), during(:infectious);
        returns = true,
        groups = [θ[9] θ[10]; θ[11] θ[12]],
        moves = [-θ[13] θ[14]; θ[13] -θ[14]]
    )
    closed_at = [
        2.0, 2.0, 2.0, 1.0, 2.0, 1.5, 2.0, 0.8, 1.0, 0.3, 0.2, 0.8, 0.2, 0.1,
    ]
    closed_start = [
        (state = i <= 2 ? :infectious : :susceptible, group = isodd(i) ? 1 : 2)
            for i in 1:8
    ]
    closed_history = rand(
        Xoshiro(3), closed(closed_at); start = closed_start, obs_time = 6.0
    )
    _push!(
        "Closed group logpdf",
        (θ, x) -> logpdf(closed(θ), x), closed_at,
        (Constant(closed_history),)
    )
    # A fit with only some numbers unknown: the contact interval's scale and
    # the rate of moving out of the first group.
    _push!(
        "Closed group, some fixed, logpdf",
        (θ, x) -> logpdf(
            closed(
                [
                    2.0, θ[1], 2.0, 1.0, 2.0, 1.5, 2.0, 0.8, 1.0, 0.3, 0.2,
                    0.8, θ[2], 0.1,
                ]
            ), x
        ),
        [2.0, 0.2], (Constant(closed_history),)
    )
    # The same group with a factor on every pair rate by date, the factors
    # fitted and the dates fixed.
    dated(m) = ComposedDistributions.closed_group(
        Gamma(2.0, 2.0),
        sequential(
            :infectious => Gamma(2.0, 1.0), :recovered => Gamma(2.0, 1.5),
            :waned => Gamma(2.0, 0.8)
        ), during(:infectious);
        returns = true, groups = [1.0 0.3; 0.2 0.8],
        moves = [-0.2 0.1; 0.2 -0.1],
        by_date = (breaks = [2.0, 4.0], multipliers = m)
    )
    dated_at = [1.0, 0.4, 1.5]
    dated_history = rand(
        Xoshiro(3), dated(dated_at); start = closed_start, obs_time = 6.0
    )
    _push!(
        "Closed group by date logpdf",
        (m, x) -> logpdf(dated(m), x), dated_at, (Constant(dated_history),)
    )
    # The same group with two other ways out of susceptible, their laws
    # fitted with the contact law and the infectious stay's.
    exiting(θ) = ComposedDistributions.closed_group(
        Gamma(θ[4], θ[5]),
        sequential(
            :infectious => Gamma(θ[6], 1.0), :recovered => Gamma(2.0, 1.5),
            :waned => Gamma(2.0, 0.8)
        ), during(:infectious);
        returns = true, groups = [1.0 0.3; 0.2 0.8],
        moves = [-0.2 0.1; 0.2 -0.1],
        exits = (
            :vaccinated => Exponential(θ[1]), :left => Gamma(θ[2], θ[3]),
        )
    )
    exiting_at = [8.0, 3.0, 2.0, 2.0, 2.0, 2.0]
    exiting_history = rand(
        Xoshiro(3), exiting(exiting_at); start = closed_start, obs_time = 12.0
    )
    _push!(
        "Closed group with exits logpdf",
        (θ, x) -> logpdf(exiting(θ), x), exiting_at,
        (Constant(exiting_history),)
    )
    # The same group with every number fitted and the exits a named tuple,
    # passed on through another function's keywords as a user's model would.
    named_exits(θ) = _forwarded_closed_group(
        θ;
        exits = (; vaccinated = Exponential(θ[15]), left = Gamma(θ[16], θ[17]))
    )
    named_at = [closed_at; 8.0; 3.0; 2.0]
    named_history = rand(
        Xoshiro(3), named_exits(named_at); start = closed_start, obs_time = 12.0
    )
    _push!(
        "Closed group with exits by name, passed on, logpdf",
        (θ, x) -> logpdf(named_exits(θ), x), named_at,
        (Constant(named_history),)
    )
    # The same group with a factor on the pair rate by the type of the one
    # passing it on, the factors fitted.
    typed(m) = ComposedDistributions.closed_group(
        Gamma(2.0, 2.0),
        sequential(
            :infectious => Gamma(2.0, 1.0), :recovered => Gamma(2.0, 1.5),
            :waned => Gamma(2.0, 0.8)
        ), during(:infectious);
        returns = true, groups = [1.0 0.3; 0.2 0.8],
        moves = [-0.2 0.1; 0.2 -0.1], by_type = (; passes_on = m)
    )
    typed_at = [1.0, 3.0]
    typed_start = [
        (; s..., type = i % 3 == 0 ? 2 : 1)
            for (i, s) in enumerate(closed_start)
    ]
    typed_history = rand(
        Xoshiro(3), typed(typed_at); start = typed_start, obs_time = 6.0
    )
    _push!(
        "Closed group by type logpdf",
        (m, x) -> logpdf(typed(m), x), typed_at, (Constant(typed_history),)
    )

    # Compete racing-hazard marginal: the survival product `∏ S_k` goes through
    # the AD-safe `logccdf_ad_safe`, so a Gamma survival differentiates w.r.t.
    # its shape/scale.
    _push!(
        "Compete racing-hazard marginal logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                compete(
                    :death => Gamma(θ[1], θ[2]),
                    :recover => Gamma(3.0, 2.0)
                ), x
            ), obs
        ),
        [2.0, 3.0], (Constant(obs),)
    )

    # The winning time of a race given its cause: the cause's sub-density over
    # its winning probability, so the gradient flows through both the density
    # and the quadrature behind the probability.
    _push!(
        "Compete winning time given the cause logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                outcome_time(
                    compete(
                        :death => Gamma(θ[1], θ[2]),
                        :recover => Gamma(3.0, 2.0)
                    ), :death
                ), x
            ), obs
        ),
        [2.0, 3.0], (Constant(obs),)
    )

    # The time from the start of a tree to that outcome.
    _push!(
        "Tree outcome time logpdf, cdf and mean",
        (θ, obs) -> begin
            law = outcome_time(
                sequential(
                    :onset_admit => LogNormal(θ[3], 0.5),
                    :admit_end => compete(
                        :death => Gamma(θ[1], θ[2]), :recover => Gamma(3.0, 2.0)
                    )
                ), :death
            )
            return sum(x -> logpdf(law, x) + cdf(law, x), obs) + mean(law)
        end,
        [2.0, 3.0, 0.4], (Constant(obs),)
    )

    # A vector of values that can be missing, a leaf's own and in a chain.
    _push!(
        "Vector with a missing value logpdf",
        (θ, x) -> logpdf(
            parallel(
                :path => sequential(
                    :a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], 0.5)
                ), :c => Gamma(2.0, θ[1])
            ), x
        ),
        [2.0, 1.5, 0.4],
        (Constant(Union{Missing, Float64}[1.0, missing, 2.5]),)
    )

    # A step-keyed record: each value scores its own step, and a missing value
    # is not observed, so it is marginalised.
    _push!(
        "Parallel step-keyed record logpdf",
        (θ, rec) -> logpdf(
            parallel(:onset => Gamma(θ[1], 1.5), :death => Gamma(3.0, θ[2])),
            rec
        ),
        [2.0, 2.0], (Constant((onset = 2.0, death = missing)),)
    )

    # A one_of node nested in a step-keyed composer: a nested outcome record
    # scores the winning time and the cause jointly, a plain time scores the
    # time marginal over the cause.
    _push!(
        "Parallel nested Compete outcome record logpdf",
        (θ, rec) -> logpdf(
            compose(
                (
                    contact = compete(
                        :transmit => Gamma(θ[1], 2.0),
                        :isolate => Gamma(3.0, θ[2])
                    ),
                    onset = LogNormal(1.5, 0.5),
                )
            ),
            rec
        ),
        [2.5, 1.0],
        (
            Constant(
                (contact = (transmit = missing, isolate = 1.29), onset = 3.73)
            ),
        )
    )
    _push!(
        "Sequential nested Resolve outcome record logpdf",
        (θ, rec) -> logpdf(
            sequential(
                :onset_admit => Gamma(θ[1], 1.0),
                :admit_resolve => resolve(
                    :death => Gamma(2.0, θ[2]), :recover => Gamma(2.0, 1.0);
                    share = (death = 0.3, recover = 0.7)
                )
            ),
            rec
        ),
        [2.0, 3.0],
        (
            Constant(
                (
                    onset_admit = 1.0,
                    admit_resolve = (death = 2.0, recover = missing),
                )
            ),
        )
    )

    # Step-keyed records with a follow-up time: a missing step is right
    # censored at `obs_time`, so the gradient flows through the survival of
    # the censored step as well as the density of the observed one.
    _push!(
        "Parallel step-keyed record with follow-up logpdf",
        (θ, rec) -> logpdf(
            parallel(:onset => Gamma(θ[1], 1.5), :death => Gamma(3.0, θ[2])),
            rec
        ),
        [2.0, 2.0], (Constant((onset = 2.0, death = missing, obs_time = 6.0)),)
    )
    _push!(
        "Sequential step-keyed record with follow-up logpdf",
        (θ, rec) -> logpdf(
            sequential(
                :onset_admit => Gamma(θ[1], 1.5),
                :admit_death => LogNormal(θ[2], 0.4)
            ),
            rec
        ),
        [2.0, 0.5],
        (Constant((onset_admit = 2.0, admit_death = missing, obs_time = 5.0)),)
    )

    # A race against a fixed cut-off: the cut-off's winning probability is
    # the other cause's survival at its point, so the gradient flows through
    # that survival rather than through a quadrature.
    _push!(
        "Compete share against a point-mass cut-off",
        (
            θ,
            obs
        ) -> log(
            probs(
                compete(
                    :transmit => Gamma(θ[1], θ[2]),
                    :isolate => Dirac(3.0)
                )
            ).isolate
        ) + sum(x -> logpdf(Gamma(θ[1], θ[2]), x), obs),
        [2.5, 2.0], (Constant(obs),)
    )

    # A Resolve's time truncated far out, where the selection probability is
    # the sum of the branches' survivals, and one outcome may never happen.
    _push!(
        "Truncated Resolve time, far lower bound",
        (
            θ,
            obs
        ) -> begin
            node = resolve(
                :death => Gamma(θ[1], θ[2]), :recover => LogNormal(θ[4], 0.4),
                :none => no_event(); share = (death = θ[3], recover = 0.3)
            )
            law = truncated(node; lower = 30.0)
            sum(x -> logpdf(law, 30.0 + x), obs)
        end,
        [1.5, 1.0, 0.4, 0.5], (Constant(obs),)
    )

    # Shapes below one give a density that is infinite at zero.
    _push!(
        "Compete share of delays with shape below one",
        (
            θ,
            obs
        ) -> log(
            probs(
                compete(:a => Gamma(θ[1], θ[2]), :b => Gamma(θ[3], 2.0))
            ).a
        ) + sum(x -> logpdf(Gamma(θ[1], θ[2]), x), obs),
        [0.4, 2.0, 0.6], (Constant(obs),)
    )

    # Parameters that reach a tree through `reconstruct`: outcome probabilities
    # with a `Dirichlet` prior, and shapes pooled across two places, one group
    # fitted by its offsets and one by its values, with the prior of the second.
    # One shape is exactly one, where a `Gamma` density takes `0 log x`.
    splitting = resolve(
        :death => uncertain(Gamma(1.5, 1.0); alpha = LogNormal(0.5, 0.2)),
        :recover => uncertain(Gamma(2.0, 1.5); alpha = LogNormal(0.5, 0.2));
        share = Dirichlet(ones(2))
    )
    _push!(
        "Reconstructed shares logpdf",
        (θ, node, data) -> begin
            fitted_split = reconstruct(node, θ)
            sum(x -> logpdf(fitted_split, x), data)
        end,
        [1.5, 2.0, 0.4], (Constant(splitting), Constant(obs))
    )
    values = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.5, 0.3))
    pooled = parallel(
        :north => uncertain(Gamma(2.0, 1.0); alpha = pool(:offset)),
        :south => uncertain(Gamma(2.0, 1.0); alpha = pool(:offset)),
        :east => uncertain(Gamma(3.0, 1.0); alpha = pool(:value, values)),
        :west => uncertain(Gamma(3.0, 1.0); alpha = pool(:value, values))
    )
    _push!(
        "Reconstructed pooled shapes logpdf",
        (θ, tree, rows, record) -> logpdf(reconstruct(tree, θ), record) +
            pool_centred_logprior(rows, unflatten(tree, θ)),
        [0.2, 0.5, 0.3, -0.4, 2.0, 3.0, 1.5],
        (
            Constant(pooled), Constant(centred_pool_rows(pooled)),
            Constant([1.0, 2.0, 3.0, 1.5]),
        )
    )

    # Choose selected-branch marginal: a `Choose` scored at the named `:index`
    # alternative routes through the type-stable `_pick`/`_select_logpdf` to
    # that branch's own `logpdf`, so the gradient flows through the selected
    # Gamma's shape/scale. The `kind` selector is discrete (held constant), so
    # only the scored branch is a gradient path.
    _push!(
        "Choose selected-branch logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                choose(
                    :index => Gamma(θ[1], θ[2]),
                    :sourced => Gamma(4.0, 1.5)
                ), x; kind = :index
            ), obs
        ),
        [2.0, 1.0], (Constant(obs),)
    )

    # Censored leaf marginal: a `Distributions.censored` wrap on a
    # composed child routes `logpdf` through Distributions.jl's own censored
    # `logpdf`/`logcdf` (boundary-mass) branches, so the gradient must flow
    # through both the interior density and the boundary `logcdf`/`logccdf`
    # terms. This is the AD coverage for the `Censored` leaf protocol.
    _push!(
        "Censored leaf marginal logpdf",
        (
            θ,
            obs
        ) -> sum(
            x -> logpdf(
                sequential(
                    :a => censored(Gamma(θ[1], θ[2]), 0.0, 8.0),
                    :b => LogNormal(0.5, 0.4)
                ), [x, 1.0]
            ), obs
        ),
        [2.0, 1.0], (Constant(obs),)
    )

    # Shared-tag codec: the same uncertain template occurs twice under one
    # `shared(:g, ...)` tag, so `composed_to_table`/`unflatten` dedup it to one
    # flat parameter and `update` places the drawn value in both occurrences.
    # The reverse-mode gradient of that one parameter must accumulate from both
    # occurrences' likelihoods, the AD-critical path for tag dedup. Driven
    # through `unflatten`/`update` with a hand-written likelihood rather than
    # the DistributionsInference-owned `to_logdensity`/`logdensity`
    # layer.
    shared_u = uncertain(Gamma(2.0, 1.0); alpha = LogNormal(log(2.0), 0.2))
    shared_tree = compose((a = shared(:g, shared_u), b = shared(:g, shared_u)))
    records = [[0.5, 2.0], [1.0, 3.0]]
    _push!(
        "Shared-tag unflatten/update codec",
        (θ, tree, data) -> begin
            d = update(tree, unflatten(tree, θ))
            sum(record -> logpdf(d, record), data)
        end,
        [2.0], (Constant(shared_tree), Constant(records))
    )

    # Truncated-wrapped uncertain leaf: `truncated(uncertain(...); upper)`
    # pushes the wrap inside the `Uncertain` template (`wrapped_leaves.jl`),
    # so the generated codec's leaf-wrapper registry (`free_leaf`/
    # `rewrap_leaf` dispatch on `Distributions.Truncated`) is what
    # `unflatten`/`update` walk through to reach the wrapped leaf's `mu`.
    # This is the registry's AD coverage. Truncates a `LogNormal` (not `Gamma`):
    # `Distributions.truncated`'s normalising constant calls the wrapped leaf's
    # `logcdf`, and `Gamma`'s routes through `StatsFuns`' `_gammalogcdf`, which
    # has concrete `Float64`/`Float32`/`Float16` methods only (no generic
    # fallback) and so errors under ReverseDiff's tracked reals — an upstream
    # Distributions.jl/StatsFuns gap, not a ComposedDistributions one.
    # `LogNormal`'s `logcdf` goes through
    # `normlogcdf(μ::Real, σ::Real, x::Number)`, which is genuinely generic, so
    # it isolates the registry/codec path this scenario targets from that
    # unrelated gap.
    trunc_tree = compose(
        (
            onset = truncated(
                uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2));
                upper = 8.0
            ),
            admit = Gamma(2.0, 1.0),
        )
    )
    _push!(
        "Truncated uncertain-leaf unflatten/update codec",
        (θ, tree, data) -> begin
            d = update(tree, unflatten(tree, θ))
            sum(record -> logpdf(d, record), data)
        end,
        [0.6], (Constant(trunc_tree), Constant(records))
    )

    # A delay multiplied by a random factor: the estimated parameter sits on one
    # component of the product.
    scaled = product(
        uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2)), Gamma(2.0, 1.0)
    )
    scaled_tree = compose((onset = scaled, admit = Gamma(2.0, 1.0)))
    _push!(
        "Product leaf unflatten/update codec",
        (θ, tree, data) -> begin
            d = update(tree, unflatten(tree, θ))
            sum(record -> logpdf(d, record), data)
        end,
        [0.6], (Constant(scaled_tree), Constant(records))
    )

    # A chain nested in a tree, rebuilt through two levels of `reconstruct`.
    nested_tree = compose(
        (
            hospital = sequential(
                :onset_admit => shared_u, :admit_death => LogNormal(0.5, 0.4)
            ),
            test = uncertain(LogNormal(0.5, 0.4); mu = Normal(0.5, 0.2)),
        )
    )
    _push!(
        "Nested tree reconstruct codec",
        (θ, tree, data) -> begin
            d = reconstruct(tree, θ)
            sum(record -> logpdf(d, record), data)
        end,
        [2.0, 0.6],
        (Constant(nested_tree), Constant([[0.5, 2.0, 1.0], [1.0, 3.0, 2.5]]))
    )

    # Records as `rand` draws them, not written out by hand: an outcome's record
    # holds a time or `missing`, and which one is known only once it is drawn.
    drawn_model(θ) = sequential(
        :onset_admit => Gamma(θ[1], 1.0),
        :admit_end => resolve(
            :death => Gamma(1.5, 1.0), :recover => Gamma(2.0, θ[2]);
            share = (; death = 0.3)
        )
    )
    draws = Tuple(rand(Xoshiro(i), drawn_model([1.5, 2.0])) for i in 1:6)
    _push!(
        "Chain ending in a Resolve, drawn records",
        (θ, model, data) -> begin
            tree = model(θ)
            sum(record -> logpdf(tree, record), data)
        end,
        [1.5, 2.0], (Constant(drawn_model), Constant(draws))
    )

    # An outcome that is a chain: seen in full, in windows, partly, and not yet.
    outcome_chain(θ) = sequential(
        :onset_admit => Gamma(θ[1], θ[2]),
        :stay => resolve(
            :home => Gamma(2.0, θ[3]),
            :worse => sequential(
                :icu => Gamma(θ[5], 1.0), :out => Gamma(3.0, θ[6])
            );
            share = (home = 1 - θ[4], worse = θ[4])
        )
    )
    unseen_stay = (
        onset = 0.0, admit = 2.0, home = missing, icu = missing, out = missing,
    )
    stay_rows = (
        merge(unseen_stay, (icu = 3.5, out = 9.0)),
        merge(unseen_stay, (icu = 4.0, out = 9.0, interval = 1.0)),
        merge(unseen_stay, (home = 6.0, interval = 1.0)),
        merge(unseen_stay, (admit = missing, icu = 4.0, interval = 1.0)),
        merge(unseen_stay, (icu = 4.0, obs_time = 7.0)),
        merge(unseen_stay, (obs_time = 7.0,)),
        (onset_admit = 1.0, stay = (home = missing, icu = 2.0, out = 5.0)),
    )
    _push!(
        "Records of an outcome that is a chain logpdf",
        (θ, rows) -> (d = outcome_chain(θ); sum(r -> logpdf(d, r), rows)),
        [1.5, 1.2, 2.5, 0.3, 1.8, 2.0], (Constant(stay_rows),)
    )
    # The same tree drawn and then filled in.
    _push!(
        "Records of a drawn pathway logpdf",
        (θ, rows) -> sum(
            r -> logpdf(
                uncertain(
                    HOSPITAL_STAY; admit = Gamma(θ[1], θ[2]),
                    home = Gamma(2.0, θ[3]), icu = Gamma(θ[5], 1.0),
                    out = Gamma(3.0, θ[6]), share = (; icu = θ[4])
                ), r
            ), rows
        ), [1.5, 1.2, 2.5, 0.3, 1.8, 2.0],
        (
            Constant(
                (
                    (
                        origin = 0.0, admit = 2.0, home = missing, icu = 3.5,
                        out = 9.0,
                    ),
                    (
                        origin = 0.0, admit = 2.0, home = 6.0, icu = missing,
                        out = missing, interval = 1.0,
                    ),
                )
            ),
        )
    )
    # The same with the first step of the chain in a race.
    _push!(
        "Records of a race for a chain logpdf",
        (θ, rows) -> sum(
            r -> logpdf(
                sequential(
                    :onset_admit => Gamma(θ[1], θ[2]),
                    :stay => compete(
                        :home => Gamma(2.0, θ[3]),
                        :worse => sequential(
                            :icu => Gamma(θ[4], 2.0), :out => Gamma(3.0, θ[5])
                        )
                    )
                ), r
            ), rows
        ), [1.5, 1.2, 2.5, 1.8, 2.0], (Constant(stay_rows),)
    )

    # Event-time records for a chain: whole-day onset, admission and death
    # (`interval = 1`), so every event is a window and the likelihood
    # integrates the admission time over its day by Gauss-Legendre and the
    # onset by a closed-form uniform-window convolution.
    # A tuple, not a vector: the records differ in type, and a tuple keeps
    # each one's type so the objective infers a concrete return.
    daily_records = (
        (onset = 0.0, admit = 2.0, death = 3.0, interval = 1.0),
        (
            onset = 1.0, admit = 4.0, death = missing, interval = 1.0,
            obs_time = 8.0,
        ),
    )
    _push!(
        "Chain event-time record, daily windows",
        (θ, data) -> begin
            chain = sequential(
                :onset_admit => Gamma(θ[1], 1.0),
                :admit_death => LogNormal(θ[2], 0.4)
            )
            sum(r -> logpdf(chain, r), data)
        end,
        [2.0, 0.5], (Constant(daily_records),)
    )

    # A report beside a chain that ends in one of two outcomes: every date seen,
    # no outcome yet, and onset and admission on one day with no report.
    reported_records = (
        (
            onset = 0.0, report = 2.0, admit = 3.0, death = 6.0,
            discharge = missing, interval = 1.0, obs_time = 12.0,
        ),
        (
            onset = 0.0, report = 2.0, admit = 3.0, death = missing,
            discharge = missing, interval = 1.0, obs_time = 12.0,
        ),
        (
            onset = 0.0, report = missing, admit = 0.0, death = missing,
            discharge = 5.0, interval = 1.0, obs_time = 12.0,
        ),
    )
    _push!(
        "Report beside a chain ending in outcomes, daily windows",
        (θ, data) -> begin
            reported = parallel(
                :onset_report => LogNormal(θ[1], 0.5),
                :path => sequential(
                    :onset_admit => Gamma(θ[2], 1.5),
                    :admit_out => resolve(
                        :death => Gamma(2.0, θ[3]),
                        :discharge => LogNormal(1.5, 0.4);
                        share = (; death = θ[4])
                    )
                )
            )
            sum(r -> logpdf(reported, r), data)
        end,
        [1.0, 2.0, 1.5, 0.3], (Constant(reported_records),)
    )

    # A hazard that is switched on and off, at fitted times, so the density
    # jumps where the parameters say.
    function gated(θ)
        opens = exp(θ[2])
        return gate(Exponential(exp(θ[1])), opens, opens + 2 * exp(θ[3]))
    end
    _push!(
        "Daily record of a race with a gated cause",
        (θ, data) -> logpdf(
            compete(:isolate => gated(θ), :recover => Gamma(3.0, 2.0)), data
        ),
        [0.7, -0.7, 0.3],
        (
            Constant(
                (
                    origin = 0.0, isolate = 3.0, recover = missing,
                    interval = 1.0,
                )
            ),
        )
    )
    _push!(
        "Record missing the date before a gated step",
        (θ, data) -> logpdf(
            sequential(:onset_admit => Gamma(2.0, 1.0), :admit_out => gated(θ)),
            data
        ),
        [0.7, -0.7, 0.3],
        (Constant((onset = 0.0, admit = missing, out = 4.0, interval = 1.0)),)
    )
    _push!(
        "Daily record of a chain with a tied step",
        (θ, data) -> logpdf(
            sequential(
                :onset_admit => shared(:stay, Gamma(θ[1], θ[2])),
                :admit_death => LogNormal(θ[3], 0.5)
            ), data
        ),
        [2.0, 1.0, 0.5],
        (Constant((onset = 0.0, admit = 2.0, death = 6.0, interval = 1.0)),)
    )

    # Two events on one day with a later one observed, first in a chain, then
    # after an earlier event, then under an origin another branch shares.
    same_day_records = (
        (onset = 0.0, admit = 0.0, death = 3.0, report = 2.0, interval = 1.0),
        (onset = 0.0, admit = 3.0, death = 3.0, report = 1.0, interval = 1.0),
    )
    _push!(
        "Event-time records with two events on one day",
        (θ, data) -> begin
            admit, death = Gamma(θ[1], 2.0), LogNormal(θ[2], 0.6)
            chain = sequential(:onset_admit => admit, :admit_death => death)
            tree = compose((path = chain, onset_report = Gamma(2.0, 1.0)))
            long = sequential(
                :infect_onset => Gamma(2.0, 1.0), :onset_admit => admit,
                :admit_death => death
            )
            late = (
                infect = 0.0, onset = 3.0, admit = 3.0, death = 5.0,
                interval = 1.0,
            )
            early = (onset = 0.0, admit = 0.0, death = 3.0, interval = 1.0)
            sum(r -> logpdf(tree, r), data) + logpdf(long, late) +
                logpdf(chain, early)
        end,
        [0.7, 0.5], (Constant(same_day_records),)
    )

    # A missing intermediate event: the two steps either side of it are
    # convolved, and the record is scored exactly at the death time.
    splice_records = [(onset = 0.0, admit = missing, death = 3.5)]
    _push!(
        "Chain event-time record, missing intermediate",
        (θ, data) -> begin
            chain = sequential(
                :onset_admit => Gamma(θ[1], 1.0),
                :admit_death => LogNormal(θ[2], 0.4)
            )
            sum(r -> logpdf(chain, r), data)
        end,
        [2.0, 0.5], (Constant(splice_records),)
    )

    # Records mixing exact, windowed and missing events on a chain ending in a
    # race: a missing step between an exact onset and a windowed admission,
    # and daily windows with the admission missing before the outcome, so the
    # race outcome is integrated against the step before it.
    # A tuple, not a vector: the records differ in type, and a tuple keeps
    # each one's type so the objective infers a concrete return.
    mixed_records = (
        (
            onset = 0.0, report = missing, admit = missing, admit_lower = 1.0,
            admit_upper = 3.0, death = 5.5, recover = missing,
        ),
        (
            onset = 0.0, report = 1.0, admit = missing, death = missing,
            recover = 4.0, interval = 1.0,
        ),
    )
    _push!(
        "Chain event-time records, mixed exact, windowed and missing",
        (θ, data) -> begin
            chain = sequential(
                :onset_report => Gamma(θ[1], 1.0),
                :report_admit => LogNormal(θ[2], 0.4),
                :admit_out => compete(
                    :death => Gamma(2.0, 3.0), :recover => Gamma(θ[3], 1.0)
                )
            )
            sum(r -> logpdf(chain, r), data)
        end,
        [2.0, 0.5, 3.0], (Constant(mixed_records),)
    )

    # A race between a delay from onset and a delay from infection, scored by
    # event time: exact, windowed and unseen outcomes with exact onsets.
    # A tuple, not a vector: the records differ in type, and a tuple keeps
    # each one's type so the objective infers a concrete return.
    anchored_records = (
        (infection = 0.0, onset = 4.0, self = 5.0, traced = missing),
        (
            infection = 0.0, onset = 3.0, self = missing,
            traced_lower = 6.0, traced_upper = 7.0,
        ),
        (
            infection = 0.0, onset = 2.0, self = missing, traced = missing,
            obs_time = 8.0,
        ),
    )
    _push!(
        "Anchored race, a delay from onset against one from infection",
        (θ, data) -> begin
            case = compose(
                (
                    infection_onset = LogNormal(θ[1], 0.5),
                    isolation = compete(
                        :self => from_event(:onset, Exponential(θ[2])),
                        :traced => Gamma(θ[3], 2.0)
                    ),
                )
            )
            sum(r -> logpdf(case, r), data)
        end,
        [1.2, 2.0, 4.0], (Constant(anchored_records),)
    )

    # A death probability logistic in age, instantiated at each record's age.
    # A tuple, not a vector: the records differ in type, and a tuple keeps
    # each one's type so the objective infers a concrete return.
    aged_records = (
        (
            (origin = 0.0, death = 5.0, recover = missing, interval = 1.0),
            72.0,
        ),
        (
            (
                origin = 2.0, death = missing, recover = missing,
                interval = 1.0, obs_time = 9.0,
            ),
            35.0,
        ),
    )
    _push!(
        "Resolve with an age-dependent death probability",
        (θ, data) -> begin
            node = resolve(
                :death => Gamma(θ[1], 3.0), :recover => no_event();
                share = (;
                    death = age -> 1 /
                        (1 + exp(-(θ[2] + θ[3] * (age - 60) / 20))),
                ), covariate = :age
            )
            sum(data) do (r, a)
                logpdf(instantiate(node; age = a), r)
            end
        end,
        [2.0, -1.0, 1.0], (Constant(aged_records),)
    )

    # A plain family and a truncated one rebuilt from a flat vector, as a
    # fitting package does on every gradient.
    delays = [0.8, 1.7, 2.5, 4.1]
    _push!(
        "Gamma rebuilt from a flat vector",
        (θ, data) -> sum(
            x -> logpdf(reconstruct(Gamma(2.0, 1.0), θ), x), data
        ),
        [2.0, 1.5], (Constant(delays),)
    )
    _push!(
        "Truncated Gamma rebuilt from a flat vector",
        (θ, data) -> sum(
            x -> logpdf(
                reconstruct(truncated(Gamma(2.0, 1.0); upper = 10.0), θ), x
            ),
            data
        ),
        [2.0, 1.5], (Constant(delays),)
    )

    # Drawn one_of records (`missing` in every slot but the fired one), scored
    # in one call so they are read as data before any derivative is taken.
    DrawnRecord = NamedTuple{
        (:origin, :death, :recover), NTuple{3, Union{Missing, Float64}},
    }
    drawn_records = DrawnRecord[
        DrawnRecord((0.0, 4.0, missing)),
        DrawnRecord((1.0, missing, 6.5)),
        DrawnRecord((0.5, 9.0, missing)),
        DrawnRecord((2.0, missing, 3.0)),
    ]
    _push!(
        "Resolve scoring a vector of drawn records",
        (θ, data) -> logpdf(
            resolve(
                :death => Gamma(θ[1], 3.0), :recover => Gamma(θ[2], 2.0);
                share = (; death = 0.3)
            ),
            data
        ),
        [2.0, 3.0], (Constant(drawn_records),)
    )
    _push!(
        "Compete scoring a vector of drawn records",
        (θ, data) -> logpdf(
            compete(:death => Gamma(θ[1], 3.0), :recover => Gamma(θ[2], 2.0)),
            data
        ),
        [2.0, 3.0], (Constant(drawn_records),)
    )

    # A fitted parameter of a truncated leaf: the mass between the bounds
    # depends on it.
    truncated_tree = sequential(
        :a => truncated(
            uncertain(Gamma(2.0, 1.0); alpha = LogNormal(0.0, 1.0)); upper = 3.0
        ), :b => LogNormal(0.5, 0.4)
    )
    _push!(
        "Truncated leaf updated from a flat vector logpdf",
        θ -> logpdf(
            event(update(truncated_tree, unflatten(truncated_tree, θ)), :a), 1.0
        ),
        [2.5], ()
    )

    # A cause that can be negative: the race is integrated from a low quantile.
    _push!(
        "Compete share and mean with a Normal cause",
        θ -> begin
            node = compete(:a => Normal(θ[1], θ[2]), :b => Exponential(θ[3]))
            probs(node).a + mean(node) + logpdf(outcome_time(node, :b), 2.0)
        end,
        [5.0, 1.0, 5.0], ()
    )

    # An event hidden, or in a window wide beside the delays around it. Its
    # quadrature points sit where those delays put them, fitted shifts included.
    _push!(
        "Hidden event before a race logpdf",
        θ -> logpdf(
            sequential(
                :infect_onset => Normal(θ[1], 0.1),
                :onset_end => compete(
                    :death => Exponential(θ[2]), :recover => Exponential(2.0)
                )
            ), (infect = 0.0, onset = missing, death = 52.0, recover = missing)
        ),
        [50.0, 2.0], ()
    )
    # The same with a count in the race, whose survival steps down each day, and
    # the mean and variance of that race.
    counted_race(θ) = compete(
        :death => Exponential(θ[1]), :recover => Poisson(θ[2])
    )
    _push!(
        "Hidden event before a race with a count, and its moments",
        θ -> logpdf(
            sequential(
                :infect_onset => Gamma(θ[1], θ[2]),
                :onset_end => counted_race(θ[3:4])
            ), (infect = 0.0, onset = missing, death = 6.7, recover = missing)
        ) + mean(counted_race(θ[3:4])) + var(counted_race(θ[3:4])),
        [2.0, 1.0, 5.0, 4.0], ()
    )
    # Events so far out that their densities multiply to nothing, and that the
    # cdf at both ends of a day rounds to one.
    _push!(
        "Records far from the model logpdf",
        θ -> begin
            steps = sequential(
                :onset_admit => Exponential(θ[1]),
                :admit_death => Gamma(2.0, θ[2])
            )
            shared = parallel(
                :onset_admit => Exponential(θ[1]),
                :onset_report => Exponential(θ[2])
            )
            logpdf(steps, (onset = 0.0, admit = 800.0, death = 900.0)) +
                logpdf(
                steps, (onset = 0.0, admit = 50.0, death = 90.0, interval = 1.0)
            ) + logpdf(
                steps,
                (onset = 0.0, admit = missing, death = 45.0, interval = 1.0)
            ) + logpdf(
                shared, (
                    onset = missing, onset_lower = 0.0, onset_upper = 1.0,
                    admit = 500.0, report = 500.0,
                )
            )
        end,
        [1.0, 1.5], ()
    )
    # Times that are fitted, in a chain and at the ends of a window.
    _push!(
        "Chain with a fitted event time and follow-up logpdf",
        θ -> logpdf(
            sequential(
                :onset_admit => Gamma(θ[1]), :admit_death => LogNormal(0.5, 0.4)
            ),
            (onset = 0.0, admit = θ[2], death = missing, obs_time = θ[3])
        ),
        [2.0, 1.5, 3.8], ()
    )
    _push!(
        "Chain with fitted window bounds logpdf",
        θ -> logpdf(
            sequential(
                :onset_admit => Gamma(θ[1]), :admit_death => LogNormal(0.0, 0.2)
            ), (
                onset = missing, onset_lower = 0.0, onset_upper = θ[2],
                admit = missing, admit_lower = θ[3], admit_upper = 9.0,
                death = 9.0,
            )
        ),
        [2.0, 1.2, 7.9], ()
    )
    # Quantiles are found by a search, and moments by quadrature or a sum.
    _push!(
        "Quantile of a race, a split and a chain",
        θ -> begin
            racing = compete(:a => Gamma(θ[1], θ[2]), :b => LogNormal(1.0, 0.5))
            parted = resolve(
                :a => Gamma(θ[1], θ[2]), :b => LogNormal(1.0, 0.5);
                share = (a = 0.3, b = 0.7)
            )
            quantile(racing, θ[3]) + quantile(parted, θ[3]) +
                quantile(outcome_time(racing, :a), θ[3]) +
                quantile(sequential(:x => Gamma(θ[1]), :y => racing), θ[3])
        end,
        [2.0, 1.5, 0.4], ()
    )
    _push!(
        "Quantile at a point mass",
        θ -> begin
            stopped = compete(
                :a => Dirac(θ[1]), :b => Exponential(θ[2])
            )
            quantile(stopped, 0.9) + quantile(stopped, 0.3)
        end,
        [3.0, 5.0], ()
    )
    _push!(
        "Moments of a race, a split and a parallel tree",
        θ -> begin
            running = compete(
                :a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], 0.5)
            )
            halved = resolve(
                :a => Gamma(θ[1], θ[2]), :b => no_event(); share = (; a = 0.3)
            )
            two_ended = parallel(
                :x => running, :y => sequential(:z => running, :w => halved)
            )
            sum(mean(two_ended)) + sum(var(two_ended)) + var(halved)
        end,
        [2.0, 1.5, 1.0], ()
    )
    _push!(
        "Moments of truncated and censored steps",
        θ -> begin
            cut_step = truncated(LogNormal(θ[1], θ[2]); upper = 2.0)
            held_step = censored(Gamma(θ[3], 2.0); upper = 4.0)
            bounded_chain = sequential(:x => cut_step, :y => held_step)
            mean(bounded_chain) + var(bounded_chain)
        end,
        [0.5, 0.4, 2.0], ()
    )
    _push!(
        "Time between two branches",
        θ -> logpdf(
            elapsed_between(
                parallel(
                    :onset_admit => Gamma(θ[1], θ[2]),
                    :onset_report => LogNormal(θ[3], 0.5)
                ), :admit, :report
            ), 0.7
        ),
        [2.0, 1.5, 1.0], ()
    )
    _push!(
        "Hidden event before a race with fitted edges logpdf",
        θ -> logpdf(
            sequential(
                :infect_onset => Gamma(2.0, θ[1]),
                :onset_end => compete(
                    :death => Uniform(1.0, 1.0 + θ[2]),
                    :recover => θ[3] + Exponential(4.0)
                )
            ), (infect = 0.0, onset = missing, death = 6.0, recover = missing)
        ),
        [1.0, 1.94, 1.5], ()
    )
    _push!(
        "Wide window between fitted shifts logpdf",
        θ -> logpdf(
            sequential(
                :onset_admit => θ[1] + Exponential(2.0),
                :admit_death => θ[2] + LogNormal(0.0, θ[3])
            ), (
                onset = 0.0, admit = missing, admit_lower = 0.0,
                admit_upper = 30.0, death = 6.0,
            )
        ),
        [1.0, 0.7, 0.2], ()
    )

    # Where a cause's density starts, stops or sits is fitted: a shift, a bound
    # and a fixed time, in the winning probability, the density and `cdf` of the
    # time to an outcome, and the mean.
    slow = Exponential(5.0)
    edge_races = (
        "shift" => m -> compete(:a => m + Gamma(2.0, 1.0), :b => slow),
        "bound" => m -> compete(:a => Uniform(0.0, m), :b => slow),
        "lower truncation" => m -> compete(
            :a => truncated(LogNormal(1.0, 0.5); lower = m / 4), :b => slow
        ),
        "fixed time" => m -> compete(:a => Gamma(2.5, 2.0), :b => Dirac(m)),
    )
    for (what, edge_race) in edge_races
        _push!(
            "Compete share, outcome time and mean with a fitted $what",
            θ -> begin
                node = edge_race(θ[1])
                law = outcome_time(node, :a)
                probs(node).a + logpdf(law, 3.5) + cdf(law, 3.5) + mean(node)
            end,
            [what == "shift" ? 3.0 : 4.0], ()
        )
    end

    # Times that are themselves fitted: in a race's and a split's record, alone
    # and nested, the outcome's time, the origin and the follow-up time.
    race = compete(:die => Exponential(5.0), :leave => Gamma(2.0, 1.5))
    split = resolve(
        :die => Exponential(5.0), :leave => Gamma(2.0, 1.5);
        share = (; die = 0.3)
    )
    seen(o, t) = (origin = o, die = t, leave = missing)
    for (name, node) in (("Compete", race), ("Resolve", split))
        _push!(
            "$name record with fitted times",
            θ -> logpdf(node, seen(θ[2], θ[1])) +
                logpdf(
                node, (
                    origin = θ[2], die = missing, leave = missing,
                    obs_time = θ[1],
                )
            ),
            [3.0, 0.5], ()
        )
        _push!(
            "$name nested in a chain and a split record with fitted times",
            θ -> logpdf(
                sequential(:onset => Gamma(2.0, 1.0), :stay => node),
                (onset = θ[2], stay = (die = θ[1], leave = missing))
            ) + logpdf(
                parallel(:onset => Gamma(2.0, 1.0), :stay => node),
                (onset = θ[2], stay = (die = missing, leave = θ[1]))
            ),
            [3.0, 0.5], ()
        )
    end
    # A line list whose rows differ in which dates are missing, scored row by
    # row and then sorted once.
    line_list = [
        (onset = 0.0, admit = 4.0, death = 9.0, leave = missing),
        (onset = 0.0, admit = 2.0, death = missing, leave = 7.0, count = 2),
        (onset = 0.0, admit = missing, death = 6.0, leave = missing),
        (onset = 1.0, admit = 5.0, death = 10.0, leave = missing),
    ]
    listed_tree(θ) = sequential(
        :onset_admit => LogNormal(θ[1], 0.6),
        :admit_out => resolve(
            :death => LogNormal(θ[2], 0.5), :leave => LogNormal(2.2, 0.4);
            share = (; death = exp(θ[3]) / 2)
        )
    )
    listed_at = [1.2, 1.8, -1.2]
    grouped_list = group_records(listed_tree(listed_at), line_list)
    for (name, list) in (
            "Vector of records that differ in what is missing" => line_list,
            "Records grouped by what is missing" => grouped_list,
        )
        _push!(
            name, (θ, rows) -> logpdf(listed_tree(θ), rows),
            listed_at, (Constant(list),)
        )
    end

    seen_tree(θ) = sequential(
        :onset_admit => Gamma(θ[1], θ[2]),
        :admit_death => LogNormal(θ[3], θ[4])
    )
    seen_list = [
        (onset = 0.0, admit = d, death = d + 2.5, obs_time = 9.0)
            for d in (1.0, 2.5, 4.0)
    ]
    _push!(
        "Grouped records with every date seen",
        (θ, rows) -> logpdf(seen_tree(θ), rows), [2.0, 1.0, 0.5, 0.8],
        (Constant(group_records(seen_tree([2.0, 1.0, 0.5, 0.8]), seen_list)),)
    )

    # Daily records that share their days, of one step and of two.
    shared_days = [
        (onset = o, admit = o + d, obs_time = 12.0, interval = 1.0)
            for o in 0.0:4.0 for d in (1.0, 2.0, 5.0)
    ]
    one_step(θ) = truncated(
        sequential(:onset_admit => Gamma(θ[1], θ[2])); on = :admit
    )
    two_steps(θ) = truncated(
        sequential(
            :onset_admit => Gamma(θ[1], θ[2]),
            :admit_death => LogNormal(0.5, 0.5)
        ); on = :admit
    )
    for (name, tree, list) in (
            "Grouped daily records of one truncated step" =>
                (one_step, shared_days),
            "Grouped daily records of a truncated chain" =>
                (two_steps, [(; r..., death = missing) for r in shared_days]),
        ) .|> (p -> (p.first, p.second...))
        _push!(
            name, (θ, rows) -> logpdf(tree(θ), rows), [2.0, 1.5],
            (Constant(group_records(tree([2.0, 1.5]), list)),)
        )
    end

    # Steps with no density: a fixed time that is fitted, and a count of days.
    whole_days = (
        onset = 0.0, admit = 2.0, test = 4.0, out = 7.0, interval = 1.0,
    )
    _push!(
        "Daily record of a chain with a fixed and a counted step",
        (θ, r) -> logpdf(
            sequential(
                :onset_admit => Gamma(θ[1], 1.5), :admit_test => Dirac(θ[2]),
                :test_out => Poisson(θ[3])
            ), r
        ) + logpdf(
            sequential(
                :onset_admit => Dirac(θ[2]), :admit_test => Poisson(θ[3]),
                :test_out => Exponential(θ[1])
            ), r
        ),
        [2.0, 1.7, 2.5], (Constant(whole_days),)
    )

    # Records that saw different outcomes, one of them at a fitted time.
    _push!(
        "Compete rows of two outcomes with a fitted time",
        θ -> logpdf(
            compete(:die => Exponential(θ[2]), :leave => Gamma(2.0, 1.5)), [
                seen(0.0, θ[1]), (origin = 0.5, die = missing, leave = 2.0),
            ]
        ),
        [3.0, 5.0], ()
    )

    # A death-or-no-event split scored by event time: a daily-windowed death,
    # and a case with no outcome by its follow-up time (the at-risk term).
    # A tuple, not a vector: the records differ in type, and a tuple keeps
    # each one's type so the objective infers a concrete return.
    cfr_records = (
        (origin = 0.0, death = 5.0, recover = missing, interval = 1.0),
        (
            origin = 2.0, death = missing, recover = missing, interval = 1.0,
            obs_time = 9.0,
        ),
    )
    _push!(
        "Resolve event-time record with follow-up",
        (θ, data) -> begin
            node = resolve(
                :death => Gamma(θ[1], 3.0), :recover => no_event();
                share = (; death = θ[2])
            )
            sum(r -> logpdf(node, r), data)
        end,
        [2.0, 0.3], (Constant(cfr_records),)
    )

    # A Parallel tree from a windowed origin: each branch's message is
    # computed on the origin window's Gauss-Legendre nodes and the messages
    # multiply there; one branch is left at risk by its follow-up time.
    parallel_records = [
        (
            onset_lower = 0.0, onset_upper = 1.0, admit = 3.0, report = missing,
            interval = 1.0, obs_time = 5.0,
        ),
    ]
    _push!(
        "Parallel event-time record from a windowed origin",
        (θ, data) -> begin
            tree = parallel(
                :onset_admit => Gamma(θ[1], 1.0),
                :onset_report => LogNormal(θ[2], 0.5)
            )
            sum(r -> logpdf(tree, r), data)
        end,
        [2.0, 1.0], (Constant(parallel_records),)
    )

    # Truncation on the admission: each record's likelihood is divided by the
    # probability its admission happened by its obs_time, from a windowed
    # onset.
    truncated_records = [
        (
            onset = 1.0, admit = 3.0, death = missing, interval = 1.0,
            obs_time = 5.0,
        ),
    ]
    _push!(
        "Chain event-time record truncated on admission",
        (θ, data) -> begin
            chain = sequential(
                :onset_admit => Gamma(θ[1], 1.0),
                :admit_death => LogNormal(θ[2], 0.4)
            )
            sum(r -> logpdf(truncated(chain; on = :admit), r), data)
        end,
        [2.0, 0.5], (Constant(truncated_records),)
    )

    # A uniform window convolved with a death-or-no-event split: the
    # primary-censored marginal. The convolution's quadrature bounds are taken
    # from an AD-stripped copy of the node (`primal_distribution`), and the
    # mixture's cdf goes through the AD-safe Gamma cdf.
    _push!(
        "Uniform window over a Resolve marginal logpdf",
        (θ, x) -> logpdf(
            convolved(
                Uniform(0.0, 1.0),
                resolve(
                    :death => Gamma(θ[1], 3.0), :recover => no_event();
                    share = (; death = θ[2])
                )
            ),
            x
        ),
        [2.0, 0.3], (Constant(4.5),)
    )

    # The same window over a race: its quadrature bounds come from the race's
    # primal copy, rebuilt from each cause's own primal copy.
    _push!(
        "Uniform window over a Compete marginal logpdf",
        (θ, x) -> logpdf(
            convolved(
                Uniform(0.0, 1.0),
                compete(:a => Gamma(θ[1], 1.0), :b => LogNormal(0.5, 0.4))
            ),
            x
        ),
        [2.0], (Constant(1.5),)
    )

    _push!(
        "Delays with a trend by day logpdf", trending_delays, [0.5, 0.05, 3.0],
        ()
    )

    # The kernels of `lower(tree, Expectation)`, weighted by lag so that a
    # gradient sees where the mass sits as well as how much there is. A
    # `max_delay` fixes every kernel's length, so a compiled tape can be
    # replayed at other parameters.
    weighted(ops) = sum(op -> sum(op.kernel .* (1:length(op.kernel))), ops)
    expected(tree) = weighted(lower(tree, Expectation; max_delay = 20))
    _push!(
        "Expectation kernels of a chain",
        θ -> expected(
            sequential(
                :onset_admit => Gamma(θ[1], θ[2]),
                :admit_death => LogNormal(θ[3], 0.4)
            )
        ),
        [2.0, 1.1, 0.5], ()
    )
    _push!(
        "Expectation kernels of a split",
        θ -> expected(
            resolve(
                :death => Gamma(θ[1], θ[2]), :discharge => LogNormal(1.0, 0.5);
                share = (death = θ[3], discharge = 1 - θ[3])
            )
        ),
        [2.0, 1.1, 0.3], ()
    )
    _push!(
        "Expectation kernels of a race",
        θ -> expected(
            compete(:a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], 0.4))
        ),
        [2.0, 1.1, 0.5], ()
    )
    _push!(
        "Expectation kernels of a race with a chain",
        θ -> expected(
            sequential(
                :onset => Exponential(2.0),
                :out => compete(
                    :worse => sequential(
                        :icu => Gamma(θ[1], θ[2]), :death => Gamma(2.0, θ[4])
                    ),
                    :better => LogNormal(θ[3], 0.4)
                )
            )
        ),
        [2.0, 1.1, 0.5, 1.3], ()
    )
    _push!(
        "Expectation kernels of a race with a cause on whole days",
        θ -> expected(
            compete(
                :a => Poisson(θ[1]), :b => Gamma(θ[2], θ[3]),
                :c => LogNormal(1.5, 0.4), :d => Weibull(2.0, 6.0),
                :e => Exponential(9.0)
            )
        ),
        [3.0, 2.0, 1.5], ()
    )
    _push!(
        "Expectation kernels of a step after a race",
        θ -> expected(
            sequential(
                :admit => compete(
                    :a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], 0.4)
                ),
                :death => Exponential(2.0)
            )
        ),
        [2.0, 1.1, 0.5], ()
    )
    # The same kernels with every number fitted. The splits wait for the new
    # form of `resolve`.
    _push!(
        "Expectation kernels of a chain, every number fitted",
        θ -> expected(
            sequential(
                :onset_admit => Gamma(θ[1], θ[2]),
                :admit_death => LogNormal(θ[3], θ[4])
            )
        ),
        [2.0, 1.1, 0.5, 0.4], ()
    )
    _push!(
        "Expectation kernels of a race, every number fitted",
        θ -> expected(
            compete(:a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], θ[4]))
        ),
        [2.0, 1.1, 0.5, 0.4], ()
    )
    # Short delays, so that the points the replay check reaches from here, up
    # to 2.5 times each number, keep the kernel's mass within lag 20.
    _push!(
        "Expectation kernels of a race with a chain, every number fitted",
        θ -> expected(
            sequential(
                :onset => Exponential(θ[5]),
                :out => compete(
                    :worse => sequential(
                        :icu => Gamma(θ[1], θ[2]),
                        :death => Gamma(θ[6], θ[4])
                    ),
                    :better => LogNormal(θ[3], θ[7])
                )
            )
        ),
        [2.0, 0.5, 0.2, 0.5, 0.8, 2.0, 0.3], ()
    )
    _push!(
        "Expectation kernels of a race with a cause on whole days, every " *
            "number fitted",
        θ -> expected(
            compete(
                :a => Poisson(θ[1]), :b => Gamma(θ[2], θ[3]),
                :c => LogNormal(θ[4], θ[5]), :d => Weibull(θ[6], θ[7]),
                :e => Exponential(θ[8])
            )
        ),
        [3.0, 2.0, 1.5, 1.5, 0.4, 2.0, 6.0, 9.0], ()
    )
    _push!(
        "Expectation kernels of a step after a race, every number fitted",
        θ -> expected(
            sequential(
                :admit => compete(
                    :a => Gamma(θ[1], θ[2]), :b => LogNormal(θ[3], θ[4])
                ),
                :death => Exponential(θ[5])
            )
        ),
        [2.0, 1.1, 0.5, 0.4, 2.0], ()
    )

    _push!(
        "Expectation kernels of a split with several endpoints",
        θ -> expected(
            resolve(
                :admitted => parallel(
                    :ward => Gamma(θ[1], θ[2]), :test => Gamma(2.0)
                ),
                :discharge => LogNormal(1.0, 0.5);
                share = (admitted = θ[3], discharge = 1 - θ[3])
            )
        ),
        [2.0, 1.1, 0.3], ()
    )

    # The expected births of a branching process over 30 days, through the
    # offspring mean, the birth and blocker rates and the gap between ancestors.
    function births(θ)
        b = branching(
            Poisson(θ[1]),
            compete(:birth => Exponential(θ[2]), :blocked => Exponential(θ[3]));
            seeds = Gamma(2.0, θ[4])
        )
        ops = lower(b, Expectation; max_delay = 20)
        y = ops.birth(
            ones(eltype(θ), 30); history = [zero(eltype(θ))],
            add = ops.seeds(30)
        )
        return sum(y)
    end
    _push!(
        "Expected births of a lowered branching", births, [1.5, 4.0, 8.0, 3.0],
        ()
    )

    function grouped_births(θ)
        b = branching(
            Poisson, [Gamma(2.0, θ[1] * g) for g in 1:2],
            Gamma(θ[2], 2.0); groups = reshape(θ[3:6], 2, 2)
        )
        ops = lower(b, Expectation; max_delay = 60)
        y = ops.birth(
            ones(eltype(θ), 2, 30); history = zeros(eltype(θ), 2, 1),
            add = ops.seeds(30)
        )
        return sum(ops.course(y)[1, :])
    end
    _push!(
        "Expected births of a branching with groups", grouped_births,
        [1.0, 2.0, 1.0, 0.4, 0.3, 0.7], ()
    )

    function moved_births(θ)
        ops = lower(moving_births(θ), Expectation; max_delay = 60)
        y = ops.birth(
            ones(eltype(θ), 2, 20); history = zeros(eltype(θ), 2, 1),
            add = ops.seeds(20)
        )
        return sum(ops.course(y)[1, :])
    end
    _push!(
        "Expected births of a branching with moves", moved_births, moving_at, ()
    )

    # Contacts blocked when their parent isolates, which is an average over the
    # time of isolation, in a course that may end otherwise.
    function blocked_births(θ)
        b = branching(
            Poisson(1.5),
            sequential(
                :onset => LogNormal(θ[1], 0.5), :isolation => Gamma(2.0, θ[2])
            ),
            compete(
                :birth => Gamma(θ[3], θ[4]),
                :blocked => varying(
                    Dirac; covariate = :parent_isolation,
                    reference = Dirac(Inf)
                )
            )
        )
        ops = lower(b, Expectation; max_delay = 30, cutoff = nothing)
        return sum(ops.birth(ones(20); add = ops.seeds(20)))
    end
    _push!(
        "Expected births of a child that reads its parent's event",
        blocked_births, [1.0, 1.5, 2.0, 2.5], ()
    )

    # A birth after a first step that races the parent's isolation.
    function delayed_births(θ)
        b = branching(
            Poisson(1.5), Gamma(θ[1], θ[2]),
            compete(
                :birth => sequential(
                    :ready => Gamma(θ[3], θ[4]), :birth => Gamma(2.0, θ[5])
                ),
                :blocked => varying(
                    Dirac; covariate = :parent_course,
                    reference = Dirac(Inf)
                )
            )
        )
        ops = lower(b, Expectation; max_delay = 30, cutoff = nothing)
        return sum(ops.birth(ones(20); add = ops.seeds(20)))
    end
    _push!(
        "Expected births after a race with the parent's event",
        delayed_births, [2.0, 2.5, 2.0, 1.5, 1.2], ()
    )

    # Births after an event, both with densities that are infinite at zero.
    function early_births(θ)
        after = varying(
            t -> affine(Gamma(0.5, 2.0); shift = t);
            covariate = :parent_course, reference = Gamma(0.5, 2.0)
        )
        child = compete(:birth => after, :blocked => Exponential(θ[3]))
        b = branching(Poisson(1.5), Gamma(θ[1], θ[2]), child)
        ops = lower(b, Expectation; max_delay = 20, cutoff = nothing)
        return sum(ops.birth(ones(15); add = ops.seeds(15)))
    end
    _push!(
        "Expected births after an event close to its parent's birth",
        early_births, [0.5, 3.0, 6.0], ()
    )

    # Dates known to the day, scored from a plan, with every number fitted. An
    # admission leads to a death, and a test follows the onset too. An admission
    # may be missing in the first of these: Enzyme compiles the other way of
    # scoring the records for each pattern of missing dates, which is slow.
    dated_rows = [
        (;
            onset = 0.0, admit = a, death = a + d, test = a, interval = 1.0,
            obs_time = 20.0 + a,
        ) for a in 0:7 for d in 0:3
    ]
    some_missing = [dated_rows; [(; r..., admit = missing) for r in dated_rows]]
    dated_tree(first, θ) = parallel(
        :path => sequential(
            :onset_admit => first, :admit_death => Gamma(θ[3], θ[4])
        ),
        :onset_test => LogNormal(θ[5], θ[6])
    )
    plain_dates(θ) = dated_tree(LogNormal(θ[1], θ[2]), θ)
    # Its density jumps at a fitted time, on a whole day.
    cut_dates(θ) =
        dated_tree(truncated(LogNormal(θ[1], θ[2]); upper = θ[7]), θ)
    # A date that may be wrong.
    mixed_dates(θ) = dated_tree(
        MixtureModel(
            [LogNormal(θ[1], θ[2]), LogNormal(θ[7], 1.0)], [1 - θ[8], θ[8]]
        ), θ
    )
    delays = [1.5, 0.5, 1.5, 1.0, 1.6, 0.5]
    # A tree that splits after the admission instead.
    later_split(θ) = sequential(
        :onset_admit => LogNormal(θ[1], θ[2]),
        :after => parallel(
            :death => Gamma(θ[3], θ[4]), :test => LogNormal(θ[5], θ[6])
        )
    )
    # The same dates to a range of days, the onset's too.
    date_ranges = map(enumerate(dated_rows)) do (i, r)
        (;
            onset_lower = -1.0 * (i % 2), onset_upper = 1.0 + i % 3,
            admit_lower = r.admit - i % 2, admit_upper = r.admit + 2.0,
            death_lower = r.death, death_upper = r.death + 1.0 + i % 4,
            test_lower = r.test, test_upper = r.test + 1.0, r.obs_time,
        )
    end
    for (name, tree, θ, rows) in (
            ("two branches", plain_dates, delays, some_missing),
            ("ranges of days", plain_dates, delays, date_ranges),
            ("a split after a later event", later_split, delays, dated_rows),
            (
                "a step cut at a fitted time", cut_dates, [delays; 8.0],
                dated_rows,
            ),
            ("a mixture", mixed_dates, [delays; 2.0; 0.2], dated_rows),
        )
        planned = ComposedDistributions.group_records(tree(θ), rows)
        _push!(
            "Dates scored from a plan logpdf, $name",
            (θ, planned) -> logpdf(tree(θ), planned), θ, (Constant(planned),)
        )
    end

    # Records of a tree that splits later, one at a time: in windows and exact,
    # with the event that the branches start at seen, missing or not yet
    # reached, and one that ends in an outcome.
    outcome_split(θ) = sequential(
        :onset_admit => LogNormal(θ[1], θ[2]),
        :after => parallel(
            :test => LogNormal(θ[3], θ[4]),
            :path => sequential(
                :icu => Gamma(θ[5], θ[6]),
                :out => resolve(
                    :death => Gamma(2.0, θ[7]), :discharge => Gamma(3.0);
                    share = (; death = 0.3)
                )
            )
        )
    )
    split_row(times, interval, obs_time) = (;
        NamedTuple{(:onset, :admit, :test, :icu, :death, :discharge)}(times)...,
        interval, obs_time,
    )
    m = missing
    split_rows = (
        split_row((0.0, 3.0, 4.0, 5.0, m, 9.0), 1.0, 20.0),
        split_row((0.0, m, 4.0, 5.0, 8.0, m), 1.0, 20.0),
        split_row((0.0, 3.0, m, m, m, m), 1.0, 7.0),
        split_row((0.0, m, m, m, m, m), 1.0, 7.0),
        split_row((0.0, 3.2, 4.1, 5.3, m, m), m, 9.0),
        split_row((0.0, m, 4.1, 5.3, m, 9.5), m, 19.0),
    )
    _push!(
        "Records of a tree that splits after a later event logpdf",
        (θ, rows) -> (d = outcome_split(θ); sum(r -> logpdf(d, r), rows)),
        [1.2, 0.5, 0.2, 0.6, 1.5, 1.1, 1.4], (Constant(split_rows),)
    )

    # A step on whole days, in a window wider than the next delay allows, and
    # one that can end at exactly the next event.
    function whole_days(θ)
        days = sequential(:a_b => Poisson(θ[1]), :b_c => Gamma(θ[2], θ[3]))
        fixed = sequential(:a_b => Dirac(3.0), :b_c => Exponential(θ[4]))
        wide = (a = 0.0, b_lower = 1.0, b_upper = 40.0, c = 25.3)
        tied = (a = 0.0, b_lower = 1.0, b_upper = 5.0, c = 3.0)
        return logpdf(days, wide) + logpdf(fixed, tied)
    end
    _push!(
        "Records with a wide window on whole days logpdf", whole_days,
        [20.0, 100.0, 0.05, 2.0], ()
    )

    # Records with dates missing beside a narrow delay, a mixture with a narrow
    # part and densities that are infinite at zero. The last has two in a row.
    unseen = (onset = 0.0, admit = m, death = 11.0)
    function hard_dates(θ)
        narrow, wide = LogNormal(1.5, θ[1]), LogNormal(2.0, θ[2])
        mixed = MixtureModel(
            [narrow, LogNormal(1.4, θ[2])], [θ[3], 1 - θ[3]]
        )
        chain(steps...) = sequential(
            map(=>, (:onset_admit, :admit_death), steps)...
        )
        three = sequential(
            :onset_admit => LogNormal(1.0, 0.4), :admit_ward => narrow,
            :ward_death => wide
        )
        return logpdf(chain(narrow, wide), unseen) +
            logpdf(chain(wide, narrow), (; unseen..., interval = 1.0)) +
            logpdf(chain(mixed, wide), unseen) +
            logpdf(chain(wide, Gamma(θ[4], 2.0)), unseen) +
            logpdf(three, (; onset = 0.0, admit = m, ward = m, death = 11.0))
    end
    _push!(
        "Records with a date missing beside narrow and steep delays",
        hard_dates, [0.005, 0.45, 0.3, 0.6], ()
    )

    return out
end

@doc raw"""
    replay_points()

Where to replay a compiled ReverseDiff tape of a scenario, by its name, when the
points the harness makes up are ones a model cannot reach, such as a shape or a
spread of exactly zero.
"""
function replay_points()
    return Dict(
        "Reconstructed shares logpdf" => [
            [0.6, 3.0, 0.1], [3.0, 0.7, 0.9], [8.0, 1.0, 0.5],
        ],
        # The cut has to stay on a whole day, after the last admission.
        "Dates scored from a plan logpdf, a step cut at a fitted time" => [
            [1.0, 0.8, 0.7, 2.0, 2.2, 0.9, 9.0],
            [2.0, 0.3, 3.0, 0.4, 1.0, 0.6, 30.0],
        ],
        # Too narrow for the plan, which scores one record at a time then.
        "Dates scored from a plan logpdf, two branches" => [
            [1.0, 0.8, 0.7, 2.0, 2.2, 0.9], [1.4, 0.05, 1.5, 1.0, 1.6, 0.5],
        ],
        "Dates scored from a plan logpdf, a mixture" => [
            [1.0, 0.8, 0.7, 2.0, 2.2, 0.9, 1.0, 0.5],
            [2.0, 0.3, 3.0, 0.4, 1.0, 0.6, 2.5, 0.05],
        ],
        # The function of the onset holds fitted numbers, so a tape is good for
        # onsets like the one it was recorded with. Others are an error, which
        # "averages over an event not seen" tests.
        "Branching birth before an unseen onset logpdf" => [
            [1.55, 0.5, 0.6, 1.9], [1.5, 0.48, 0.3, 1.2],
        ],
        "Moments of truncated and censored steps" => [
            [-1.0, 0.1, 0.5], [1.5, 1.2, 4.0], [0.0, 0.8, 1.0],
        ]
    )
end

end # module ADFixtures
