# A course with an outcome that is a chain, as a stay on a ward that may go on to
# intensive care.

@testsnippet ChainCourses begin
    using ComposedDistributions, Distributions, Random

    onset, home = Gamma(2.0, 1.0), Gamma(2.0, 2.5)
    icu, out, gt = Gamma(2.0, 2.0), Gamma(3.0, 2.0), Gamma(3.0, 1.0)
    worse = sequential(:ward_icu => icu, :icu_out => out)
    split = resolve((; home, worse); share = (; home = 0.6))
    race = compete((; home, worse))
    course(node) = sequential(:onset => onset, :stay => node)
    # The score of a course followed for a time `D`, by hand.
    function by_hand(node, c, D)
        c.onset === missing && return logccdf(onset, D)
        total, left, s = logpdf(onset, c.onset), D - c.onset, c.stay
        raced = node === race
        if s.home !== missing
            return total + logpdf(home, s.home) +
                (raced ? logccdf(icu, s.home) : log(0.6))
        elseif s.icu !== missing
            total += logpdf(icu, s.icu) +
                (raced ? logccdf(home, s.icu) : log(0.4))
            return total + (
                s.out === missing ? logccdf(out, left - s.icu) :
                    logpdf(out, s.out - s.icu)
            )
        end
        raced && return total + logccdf(home, left) + logccdf(icu, left)
        return total + log(0.6 * ccdf(home, left) + 0.4 * ccdf(icu, left))
    end
    ended(s) = coalesce(s.home, s.out, Inf)
end

@testitem "a course with a chain as an outcome: draws and scores" setup = [
    ChainCourses,
] begin
    for node in (split, race)
        law = branching(Poisson(1.5), course(node), gt)
        inside = 0
        for seed in 1:30
            tree = rand(Xoshiro(seed), law; max_time = 12.0)
            D, cases = tree.obs_time, tree.individuals
            score = sum(cases) do c
                n = logpdf(Poisson(1.5), c.n_children)
                return n + by_hand(node, c.course, D - c.birth_time)
            end
            score += sum(tree.children; init = 0.0) do c
                c.time === missing || return logpdf(gt, c.time)
                return logccdf(gt, D - cases[c.parent].birth_time)
            end
            @test logpdf(law, tree) ≈ score
            for c in cases
                s = c.course.stay
                # Nothing after the end of follow-up is in the record.
                seen = filter(!ismissing, values(s))
                all(<=(D - c.birth_time), c.course.onset .+ seen) || @test false
                inside += s.icu !== missing && s.out === missing
            end
        end
        # Some were in intensive care at the end.
        @test inside > 5
    end
end

@testitem "a course with a chain as an outcome: a forecast goes on" setup = [
    ChainCourses,
] begin
    for node in (split, race)
        law = branching(Poisson(0.8), course(node), gt)
        for seed in 1:20
            tree = rand(Xoshiro(seed), law; max_time = 12.0)
            later = rand(Xoshiro(seed), law; given = tree)
            for (c, d) in zip(tree.individuals, later.individuals)
                D = tree.obs_time - c.birth_time
                was, is = c.course.stay, d.course.stay
                was.icu === missing || @test is.icu == was.icu
                was.out === missing || @test is.out == was.out
                was.home === missing || @test is.home == was.home
                @test ended(is) < Inf
                ended(was) < Inf || @test d.course.onset + ended(is) > D
            end
        end
    end
end

@testitem "a course with a chain as an outcome: births during a stay" setup = [
    ChainCourses,
] begin
    R = 2.0
    for node in (split, race), from in (:birth, :onset)
        law = branching(Poisson(R), course(node), during(from; until = :stay))
        # The average stay, to the end of whichever outcome happens.
        average = sum(
            p * mean(outcome_time(node, name))
                for (name, p) in pairs(probs(node))
        ) + (from === :birth ? mean(onset) : 0.0)
        for seed in 1:15
            tree = rand(
                Xoshiro(seed), law; max_time = 14.0, observed = :births
            )
            score = sum(tree.individuals) do c
                D, x = tree.obs_time - c.birth_time, c.course
                start = from === :birth ? 0.0 : coalesce(x.onset, Inf)
                stop = coalesce(x.onset, Inf) + ended(x.stay)
                born = count(k -> k.parent == c.id, tree.children)
                return by_hand(node, x, D) + born * log(R / average) -
                    R / average * max(min(stop, D) - start, 0.0)
            end
            @test logpdf(law, tree) ≈ score rtol = 1.0e-7
        end
    end
    @test_throws "Say `until = :stay`" branching(
        Poisson(R), course(split), during(:onset)
    )
end

@testitem "a course with a chain as an outcome: groups, moves and sizes" setup = [
    ChainCourses,
] begin
    one = course(split)
    K = [0.8 0.8; 0.7 0.7]
    for more in ((;), (; moves = [-0.2 0.1; 0.2 -0.1]))
        shared_law = branching(Poisson, one, gt; groups = K, more...)
        each = branching(Poisson, [one, one], gt; groups = K, more...)
        for seed in 1:10
            tree = rand(Xoshiro(seed), shared_law; max_time = 12.0)
            @test isfinite(logpdf(shared_law, tree))
            @test logpdf(shared_law, tree) ≈ logpdf(each, tree)
        end
    end
    closed = branching(
        Poisson, course(race), gt; groups = [2.0;;], sizes = [20]
    )
    @test isfinite(logpdf(closed, rand(Xoshiro(4), closed)))
end

@testitem "a course with a chain as an outcome: a child that reads its end" setup = [
    ChainCourses,
] begin
    reads = varying(t -> gt + min(t, 20.0); covariate = :parent_stay)
    law = branching(Poisson(0.8), course(split), reads)
    tree = first(
        t for t in (rand(Xoshiro(s), law) for s in 1:200)
            if 10 <= length(t.individuals) <= 30
    )
    whole = sum(tree.individuals) do c
        by_hand(split, c.course, Inf) + logpdf(Poisson(0.8), c.n_children)
    end
    whole += sum(tree.children) do c
        x = tree.individuals[c.parent].course
        return logpdf(gt, c.time - min(x.onset + ended(x.stay), 20.0))
    end
    @test logpdf(law, tree) ≈ whole
end
