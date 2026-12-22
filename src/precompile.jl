# Compile the first draw, score and print of a chain, a tree with a probability
# split and a race, so they are quick in a new session.

using PrecompileTools: @compile_workload, @setup_workload

@setup_workload begin
    rng = Random.Xoshiro(1)
    @compile_workload begin
        delay, other = Distributions.Gamma(2.0, 1.0), Distributions.LogNormal()
        chain = sequential(:onset_admit => delay, :admit_death => other)
        tree = compose(
            (
                path = sequential(
                    :onset_admit => delay,
                    :outcome => resolve(
                        :death => (delay, 0.3), :discharge => other
                    )
                ),
                onset_report = delay,
            )
        )
        race = compete(:recover => delay, :die => other)
        for d in (chain, tree, race)
            logpdf(d, rand(rng, d))
            show(IOBuffer(), MIME("text/plain"), d)
        end
    end
end
