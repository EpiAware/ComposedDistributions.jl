# Event-keyed records: scoring a tree whose events are exact, windowed or
# missing. The cost follows what is observed: exact events score by densities,
# windows by quadrature over their nodes, and missing events by the
# convolution of the steps either side of them.

SUITE["Event records"] = BenchmarkGroup()

let
    g = Gamma(2.0, 1.0)
    l = LogNormal(0.5, 0.4)
    race = compete(:death => Gamma(2.0, 3.0), :recover => Gamma(3.0, 1.0))
    chain = sequential(:onset_admit => g, :admit_death => l)
    to_race = sequential(:onset_admit => g, :admit_out => race)
    records = (
        "chain exact" => (chain, (onset = 0.0, admit = 1.5, death = 3.0)),
        "chain daily" => (
            chain, (onset = 0.0, admit = 1.5, death = 3.0, interval = 1.0),
        ),
        "chain missing admit" => (
            chain, (onset = 0.0, admit = missing, death = 3.0),
        ),
        "chain follow-up" => (
            chain,
            (onset = 0.0, admit = 1.5, death = missing, obs_time = 4.0),
        ),
        "race daily" => (
            to_race,
            (
                onset = 0.0, admit = 1.5, death = 4.0, recover = missing,
                interval = 1.0,
            ),
        ),
        "race missing admit daily" => (
            to_race,
            (
                onset = 0.0, admit = missing, death = 4.0, recover = missing,
                interval = 1.0,
            ),
        ),
        "report beside a chain to a split daily" => (
            parallel(
                :onset_report => l,
                :path => sequential(
                    :onset_admit => g,
                    :admit_out => resolve(
                        :death => g, :discharge => l; share = (; death = 0.3)
                    )
                )
            ),
            (
                onset = 0.0, report = 2.0, admit = 1.0, death = 4.0,
                discharge = missing, interval = 1.0,
            ),
        ),
    )
    for (name, (tree, record)) in records
        SUITE["Event records"][name] = @benchmarkable logpdf($tree, $record)
    end
end
