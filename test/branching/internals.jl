# The branching folder reads only these internals from the rest of the
# package, so that it can later stand alone as its own package. The list is
# pinned: a new one fails here, and should be either moved into the folder or
# added on purpose.
@testitem "branching uses a fixed list of package internals" begin
    using ComposedDistributions
    folder = joinpath(pkgdir(ComposedDistributions), "src", "branching")
    code = join(
        (read(joinpath(folder, f), String) for f in readdir(folder)), "\n"
    )
    # Comments and strings name things without using them.
    code = replace(code, r"#[^\n]*" => "", r"\"(?:[^\"\\]|\\.)*\"" => "\"\"")
    names(pattern) = Set(m[1] for m in eachmatch(pattern, code))
    called = names(r"\b(_[a-z][A-Za-z0-9_!]*)\s*\(")
    # A definition starts a line: a function, a struct, a constant, or a
    # one-line method.
    head = "(?:[^\\n=]*\\bfunction\\s+|struct\\s+|const\\s+)?"
    defined = names(Regex("(?m)^" * head * "(_[A-Za-z0-9_!]+)\\s*[({=]"))
    @test setdiff(called, defined) == Set(
        [
            "_as_leaf", "_break_value", "_child_types", "_chosen_again",
<<<<<<< HEAD
            "_data_float", "_draw_after", "_draw_outcome_after",
            "_event_names_of", "_event_times_after",
            "_fitted", "_is_no_event", "_is_nonterminal",
=======
            "_data_float", "_draw_concrete", "_event_names_of",
            "_event_times_after", "_fitted", "_is_no_event", "_is_nonterminal",
>>>>>>> claude/open-outcomes
            "_log_average", "_log_chance_of", "_moving_points",
            "_nonterminal_marginal_error", "_offset", "_one_of_times_logpdf",
            "_outcome_sublaw",
            "_score_term", "_score_type", "_settle",
            "_step_logpdf", "_tree_leaves", "_value_names",
            "_value_names_of", "_walk_edge!", "_walk_times",
            "_watch_points",
        ]
    )
end
