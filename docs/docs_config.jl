# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Package-specific configuration read by the managed `make.jl`. It drives the
# Literate.jl tutorial pipeline and the README/index link rewrites, and lists
# the linkcheck URLs to ignore. The defaults below build a site with no
# tutorials, so a fresh package needs no edits here; fill these in as the docs
# grow. CensoredDistributions.jl's `docs/make.jl` is a worked example of the
# values these consts take.

# Tutorial source `.jl` files (Literate scripts) under `TUTORIALS_SUBDIR`.
#
# Light tutorials emit `@example` blocks that Documenter runs in-process; keep
# cheap tutorials here.
const LIGHT_TUTORIALS = [
    "composing-distributions.jl",
    "competing-outcomes.jl", "linear-chain.jl", "strata-uncertainty.jl",
    "event-skeletons.jl", "real-time-cfr.jl", "transmission-trees.jl",
]

# Heavy tutorials (live MCMC fits, multi-backend AD, plotting) are each
# executed once in a fresh subprocess so native/memory state cannot accumulate.
const HEAVY_TUTORIALS = String[]

# Where the tutorial `.jl` sources and rendered `.md` pages live, relative to
# `docs/src`.
const TUTORIALS_SUBDIR = "tutorials"

# Fast-build stubs (`--skip-notebooks`): `"file.md" => "# Heading"` pairs. The
# heading should preserve the tutorial's `@id` (e.g.
# `"# [Title](@id my-anchor)"`) so cross-references from other pages still
# resolve in a fast build.
const TUTORIAL_STUBS = [
    "composing-distributions.md" => "# [Composing distributions](@id composing-distributions)",
    "competing-outcomes.md" => "# [Competing outcomes: resolve versus compete](@id competing-outcomes)",
    "linear-chain.md" => "# [Delay chains, additive moments, and collapsing](@id linear-chain)",
    "strata-uncertainty.md" => "# [Multi-strata trees and parameter uncertainty](@id strata-uncertainty)",
    "event-skeletons.md" => "# [Event skeletons: reusable topologies with `@events`](@id event-skeletons)",
    "real-time-cfr.md" => "# [Estimating a case fatality ratio in real time](@id real-time-cfr)",
    "transmission-trees.md" => "# [Transmission trees with `branching`](@id transmission-trees)",
]

# The `docs/src/benchmarks/` Literate pipeline: AD-comparison report.
const HEAVY_BENCHMARKS = ["ad-comparison.jl"]

const BENCHMARK_STUBS = [
    "ad-comparison.md" => "# [AD backend comparison](@id ad-comparison)\n\n## [Choosing a backend](@id ad-backends)",
]

# Whether this package advertises itself as part of the EpiAware ecosystem: a
# "Part of the EpiAware ecosystem" section in the managed README block, and the
# EpiAware logo + org links in the docs footer. Opt-in and off by default — the
# kit scaffolds packages outside the org too, and they should carry no EpiAware
# branding. Set `true` in an EpiAware org package; the content it turns on is
# kit-managed and re-synced, so only this line is package-owned.
const ORG_BRANDING = true

# Regexes for URLs to skip during the (full-build) linkcheck, e.g. a page
# published by a separate workflow that is not yet live.
# - The stable docs URL 404s until the first tagged release deploys it.
# - The Discussions URL 404s until Discussions is enabled on the repo.
const LINKCHECK_IGNORE = [
    r"composeddistributions\.epiaware\.org/stable",
    r"github\.com/EpiAware/ComposedDistributions\.jl/discussions",
]

# README -> index.md link rewrites: `from => to` pairs applied line by line,
# e.g. rewriting an absolute docs URL to an in-site `@ref` so links stay within
# the built version.
const INDEX_REWRITES = Pair{String, String}[]

# Whether README ```julia blocks become runnable `@example readme` blocks on the
# generated home page. Keep `true` when the README's examples are real, runnable
# code; set `false` when they are illustrative (placeholder names) and must not
# execute.
const README_EXECUTE = true

# README headings whose whole section (heading + body, up to the next heading
# of the same or a higher level) is dropped when generating the home page. The
# managed badge block is always stripped via its `<!-- badges:start/end -->`
# markers; this list is the package-owned hook for omitting any OTHER named
# section from the home page (the managed build hardcodes none). Leave empty to
# keep the whole README — content tables and all.
const INDEX_STRIP_SECTIONS = String[]

# Whether the build generates the benchmark page (`src/benchmarks.md`): the
# package-owned `docs/benchmarks.md` prose hook plus the rendered performance
# history (the timeline published to the repo's `benchmarks` branch). Defaults
# to the `benchmarks` flag the package was scaffolded with; `false` drops the
# page and `make.jl` also omits its `pages.jl` nav entry.
const BENCHMARK_PAGE = true

# Benchmark suites to render on the history page (allowlist; empty shows all).
# The kit now parses the stacked timing and allocation history tables without
# leaking a phantom empty-named suite (EpiAwarePackageTools#227/#233) and guards
# the inventory against an empty anchor id (#238), so the earlier allowlist
# workaround is no longer needed and every suite renders.
const HISTORY_SUITES = String[]

# --- docs/pages.jl: the documentation skeleton ------------------------------
const TUTORIALS = [
    "Composing distributions" => "composing-distributions.md",
    "Competing outcomes" => "competing-outcomes.md",
    "Delay chains, additive moments, and collapsing" => "linear-chain.md",
    "Multi-strata trees and parameter uncertainty" => "strata-uncertainty.md",
    "Event skeletons: reusable topologies with @events" => "event-skeletons.md",
    "Estimating a case fatality ratio in real time" => "real-time-cfr.md",
    "Transmission trees with branching" => "transmission-trees.md",
]

const HOW_TO_GUIDES = [
    "Time- and covariate-varying distributions" => "varying-distributions.md",
    "Censoring every event of a tree" => "censoring-every-event.md",
    "Timing a delay from another event" =>
        "delays-from-another-event.md",
    "FAQ" => "faq.md",
]

const EXPLANATION = [
    "Concepts" => "concepts.md",
    "Records, censoring and follow-up" => "records-and-censoring.md",
    "Scope and boundary" => "scope-and-boundary.md",
]

const REFERENCE = Pair{String, String}[]

const DEVELOPMENT_EXTEND_PAGE = "Extending" => "developer/extending.md"
