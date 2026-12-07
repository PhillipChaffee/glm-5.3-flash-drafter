# Reusable repository setup: evidence and recommendations

## Recommendation and scope

Recommendation: make `setup-repository` coordinate existing initializer and working-rule skills. Keep language templates in their canonical repository. Record the selected revision, local adaptations, and execution results in each adopting repository. Add research and teaching support only when the project needs them.

This report synthesizes four attributed research reports. Research A covers template provenance and drift, B covers enforcement evidence, C covers working-rule history, and D covers optional practices and portability. Their inspection context is 2026-10-24. Action timestamps below retain UTC dates, including 2026-10-25. This synthesis did not rerun their checks or independently fetch their sources.

The inspected project baseline is [`0120409b5003a187ac760391345a630fcf1fdc5a`][baseline]. The canonical template revision is [`4f982ea91585c6607bbba3a6a95da2555b88ded6`][canonical]. These are historical snapshots, not promises about current branches. Recommendations below are synthesis judgments. Reported execution results apply only to the cited revision and environment.

## Contents

- [Bootstrap and rule history](#bootstrap-and-rule-history)
- [Canonical source and adaptations](#canonical-source-and-adaptations)
- [Complete gate inventory](#complete-gate-inventory)
- [Execution evidence and limits](#execution-evidence-and-limits)
- [Rule authority and document ownership](#rule-authority-and-document-ownership)
- [Optional research and learning support](#optional-research-and-learning-support)
- [Adoption, maintenance, and skill dependencies](#adoption-maintenance-and-skill-dependencies)

## Bootstrap and rule history

The repository began with strict Python enforcement and pinned external sources. Later changes assigned document ownership, connected the tracker, and turned coding questions into procedures. The [README at the baseline][readme] identifies learning through reproducible experiments as the goal. Its milestone still separates approved design choices from unresolved dataset, software-stack, and compute decisions.

| Sequence | Immutable evidence | What changed |
| --- | --- | --- |
| Bootstrap | [`2544afc`][bootstrap-commit] | Imported the canonical Python baseline, source provenance, checksum verification, and development checks. |
| Tracker and ownership | [`13e4fae`][tracker-commit], PR #8 | Added tracker, triage, domain instructions, and an initial glossary. Also added authentication for private documentation links. |
| Lesson authoring | [`2750084`][authoring-commit], [`25d98a3`][authoring-pointer], [`e80e8ce`][authoring-layout], PR #11 | Added the seven-part authoring process, conditional reading pointers, and demand-driven supporting files. |
| Shared glossary | [`8a87043`][glossary-rule], [`2f94d60`][glossary-content], PR #12 | Required shared definitions and populated them. Example symbols and derivations remained local. |
| Repository-wide naming | [`72c5eea`][naming-commit], PR #13 | Required one term per concept across code, documentation, and sessions. |
| Coding procedures | [`5905904`][coding-commit], PR #14 | Added concrete actions and completion criteria for reuse, placement, dependencies, documentation, simplification, and evidence. |

Recommendation: preserve this order of adoption. Establish ownership before adding more documents. Populate known vocabulary before requiring authors to reuse it. Turn review questions into actions with observable completion criteria. [PR #14][coding-pr] explicitly leaves cross-session prompt effectiveness untested.

## Canonical source and adaptations

Research A observed that `PhillipChaffee/67-sus-95-clean` redirected to `PhillipChaffee/full-lint`. Its inspected `main` resolved to the canonical revision above, committed 2026-09-27 at 00:55:14 UTC. That revision exactly matches the project's [recorded baseline pin][manifest]. The main mismatch was installed-skill drift, not a newer canonical release.

The installed `~/.config/opencode/skills/init-python-repo/` contained two templates and instructions for five tools, four core commands, and Codecov. The [canonical initializer][python-initializer] copies 17 templates, installs ten pinned Python tools, uses a hashed lockfile, and describes Coveralls. The installed configuration ignored `FIX002`, which the canonical configuration enabled. Installed CI used tagged actions and direct installation, while canonical CI used commit-pinned actions and the lockfile.

The installed `add-language` also lacked explicit hygiene research and accepted-gap requirements. These local copies have no established source revision. Comparing their content exposed drift that their skill names alone did not reveal.

Recommendation: read the initializer and templates together at one recorded commit. The [canonical installer][installer] targets `~/.agents/skills/` and skips existing skills without `--force`. Running it does not establish which copy OpenCode loads.

Canonical provenance alone does not establish internal consistency. The [bootstrap record][bootstrap-record] reports a failed upstream sync check. Research A confirmed that canonical root Markdown configuration had `MD036` and `MD041` exceptions absent from all five language template copies. The [sync script][sync-script] treats that difference as failure. The initializer requires sync success.

Recommendation: resolve the mismatch upstream, or document an explicit exception and the selected files. Preserve the failed result. Also reconcile canonical prose that says "exactly two placeholders" with additional mutation, vulture, and import-contract substitutions. Its short bootstrap command list omits shared hygiene commands included in the full runner.

Of the 17 templates, seven remained byte-identical in the project: `.github/workflows/mutation.yml`, `.gitleaks.toml`, `.yamllint.yaml`, `osv-scanner.toml`, `requirements.in`, `requirements-lock.txt`, and `vulture-allowlist.py`. The ten adapted files changed package identity, ownership exclusions, workflows, or artifact ignores. [Bootstrap documentation][bootstrap-record] records the reasons without changing canonical thresholds.

Reusable adaptation points include package/test paths, real import boundaries, third-party exclusions, generated artifacts, and private-link access. Separate CI concurrency identities prevent independent jobs from canceling each other. Workflow lint paths must match the application layout. Those last two adaptations are candidates for canonical fixes. Model-specific paths and GPU exclusions require project decisions.

## Complete gate inventory

A gate is a check that can fail the run. At the inspected baseline, [`run-gates.sh`][runner] defines 21 local gates. [CI][ci] runs corresponding checks on pull requests and pushes to `main`. The tables describe this Python case, not universal language settings. Versions come from CI, the [Python configuration][pyproject], and [tool requirements][requirements].

### First-party code: six gates

| Gate | Tool and configured scope |
| --- | --- |
| Lint, docstrings, TODO markers | Ruff 0.16.6, stable `ALL` minus documented ignores, Google docstrings, line length 100, `FIX002` enabled, explicit test exceptions. |
| Formatting | `ruff format --check .`, including docstring examples. |
| Types | mypy 2.3.1, `strict=true`, `warn_unreachable=true`, Python target 3.12. |
| Tests and coverage | pytest 9.1.1, pytest-cov 7.1.0, coverage 7.16.0. Tests in `tests/`, package coverage, branch-inclusive aggregate floor 95%. |
| Cognitive complexity | complexipy 8.0.1, maximum 15 per function, `complexipy .`. |
| File length | Maximum 1000 effective lines per Python file, including tests. Excludes blanks, whole-line comments, and AST-recognized docstrings. |

First-party discovery excludes `reference/` and `upstream/` where configured. The [effective-lines implementation][effective-lines] also excludes environments and caches. Its explanatory claim reverses the comparison: 1000 effective lines is less restrictive than 1000 raw lines.

### Prose, supply chain, and artifacts: eleven gates

| Gate | Tool and configured scope |
| --- | --- |
| Spelling | typos 1.50.1. Excludes upstream/reference and lockfile. Explicit identifier exceptions. |
| Markdown | markdownlint-cli2 0.23.2. Excludes upstream/reference and `.venv`. Disables MD013, MD025, MD033, with code-block exception for MD010. |
| Links | lychee 0.24.2, 2 retries, 20-second timeout. Excludes coverage/upstream/reference/environment output. Private links need authentication. |
| Secrets | gitleaks 8.30.1, default rules, no configured allowlist. Local scan uses `detect --no-git --redact`; CI scans full Git history. |
| Duplication | jscpd 5.2.0, threshold 5. Excludes third-party trees, environments, templates, runner, CI file, coverage, and Markdown. |
| Advisories | OSV Scanner 2.5.1 scans project manifests/locks recursively, excluding `upstream`. No vulnerability suppressions. |
| Licenses | Same OSV scope. Allowlist includes `LGPL-3.0-only`; "permissive-only" is inaccurate. Version-specific metadata overrides cover vulture and libcst. |
| Shell lint | ShellCheck 0.11.0, tracked `*.sh` files. |
| Shell format | shfmt 3.14.0, tracked `*.sh` files. |
| Workflow YAML | yamllint 1.38.0, `.github/workflows/*.yml`. Disables line-length, document-start, and truthy-key checks. |
| Workflow semantics | actionlint 1.7.12, `.github/workflows/*.yml`. |

The [runner][runner] provides commands and exclusions. CI provides external tool pins and installation checksums. These exclusions reflect ownership boundaries. They do not establish that excluded dependencies are safe.

### Dependency structure and installation: four gates

| Gate | Tool and configured scope |
| --- | --- |
| Dependency use | deptry 0.25.1, undeclared/unused/transitive/dev-import rules, third-party exclusions and tool defaults. |
| Dead code | vulture 2.16, minimum confidence 60, package plus empty allowlist, tests excluded. |
| Import boundaries | import-linter 2.15. CLI above reference verifier, optional layer entries, shipped package cannot import pytest. |
| Lockfile | `pip install --require-hashes --dry-run -r requirements-lock.txt`. CI first installs that lock. |

The [import contracts][imports] describe actual modules. The lockfile command does not compare `requirements.in` with regenerated output. An "already satisfied" result does not rehash installed files.

### Separate mutation and reporting

[Mutation testing][mutation] changes code to test whether tests detect the change. mutmut 3.8.0 targets package source and `tests/`, with coverage addopts cleared. Scheduled execution is 04:17 UTC, plus manual dispatch. The configured floor is integer `100*killed//total >= 85`, with a 60-minute timeout.

Regular CI uses separate `test` and `hygiene` jobs, each with a 20-minute timeout. Later steps normally skip after a failure. Coveralls uses `if: always()` and `continue-on-error: true`, so it reports coverage without gating success.

## Execution evidence and limits

The [historical bootstrap record][bootstrap-record], dated 2026-10-23, reports Python 3.12.13 and all 21 local gates passing. It records 9 tests with 100% branch-inclusive coverage. `pytest -k 'not test_reports_modified_reference'` produced 8 passing tests, 94.29% coverage, and exit 1 against the 95% floor. The test remained in the repository. Researchers did not reproduce this negative proof or inspect its original raw log.

Research B inspected these GitHub execution records:

- [Bootstrap run 40062966839][bootstrap-run]: Both jobs passed at `2544afc`. Logs show Python 3.12.15, 9 tests, and 100% coverage.
- [Baseline run 40152684754][baseline-run]: Test/hygiene steps passed at the exact baseline, dated 2026-10-25 UTC. Logs show 9 tests, 100% coverage, 33 locked packages scanned by OSV, and 11 commits scanned without gitleaks findings.
- [Run 40151394559][failed-run]: Link checking failed on six HTTP 503 errors, exit 2. Later success does not erase this failure.

The baseline Coveralls upload returned "Unprocessable Entity" because private-repository subscription capacity was unavailable. The mutation API reported an active workflow with `total_count: 0` runs. Its execution and score remain unproven.

Branch protection, repository/inherited rulesets, and effective main-branch rules returned HTTP 403. The response requested a GitHub Pro upgrade or public visibility. Required merge enforcement remains inaccessible, even though authenticated metadata reported admin permission. Workflow success establishes neither branch protection nor successful optional reporting.

Source inspection found a shell-wrapper concern: lint/format loops can lose an earlier file failure when a later file passes. The runner lacks `errexit` or per-iteration aggregation there. Researchers did not reproduce it. Recommendation: test failure propagation through wrappers, including mutation boundaries and zero-total behavior, before claiming enforcement.

Actions use commit SHAs, and directly downloaded hygiene binaries have SHA-256 checks. npm tools and separately installed yamllint have version pins without committed transitive locks. `ubuntu-latest` and Python `"3.12"` float. Hygiene uses runner-provided Python. Local execution does not enforce tool versions or install prerequisites.

Research B found no virtual environment in the worktree. Available tools differed from CI: Ruff 0.15.8, OSV 2.6.0, and shfmt 3.14.1. Several Python tools were absent from PATH. Default Python 3.13.3 probes emitted missing-BLAKE2 errors. A separate Python 3.12.13 installation had only pip.

Fresh validation needs the pinned environment, external tools, writable caches, network access, and private-link authentication. These are dated machine observations, not portable prerequisites by path. The bootstrap verifier and successful CI did not require the DeepSpec submodule, which remained uninitialized in the inspected worktree.

The [reference verifier][verifier] checks 18 checksum records. Its tests cover malformed, missing, modified, and valid inputs plus limited metadata and CLI behavior. It does not validate tensors, GPU compatibility, DeepSpec, or complete manifest coverage. The historical excluded-upstream audit reported 105 vulnerabilities across 8 package versions. Source pins establish provenance, never runtime compatibility.

## Rule authority and document ownership

Recommendation: distinguish active session instructions, project conventions, and behavioral evidence. An installed policy file is not automatically active. Implementation and executed checks support behavior claims. Prose records intended conventions and rationale. When they disagree, record the conflict and inspect callers before changing either.

The [root instructions][agents] use conditional pointers to the coding, tracker, domain, and lesson guides. The [coding guide][coding-guide] requires reuse searches, caller inspection, responsibility-based placement, version-matched documentation, and independently established test expectations. These practices transfer across projects. Exact model identifiers, target dimensions, GPU assumptions, and research paths do not.

Recommendation: assign one owner to each fact, using existing equivalent files where available:

| Owner | Content and creation trigger |
| --- | --- |
| README | Goal, current milestone, navigation, established reproduction commands. |
| Active root instruction file | Naming rules, conditional pointers, evidence duties, adopted ownership policy. |
| Coding guide | Reuse, placement, dependency decisions, caller-focused documentation, simplification, evidence. |
| Domain guide | Ownership and conflict rules. Create a glossary when the first shared concept is resolved. |
| Tracker guide | Chosen tracker, repository identity, assignment, dependencies, resolution and closure conventions. |
| Provenance/result record | Canonical URL and revision, file mapping, adaptations, commands, environment, outcomes, missing checks. |
| Conditional records | ADRs for qualifying architectural choices, research for dated findings, contracts for adopted technical conventions. |

An ADR records an architectural decision and its rationale. The [domain guide][domain-guide] creates no placeholder glossary or ADR directory. The baseline has no tracked ADR files. Recommendation: preserve this demand-driven rule. It prevents empty documents from becoming competing authorities. Shared definitions belong in one glossary, while examples retain their assumptions and derivations locally.

The [tracker guide][tracker-guide] assigns ownership and uses native parent/blocking relationships as dependency truth. Recommendation: reuse those relationships so work readiness does not depend on stale prose lists. Search existing issues, read discussions, resolve against stated criteria, and record closure reasons. [Issue #3's resolution][issue-resolution] closed a planning question without certifying runtime compatibility.

Generic practices include scoped changes, present-state comments, measured performance claims, and protecting other sessions' work. Repository choices include tracker, triage vocabulary, import boundaries, license allowlist, and review policy. Worktrees and no-amend rules are adoptable policies, not language requirements. Worktree adoption needs an initial-commit boundary and explicit ownership. Machine-local scratch paths, credential workarounds, platform details, and delegated model preferences remain local.

Some inherited rules need reconciliation. The project glossary includes teaching vocabulary beyond the installed domain skill's context-specific scope. Its coding guide favors shared responsibility over automatic extraction whenever code repeats twice. Installed instruction-file preferences also require checking which files the host loads. Research C found no conversation comments or submitted/inline reviews on its four inspected PRs. Those records do not establish independent review or prove that a separate local PR-format policy applied.

## Optional research and learning support

Recommendation: when work depends on external implementations, record origins, immutable revisions, and reading paths. Preserve snapshot bytes and licenses, with checksums where needed. [Source notes][source-notes] demonstrate pointers to authoritative manifest/checksum records instead of duplicated values. Artifact inventories can distinguish listing, download/hash verification, successful loading, and reproduced results.

When the repository teaches concepts, add a mission and shared source index. The [authoring guide][authoring-guide] requires a coherent worked example, explicit assumptions, authoritative computation, independent expectations, and precision retained until display. Multiple renderers can consume the same outputs. Visual work also needs editable sources, render instructions, tested tool versions, and inspection of delivered controls and frames.

Machine validation, visual inspection, and user understanding need separate evidence. Passing arithmetic tests does not prove understanding. Sampled frames do not prove complete visual review. Topic-local notes can preserve feedback and remaining gaps without redefining shared terms.

The baseline is renderer-neutral. Research D corrected earlier "uncommitted" scoping with published side-branch commit [`7e2fdd5fc54015d9bb3f469ad07e0586cf1af915`][side-branch]. That immutable snapshot sets a future Manim Community default while retaining ManimGL 1.7.2 for the current artifact and deferring conversion. Publication does not establish merger into the inspected baseline. This is a project choice, not generic setup policy.

## Adoption, maintenance, and skill dependencies

Recommendation: use the following staged adoption, with explicit completion evidence:

1. Identify project purpose, languages, package layout, active instructions, and existing enforcement. Completion means the setup scope and preserved policies are explicit.
2. Select a canonical revision and its initializer. Compare installed copies and resolve sync conflicts. Completion means provenance and deviations are recorded.
3. Follow the initializer, then configure tracker/domain conventions through existing setup skills. Completion means paths, ownership, and conditional pointers match the project.
4. Run applicable gates and deliberate failure checks. Completion means commands, environment, metrics, exit codes, failures, and unexecuted checks are recorded.
5. Review the skill's behavior and deployment separately. Completion means the host discovers the intended copy and behavioral tests support the claimed workflow.

The [canonical language table][languages] covers Python, Rust, TypeScript, Go, and Shell. Select each language's initializer rather than copying Python settings. Shell has no type checker and explicitly refuses a cognitive-complexity gate. For an unsupported language, follow canonical [`add-language`][add-language] first. It requires official-source research, synchronized templates, documented gaps, and failure below 95% coverage. It stops when coverage tooling does not exist.

For polyglot repositories, design workflow composition separately. Initializers share destinations and can overwrite one another. For existing repositories, propose a scoped migration that preserves current layout and enforcement. The local new-repository policy does not mandate retrofitting existing projects.

The installed `setup-matt-pocock-skills` already handles exploration, tracker selection, conditional triage, and domain conventions. `domain-modeling` handles resolved terms and qualifying ADRs. Reuse these dependencies rather than copying their templates. Setup conventions alone do not create remote labels or a live decision map. Their inspected local files under `~/.config/opencode/skills/` have no established Git revision. Research C recorded blob fingerprints `7f6f576e2e54e0d287cbb9731ebe0343f54e50cf` and `9b97707e19ef1f590aada356f2b3f6bb881f91be`, respectively.

Local-only policy evidence also includes `~/.config/opencode/AGENTS.md`, `~/.agents/rules/new-repo-setup.md`, and `~/.agents/rules/git-worktrees.md`. Their revisions are unavailable. Writing dependencies are `writing-for-agents`, `avoid-ai-writing`, and `simple-english` in Plain mode. Their inspected installed revisions are also unavailable. Preserve canonical terms, attributed text, evidence limits, commands, numbers, and links during writing review.

Recommendation: keep the skill's ordered procedure short and bundle this report as conditional reference. The [Agent Skills specification][skill-spec] recommends progressive disclosure and a main file under 500 lines. Keep the authoritative directory in Git and deploy the whole directory. Record deployment revision and test discovery. [OpenCode v1][opencode-v1] ignores unknown frontmatter. [OpenCode v2][opencode-v2] accepts `disable-model-invocation` as an advertising-control alias while allowing explicit loading. It is not a portable authorization boundary. These findings are documentation-backed, not tested discovery behavior.

For updates, compare old canonical templates, new canonical templates, and adapted project files. Preserve justified changes, rerun checks, and update provenance together. Skill behavior requires separate testing against representative tasks. Historical repository results do not establish skill effectiveness. Missing review transcripts, runtime reproductions, branch-protection results, and mutation scores remain evidence gaps.

[baseline]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/tree/0120409b5003a187ac760391345a630fcf1fdc5a
[canonical]: https://github.com/PhillipChaffee/full-lint/commit/4f982ea91585c6607bbba3a6a95da2555b88ded6
[readme]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/README.md
[bootstrap-commit]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/2544afcd98480f60442adb6bd44cc15da0ca9741
[tracker-commit]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/13e4faec99fbdbd3d348036e6f47540e6df200ef
[authoring-commit]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/2750084d30f20e295349b19693d157afcfb386a0
[authoring-pointer]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/25d98a3324987fb2a0a543f5ec9a0aae791e4e09
[authoring-layout]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/e80e8cee7a6ba1da7279465861a7c81d2aeee814
[glossary-rule]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/8a8704394ed42e611fa120f5b9acf1373ed203b3
[glossary-content]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/2f94d6019fabd74d0a128aabb2fac2cf06da72e4
[naming-commit]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/72c5eeae0920537ce293ec10ff0452aafeed7167
[coding-commit]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/commit/5905904e02de887dde3d4de3d7b83313ffc38c5e
[coding-pr]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/pull/14
[manifest]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/UPSTREAMS.toml#L39-L45
[python-initializer]: https://github.com/PhillipChaffee/full-lint/blob/4f982ea91585c6607bbba3a6a95da2555b88ded6/python/init-python-repo/SKILL.md
[installer]: https://github.com/PhillipChaffee/full-lint/blob/4f982ea91585c6607bbba3a6a95da2555b88ded6/scripts/install-skills.sh#L7-L19
[bootstrap-record]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/docs/bootstrap-verification.md
[sync-script]: https://github.com/PhillipChaffee/full-lint/blob/4f982ea91585c6607bbba3a6a95da2555b88ded6/scripts/verify-sync.sh
[runner]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/run-gates.sh#L21-L65
[ci]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/.github/workflows/ci.yml
[pyproject]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/pyproject.toml
[requirements]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/requirements.in
[effective-lines]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/effective-lines-gate.sh
[imports]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/.importlinter
[mutation]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/.github/workflows/mutation.yml
[bootstrap-run]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/actions/runs/40062966839
[baseline-run]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/actions/runs/40152684754
[failed-run]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/actions/runs/40151394559
[verifier]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/glm_flash_drafter/references.py
[agents]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/AGENTS.md
[coding-guide]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/docs/agents/coding.md
[domain-guide]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/docs/agents/domain.md#L3-L19
[tracker-guide]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/docs/agents/issue-tracker.md#L22-L49
[issue-resolution]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/issues/3#issuecomment-6383354884
[source-notes]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/reference/transformers/SOURCE.md#L3-L8
[authoring-guide]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/0120409b5003a187ac760391345a630fcf1fdc5a/docs/learning/AUTHORING.md
[side-branch]: https://github.com/PhillipChaffee/glm-5.3-flash-drafter/blob/7e2fdd5fc54015d9bb3f469ad07e0586cf1af915/docs/learning/NOTES.md#L146-L152
[languages]: https://github.com/PhillipChaffee/full-lint/blob/4f982ea91585c6607bbba3a6a95da2555b88ded6/README.md#L35-L75
[add-language]: https://github.com/PhillipChaffee/full-lint/blob/4f982ea91585c6607bbba3a6a95da2555b88ded6/add-language/SKILL.md
[skill-spec]: https://agentskills.io/specification
[opencode-v1]: https://opencode.ai/docs/skills/#write-frontmatter
[opencode-v2]: https://opencode.ai/v2/docs/skills/
