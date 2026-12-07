# Reusable repository setup

Recommendation: reuse the canonical language initializer, then add project-owned working rules with explicit document ownership. Keep source revisions, adaptations, and execution evidence together. Add research and teaching support when the project needs them.

The [bundled research reference](../../skills/setup-repository/references/research.md) reconstructs this repository's bootstrap and rule history at `0120409b5003a187ac760391345a630fcf1fdc5a`. It covers Python, Rust, TypeScript, Go, and Shell selection, installed-skill drift, the 21 local gates, observed CI runs, and staged adoption. It also separates generic practices from project choices and machine-local policy.

The evidence has limits. Canonical template synchronization failed, branch-protection APIs were inaccessible, and mutation testing had no observed runs. Researchers identified a shell-wrapper concern through inspection but did not reproduce it. Historical coverage results do not establish fresh validation or runtime compatibility.

The [setup-repository skill](../../skills/setup-repository/SKILL.md) applies these findings through existing initializer and tracker/domain skills. Its [behavioral test record](setup-repository-validation.md) includes the test cases, observed omissions, results, and limits. Copy the whole skill directory when installing it elsewhere.
