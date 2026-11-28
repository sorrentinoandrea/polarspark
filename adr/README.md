# Architecture decision records

Each file records one decision: the problem, what we chose, what we rejected and why.
Records are numbered and never renumbered. To change a decision, add a new record that
supersedes the old one and update the old one's status line.

| # | Title | Status |
|---|---|---|
| [0001](0001-column-identity-and-hardening-plan.md) | Column identity and the adapter hardening plan | Accepted |
| [0002](0002-adapter-hardening-roadmap.md) | Adapter hardening roadmap: all tracks, column work first | Accepted |
| [0003](0003-column-identity-delivery-plan.md) | Column identity delivery plan: one pull request per stage | Accepted |
| [0004](0004-identity-before-internal-names.md) | Column identity before internal names: the plan keeps display names until stage 6 | Proposed |

Start with 0002 for the overall order, then 0001 for the active work, then 0003 for how
that work is split into pull requests and which one is next.
