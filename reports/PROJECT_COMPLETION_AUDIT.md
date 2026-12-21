# Project Completion Audit — Mobility Insights Casablanca–Settat

**Repository:** `houda-ajeouali/analyse2`  
**Branch:** `audit/data-provenance-clarity`  
**Audit scope:** GitHub branch snapshot and the evidence currently committed in the repository.  
**Important:** this report does not claim access to uncommitted files on a contributor's local machine.

## 1. Executive status

The repository contains a substantial, feature-complete Streamlit application with 14 navigation pages, a consolidated dataset of 6,724 rows × 48 columns, 12 geographic layers, statistical analysis, forecasting, and GIS functionality.

The project is **functionally advanced, but not fully release-verified**. The remaining release gates are a fresh remote CI run, classification of the latest local test warnings, and acquisition/archival of missing primary source artifacts.

## 2. Evidence-backed quality status

| Area | Current evidence | Status |
|---|---|---|
| Application structure | 14 active pages documented and asserted by CI smoke test | Implemented; remote run not verified |
| Production dataset | 6,724 × 48; duplicate-key and SHA-256 checks defined in CI | Integrity checks specified |
| GIS | 12 geographic layers documented; WGS84 / UTM 29N workflow | Implemented; remote run not verified |
| Critical audit findings | MI-001 to MI-005 recorded as fixed and covered by regression tests | 5/5 P0 marked fixed |
| Correction tracker | 80 findings: 70 fixed and verified, 7 mitigated, 3 blocked by external data | 87.5% marked fixed |
| KPI validation | 12 validation rows in `KPI_VALIDATION.csv`, each marked PASS | 12/12 recorded PASS |
| Local test report | 217 passed, 0 failed, 25 warnings; 67% coverage; 163.62 seconds, reported for 21 December 2026 | Reported locally; not independently rerun here |
| GitHub Actions | CI workflow exists for Python 3.11 and 3.12 | No run evidence returned for the audited commit |
| Deployment | Streamlit Community Cloud instructions and runtime requirements are present | Deployment procedure documented; live deployment not verified |

## 3. Data provenance — major scientific limitation

The dataset contains 6,724 observations. Its internal classification reports 420 rows labelled `Reelle_Officielle` and 42 labelled `Calculee_Donnees_Reelles` (462 rows, 6.87%). The remaining 6,262 rows (93.13%) are mixed, interpolated, or model-estimated.

The source register lists 18 tabular source references, but currently marks the primary source artifact as unavailable in the repository for each. Therefore, the 6.87% figure is an **internal data-status classification**, not proof that all corresponding source documents have been independently archived and verified.

Three correction items remain blocked by external primary data. They must not be closed by inventing values or replacing missing evidence with synthetic data.

## 4. Release blockers and next actions

1. **Run CI on the current branch.** Confirm both Python 3.11 and 3.12 jobs, dataset integrity, all tests, and the application smoke test. The existence of the workflow is not evidence that it passed.
2. **Classify the 25 reported warnings.** Capture the full `pytest -ra` output, identify warning sources, and fix only actionable project warnings. Do not describe warnings as failures without evidence.
3. **Archive primary source evidence.** Obtain the missing HCP, NARSA/METL, ONCF, ADM, and operator source tables/reports; record document identifiers, publication dates, extraction dates, and checksums. Until then, preserve provisional labels.
4. **Verify the deployed application.** If publishing to Streamlit Community Cloud, test all 14 pages, the GIS map, data filters, exports, and forecasting on the deployed URL.
5. **Reconcile local and remote Git states.** This report covers the GitHub branch only. Before release, review any local uncommitted or untracked changes separately and preserve them.

## 5. Final verdict

**Status: READY FOR FINAL VALIDATION — NOT YET CERTIFIED AS A VERIFIED RELEASE.**

The application and core analytical work are substantially implemented. A release claim should be made only after a fresh successful GitHub Actions run, warning review, and explicit acknowledgement of the unresolved external-source limitations.

## 6. Update — draft validation pull request (21 December 2026)

A draft pull request was opened against `main` to request a fresh validation without merging any code:

- PR #2: https://github.com/houda-ajeouali/analyse2/pull/2
- Head: `audit/data-provenance-clarity` at `5e5fbe5d31398efd512170caf70876e5d80ee91f`
- Base: `main` at `b1e5a99ddc5691e59d9dcc50a6254dc3f8d8e9bb`
- Scope at opening: 231 commits, 59 changed files.
- PR state: open, draft, not merged.

After opening the draft PR, the GitHub integration returned no workflow runs for the head SHA and no commit status checks. Therefore, CI has **not been verified as triggered**. This report does not infer whether Actions are disabled, restricted by repository settings, or delayed. A repository maintainer should inspect the Actions tab and repository Actions permissions.

The draft PR is intentionally not merged. Its mergeability was reported as false at creation; resolve branch conflicts/review requirements only after inspecting GitHub's PR page and CI state.

- CI workflow follow-up: added a `workflow_dispatch` trigger and a 45-minute job timeout in `.github/workflows/ci.yml`. This enables a maintainer to start the same validation manually from the GitHub Actions tab if repository Actions are enabled. It does not itself prove that a run has executed.
