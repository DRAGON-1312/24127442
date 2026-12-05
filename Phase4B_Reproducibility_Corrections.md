# Phase 4B post-correction full evidence verification

**Scientific reproducibility: PASS. All B-1/B-2/B-3 blockers are resolved in the
saved full runs. N-3 presentation is now verified PASS.** This
verification does not claim independent acceptance. No models were refitted, no
full experiments were rerun, and no canonical results or methodology were changed
by this post-correction verification.

## Final correction matrix

| Item | Verdict | Verified full evidence |
| --- | --- | --- |
| B-1 | PASS | All regenerated encoding scientific exports and packet payloads agree with accepted evidence through the same CSV semantics; only approved compute_seconds/seconds are excluded. Byte integrity is checked separately. |
| B-2 | PASS | Main and isolated completions validate against current section-scoped dependencies and actual canonical Cooperlake libraries/cores/binaries/threads. Both cold runs have zero cache hits. Prior dependency regression tests remain recorded. |
| B-3 | PASS | Isolated full execution regenerated missing 4.6/4.7 caches and completed all 23 code cells without historical commit/cache bypasses. Both generations verify with estimator fitting entry points prohibited. |
| 43 encoding / 122 selection units | PASS | All complete units verify read-only in main and isolated workspaces; same complete experiment grid as archived originals. |
| 24 canonical scientific CSVs | PASS | Byte-identical across initial preservation snapshot, student archive, current main results and isolated results; student archival hash inventory also matches. |
| Regenerated scientific equality | PASS | All original scientific packet tables match, ignoring only approved timing fields. The sanctioned 60 supplementary F/Chi-square/p-value records are the only added scoring diagnostic records. All 15 isolated regenerated Phase 4A tables also match accepted science. |
| Selected configurations | PASS | F1-E1 and RFE-50 selected in both full generations; accepted MICE/Keep/StandardScaler unchanged. |
| N-1/N-2/N-4 | PASS | Repaired scientific math and portable reporting remain present; auxiliary-regression explained variance is distinguished from PCA variance. Prior rendered-math inspection is preserved. |
| N-3 | PASS | All 60 saved records are parsed into explicit numeric statistic/p_value columns and fully rendered: 35 ANOVA F and 25 Chi-square rows. Every displayed number matches saved evidence exactly, with no truncated rows or JSON. |
| N-5 | PASS | Regenerated PCA and t-SNE axes are labeled and visually inspected. Six embedded notebook PNGs exactly match verified isolated figure bytes. |
| N-6/N-7/N-8 | PASS | Isolated preservation tests remain recorded; five CSVs are registered with phase-aware requirements. Approved selection expressions and classifier configuration remain unchanged. |
| D-1 | PASS | execution.json is full/PASS with genuine counts 1..23. After the N-3 fix, the published notebook is byte-identical to the new cache-only executed reporting copy, retains genuine counts 1..23 and has no error outputs. The previous isolated full notebook is preserved. TOC and successful warnings-as-errors build include Notebook 02; no incomplete Text chapter is included. |
| D-3 | PASS | Both regenerated section manifests contain positive measured seconds. Original unmeasured selection wall time is still explicitly unknown. |
| Original archives | PASS | 757 original scientific/provenance files match the pre-correction snapshot byte-for-byte. Operational writer.lock files are excluded from this archival comparison. |
| Build / whitespace | PASS | Post-correction warnings-as-errors book build and git diff --check pass. |

## Exact measurements and provenance

| Generation | Encoding seconds | Selection seconds | Cache hits |
| --- | --- | --- | --- |
| Student main cold regeneration | 11.945749600010458 | 134.34995439997874 | 0/43; 0/122 |
| Isolated clean-copy full notebook | 11.791456200007815 | 141.68779480000376 | 0/43; 0/122 |
| Original experiments | 10.844545500003733 | Not measured | Historical evidence |

These are the measured section-invocation `seconds` fields, not a measurement of
total notebook wall time or a sum of historical and regeneration durations.
The original Section 4.7 summed CV compute_seconds remains
**19.866022299887845**; it excludes scoring, descriptive PCA/t-SNE and overhead and
must not be substituted for its missing total wall time. Neither this original
observation nor its original completion manifest was rewritten.

The active requested core is Cooperlake. Both NumPy and SciPy's verified OpenBLAS
libraries report Cooperlake and one thread, with binary identities matching the
manifests; all six thread controls are 1. The verifier was additionally run with
Pipeline, LogisticRegression, PCA and t-SNE fitting entry points patched to raise,
so the post-correction check could not refit those models.

No Selection remains 0.8013495967976905 and RFE-50 remains 0.7968645654436495,
with gap 0.004485031354040991 and 26 rather than 51 classifier-input columns.
Archived predictions, probabilities, masks, PCA diagnostics and visualization
coordinates match regenerated scientific payloads. No post-hoc tolerance or solver
change is used. Supplementary PCA solver experiments remain reviewer-reported;
Codex has not independently repeated them.

## Evidence locations

- Student original archive:
  `data/processed/evidence_archive/student_reproduction_1796438570817957300/`.
  Contains original encoding/selection directories, results, notebook and
  `official_hashes.json`.
- Initial pre-correction snapshot:
  `data/processed/fast/phase4/review_corrections/1796437465506834200/`.
- Main regenerated completions:
  `data/processed/full/phase4/encoding/completion.json` and
  `data/processed/full/phase4/selection/completion.json`.
- Successful isolated full execution:
  `data/processed/isolated_reproduction/1796438765275634700/execution.json`,
  its `book/02_preprocessing_tabular.ipynb`, and its two full completion manifests.
- Published notebook: `book/02_preprocessing_tabular.ipynb`, SHA-256
  `6180beb85d7dd6fe96a3e4421a1c1b1a7aec29bc164f35ef8d2ce3831f30f44c`.
- New guarded verification: `data/processed/fast/phase4/review_corrections/verify_post_correction.py`;
  full results and all 24 canonical hashes in
  `data/processed/fast/phase4/review_corrections/post_correction/verification.json`.
- Full untruncated statistical supplement exported from verified saved records:
  `data/processed/fast/phase4/review_corrections/post_correction/supplementary_statistics.csv`
  (60 rows, no recalculation/refit).
- Logs: `data/processed/fast/phase4/review_corrections/post_correction_verification.log`
  and `post_correction_book.log`; actual built chapter is
  `book/_build/html/02_preprocessing_tabular.html`.

## Final N-3 presentation verification

Only notebook code cell 54's reporting source changed. It parses the existing
JSON diagnostics into `fold`, `attribute`, `test`, `statistic` and `p_value` columns;
no ANOVA/Chi-square calculation is performed. HTML rendering is explicitly
untruncated and uses round-trip-safe numeric formatting, including scientific
notation for small p-values. Expected-frequency diagnostics are reported separately.
The code asserts 60 unique records, 12 per fold: 35 numeric ANOVA F reports and
25 categorical Chi-square reports. No selection rule or interpretation changed.

The entire notebook was genuinely executed in order using read-only adapters for
its already verified prerequisite caches. Fitting, ANOVA/Chi-square/MI computation
and experiment writes were prohibited during this execution. This avoids even
warm experimental runners recomputing statistics or rewriting run metadata. The
execution-only providers and the exact guarded execution notebook are retained
for audit; they are not added to the published notebook source. No execution
counts were manually renumbered: all 23 code cells executed sequentially.

Verification inspected the actual built chapter's `section47-statistics` table:
exactly 60 complete body rows and five named columns, no ellipses or abbreviated
JSON; every parsed numeric value equals its saved diagnostic value exactly.
All 24 canonical CSVs and every protected experiment artifact remain byte-identical.
Warnings-as-errors book build and git diff --check pass.

Evidence:

- `book/02_preprocessing_tabular.ipynb`: refreshed full cached outputs, counts 1..23.
- `book/_build/html/02_preprocessing_tabular.html#section47-statistics`: complete
  rendered numeric table.
- `data/processed/fast/phase4/review_corrections/n3_presentation/verification.json`:
  rendered-value equality, preservation checks, counts and hashes.
- Same evidence directory: `execution.json`, `statistics_displayed.csv`,
  `statistics_table.html`, `book_build.log`, `render_verification.log`,
  `preservation_before.json`, original `notebook_before.ipynb`,
  `executed_with_readonly_guards.ipynb` and `notebook_refreshed.ipynb`.
- Execution-only audit helpers in the parent directory: `fix_n3_presentation.py`,
  `n3_readonly_providers.py` and `verify_n3_rendered.py`; `n3_execution.log` records
  the cache-only execution. The old post-correction N-3 visibility limitation
  is historical and superseded by this verification.

## Readiness recommendation and remaining limits

**Ready for targeted independent re-review of B-1/B-2/B-3 and N-3.** The remaining
N-3 presentation issue is resolved. All sixty numerical records are now visible
in the rendered book, and reporting-only execution preserves genuine sequential
counts. No independent acceptance is claimed.

D-2 and D-4 remain Phase 7 deferrals. Original selection total runtime remains
unavailable, and reviewer-reported supplementary PCA experiments retain their
provenance limitation. RFE-50 remains conditional on the frozen classifier.
No independent acceptance, commit, push, consolidated report or Section 4.8 work.

The earlier correction/command record below is historical. Its pending-full-run
statements are superseded by this measured post-correction verification.

---

# Phase 4B reproducibility corrections (student full execution pending)

Independent review rejected reproducibility, while passing mathematics, leakage,
scientific selection and library compliance. The reviewer reports cold scientific
agreement after isolated provenance bypasses; this report does not claim independent
acceptance or that Codex reproduced the reviewer's supplementary full experiments.

| Finding | Correction / verification |
| --- | --- |
| B-1 | CSV round-trip normalization of declared textual fold/value fields; numeric fields retain float64 semantics. Identical accepted encoding tables pass; altered values, absent fields and invalid numeric values fail. Failure-aware schemas remain valid. Only compute_seconds/seconds are excluded; payload bytes retain SHA-256 checks. |
| B-2 | AST dependency closure of each section's execution, validation and status entry points, following shared functions/classes/constants across tabular/data/stats_utils and explicit configuration references. Complete supporting-module ASTs also bind subprocess/data-recovery and statistical dependencies that cannot be inferred from direct calls alone. Parameter/versions/data/fold/upstream identities remain bound. Unrelated downstream additions do not invalidate upstream; relevant helper/config changes do. Actual BLAS library/core/binary/thread identity is separate from requested-core metadata. |
| B-3 | Removed commit-specific evidence gate. Current section verification establishes provenance. Mode-aware ensure_encoding/ensure_selection verify or recover prerequisites with approved runners; smoke uses provisional F1-E1 without a full encoding cache or publishing selections. Old evidence is copied before replacing outdated completion metadata; unit payloads remain preserved. |
| N-1 | Repaired ceil/log and pi commands; inspected rendered formula images and built HTML. |
| N-2 | Removed obsolete notebook implementation/assessment statements; README commands are repository-relative. Earlier verification records are explicitly historical. |
| N-3 | New scoring units save actual ANOVA F / Chi-square statistics and p-values in supplementary diagnostics. Ranking scores and all five canonical schemas are unchanged; no significance-based selection. |
| N-4 | Explained auxiliary-regression R? = 1 - 1/VIF as the encoding diagnostic's explained variance, distinct from PCA component variance. |
| N-5 | Regenerated plots label PC1/PC2 and t-SNE dimensions 1/2; original figures remain untouched. New smoke examples visually inspected. |
| N-6 | Selector tests use isolated processed-data fixtures and preserve actual official artifacts, without assuming full directories are absent or corrected cells equal obsolete text. |
| N-7 | Five selection CSVs added to REQUIRED_RESULTS; required_results_for_phase excludes them before the completed tabular stage. Phase 2 preparation uses its existing scoped result lists. |
| N-8 | Both approved selection expressions, candidate grids and every classifier setting are unchanged. |
| D-1 | TOC now includes Notebook 02; actual chapter builds with warnings treated as errors. Clean-copy smoke execution genuinely ran all 23 code cells sequentially from a fresh kernel. Final full notebook execution/publication remains student-operated. No incomplete Text chapter is exposed. |
| D-3 | Regenerated completions record measured invocation wall-clock seconds. Historical Section 4.7 wall-clock remains unmeasured; original summed CV compute_seconds = 19.866022299887845 is preserved. Resumed invocation seconds do not retroactively measure interrupted prior invocations. |

A final isolated run exposed a transient Windows PermissionError during atomic progress replacement. A bounded six-attempt retry now retains fsync/atomic replacement; persistent errors still propagate, preserve the prior payload and clean temporary files. Transient and persistent-error fixtures both pass. Broader D-2 and D-4 remain Phase 7 deferrals, as directed. No Phase 4.8 implementation,
new dependency, classifier change, commit, push or consolidated Phase 4B report.

## Evidence

- Four correction tests PASS (three main tests plus active-lock archival test),
  including isolated cold/warm encoding, full-free smoke selection recovery,
  one-unit corruption recovery, dependency/profile regressions and failure schemas.
- Twelve selector tests PASS with isolated fixtures.
- Fresh-kernel, isolated notebook smoke PASS: genuine counts 1 through 23. This
  exercise omitted encoding/selection caches, recovered both, and verified them
  in smoke mode. A reporting-path defect found by this check was corrected, then
  the entire notebook was rerun fresh using the recovered caches.
- Warnings-as-errors Jupyter Book build PASS and git diff --check PASS.
- 3,149 snapshotted scientific/evidence files unchanged, including all 24 accepted
  Phase 4A/4.6/4.7 scientific CSVs and original full packets/manifests/figures/logs.
  Original notebook copied before authorized textual corrections. The snapshot
  contains copied 4.6/4.7 trees, all results, notebook and a full hash inventory;
  accepted Phase 4A caches remain in place unchanged.
- Local evidence: data/processed/fast/phase4/review_corrections/ (latest.txt points
  to the unique snapshot; checks.json, tests.log, archive_test.log,
  selection_tests.log, notebook_smoke.log, book.log, math.png).
- No official full rerun was performed by Codex. Old main completions intentionally
  retain their historical provenance; current-code full verification requires
  the student regeneration below rather than a provenance bypass.

Changed files: src/tabular.py, src/config.py, Notebook 02, book/_toc.yml,
README.md, tests/test_selection.py, tests/test_review_corrections.py,
scripts/phase4b_reproduce.py, and this correction report. Historical closeout
reports and scientific CSVs retain their original observations.

## Student PowerShell commands

Run from the repository root in a dedicated terminal. Do not run a second writer.
The script sets the six single-thread controls before importing numerical libraries.
All original evidence is retained under uniquely named ignored directories.

```powershell
$python = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path
$env:OPENBLAS_CORETYPE = 'Cooperlake'
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
# Do archive ONCE, with no existing writers. It preserves official CSVs and
# notebook, then moves original section directories into an ignored archive.
& $python -B -u -X utf8 scripts/phase4b_reproduce.py archive
if ($LASTEXITCODE -ne 0) { throw 'Archival failed; inspect before continuing' }
# Missing-cache cold regeneration: encoding first, then selection.
& $python -B -u -X utf8 scripts/phase4b_reproduce.py run
if ($LASTEXITCODE -ne 0) { throw 'Regeneration failed; preserve diagnostics' }
& $python -B -u -X utf8 scripts/phase4b_reproduce.py verify
if ($LASTEXITCODE -ne 0) { throw 'Saved verification failed' }
Get-Content data/processed/full/phase4/encoding/completion.json -Raw | ConvertFrom-Json | Select-Object status, FAST, seconds, expected_units, selected_encoder, requested_blas_core
Get-Content data/processed/full/phase4/selection/completion.json -Raw | ConvertFrom-Json | Select-Object status, FAST, seconds, expected_units, selected_selector, requested_blas_core
Get-ChildItem results/tabular_encoding_*.csv, results/tabular_selection_*.csv, results/tabular_pca_variance.csv | Get-FileHash -Algorithm SHA256
```

From another repository-root terminal (set the same Cooperlake environment), inspect:

```powershell
& ./.venv/Scripts/python.exe -B -X utf8 -m src.tabular --encoding --full --status
& ./.venv/Scripts/python.exe -B -X utf8 -m src.tabular --selection --full --status
Get-Content data/processed/full/phase4/encoding/progress.log -Tail 15 -Wait
# Ctrl+C stops following the log; then inspect the selection log:
Get-Content data/processed/full/phase4/selection/progress.log -Tail 15 -Wait
```

To interrupt computation: Ctrl+C in its execution terminal, wait for Python to exit
and the prompt to return. Resume with the `run` command, then `verify`. Do NOT
repeat `archive`, delete locks, or start another writer. Valid units are reused.
Completed original scientific CSV bytes remain immutable. Any non-timing scientific
mismatch stops publication; retain its error and both generations for review.

Combine fresh-kernel full notebook execution and isolated missing-section-cache
recovery in ONE clean-copy check, preserving main Phase 4A artifacts:

```powershell
& $python -B -u -X utf8 scripts/phase4b_reproduce.py clean-copy
if ($LASTEXITCODE -ne 0) { throw 'Isolated full notebook recovery failed' }
# The tool prints its unique isolated notebook path. Its execution.json records
# genuine sequential counts. Only successful full execution copies that notebook
# back to book/02_preprocessing_tabular.ipynb, after scientific checks.
& ./.venv/Scripts/jupyter-book.exe build book --warningiserror
if ($LASTEXITCODE -ne 0) { throw 'Completed-book build failed' }
git diff --check
if ($LASTEXITCODE -ne 0) { throw 'Whitespace validation failed' }
```

The clean copy reuses copied Phase 2/4A prerequisites when valid and recovers them
through existing runners when necessary, entirely in isolation. Encoding/selection
caches are omitted to exercise recovery. For a cache-reuse-only fresh-kernel check,
`notebook-copy` is available; do not additionally run it when clean-copy already
established fresh execution. A failed copy can resume using
`clean-copy --resume-copy '<printed isolated copy directory>'`; this preserves its
valid regenerated cache units and restarts the notebook with a fresh kernel.

Required completion indicators: ENCODING_FULL_COMPLETE (43 units),
SELECTION_FULL_COMPLETE (122 units), ENCODING_VERIFY_PASS and SELECTION_VERIFY_PASS
with no_refits=True; FAST false; selected F1-E1 and RFE-50; measured seconds in both
new completions; unchanged accepted CSV hashes; isolated execution.json PASS with
sequential counts 1..23; actual Notebook 02 present in successful built book.
Supplementary ANOVA/Chi-square diagnostics and labeled plots belong to the new
packets. Original probability evidence and reviewer-reported PCA experiments remain
historical evidence; official solver/tolerance are unchanged.

## Remaining verification gates

Student full cold regeneration, full clean-copy fresh execution, final sequential
full notebook outputs and independent assessment are PENDING. The current main
notebook retains accepted full outputs until student full execution replaces them
with genuine new full counts; no manual renumbering was performed. The historical
missing total runtime cannot be recovered. Reviewer-reported PCA rank-42,
centering-only 12 disagreements, PCA 13 disagreements and tight-tolerance/Newton-
Cholesky zero disagreements are attributed to the reviewer, not independently
reproduced here. RFE-50 remains conditional on the frozen classifier.

Stop for student-operated full execution. No independent acceptance claimed.
