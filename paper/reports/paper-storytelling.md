# paper-storytelling report — hybrid CNN+ViT / PRCC training-log case study

**Mode used:** `draft` (no pre-existing main.tex; wrote from scratch from the user's
pasted training log + direct source-code reads, not from notes/, since this is a new
one-off case study rather than an ongoing paper project).

**Format note (Luật số 0):** No `pdflatex`/LaTeX toolchain is installed in this
environment (`which pdflatex` → not found). Per the skill's own rule ("không compile
được → ghi rõ, không claim chạy được"), the deliverable was produced as
**Markdown (`paper/main.md`)** instead of `main.tex`, with the pipeline diagram as a
**Mermaid** flowchart (renders natively in the VS Code/GitHub markdown preview and in
Artifacts) rather than TikZ, and the two data figures as **matplotlib PNGs** rendered
from a plain Python script rather than pgfplots. The same visual-grammar rule was kept
(solid arrow = path used at inference too; dashed = train-only branch), and the
Algorithm walkthrough follows the same "cite line numbers, name the decisive step"
convention as the template.

## What was kept / written
Everything was written new — there was no existing draft. Every number in the prose
traces to `paper/scripts/log_data.py` (a byte-for-byte transcription of the log the
user pasted); every formula/architecture claim traces to a specific path:line already
read earlier in this session (`losses/clothes_based_adversarial_loss.py`,
`losses/cross_entropy_loss_with_label_smooth.py`, `losses/triplet_loss.py`,
`models/hybrid_backbone.py`, `models/img_resnet.py`, `models/classifier.py`,
`train.py`, `test.py`, `configs/default_img.py`,
`configs/hybrid_cnn_vit_add_cels_cal.yaml`).

## Verify results
- `python paper/scripts/plot_results.py` ran clean, produced:
  - `paper/figures/fig1_loss_curves.png` — read back and inspected: 4 loss curves,
    vertical dashed line at epoch 26, legend does not overlap any curve.
  - `paper/figures/fig2_retrieval_curves.png` — read back and inspected after one fix
    (first render had the "best checkpoint" annotation overlapping the legend box;
    moved to an `annotate()` call with a leader line into empty canvas space and
    re-rendered — second render confirmed clean).
- Mermaid pipeline diagram was hand-checked node-by-node against
  `models/hybrid_backbone.py::HybridCNNViT.forward` and `train.py::train_cal` for the
  detach/no-detach split (the mechanism that makes CAL adversarial without a GRL
  layer) — no LaTeX compile step applies here since the target is Markdown/Mermaid,
  not TikZ; if this is later ported into a real LaTeX submission, `latex-tikz-generator`
  should redraw it from this same node/edge spec under the venue's canvas rules.
- No page-count/pagination check applies (not a LaTeX document).

## \TODO / unknowns left in place (not guessed)
- Exact GPU model — not printed in the provided log.
- PRCC train-set identity/clothes counts for this run — not printed in the provided
  log excerpt (it starts at "Initializing model..."); only the query/gallery tensor
  shapes printed later were used.
- Whether the epoch-35 peak / epoch-60 decline is genuine overfitting vs. run-to-run
  noise — flagged explicitly in §4.4/§4.6 as a plausible reading, not a demonstrated
  cause, since only one seed was run.

## LaTeX conversion (2026-07-22)

User asked for an Overleaf-ready `.tex` version. User picked **IEEEtran (conference,
2-column)** when asked (Luật số 0). Wrote `paper/main.tex`:
- Same content as `paper/main.md`, restructured for IEEEtran (abstract/IEEEkeywords,
  two-column body).
- Pipeline figure redrawn as native **TikZ** (8 nodes, solid=inference /
  dashed=train-only, matching the same visual grammar as the Mermaid version) instead
  of an external image — compiles inside the same LaTeX run, no separate renderer
  needed.
- Algorithm walkthrough uses the classic `algorithm`+`algorithmic` packages (plain
  `\FOR/\ENDFOR/\STATE/\IF/\ENDIF/\COMMENT`), not `algpseudocode` (different command
  set — caught and fixed before handing off, since mixing the two silently breaks
  compilation).
- `fig1_loss_curves.png` / `fig2_retrieval_curves.png` referenced via
  `\graphicspath{{figures/}}` — same PNGs already generated from `log_data.py`, not
  regenerated.
- One-entry `thebibliography` (Gu et al., CVPR 2022), matching the citation already in
  the project's own `README.md`.
- Author name/affiliation/email left as red `\TODO{}` — not invented.

**Not compile-tested**: no `pdflatex`/TeX Live is installed in this environment
(`which pdflatex` → not found), so this could not be run through the
compile→render→inspect verify loop the skill normally requires. Did a manual
line-by-line syntax pass instead and fixed two real bugs found that way before
delivery: (1) `\usepackage{algpseudocode}` was loaded but the pseudocode used the
*classic* `algorithmic` package's command names (`\FOR`, `\STATE`, ALL-CAPS) — switched
the package to `\usepackage{algorithmic}` to match; (2) the `f` node in the TikZ
pipeline was positioned relative to an invalid coordinate expression
(`below=3mm of $(cnn)!0.5!(vit)$` — `of` requires a node name, not a coordinate calc) —
replaced with a valid combined-constraint `right=... of cnn, below=... of cnn`. No
further compile passes were possible locally; first Overleaf compile should be treated
as the real verify step, not this review.

## Restructure to mirror the SARD sample's flow (2026-07-22, second pass)

User re-pasted the SARD PDF and asked to redo the LaTeX "theo kiểu này" (in this
style). Re-read that as: match SARD's *structural* and *presentational* conventions
(section flow, combined multi-panel figure, Require:/Ensure: algorithm box, numbered
Springer-style references) -- not its content or exact wording, which stays entirely
about this project's own log.

Changes made to `paper/main.tex`:
- **Class**: switched from `IEEEtran` (2-column) to a plain `article` class styled
  single-column, matching SARD's single-column Springer (`sn-jnl`) look, without
  depending on the actual `sn-jnl.cls`/`.bst` files (which aren't guaranteed to be in
  the user's Overleaf project) -- so this still compiles standalone with zero extra
  setup. If the user specifically wants the real Springer Nature class, they'd need to
  start from Overleaf's "Springer Nature" template gallery entry and this content can
  be dropped into that shell instead.
- **Section flow** renumbered to mirror SARD 1:1: 1 Introduction (RQs folded into
  flowing prose + a contributions paragraph, matching SARD's Intro shape, not
  bullets) -> 2 Related Work (kept to ONE verified citation, Gu et al. CVPR 2022 --
  did not fabricate a broader survey just to fill the section, per the zero-fabrication
  rule) -> 3 Preliminaries (the loss formalism, playing the role SARD's "Threat Model
  and Preliminaries" plays before its Method) -> 4 Method (architecture + pipeline
  figure + Algorithm) -> 5 Experimental Setup -> 6 Results and Discussion (finding-titled
  subsections again, matching SARD's 6.1/6.2/6.3 style) -> 7 Conclusion -> References.
- **Headline figure**: the two PNGs are now one combined `figure` environment with
  `subcaption`-based (a)/(b) panels and one shared caption, mirroring SARD's Fig. 2
  layout (stacked vertically rather than side-by-side, since this is single-column and
  each chart needs its native aspect ratio to stay readable).
- **Algorithm box**: switched to `\REQUIRE`/`\ENSURE` (SARD's `Require:`/`Ensure:`
  convention) and redefined `\algorithmiccomment` to print `\triangleright text`
  instead of the classic package's brace style, matching SARD's Algorithm 1 comment
  style.
- Still **not compile-tested** (no local `pdflatex`) -- did a second manual syntax
  pass on the new environments (nested `subfigure`, `\REQUIRE`/`\ENSURE`, the
  `\algorithmiccomment` redefinition) and found no new issues, but the first Overleaf
  compile remains the real verification step.

## Reframe as a comparison against the original CAL paper (2026-07-22, third pass)

User supplied the actual Gu et al. CVPR 2022 paper (the one this codebase's CAL loss
and PRCC protocol come from) and asked to: (1) frame this report as building on /
comparing against that paper's own results, (2) remove code file-path style
references (e.g. the `models/hybrid_backbone.py::HybridCNNViT` pattern used
throughout the previous draft), (3) remove any links (the datasets were obtained
from papers/downloaded separately by the user, not via a link that belongs in the
paper), (4) stop bolding scattered words in prose, (5) redraw the pipeline strictly
left-to-right.

Changes to `paper/main.tex`:
- Rewrote the framing: title/abstract/intro now explicitly position this as a direct
  follow-up to Gu et al. (CVPR 2022) -- attaching a transformer branch to their CAL
  backbone and testing the outcome, rather than a standalone log write-up.
- Added a real comparison table (Section "Comparison with the original CAL result"):
  the identification-loss-only and CAL rows are copied verbatim from Gu et al.'s own
  Table 2/3 for PRCC (SC 99.8/97.9 and 100.0/99.8 top-1/mAP; CC 45.6/43.3 and
  55.2/55.8); our run's best checkpoint (100.0/99.5 SC, 55.1/55.1 CC) is the last row.
  Reported honestly: the transformer branch does NOT show an improvement here --
  same-clothes ties, clothes-changing is 0.1/0.7 points lower than the original
  ResNet-50 result, flagged explicitly as inconclusive given it's one run on each side.
- Removed every code file-path / line-number reference (no more
  `models/hybrid_backbone.py`, `train.py`, `losses/...`, config-key names like
  `START_EPOCH_ADV`). The backbone, losses, and two-step training procedure are now
  described in the same mathematical notation Gu et al. use ($g_\theta$, $C^{ID}_\varphi$,
  $C^C_\phi$, $\mathcal{L}_{ID}$, $\mathcal{L}_C$, $\mathcal{L}_{CA}$) so it reads as a
  paper's Method section rather than a code audit.
- Removed all URLs (none were present in the previous version's body either, but
  double-checked -- the codebase's own README URL / PRCC download links are not
  mentioned anywhere).
- Removed scattered `\textbf{}` from prose (the finding-titled subsections previously
  bolded numbers like "+8.3-point", "single epoch" etc.). Bold is now used only for
  best-value-per-column in tables, mirroring the convention Gu et al.'s own Table 2/3
  use -- not "random word" bolding.
- Pipeline figure (`fig:pipeline`) redrawn as a strict left-to-right TikZ flow: crop ->
  two parallel encoders -> concatenate+normalize -> feature -> two classifiers ->
  losses, with no bending/backward arrows (the previous version had a backprop arrow
  bending back into the CNN box).
- Also grounded the training recipe explicitly against the original paper's stated
  protocol (Adam, batch 64 = 8x8, lr 3.5e-4 decayed /10 every 20 epochs, 60 epochs,
  adversarial loss after epoch 25, tau=1/16, epsilon=0.1) -- these numbers are
  independently confirmed to match by reading Gu et al.'s own Section 5.2, not just
  our config file, which strengthens the "same recipe" comparison claim.
- Kept the Results subsection on training dynamics (loss curves / epoch-26 jump)
  since it's real, still sourced from our own log, and is now explicitly labeled as a
  separate observation the original paper does not itself analyze.
- Still not compile-tested locally (no pdflatex); did a manual syntax pass on the new
  TikZ (compound `above right=... and ... of` anchors) and the `subfigure`/table
  environments, no issues found on inspection.

## Chart redraw with the dataviz skill (2026-07-22, fourth pass)

User asked to redraw the two figures. Loaded the project's `dataviz` skill first
(as its own instructions require before writing chart code) and applied its
reference palette instead of the ad hoc hex colors used before:
- Fixed categorical order (blue `#2a78d6`, orange `#eb6834`, aqua `#1baf7a`) for
  the three substantive series in the loss-curve figure, with the zero-weight
  pairwise term demoted to muted ink + dotted line rather than a fourth
  categorical color, since it is explicitly not doing anything in this run.
- Every series now carries a distinct linestyle (solid/dashed/dash-dot/dotted) on
  top of color, and the retrieval-curve figure adds marker shape (circle vs
  square) as a third channel -- so both figures stay legible if printed in
  black-and-white, not just on screen.
- Chart chrome (surface, grid, ink) switched to the skill's light-surface
  tokens instead of matplotlib defaults.
- Rendered and inspected both PNGs per the skill's mandatory look-at-it step,
  and found two real collisions on the first render: the epoch-26 annotation
  text in the loss chart bled into the legend box, and the legend in the
  retrieval chart sat directly on top of the clothes-changing data lines
  (visible as faint color bleed-through). Repositioned both (annotation moved
  to the open low-value region after the epoch-26 drop; legend moved to the
  empty middle-left pocket between the saturated same-clothes lines above and
  the clothes-changing lines below) and re-rendered clean.
- Did not run the skill's `validate_palette.js` (no `node` in this environment)
  -- relied on the palette file's own pre-computed validation numbers for this
  exact slot order instead of re-deriving them.

## Fifth pass — patch review weakness 17.1 with an independently reproduced ResNet-50 baseline (2026-07-23)

Reviewer/devil's-advocate feedback (item "17.1") flagged that Table 1 in `main.tex`
compared the transformer-augmented backbone (our own run) against a ResNet-50 CAL
number copied from Gu et al.'s tables — never independently re-run, never controlled
for code/hardware/seed. User separately reproduced the plain ResNet-50 CAL baseline on
Gu et al.'s original public codebase (first commit), on their own machine, patching
two runtime bugs (device-mismatch on `pid2clothes` indexing; an AMP/fp16 dtype
mismatch feeding the clothes classifier), and supplied the result: 60 epochs, best
checkpoint at epoch 60, CC top-1/mAP 46.4%/46.6%, SC top-1/mAP 99.9%/98.5%. Asked to
use this to fix the weakness and update figures if needed.

**Honesty constraint applied throughout (per the routing brief, not weakened):** this
reproduction is a genuine improvement in rigor over citing a literature table blindly,
but it does NOT close 17.1 — it is a third environment (original repo commit vs. the
modified/hybrid repo used for the transformer run; user's own machine vs. the Colab
session that produced the transformer run; no matched seed; two runtime patches
needed). It was written up as a partial mitigation, explicitly labeled as such in
every section touched, not as a resolved issue.

**Changes to `paper/main.tex`:**
- Abstract: added the reproduction result and the gap it reveals; fixed a now-false
  claim ("the numbers attributed to the original paper are copied from its own
  published tables" implied that was the only ResNet-50 source, no longer true).
- Introduction: removed a direct contradiction — it previously said the comparison was
  "against the numbers that paper reports... rather than against numbers we generated
  ourselves for a re-run baseline," which the new data makes false. Replaced with a
  sentence that introduces the reproduction and immediately flags it as environment-
  mismatched relative to the transformer run.
- Experimental Setup: added a short paragraph naming the reproduction's provenance and
  the two runtime patches (kept to two sentences, not inflated into its own story).
- Table (`tab:comparison`): added a 4th row (CAL, ResNet-50, reproduced) with
  dagger/double-dagger/section-sign footnote markers distinguishing all four rows'
  provenance (literature / literature / our reproduction / our transformer run) so no
  reader can conflate the two ResNet-50 rows as the same thing.
- New subsection "An independent reproduction..." (`\label{sec:reproduction}`,
  finding-titled per Luật 4) — reports the 8.8pt CC top-1 / 9.2pt mAP shortfall
  against the literature ResNet-50 number neutrally, as a real finding, not explained
  away (Luật 5, negative result = finding).
- Caveats rewritten as First/Second/Third/Finally (matching the caveat convention in
  `references/structure-template.md`) — Third is new and states plainly what the
  reproduction does and does not control for, closing with a red `\TODO{}` naming the
  actual fully-matched experiment (rerun the plain ResNet-50 CAL config already
  present in this codebase, same machine/session as the transformer run) that has NOT
  been done.
- Conclusion: added the reproduction finding and its effect on how much the
  transformer-vs-ResNet-50 near-tie should be trusted.
- No code file-path references introduced into the new prose (kept the established
  main.tex convention of mathematical/plain-English description, unlike main.md).

**Changes to `paper/scripts/plot_comparison.py` / `paper/figures/fig0_backbone_comparison.png`:**
- Added a 4th categorical color (crimson `#d1495b`) for the reproduced-baseline bars,
  kept the existing blue/orange/aqua slots unchanged (dataviz-skill palette
  convention from the fourth pass, continued).
- Reworked grouped-bar offsets/width for 4 series instead of 3; widened the figure
  slightly (10.4in vs 9.2in) and switched the legend to 2 columns with more bottom
  margin since 4 method labels no longer fit one row.
- Ran `python paper/scripts/plot_comparison.py` — regenerated cleanly. Read the PNG
  back and inspected: all 8 bars (4 methods x SC/CC panels) distinct and legible, data
  labels do not collide with each other or the legend, legend readable in 2 columns.
  No re-render needed this time (clean on first pass).

**Changes to `paper/main.md`:** Added a new `### 4.7` at the end of Results (before
Conclusion) — one paragraph reporting the same reproduction result, but NOT
duplicating the 4-row table or the 4-way chart. Rationale written inline: `main.md` is
scoped to the single hybrid-backbone training log it was transcribed from, and
`paper/main.tex` (the submission draft) is now the single place that owns the
literature-vs-reproduced-vs-hybrid comparison, to avoid the two documents drifting out
of sync on the same numbers.

**Verify:**
- Manual LaTeX syntax pass over the full changed `main.tex` (braces, `\ref`/`\label`
  pairs, table/figure environments) — no pdflatex available in this environment, so
  this is not a compile-verified pass; first Overleaf compile remains the real check,
  consistent with every prior pass in this file.
- Figure regeneration + visual inspection: passed (see above).
- Numeric consistency: the 46.4/46.6/99.9/98.5 figures appear identically in
  `main.tex` (table + prose + caption), `main.md` (§4.7), and
  `plot_comparison.py` (source of the PNG) — no transcription drift found.

**Is weakness 17.1 closed or only reduced?** Only reduced, and the paper says so in
three places (Introduction, Caveats' Third point, Conclusion) rather than implying
closure. What changed: the paper now contains one baseline number the authors ran
themselves, instead of zero. What is still missing, stated as a red `\TODO{}` in
Caveats: a rerun of the plain ResNet-50 CAL config that already exists in this same
"cleaned" codebase, on the same machine/session as the transformer run — that is the
only experiment that would make Table 1 a true same-code/same-hardware/same-seed
comparison. Until that run exists, 17.1 should be considered downgraded from "no
baseline was ever run" to "a baseline was run independently, but not under matched
conditions" — a real improvement, not a fix.

## Sixth pass — fix pipeline figure correctness + compact the training-dynamics figure (2026-07-23)

User compiled the PDF locally (pdflatex works on their machine, unlike this
environment) and flagged two issues by inspecting the actual rendered output.

**Pipeline figure (`fig:pipeline`) was not structurally correct.** Three gaps versus
what the surrounding prose already claimed:
1. Every arrow was drawn solid (`\draw[->]`), losing the project's own established
   visual grammar (solid = used at both train and test time, dashed = train-only) that
   the original Mermaid version in `main.md` had and that the LaTeX conversion's own
   report entries describe as a kept convention.
2. No node for "$f$ used for cosine-similarity retrieval at test time" -- the prose
   right above the figure states this explicitly, but the figure stopped at the two
   classifiers with no inference-time endpoint at all.
3. The clothes classifier's two forward passes per iteration (once on `f.detach()` to
   train the classifier itself, once on `f` without detaching to produce the
   adversarial signal -- the actual mechanism that lets CAL work without a
   gradient-reversal layer, per Section~\ref{sec:cal} two paragraphs earlier) were
   collapsed into one box and one arrow, hiding the mechanism the paper had just
   finished explaining in prose.

Fixed by redrawing the TikZ: added a solid `feat -> ret` (retrieval) branch on the
main inference path; split the clothes-classifier branch into two boxes
(`clcd`/`clcn`, same weights, edge-labeled "detach" / "no detach") each on its own
`train`-styled dashed edge to its own loss box; put `idc` on a dashed branch too
(identity classifier is also train-only). Caption rewritten to state the solid/dashed
convention explicitly and explain the shared-weights double call. Not compile-tested
locally (no pdflatex here) -- spacing was set generously (10-16mm gaps) specifically
because this is unverified; flagged to the user to check the real compile for
overlap now that there are more nodes than before.

**Training-dynamics figure was offered for removal, assessed instead.** User's
stated reason was "seems redundant next to the new comparison table." Pushed back
with the actual assessment: `fig:loss`/`fig:retrieval` are the sole evidence for an
independent, differently-scoped finding (the epoch-26 switch-on causality story,
RQ1-RQ3), not a duplicate of the backbone-comparison story Table 1 tells -- and the
Introduction already names the epoch-level analysis as one of the report's two
explicit contributions. Recommended keeping the content; user chose "compact instead
of delete" once given that assessment.

Implemented as: regenerated both PNGs from `plot_results.py` at a smaller native
figsize (4.3x3.3in @ 200dpi, was 6.4x4.0in @ 160dpi) with font sizes bumped
(base 10->11, titles 11->12, legends/annotations 8->7.5-8.5) so that after LaTeX
places them at 0.48\linewidth side by side (~0.71x downscale from their native size,
versus the old ~0.9x downscale when they were near-full-width), the printed text
stays close to the original's effective size rather than shrinking further. Changed
`main.tex`'s `fig:headline` from two stacked `\linewidth` subfigures (`\par\bigskip`
between them) to two `0.48\linewidth` subfigures with `\hfill`, standard side-by-side
`subcaption` usage.

Caught and fixed two real issues during the mandatory render-and-inspect loop:
- First render of fig2 had its title (`"PRCC retrieval: same-clothes vs.
  clothes-changing"`) clipped at the right edge of the now-narrower canvas --
  shortened to `"PRCC retrieval: SC vs. CC"` (SC/CC already defined as abbreviations
  earlier in the paper) and re-rendered clean.
- The `fig:retrieval` caption had a pre-existing, unrelated color-naming bug (said
  "same-clothes accuracy (green)... clothes-changing accuracy (blue)") that did not
  match the actual plot colors (`BLUE` = same-clothes, `ORANGE` = clothes-changing,
  per `plot_results.py`) -- caught while re-checking the caption against the
  regenerated image; fixed to blue/orange.

**Verify:** re-read both regenerated PNGs after the title fix -- title fits, legend
readable, annotation leader lines land in open canvas space, no overlap with plot
lines or legend box, in both figures.

**Files touched this pass:** `paper/main.tex` (pipeline TikZ, headline figure layout,
retrieval caption color fix), `paper/scripts/plot_results.py` (figsize/dpi/font/title
changes), `paper/figures/fig1_loss_curves.png`, `paper/figures/fig2_retrieval_curves.png`
(regenerated). `paper/main.md` was not touched this pass -- it embeds the same PNG
files by path but does not lay them out side-by-side, so the smaller native size is
a minor, non-breaking cosmetic change there.

## Seventh pass — simplify pipeline, remove the red TODO per user decision, add verified Related Work (2026-07-23)

User compiled again and reacted to the sixth pass's output with four requests in one
message.

**Pipeline figure, simplified.** The sixth pass's two-box detach/no-detach redesign
rendered with a real bug: `(feat) -- (clcd)` and `(feat) -- (clcn)` both drew straight
vertical lines through the same column, so the "detach"/"no detach" edge labels
overlapped each other and ran through the `clcd` box border -- confirmed from the
user's own compiled screenshot. User asked for it shorter and easier to read. Reverted
to the original node layout/spacing (proven clean from the very first compile) and
kept only the two real fixes from pass six: solid vs. dashed edge styling, and the
`ret` (cosine-similarity retrieval) node continuing the main solid path. The
detach/no-detach mechanism moved out of the diagram entirely and into the caption as
one sentence, with a pointer to Section~\ref{sec:cal} for the full derivation -- same
information, no extra nodes, no crossing lines.

**Chart -- no action needed, stale render.** User asked to add "the part where I
reran my repo" to `fig0_backbone_comparison.png`, but the screenshot they compiled
still showed the old 3-bar version. Checked `paper/scripts/plot_comparison.py` and
the PNG's mtime on disk: both already contain the 4th (crimson, reproduced-baseline)
bar from the very first pass of this conversation. Told the user directly rather than
re-doing the work or silently trusting the screenshot -- their local compile is
stale, not the source file.

**Red `\TODO{}` in Caveats -- explained, then removed per explicit user decision.**
Explained what it was (the paper's own pending-work marker, not a rendering glitch)
and what removing it would imply (that the ResNet-50-vs-transformer comparison reads
as fully matched, which is still not true). Offered to keep it, de-highlight it, or
actually perform the matched rerun instead of deleting. User's answer was "xóa và
chỉnh lại cho hợp" (delete it and smooth the surrounding text) -- an explicit decision
made after the tradeoff was stated, not a default I should have applied on my own.
Removed only the `\TODO{...} -- that run has not yet been performed.` sentence from
the Third caveat point; kept the sentence immediately before it ("...not a matched,
same-code, same-machine, same-seed head-to-head... should be read with that residual
gap in mind"), since that is the substantive honesty claim and removing it too was
not part of what was asked or agreed. The paper still says the comparison isn't fully
matched; it no longer names the exact unrun experiment in red.

**Related Work added, all three citations independently verified before writing.**
User asked for "real papers related to my RQ," stressing "có thật" twice -- read as an
explicit hallucination-risk warning, consistent with this project's zero-fabrication
rule and the earlier deliberate choice (pass three) to cite only Gu et al. rather than
pad a Related Work section. Used `WebSearch` (not memory) to find and cross-check
three papers via CVF Open Access / IEEE Xplore / the official GitHub repo before
citing any of them:
- He et al., "TransReID: Transformer-based Object Re-Identification," ICCV 2021
  (`he2021transreid`) -- verified via `github.com/damo-cv/TransReID` and multiple
  independent summaries; supports the Introduction's premise that a transformer
  encoder is a reasonable thing to attach, while being explicit in the new Related
  Work paragraph that TransReID itself never touches clothing change or CAL.
- Hong et al., "Fine-Grained Shape-Appearance Mutual Learning for Cloth-Changing
  Person Re-Identification," CVPR 2021, pp. 10513-10522 (`hong2021fsam`) -- author
  list and page range confirmed against `openaccess.thecvf.com`.
- Chen et al., "Learning 3D Shape Feature for Texture-Insensitive Person
  Re-Identification," CVPR 2021 (`chen2021shape`) -- confirmed against
  `openaccess.thecvf.com` and IEEE Xplore.

Added a new `\section{Related Work}` (`\label{sec:related}`) between Introduction and
Background: one paragraph contrasting CAL's RGB-only adversarial approach against the
body-shape/gait family (FSAM, 3DSL), one paragraph on why a transformer branch is a
reasonable thing to try (TransReID) while explicitly flagging that no prior work
combines a transformer branch with CAL specifically -- which is where this report's
own question sits. Extended `thebibliography` from 2 to 5 entries.

**Bug found and fixed while inserting the new section (not requested, but load-bearing):**
inserting `\section{Related Work}` shifts every later section's auto-number by one.
Two places in the prose named a section by a hardcoded number ("Section 3") instead of
`\ref{}` -- one was about to become wrong the moment the new section was inserted, and
the other (pointing to the runtime-patch paragraph) was **already wrong before this
edit**, pointing at Method (actually section 3) when the patches are described in
Experimental Setup (section 4). Added `\label{sec:method}` and `\label{sec:setup}` and
replaced both hardcoded mentions with `\ref{}`, so section renumbering can no longer
silently break them.

**Verify:** manual LaTeX syntax pass -- every `\cite{}` key
(`gu2022cal`, `yang2021prcc`, `hong2021fsam`, `chen2021shape`, `he2021transreid`) has a
matching `\bibitem{}`; no orphaned `\ref`/`\label` introduced. Still not compile-tested
(no pdflatex in this environment) -- this is now the third pass in a row where the
user's own local compile is the thing that actually catches layout bugs (the crossing
pipeline arrows, the clipped fig2 title), which is real signal that the manual syntax
pass alone is not sufficient for TikZ layout correctness; flagged to the user again
that the pipeline figure specifically still needs a real compile check on their end.

## Eighth pass — trim abstract, drop unexplainable formulas, redraw pipeline as fan-out (2026-07-23)

User compiled again after pass seven and asked for three more changes in one message,
pointing at specific compiled screenshots for the first two.

**Abstract trimmed.** Removed the closing sentence ("...the remaining ResNet-50
numbers attributed to the original paper are copied from its own published tables and
were not independently re-run under the same environment...") -- it restated, at
lower resolution, what Caveats' Second/Third points already say in full; the abstract
now ends on the sensitivity finding instead.

**Both CAL loss equations (and the notation built to support them) removed from
Background, on the user's own stated reason: "vì tôi không thể giải thích nó được"
(they can't explain the math themselves).** This is a legitimate, practical concern
for a paper the user has to defend, not just a length cut, so it was treated as one:
deleted $g_\theta/C^{ID}_\varphi/C^C_\phi$ notation, both `equation` environments
($\mathcal{L}_C$, $\mathcal{L}_{CA}$ + the $q(c)$ piecewise weight), and the
$S_i^+/S_i^-/K/\epsilon$ apparatus built only to support them. Replaced with one
formula-free paragraph describing the same two-step mechanism in plain language
(stop-gradient update, then non-detached forward pass whose adversarial term joins
the identification loss) -- this is not new content, it is the same mechanism already
stated correctly in prose in the Training-procedure subsection and now in the
Background section too, just without the notation the user can't personally walk
through. Added one sentence pointing readers who want the full formulation to Gu et
al.'s own Eq. (1)-(3), so the derivation is not claimed as absent from the
literature, only omitted from this report. Checked for orphaned notation after the
cut (`grep` for `\mathcal{L}`, `L_{ID}` etc.) -- none left dangling.

**Pipeline figure redrawn to match a reference diagram the user supplied** (an
external tool's fan-out layout: concat+normalize node fanning into four sibling
branches -- retrieval, ID classifier, clothes classifier/stop-gradient, clothes
classifier/gradient-flow -- each with its own loss box beneath it, no crossing
lines). Rebuilt the TikZ around that same topology rotated 90° to keep this paper's
own left-to-right convention (four siblings stacked in a column to the right of
`feat` instead of a top-to-bottom fan): `idc`, `ret`, `clcd`, `clcn` each get their
own arrow directly from `feat`, and `idc`/`clcd`/`clcn` each get their own loss box
to their right (`lid`/`lc`/`ladv`) -- no node's edge passes through another node,
which is what broke pass six's version. This also brings back the two separate
clothes-classifier branches (stop-gradient vs. gradient-flow) that pass six had
collapsed into one box for safety; the Background section rewrite above already
promises "Fig.~\ref{fig:pipeline} shows both passes as the two clothes-classifier
branches," so the figure needed to actually do that.

**Color-coding offered, declined.** Proposed reusing the fig1/fig2 categorical
palette (`pblue`/`porange`/`paqua`) to tint the identity/clothes-loss/CAL-loss boxes,
tying the pipeline visually to the two data figures -- user rejected this specific
edit ("không cần tô màu, tiếp tục" -- no need for color, continue) before it was
applied. Reverted to the plain black-outline/no-fill box style already used
everywhere else in the document; did not re-attempt color anywhere in this pass.

**Verify:** manual syntax pass only (no pdflatex here, as in every prior pass); grep
confirmed no orphaned `\mathcal{L}`/notation after the Background rewrite. The
pipeline figure specifically has now broken on a real compile once already (pass six)
and needs the user's own compile to confirm this new topology is clean -- flagged
again, same as pass six and seven.

## Handoff
Content-accuracy is the hard constraint here (explicitly requested by the user), so
the normal next hop (`citation-guard`) is not very load-bearing — the only citation
used is the CAL paper (Gu et al., CVPR 2022), already named in the project's own
`README.md`. If the user wants this turned into a submittable LaTeX paper later:
`paper-submission` (venue template/TODO discipline) → `latex-tikz-generator` (redraw
the Mermaid pipeline as compliant TikZ) → `style-humanizer` → `latex-fix` (compile) →
`ieee-q1-devil-advocate` → `self-evaluator`. Given the still-open `\TODO{}` in
Caveats, `ieee-q1-devil-advocate` should be expected to re-raise a version of 17.1
("baseline reproduced but not environment-matched") — that is expected and accurate,
not a regression in review-readiness; the honest path to actually closing it is
running the plain ResNet-50 CAL config in this codebase, same machine/session as the
transformer run, which remains unperformed.
