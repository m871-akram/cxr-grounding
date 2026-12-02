# Do medical vision-language models look at the X-ray?

Recent papers check whether medical AI models really use the X-ray, or answer from the question
alone, by hiding or shuffling the image. I wanted a cleaner test: change only one thing in a chest
X-ray (a film), like the size of the heart, and see if the answer follows. So I add a finding to
normal films with RadEdit, a model that edits X-rays: an enlarged heart (cardiomegaly) or fluid
around a lung (pleural effusion). I check every edit automatically, and ask two versions of Google's
MedGemma (4B and 1.5) the same yes/no question before and after. I started with heart size because
it can be measured, so I could check my own edits.

> Research project on public data (NIH ChestX-ray14). Not for clinical use.

![One film: a sham, then six edits of growing strength, with the measured CTR and MedGemma 4B's P(yes) above each](figures/dose_series.jpg)

*One test film: a sham (made like an edit, but with a prompt for a normal film), then six edits
that enlarge the heart more and more. MedGemma 4B's P(yes), its score for "yes" from 0 to 1, jumps
from 0.02 to 0.99 between the two weakest edits, while the heart size (CTR: heart width divided by
chest width) is still a normal 0.46
([chapter 5](notebooks/05_what_the_model_reacts_to.ipynb)).*

## What I expected, and what I found

In my first plan, on 28 September 2026, I wrote that MedGemma would keep the same answer on a large
share of the edited films, because it would answer from the question and not from the image. The
audit showed the opposite: in its first run, on 29 September 2026, every edit that passed the checks
flipped, and some shams too. So I paused the GPU work and ran more tests first. The rates below use
the scores I computed again the next day (see [What went wrong](#what-went-wrong)) and count
P(yes) > 0.5 as "yes" ([Limitations](#limitations) says why).

**MedGemma reacts to the edits.** The audit has 980 cases (a film used for one finding) from 632
different films, with two questions per finding. When the original film gets a no, edits that pass
the automatic checks turn MedGemma 4B's answer to yes in 98.6 to 100% of these cases, depending on
the question. Shams do so in only 2.4 to 20.3%. Edits that fail the checks flip it often too (67.6
to 98.2%), so a flip shows that the model reacts to the edit, not that it reads the anatomy
([chapter 4](notebooks/04_the_audit.ipynb)).

**It reacts to what RadEdit paints, not only to heart size.** When I asked RadEdit for cardiomegaly
only inside the heart's own outline, the heart got brighter but barely wider (median CTR 0.430 →
0.434). Yet MedGemma 4B said yes to "Is there cardiomegaly?" for 39% of these films, against 14% of
the originals and 12% of their shams. So a changed answer shows that the model uses the image, not
that it measures the heart ([chapter 5](notebooks/05_what_the_model_reacts_to.ipynb)).

**Training on edits helps on real films, but only by my own heart-size measure.** My plan had a
"fix": train MedGemma on edited films. I dropped it, because a model trained and tested on RadEdit's
images would have looked fixed without proving anything. Instead, with rules saved before any
training, I fine-tuned MedGemma 4B with LoRA (a small add-on trained in place of the whole model) on
real films (R), on edits only (E) or on both (RE), and tested it on real films of patients kept
aside. Its AUROC for ranking these films by heart size, as measured by a segmentation model (1 is
perfect, 0.5 is guessing), goes from 0.900 to 0.937 with R and to 0.925 with E. So E got about
two-thirds of R's gain (0.67), where I had predicted less than half, but by my rules the test of
this prediction (H3.1) is inconclusive. Adding edits to real films (RE) gives no gain over R as
large as the 0.02 margin set in advance. Against NIH's own cardiomegaly labels, none of the three
gains measurably: the 95% interval of every gain includes 0
([chapter 6](notebooks/06_fine_tuning_on_edits.ipynb)).

<p>
<img src="figures/dose_response.png" width="58%" alt="P(yes) against measured CTR for real and edited films, both models">
<img src="figures/fine_tuning.png" width="40%" alt="Real-film CTR-AUROC of the base model and the three fine-tuned arms">
</p>

*Left: P(yes) against the measured CTR, for real films (gray) and edits (blue); the edits' curve
crosses 0.5 at a smaller heart size. Right: the real-film AUROC after training on real films, on
edits, or on both, for patients kept aside; dots are seeds.*

## The chapters

Each chapter is a notebook that runs on a laptop in under a minute. It loads the saved results in
`results/` and shows the code that ran on RunPod as text.

| | Chapter | What you will see |
|---|---|---|
| 1 | [Data and heart size](notebooks/01_data_and_heart_size.ipynb) | the NIH films, why they are split by patient, and how I measure heart size (the CTR) |
| 2 | [Editing an X-ray](notebooks/02_editing_an_xray.ipynb) | how RadEdit adds a finding, what a sham is, and the three checks every edit must pass |
| 3 | [Asking MedGemma](notebooks/03_asking_medgemma.ipynb) | how a yes/no question becomes a score, when that score is MedGemma's answer, and two mistakes |
| 4 | [The audit](notebooks/04_the_audit.ipynb) | how often edits and shams move the score from no to yes, and how sure we can be |
| 5 | [What the model reacts to](notebooks/05_what_the_model_reacts_to.ipynb) | weaker edits, real films as a yardstick, two questions that disagree, and blurred films |
| 6 | [Fine-tuning on edits](notebooks/06_fine_tuning_on_edits.ipynb) | training on real films, on edits or on both, with rules fixed in advance and a final test on patients kept aside |

## What went wrong

- **One token too many.** Until 30 September 2026, every input to MedGemma began with two `<bos>`
  start tokens instead of one, so I computed every score again
  ([chapter 3](notebooks/03_asking_medgemma.ipynb)).
- **Blank images read wrongly.** Plain gray images crossed the near-zero thresholds of my primary
  rule for MedGemma 4B, and I wrote that the question mattered more than the image. Yet no blank
  image gets P(yes) above 0.5 ([chapter 3](notebooks/03_asking_medgemma.ipynb)).
- **An explanation that didn't hold.** From 32 images, I explained why some effusion shams flip:
  "lost detail at the lung bases". Measured on all 600 shams, it didn't hold
  ([chapter 5](notebooks/05_what_the_model_reacts_to.ipynb)).
- **The final run hit its own time limit** after scoring 12 of its 13 models (the base model and
  12 checkpoints). The last one was scored in a short second run
  ([chapter 6](notebooks/06_fine_tuning_on_edits.ipynb)).

These taught me to check the simplest things first, and to measure before I explain.

## Limitations

- **Only additions.** RadEdit could not remove findings: no removal setting passed more than 3 of
  its 10 edits ([chapter 2](notebooks/02_editing_an_xray.ipynb)).
- **The 0.5 threshold.** Before any result, I wrote down two rules for "yes": a primary one, with a
  threshold per question chosen on validation films (Youden's J), and a secondary one, P(yes) > 0.5.
  The 0.5 rule became the main one only after the first results: three of MedGemma 4B's four primary
  thresholds are near zero, and 99.5 to 100% of blank images cross them. Under the primary rule too,
  every edit that passes the checks flips if its original film was below the threshold, for both
  models ([chapter 3](notebooks/03_asking_medgemma.ipynb),
  [chapter 4](notebooks/04_the_audit.ipynb)).
- **The checks are models too.** The effusion checks pass 22% of films whose lung bases were only
  blurred strongly (sigma 8). The segmenter, which measures the CTR of edited films, agrees with the
  CTR from CheXmask (a public set of heart and lung outlines) at r = 0.893 on validation films with
  cardiomegaly or no finding, but only at r = 0.732 on all fresh test films. One of the two effusion
  classifiers was trained on CheXpert, like RadEdit, so it is not fully independent of it.
- **"Answer" for MedGemma 4B only.** Its score matches its written reply for 98.9 to 100% of the
  replies with a yes or no: close, not exact, and checked for one cardiomegaly question. MedGemma 1.5
  rarely starts its reply to a film with yes or no, so for it and the fine-tuned models, P(yes) is
  only a score.
- **Fine-tuning.** The training label and the main measure come from the same segmentation model.
  Cardiomegaly only, one editor, one model, three seeds. LoRA changes only the language part of the
  model, not the part that turns the image into numbers. I made some decisions after looking at the
  test split, so it is exploratory and the verdicts come from a fresh test set.
- **RadEdit saw NIH films in training,** with its own patient split and no test split, so some of my
  patients may have been in it. Its released code also has two bugs. Copying the original pixels
  back outside the edited area removes the bugs' effect there, but not inside it
  ([chapter 2](notebooks/02_editing_an_xray.ipynb), [radedit/](radedit/)).
- **A small scope.** One dataset, two findings, two models. No clinician has reviewed the edits yet.

## What I would do next

- Ask people with medical training to judge the edited films: a blinded test with 100 images is
  ready, but nobody has taken it yet.
- Repair the two bugs in RadEdit's code and make the edits again.
- Try another finding and another model.
- If I started again, I would test my scoring rule on blank images before fixing it, and keep a test
  set untouched from the first day.

## Run it

```bash
pip install -r requirements.txt   # numpy, pandas, matplotlib, scikit-learn, scipy, pillow, jupyter
jupyter lab notebooks/
```

The chapters never run the GPU work again. The only files they write are the README figures in
`figures/`.

## How I ran the GPU work

RadEdit, MedGemma and the fine-tuning need a GPU, so I rented one by the hour on RunPod. The code
that ran there is in `cxr/`, and the scripts in `pod/` send it to the rented machine (a *pod*), start
it, and bring the results back. For example:

```bash
# On the Mac: send the code, then prepare the pod
bash pod/sync.sh push
ssh cxr-pod bash /workspace/cxr-grounding/pod/setup.sh

# On the pod: set a 3-hour limit, then start a run and save its log
bash pod/run.sh watchdog "bash pod/watchdog.sh 3"
bash pod/run.sh audit "python -m cxr.audit run --model 4b"

# On the Mac: bring the results back
bash pod/sync.sh pull
```

These are the main runs. Costs are rounded, and each one covers a whole session:

| Run | Date and time (UTC) | What it did | Machine | Cost |
|---|---|---|---|---|
| `data` | 29 Sept, 07:32–07:54 | Prepare the NIH films and measure heart and chest widths | 2-vCPU CPU pod | $0.06 |
| `smoke` | 29 Sept, 08:17–08:32 | First tests of MedGemma and RadEdit | A100 (GPU) | $0.48 |
| `validate` | 29 Sept, 12:07–12:08 | Test the classifiers and the segmenter on real films | RTX PRO 6000 (GPU) | about $0.31 (with `tune`) |
| `tune` | 29 Sept, 12:10–12:14 | Try 7 RadEdit settings on validation films | RTX PRO 6000 (GPU) | same session as `validate` |
| `removals` | 29 Sept, 12:40–13:02 | Try 10 more settings to remove findings | A100 (GPU) | about $1.14 |
| `generate_test` | 29 Sept, 16:02–17:39 | Edit the test films, make a sham for each edit, and run the checks | RTX PRO 6000 (GPU) | about $4 |
| `audit` | 29 Sept, 17:56–(end not logged) | First full audit of both MedGemma versions | RTX PRO 6000 (GPU) | about $1.21 |
| `dose` | 29 Sept, 18:55–19:30 | Make edits that enlarge the heart step by step, and blurred films | RTX PRO 6000 (GPU) | about $1.30 |
| `followup` | 30 Sept, 07:35–08:09 | Make weaker effusion edits and more shams, and measure them | RTX PRO 6000 (GPU) | about $1.45 |
| `rescore` | 30 Sept, 16:26–17:30 | Compute every MedGemma score again after the double `<bos>` fix | RTX PRO 6000 (GPU) | about $2.66 |
| `h3gen (1)` | 30 Sept, 19:16–00:42 (1 Oct) | Make the edited images for fine-tuning, first part | RTX PRO 6000 (GPU), 16 vCPUs | about $11.42 |
| `h3gen (2)` | 1 Oct, 06:41–08:00 | Make the remaining images, then measure heart size on them and on real films | RTX PRO 6000 (GPU), 32 vCPUs | about $2.87 |
| `h3test` | 1 Oct, 09:45–09:55 | Test the training code on 32 films, then score the test split with the base model | RTX PRO 6000 (GPU), 36 vCPUs | about $0.50 |
| `h3train` | 1 Oct, 10:10–14:16 | Train the 9 models, then score the test split | RTX PRO 6000 (GPU), 32 vCPUs | about $8.70 |
| `h3final` | 1 Oct, 16:44–19:08 | Check the 12 checkpoints, then score the fresh test set | RTX PRO 6000 (GPU) | about $5.07 |
| `h3e2real` | 1 Oct, 19:48–19:56 | Score the last model, E2real, on the fresh test set | RTX PRO 6000 (GPU) | about $0.38 |

[results/runpod_sessions.csv](results/runpod_sessions.csv) lists every run, including the small ones,
with its exact command when one was logged. [results/README.md](results/README.md) says which run
made each result file.

Most steps treat existing output files as finished work, even if the code or the settings have
changed. Before running a step again, move its old outputs to another folder.

## Layout

```
notebooks/   the six chapters
results/     saved results from the RunPod runs; its README says where each file comes from
figures/     the figures of this README
cxr/         the GPU pipeline, one module per stage (python -m cxr.<stage>)
pod/         scripts to send work to RunPod and bring the results back
radedit/     standalone reproduction of the two RadEdit bugs
docs/        lab notebook (edited copy): plan, pre-registered rules and dated entries
```

## Research record

The plan, the pre-registered rules with their later changes, and a dated lab notebook are in
[docs/lab_notebook.md](docs/lab_notebook.md). It is an edited copy of `PLAN.md`: in five places,
details about the tools used were removed. The original, with the old analysis
notebooks and every table they wrote, is at tag
[v1-research](https://github.com/m871-akram/cxr-grounding/tree/v1-research); the lab notebook's file
paths and commands refer to that version. The chapters recompute what they show from `results/`,
and their main results were checked against those tables.

The fine-tuning hypotheses (H3) were saved in git before any training run (commit 29ac221,
30 September 2026), but pushed to GitHub only after the final run. One condition was added during
training (commit 1cf72fe): H3.1 is supported only if E's gain on edited films is also positive for
every seed. H3.1 is inconclusive with or without it. A planned exploratory scoring on the test split,
before the final run, read "H3.1 falsified: E transfers", but the verdicts come from the fresh test
set.

## Data, models and license

Code under the MIT License ([LICENSE](LICENSE)). No model weights are included.

- **NIH ChestX-ray14**, provided by the NIH Clinical Center
  ([download site](https://nihcc.app.box.com/v/ChestXray-NIHCC); Hugging Face mirror
  `alkzar90/NIH-Chest-X-ray-dataset`): Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM.
  ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised
  classification and localization of common thorax diseases. CVPR 2017. `results/` includes
  per-image tables, galleries of edited validation films and 11 example images made from two test
  films.
- **CheXmask** v1.0 (PhysioNet, CC BY 4.0): Gaggion N, Mosquera C, Mansilla L, et al. CheXmask: a
  large-scale dataset of anatomical segmentation masks for multi-center chest x-ray images.
  Scientific Data 11, 511 (2024).
- **RadEdit** (`microsoft/radedit`): research use only; weights not redistributed. The edited images
  in `results/` and `figures/` are its outputs, except one example film that was only blurred.
- **MedGemma** (`google/medgemma-4b-it`, `google/medgemma-1.5-4b-it`): Health AI Developer
  Foundations terms.
- **TorchXRayVision**: PadChest- and CheXpert-trained classifiers and the PSPNet segmenter. The
  segmenter was trained on 1,000 images from unnamed external data, so an overlap with NIH can be
  neither ruled out nor confirmed.

`figures/ctr_schematic.jpg`, in chapter 1, is an illustration (not a patient film).
