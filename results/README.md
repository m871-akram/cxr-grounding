# Where the results come from

I ran the heavy work on computers I rented by the hour on [RunPod](https://www.runpod.io), mostly with a
GPU. It cost real money, so the notebooks never run it again: they load the files in this folder.

- **[`runpod_sessions.csv`](runpod_sessions.csv) lists the runs**: date, start and end (UTC), machine, command, cost,
  and the files each run made. A run is named after its log (`h3gen` had two sessions); a note says when there is
  no log. The `chapters` column lists the chapters that use its files.
- **Times and commands** come from the logs, or from saved files and my lab notebook when there is no log. The logs
  themselves are not in git.
- **Costs** are copied from my [lab notebook](../docs/lab_notebook.md), usually rounded ("about"). Each covers a
  whole session. If two runs shared one session, its cost is listed only once.
- **Blank cells** mean that something was not recorded or does not apply. Nothing is guessed.
- **Repeated runs:** some results were made more than once. Until 30 September 2026, every input sent to
  MedGemma started with one token too many (a second `<bos>`), so all the scores were computed again (run
  `rescore`). The tables below give the run behind the version kept here.

## Data and heart size

| File | What it contains | Where it comes from |
|---|---|---|
| `nih_ctr.csv.gz` | One row per NIH film (112,120): view, labels, and the heart and chest widths from the CheXmask outlines, with their ratio (CTR) | run `data`, `cxr/data.py ctr`; packed on the Mac, unchanged |
| `nih_subset.csv.gz` | One row per film used in the project (18,360): labels, patient and split | run `data`, `cxr/data.py prepare`; packed on the Mac, unchanged |
| `ctr_summary.csv`, `ctr_by_view.png` | CTR by view and label, as a table and a histogram | run `data`, `cxr/data.py ctr` |

## Choosing and checking the edits

| File | What it contains | Where it comes from |
|---|---|---|
| `edit_classifiers.csv` | How well each classifier finds each disease on real films, its threshold, and whether I use it | run `validate`, `cxr/checks.py validate` |
| `segmenter_ctr.csv`, `segmenter_ctr.png` | How well the segmenter's CTR agrees with CheXmask's on validation films | run `validate`, `cxr/checks.py validate` |
| `checks_val.csv.gz` | One row per validation film (1,035): classifier scores and both CTRs | run `validate`, `cxr/checks.py validate`; packed on the Mac, unchanged |
| `radedit_tuning_summary.csv` | Share of edits that pass each check, for the 7 settings of the first round (10 edits each) | run `tune`, `cxr/edit.py tune` |
| `radedit_tuning_removals_summary.csv` | The same for 10 more settings that try to remove a finding | run `removals`, `cxr/edit.py tune --round removals` |
| `radedit_tuning_cardiomegaly_add_large.jpg`, `radedit_tuning_effusion_add.jpg` | The two settings I kept, each on 10 validation films | run `tune`, `cxr/edit.py tune` |
| `radedit_repro.txt` | Printed results of the test for two bugs in RadEdit's code | run `radedit-repro`, `radedit/reproduce_radedit_bugs.py`; text file saved on the Mac |

## Edited test films

| File | What it contains | Where it comes from |
|---|---|---|
| `pairs_test.csv` | One row per edited image (1,960: an edit and a sham for 380 cardiomegaly and 600 effusion films), with the results of the checks | run `generate_test`, `cxr/edit.py generate`; copied on the Mac, unchanged |
| `pairs_test_summary.csv` | How many edits and shams pass each check | run `generate_test`, `cxr/edit.py generate` |
| `examples.npz` | 11 example images from two test films | runs `generate_test` (3 images), `dose` (6) and `followup` (2); packed on the Mac, unchanged |

## MedGemma's scores

| File | What it contains | Where it comes from |
|---|---|---|
| `medgemma_smoke.csv` | MedGemma 4B on real validation films (100 with each finding, 100 normal): AUROC for each question | run `rescore`, `cxr/audit.py smoke` |
| `audit_4b_thresholds.csv`, `audit_1.5-4b_thresholds.csv` | The threshold chosen for each question on validation films, as log-odds and as P(yes) | run `rescore`, `cxr/audit.py run` |
| `audit_4b_test.csv`, `audit_1.5-4b_test.csv` | One row per image and question wording (11,760 per model): log-odds, P(yes) and yes/no mass | run `rescore`, `cxr/audit.py run`; images and the `valid` column from run `generate_test` |
| `decode_4b.csv`, `decode_1.5-4b.csv` | The written replies to 400 images, with the score and the yes or no found in the text | run `rescore`, `cxr/audit.py decode` |
| `bos_check.csv` | The scores with one `<bos>` token compared with two | run `rescore`, `cxr/audit.py boscheck` |
| `dose_measures.csv` | One row per image of the first dose run and per real test film (2,883): heart size, lung area and classifier scores | run `rescore`, `cxr/dose.py run`; images from runs `dose` and `generate_test` |
| `dose_scores_4b.csv`, `dose_scores_1.5-4b.csv` | MedGemma's scores for the same 2,883 images | run `rescore`, `cxr/dose.py run` |
| `dose2_measures.csv` | One row per image of the follow-up (800: weaker effusion edits and more shams) | run `followup`, `cxr/dose.py followup` |
| `dose2_scores_4b.csv`, `dose2_scores_1.5-4b.csv` | MedGemma's scores for the same 800 images | run `rescore`, `cxr/dose.py followup`; images from runs `followup` and `generate_test` |
| `dose_heart_intensity.csv` | How much each edit or sham changes the brightness of the heart (900 images) | runs `followup` and `rescore` (same content), `cxr/dose.py followup` |
| `costophrenic_sharpness.csv` | How sharp the corners at the bottom of the lungs are, before and after each edit (1,900 images) | runs `followup` and `rescore` (same content), `cxr/dose.py followup` |

## Fine-tuning (H3)

| File | What it contains | Where it comes from |
|---|---|---|
| `h3_ctr_edits.csv.gz` | The measured CTR of each of the 4,860 edited training and validation images. The images themselves were not saved before the pod's storage was deleted | run `h3gen (2)`, `cxr/h3.py measure`; packed on the Mac, unchanged |
| `h3_ctr_real.csv.gz` | The measured CTR of the 11,127 real training and validation films | run `h3gen (2)`, `cxr/h3.py measure`; packed on the Mac, unchanged |
| `h3_supply.csv` | How many training and validation images were available | `cxr/h3.py supply` on 1 October 2026; no log, and the machine is not recorded |
| `h3_overfit.csv` | A test of the training code on 32 films | run `h3test`, `cxr/lora.py overfit` |
| `h3_val_prior.csv` | Share of validation images with CTR > 0.5, used to correct for the 50/50 training mix | run `h3test`, `cxr/lora.py evaluate` |
| `h3_run_records.zip` | Settings, loss logs and names of the trained layers for the 9 training runs and the overfit test (no model weights) | runs `h3train` and `h3test`, `cxr/lora.py`; packed on the Mac, unchanged |
| `h3_runs.csv`, `h3_curves.csv` | The 12 saved checkpoints, and the validation results during training | run `h3final`, `cxr/lora.py runs`, from the training records of run `h3train` |
| `h3_measures_test.csv` | The measured CTR of the test-split images | run `h3test`, `cxr/lora.py evaluate` |
| `h3_scores_base_test.csv`, `h3_scores_base_test.json` | The base model's scores on the test split, and a short record of that scoring | run `h3test`, `cxr/lora.py evaluate` |
| `h3_scores_test.zip` | The scores of the 12 fine-tuned checkpoints on the test split, with a record for each (exploratory) | run `h3train`, `cxr/lora.py evaluate`; packed on the Mac, unchanged |
| `h3_measures_fresh.csv` | The measured CTR of the fresh test set | run `h3final`, `cxr/lora.py evaluate` |
| `h3_scores_fresh.zip` | The scores of the base model and the 12 checkpoints on the fresh test set, with a record for each | runs `h3final` (12 models) and `h3e2real` (E2real), `cxr/lora.py evaluate`; packed on the Mac, unchanged |
| `h3_contrasts_fresh.csv`, `h3_verdicts_fresh.csv` | The differences between models with their intervals, and the final verdicts | calculated **on the Mac** on 1 October 2026 from the RunPod scores, by `notebooks/05_h3_eval_fresh.ipynb` (at tag `v1-research`) |

## Records of the software and images

| File | What it contains | Where it comes from |
|---|---|---|
| `provenance_images.csv`, `provenance_image_failures.csv` | A check that every saved image opens (none failed) | run `provenance`, `cxr/provenance.py images` |
| `provenance_models.csv`, `provenance_pip_freeze.txt` | The versions of the models and Python packages | run `provenance`, `cxr/provenance.py environment` |
| `provenance_manifests.csv` | The settings and code version behind each folder of fine-tuning images | `cxr/provenance.py manifests` on 1 October 2026; no log, and the machine is not recorded |
| `provenance_check.txt` | Dates of the image folders next to the dates of the run logs | `pod/provenance.sh`, no log; its contents date it to 30 September 2026, just before run `rescore` |

## Early RadEdit runs (`early_runs/`)

| File | What it contains | Where it comes from |
|---|---|---|
| `early_runs/radedit_smoke*` | 40 first edits with RadEdit's default settings, as a table and four galleries | run `smoke`, `cxr/edit.py smoke`; the galleries were saved as PNG and converted to JPEG afterwards |
| `early_runs/radedit_bugcheck.csv` | The first check of RadEdit's editing code, on one film | run `bugcheck`, `cxr/edit.py bugcheck` |
| `early_runs/radedit_tuning.csv`, `early_runs/radedit_tuning_cardiomegaly_add_small.jpg`, `early_runs/radedit_tuning_*_remove_generic.jpg`, `early_runs/radedit_tuning_*_remove_specific.jpg` | The first round of settings: all 70 edits as a table, and galleries of the settings I did not keep | run `tune`, `cxr/edit.py tune` |
| `early_runs/radedit_tuning_removals.csv`, `early_runs/radedit_tuning_*_skip0.*.jpg` | The second round, which tried to remove findings: all 100 edits as a table, and one gallery per setting | run `removals`, `cxr/edit.py tune --round removals` |
