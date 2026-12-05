# Aircraft Damage Classification and Captioning

An educational computer vision portfolio project combining a frozen ImageNet VGG16 backbone for **crack vs dent classification** with Salesforce BLIP for **image captioning**. Adapted from an IBM / Skills Network lab; original attribution and outputs are preserved.

The engineering focus is reliable evaluation, explicit data provenance, reusable inference, and honest reporting. This project is not validated for aircraft inspection or maintenance decisions.

## View the image and summary

Open [`results/visual-results.html`](results/visual-results.html) in a browser to see the saved image beside its actual BLIP summary, the classification example, and training curves. The report is self-contained and works offline. Extracted PNGs are also in `results/`.

### Saved image and BLIP summary

![Aircraft image used for the saved BLIP summary](results/summary-image.png)

**Actual saved summary:** “this is a detailed photo showing the damage to the fuselage of the aircraft”

This is the historical notebook output, not a new inference result. The separate caption task failed because its image path did not exist.

### Saved classification example

![Original classification example: true crack, predicted crack](results/classification-example.png)

This single example is preserved from the original notebook and is not an overall performance measure.

## Results and current status

| Evidence from the uploaded notebook | What it establishes |
|---|---|
| 300 train / 96 validation / 50 test images | Counts printed by the original directory loaders |
| Test accuracy **0.8438**, loss **0.4951** | Only the first **32 of 50** test images were evaluated; 18 were omitted |
| Caption task | Failed: `/content/sample_image.jpg` did not exist |
| Prompted summary | Saved output: “this is a detailed photo showing the damage to the fuselage of the aircraft” |

The summary is a recorded model output, not a verified assessment. “Summary” means caption generation with a different prompt; no separate summarization model was trained. The original model weights and dataset were not supplied.

**The revised pipeline has not been trained or run through BLIP inference.** Historical numbers do not measure the revised code. Local checks cover syntax, notebook structure, archive extraction, duplicate detection, and mocked inference behavior. The proposed dependency environment still requires installation and a fresh execution on the target machine.

## What was improved

- Complete test evaluation, including the final partial batch; explicit class mapping and prediction alignment.
- VGG16-specific preprocessing and validation-based checkpoint selection.
- Per-class precision, recall and F1, macro F1, confusion matrix, and per-image probabilities.
- Separate classifier and BLIP variables; processor and model reused explicitly.
- Direct PyTorch captioning with evaluation/inference mode, bounded generation, and visible failures.
- Non-destructive dataset preparation, filtered archive extraction, input hashes, and exact cross-split duplicate checks.
- Original notebook retained byte for byte; cleaned notebook starts with no stale outputs.

## Local setup

Use **Python 3.12** in a fresh environment. Commands below work in a macOS/Linux shell; Windows users can use the equivalent virtual-environment activation command. Packages and weights require internet access and several GB of storage/memory. CPU execution is supported in the code and can be slow; GPU configuration is outside this baseline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Requirements are bounded compatibility targets, not a validated lockfile. TensorFlow resolves its matching Keras package; do not force-install a separate Keras version. After a successful full run, record the exact environment with `python -m pip freeze > runs/environment.txt` (create `runs/` first if needed). Inspect that file before sharing it because environments can include local paths.

## Prepare data

```bash
python prepare_data.py
```

This downloads the archive linked in the original course notebook, records its SHA-256, and extracts it into a **new** `data/` directory. It refuses to delete or overwrite an existing destination. Extraction errors may leave a partial destination; inspect it and choose a new destination for a retry. The hash records the downloaded artifact; there is no independently verified publisher checksum.

Locate the folder containing `train`, `valid`, and `test` after extraction. The commands below assume:

```text
data/aircraft_damage_dataset_v1/
  train/{crack,dent}/
  valid/{crack,dent}/
  test/{crack,dent}/
```

Use a different `--data` path if the archive has a different layout. Existing local data can be used without downloading. Data is excluded from Git. Exact duplicates across splits stop training; investigate split provenance rather than deleting examples blindly. Hash checks cannot establish independence of augmented images or crops from the same source.

## Train and evaluate

```bash
python train.py --data data/aircraft_damage_dataset_v1 --output runs/baseline --epochs 5
```

A run requires a new output directory. Training retains the course's frozen VGG16 and Flatten → Dense(512) → Dropout → Dense(512) → Dropout → sigmoid head. Classes are `crack=0`, `dent=1`; `p_dent >= 0.5` predicts dent. The checkpoint with minimum validation loss is evaluated over all test batches. Seeds and deterministic TensorFlow operations are enabled; results may still vary across library versions and hardware.

Artifacts in `runs/baseline/`:

- `classifier.keras`: selected model weights and architecture.
- `metrics.json`: complete test metrics, class mapping, counts and key versions.
- `predictions.csv`: image paths, true/predicted labels and dent probability.
- `manifest.json`: input paths, labels, splits and SHA-256 hashes.
- `history.json` and `learning_curves.png`: training/validation history.

These generated runs are ignored by Git. After reviewing a real run, selectively copy suitable small reports into `reports/` with an accurate explanation. Do not copy the historical score onto the revised pipeline.

## Generate image text

```bash
python caption.py data/aircraft_damage_dataset_v1/test/dent/149_22_JPG_jpg.rf.4899cbb6f4aad9588fa3811bb886c34d.jpg --task caption --output runs/caption.json
python caption.py data/aircraft_damage_dataset_v1/test/dent/149_22_JPG_jpg.rf.4899cbb6f4aad9588fa3811bb886c34d.jpg --task summary --output runs/description.json
```

Use an existing image path. The default BLIP revision is `main`; pass `--revision` with a Hugging Face model commit SHA for a fixed snapshot. Reports include requested/resolved revisions, image hash, prompt, generation settings and package versions. Existing output files are protected from overwriting. Model weights remain in the Hugging Face cache and are not bundled here.

The `summary` option preserves the lab terminology. It generates a prompted caption, without guaranteeing more detail or accurate damage descriptions. The PyTorch model is independent of the TensorFlow classifier.

## Notebooks and review

```bash
jupyter lab
```

Open `notebooks/Aircraft_Damage_Portfolio.ipynb` and run from top to bottom after setup and dataset preparation. Update its DATA path if needed. The cleaned notebook imports the same scripts as the command line.

- `notebooks/Final_Project_Classification_and_Captioning.original.ipynb`: unchanged source, with saved results and original notices.
- `reports/original_results.json`: structured historical evidence with source cell indices and original file hash.
- `reports/original_output_log.txt`: selected original text outputs.
- `reports/REVIEW.md`: findings, changes and remaining limitations.
- `ATTRIBUTION.md`: source and licensing notices.

## Limits and next experiments

The dataset is small, and only two defect categories are represented. Neither model locates damage, estimates severity, recognizes “no damage,” nor establishes airworthiness. The captioner was not fine-tuned on this dataset, and no expert caption evaluation is available.

Before claiming generalization, review class balance and near duplicates, group images by aircraft/source when possible, and test on independently collected images. Use validation data for architecture and threshold choices. A global-average-pooling head is a reasonable future comparison to the large Flatten head; it is not part of this baseline. Keep the final test set out of model selection.

## Attribution and sharing

Original lab author: **Vandana Pandey**; other contributors: **Srishti Srivastava** and **Aman Aggarwal**. Original notice: **© IBM Corporation. All rights reserved.** The dataset is attributed by the course to a Roboflow contributor under CC BY 4. See [ATTRIBUTION.md](ATTRIBUTION.md).

No blanket open-source license is asserted for the course notebook. Verify redistribution permission for the original lab before making this folder public. Attribution alone does not grant permission. Nothing has been published remotely.

## Technical references

- [Keras VGG16 and preprocessing](https://keras.io/api/applications/vgg/) — the revised pipeline uses `vgg16.preprocess_input`.
- [TensorFlow Model evaluation](https://www.tensorflow.org/api_docs/python/tf/keras/Model) — evaluation runs until a finite input is exhausted when no step limit is supplied.
- [Transformers BLIP documentation](https://huggingface.co/docs/transformers/v4.50.0/en/model_doc/blip) — image-conditioned text generation.
- [Salesforce BLIP model card](https://huggingface.co/Salesforce/blip-image-captioning-base) — model provenance, examples and limitations.
