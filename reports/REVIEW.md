# Notebook review

Cell references below are zero-based JSON cell indices in the unchanged original notebook. Findings come from code and saved outputs; the original notebook was not rerun.

| Priority | Finding and evidence | Portfolio change |
|---|---|---|
| High | Cell 53 uses `samples // batch_size` for test evaluation. 50 // 32 = 1, omitting 18 images. Printed accuracy 0.8438 is a partial-test result. | Evaluate the finite test generator without a step limit; require prediction count to equal test count. Preserve historical metric with scope clearly labeled. |
| High | Cell 27 rescales by 1/255, rather than using VGG16's expected preprocessing. | Apply VGG16 preprocessing consistently for train/valid/test; retraining required. |
| High | Cell 76 replaces the valid Task 9 image with `/content/sample_image.jpg`; saved output shows file-not-found and an error string. | Validate file existence, use a real path and propagate failures. Do not present an error string as a caption. |
| High | Cell 64 assigns BLIP to `model`, overwriting the classifier; cell 72 loads BLIP again under `blip_model`. Cell 68 depends on the later initialization. | Use `classifier`, `processor`, and `blip_model` explicitly; load once per workflow and inject dependencies. |
| Medium | Cell 66 wraps PyTorch/PIL operations in a TensorFlow `py_function`; every invalid task becomes “summary,” and broad exception handling returns successful-looking text. | Direct PyTorch inference, explicit task validation, eval/inference mode, bounded token generation. |
| Medium | Cell 23 recursively deletes an existing dataset folder and uses unrestricted archive extraction. | New destination only, reject links/special files/path traversal and use the standard data extraction filter. |
| Medium | Cell 12 force-reinstalls Keras without dependencies, mixes in-kernel installations, omits an explicit TensorFlow target and installs unused packages. Cell 9 suppresses all warnings. | Fresh environment, TensorFlow-managed Keras dependency, bounded requirements and visible warnings. Dependency set still needs full installation verification. |
| Medium | No model checkpoint, class report, confusion matrix, prediction export, data fingerprints or split-leakage audit are saved. | Validation-loss checkpoint, full metrics, per-image CSV, manifest and exact cross-split hash check. Near-duplicate audit remains outstanding. |
| Medium | Cell 51 omits requested title, axes and legend; history uses mutable `model.history` in cell 46; visual sampling relies on iterator position in cell 55. | Export labeled curves from returned History and deterministic ordered predictions. Original plots remain untouched. |
| Medium | Introduction implies real-world aviation applicability; BLIP is described as a summarizer, without domain evaluation. | Frame as educational two-class classification and prompted captioning. Record failures and uncertainty. |

## Actual saved results

- Loader counts: train 300 (cell 29), validation 96 (cell 31), test 50 (cell 33).
- Five training epochs are recorded in cell 45. Final printed validation accuracy: 0.7500, validation loss: 0.4733. Training progress accuracy may be a display aggregate; it is not substituted for exported epoch history.
- Cell 53 prints test loss 0.4951 and accuracy 0.8438 after a single batch. Full-test accuracy is unknown.
- Cell 76's caption failed. No successful Task 9 caption is claimed.
- Cell 79 saved: “this is a detailed photo showing the damage to the fuselage of the aircraft”. This is a prompted model output, unverified against the image.
- Different execution counts and repeated model initialization show interactive state. The saved source and outputs do not prove a clean top-to-bottom run.

## Validation and remaining work

Local validation covers script/notebook syntax, cleaned notebook output state, original-file hash preservation, safe archive handling, split inventory, and mocked caption inference. These checks do not prove package compatibility, convergence, actual pretrained-model loading or image quality.

The review environment contains none of TensorFlow, PyTorch, Transformers, Pillow or the aircraft dataset. No heavy packages, dataset or pretrained weights were downloaded. Before claiming a reproducible ML result: install the proposed Python 3.12 environment, run `pip check`, train on the inspected dataset, generate both text modes, restart and run the cleaned notebook, and retain versioned reports and a resolved environment. The revised preprocessing, checkpoint selection and explicit BLIP generation settings mean new results may differ from the upload.

Review distribution rights for the course notebook before public upload. No remote repository was created, modified or published.
