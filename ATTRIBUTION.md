# Attribution and rights

## Course notebook

Source: uploaded `Final_Project_Classification_and_Captioning.ipynb`, titled “Final Project: Classification and Captioning Aircraft Damage Using Pretrained Models,” from IBM / Skills Network. The uploaded file does not establish a precise course title, certificate, or completion credential; none is claimed here.

- Author: Vandana Pandey.
- Other contributors: [Srishti Srivastava](https://www.linkedin.com/in/srishti-srivastava-343095a8/) and [Aman Aggarwal](https://www.linkedin.com/in/aggarwal-aman/).
- Original copyright notice: © IBM Corporation. All rights reserved.
- The original file, including its logo, links, authorship, saved results and copyright, is preserved without modification under `notebooks/`.

The cleaned notebook and scripts reorganize and adapt the course workflow. They add explicit provenance, complete evaluation, repeatable entry points, error handling and validation. The notebook combines course material with learner task implementations; the exact ownership of individual snippets cannot be established from the upload. No claim is made that the entire lab, pretrained architectures or dataset are original portfolio work.

The original notebook does not include an explicit redistribution license. This project does not replace that notice or apply a blanket license to third-party material. Confirm the course provider's redistribution terms before uploading the original or adapted lab publicly.

## Dataset

The source notebook attributes the dataset to a Roboflow user and states “License: CC BY 4.” This is a report of the supplied notebook's attribution, not an independent rights audit.

- [Original Roboflow project, under the youssef-donia-fhktl workspace](https://universe.roboflow.com/youssef-donia-fhktl/aircraft-damage-detection-1j9qk).
- [Course dataset archive](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ZjXM4RKxlBK9__ZjHBLl5A/aircraft-damage-dataset-v1.tar).
- [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/).

The dataset is not bundled. The revised code resizes images to 224×224 and applies VGG16 preprocessing for classification; BLIP uses its own processor. The source splits are retained. Review the dataset's included notices and version-specific terms after download.

## Pretrained models

- VGG16 / ImageNet weights are accessed through TensorFlow/Keras; [Keras reference](https://keras.io/api/applications/vgg/). Model architecture and weights were not authored for this portfolio.
- [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base), Salesforce Research. The model card identifies BSD-3-Clause licensing. Follow the upstream model terms and notices if redistributing weights; weights are not bundled.
- BLIP paper: Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi, [“BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation”](https://arxiv.org/abs/2201.12086), 2022.
