---
title: AgNP Omethoate Screening
emoji: 🧪
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Smartphone screening of omethoate with an AgNP color assay
---

# AgNP–omethoate smartphone screening (version 1.0)

This app accompanies the paper *Development of a Silver Nanoparticle-Based Colorimetric Method for Omethoate Detection Integrated with Machine Learning Image Analysis*.

You upload a smartphone photograph of a reacted AgNP cuvette taken in the imaging box. The app returns:

- the **MRL decision**: whether the sample is at or below, or above, the maximum residue limit (MRL) of 0.01 ppm, with the model probability;
- an **estimated concentration level**: one of 0, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5 and 10 ppm.

It is a screening tool. Samples above the MRL should be confirmed by a laboratory method.

## How it works

1. The app finds the two dark holder arms and the bottom of the cuvette, and places a measuring region in the middle of the liquid, away from the cuvette walls and floor.
2. It computes **20 features**:
   - **12 color features** from the mean R, G and B of the measuring region: RGB, chromaticity (r, g, b), HSV and CIELAB (*L*\*, *a*\*, *b*\*).
   - **8 absorbance features** in linear light, with the white wall of the box as 100% and the dark holder arms as 0%: the absorbance in the red, green and blue channels, two differences, the mean, and the blue and green shares.
3. Two Extra Trees models (400 trees each) give the MRL decision and the concentration level.
4. The app refuses photographs in which it cannot find the cuvette, the white wall or the holder arms. It also refuses photographs whose color is far outside the range of the training photographs.

## Performance (from the paper)

The values below come from 84 cuvettes, one photograph each, using ten repetitions of five-fold cross-validation. Every test cuvette was unseen during training.

| Measure | Value |
|---|---|
| MRL decision (≤ 0.01 vs > 0.01 ppm), accuracy | 96.1 ± 1.2% (95% CI 92.4–99.2%) |
| Sensitivity / specificity | 96.1% / 96.0% |
| PPV / NPV | 97.7% / 93.2% |
| AUC | 0.990 (0.974–0.999) |
| Nine levels, exact | 51.2 ± 2.1% (95% CI 41.7–60.4%; chance 11.1%) |
| Within one level | 88.1% (81.8–93.7%) |
| Mean absolute error | 0.65 levels |
| Three bands (≤ 0.01, 0.05–0.5, 1–10 ppm) | 87.1% |
| *R*² of log10 concentration | 0.919 |
| LOD of a single photograph | 0.082 ppm |

## How to take the photograph

- **Phone and camera:** Samsung Galaxy S21 (SM-G991B), main rear camera, 4032 × 3024 JPEG, flash off, ISO 50.
- **Imaging box:** 15 × 10 × 20 cm, white interior, fixed light source.
- **Cuvette placement:** upright between the dark holder arms; the phone stays fixed at the front of the box.

## Limitations

- The models were trained on one AgNP batch, one smartphone and one imaging box. Check each new reagent batch with standards before use.
- The example photographs are from the training set, so their confidence is optimistic.
- The app checks that the photograph shows a cuvette in this box. It cannot detect a failed preparation or a photograph taken before the color has developed.

## Run locally

```
pip install -r requirements.txt
python app.py
```

`tools/build_v1.py` rebuilds the models from the original photographs and verifies them. It checks that the features equal the paper's feature tables and that the cross-validation matches the paper. Its output is in `tools/build_v1_log.txt`.

## How to cite

Cite the paper, and cite the software through its Zenodo concept DOI (see `CITATION.cff`). Version 1.0 was used in the paper.

## Changelog

- **1.0.0** — first public version. Uses the paper's model: 20 color and absorbance features, Extra Trees, trained on 84 cuvettes.
