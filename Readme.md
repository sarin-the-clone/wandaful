# Simultaneous DCF, UA and AA quantification from DPV spectra

Code and results for the manuscript “Simultaneous electrochemical detection of diclofenac, ascorbic acid, and uric acid using machine learning-assisted analysis of voltammetric fingerprints”. The study estimates diclofenac (DCF), uric acid (UA) and ascorbic acid (AA) concentrations from differential pulse voltammetry (DPV) profiles.

The main analysis uses PLSR–SVR. Partial least squares (PLS) projects each profile onto a small set of scores. For each analyte, a separate support vector regression (SVR) model with a radial basis function (RBF) kernel predicts concentration from those scores. The Supplementary Information compares three alternatives on the same held-out compositions.

- **Plain PLSR** uses a linear calibration to predict all three analytes from the PLS scores.
- **Standalone SVR** fits one RBF regressor per analyte directly to the 66 standardised first-derivative currents. Comparing it with PLSR–SVR tests the effect of the PLS projection.
- **Transformer-based artificial neural network (ANN)** learns features from the sequence of derivative currents and predicts all three concentrations jointly.

Table S2 compares test errors for all four models. Their errors were broadly similar. Standalone SVR gave slightly lower mean errors than PLSR–SVR for each analyte, and the paired 95% bootstrap intervals for all three differences included zero.

## Design

- **Dataset.** The analysis used 148 distinct profiles from 48 compositions (15 single-compound, 20 binary and 13 ternary). Six exact copies introduced during dataset assembly were removed. All other profiles were retained. After excluding the initial 0–0.04 V transient, each profile contained 66 current measurements from 0.05 to 0.70 V. Table S1 reports replicate precision by composition.
- **Outer validation.** All four models used five-fold cross-validation repeated with ten random fold assignments. All replicates of a composition stayed in the same fold. The supplement also reports leave-one-composition-out results for all four models.
- **Model selection.** Within each outer training set, five inner group folds selected the number of PLS components for PLSR–SVR and plain PLSR, or the number of training epochs for the ANN. Standalone SVR used fixed scikit-learn settings (`C=1.0`, `epsilon=0.1`, `gamma="scale"`) and was fitted once per outer training fold.
- **Scoring.** For each assignment, held-out predictions were pooled across its five folds and clipped to 0–100 µM before calculating the root mean squared error (RMSE) for each analyte. Table S2 gives the mean and standard deviation across the ten assignments.
- **Additional analyses.** The learning curves varied the number of training compositions. Peak alignment was tested separately for PLSR–SVR and the ANN. The manuscript reports the unaligned analyses. The settings in `peak_alignment.py` come from a reconstruction of the original alignment routine.

## Files

| File | Purpose |
|---|---|
| `shared.py` | Data loading, composition-grouped folds and scoring for all four models |
| `modeling.py` | The Transformer and its preprocessing |
| `peak_alignment.py` | Reference-guided peak alignment for the separate alignment tests |
| `run_plsr_svr.py` | PLSR-SVR results, saved to `Output/PLSR-SVR/` |
| `run_plsr.py` | Plain PLSR results, saved to `Output/PLSR/` |
| `run_svr.py` | Standalone RBF–SVR test RMSE for repeated five-fold and leave-one-composition-out validation, saved to `Output/SVR/` |
| `run_ann.py` | ANN results, saved to `Output/ANN/` |
| `run_predictions.py` | Held-out predictions of PLSR–SVR, plain PLSR and the ANN, saved to `Output/Predictions/` |
| `run_summary.py` | Scores, residual summaries and paired comparisons for PLSR–SVR, plain PLSR and the ANN from saved predictions, written to `Output/Summary.json` |
| `run_tuning_curves.py` | Error against PLS components and epochs, saved to `Output/Tuning curves/` |
| `run_learning_curve.py` | Error against the number of training compositions, saved to `Output/Learning curves/` |
| `make_figures.py` | Workflow, spectra, model performance and learning-curve figures, saved to `Output/Figures/` |

Add `--align` to `run_plsr_svr.py` or `run_ann.py` for the alignment variant, saved in an `alignment/` subfolder.

## Figures

| File in `Output/Figures/` | In the manuscript |
|---|---|
| `Workflow scheme.png` | Figure 1 |
| `Spectra grids.png` | Figure 3 |
| `Predictions PLSR-SVR.png` | Figure 4 |
| `Error curve PLSR-SVR.png` | Figure 5 |
| `Extra samples PLSR-SVR.png` | Figure 6 |
| `Predictions ANN.png` | Figure S1 |
| `Error curve ANN.png` | Figure S2 |
| `Predictions PLSR.png` | Figure S3 (held-out predictions from the same fits as Table S2) |
| `Error curve PLSR.png` | Figure S4 (1–15 components, with the median fold-specific selection marked) |
| `Peak alignment steps.png`, `Peak alignment problems.png` | Not used |

Figure 2 in the manuscript shows the single-compound electrochemical characterisation and calibration curves. It was prepared separately.

For the plain PLSR figures, run `python run_plsr.py`, `python run_tuning_curves.py --model PLSR` and `python make_figures.py --model PLSR`. Figure S3 and the plain PLSR row of Table S2 use the component count that minimised mean inner-validation RMSE for each outer training set. The dashed line in Figure S4 marks the median of those 50 selections.

## Reproducing the results

The public repository contains analysis code, figures and saved model outputs. Refitting the models requires a local copy of the raw data file, `DatasetWanda.mat`, which is excluded from Git. Run the commands from the repository root with the file there, or pass its location with `--data` to the analysis scripts.

```bash
pip install numpy scipy scikit-learn skorch torch matplotlib joblib

# Fit and evaluate the four calibration models
python run_plsr_svr.py
python run_plsr.py
python run_svr.py
python run_ann.py

# Run the peak-alignment variants used by the prediction summary
python run_plsr_svr.py --align
python run_ann.py --align
python run_predictions.py
python run_summary.py
python run_tuning_curves.py

# Calculate error as the number of training compositions increases
python run_learning_curve.py --model PLSR-SVR
python run_learning_curve.py --model PLSR-SVR --ua-by-aa
python run_learning_curve.py --model ANN
python make_figures.py
```

On 24 CPU threads, each `run_ann.py` run takes about an hour, `run_predictions.py` about 15 minutes, `run_tuning_curves.py` about 10 minutes, and the ANN learning curve, with its three random draws of training compositions, about 7 hours. The other steps take seconds to a minute. The learning curve saves after each point, so an interrupted run continues when started again.

ANN results are seeded, on one CPU thread per fit, but can change with library versions. These results used Python 3.12, numpy 2.5, scipy 1.18, scikit-learn 1.9, skorch 1.4, torch 2.15 and joblib 1.6.

All reported results were run on the CPU. A CUDA build of torch with `--device cuda --n-jobs 8` was about 2.7 times faster on an RTX 5070 Ti Laptop GPU, but the same seeds give different numbers from the CPU.

## History

The first draft's pipeline, including the hyperparameter search and the row-level split, is in git at commit `3841497`.
