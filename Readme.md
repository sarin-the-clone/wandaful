# Simultaneous DCF, UA and AA quantification from DPV spectra

Code and results for the manuscript "Simultaneous electrochemical detection of diclofenac, ascorbic acid, and uric acid using machine learning-assisted analysis of voltammetric fingerprints". PLSR-SVR is the main model; plain PLSR and a small 1D Transformer (ANN) are comparisons in the Appendix.

## Design

- **Data:** the 148 distinct DPV profiles in `DatasetWanda.mat`, from 48 compositions (15 single-compound, 20 binary and 13 ternary), from 0.05 to 0.70 V in 66 points. The first five points (0 to 0.04 V) are excluded, exact copies are dropped and all outliers are kept.
- **Main result:** 5-fold group cross-validation, repeated on 10 random fold assignments, so all replicates of a composition are held out together.
- **Inner 5-fold group cross-validation:** chooses only the number of PLS components or ANN epochs. The ANN capacity is fixed, with no hyperparameter search.
- **Also computed:** leave-one-composition-out on the same design, which the learning curves also use, and peak alignment as a tested variant. Alignment is not used in the manuscript. `peak_alignment.py` is a recreation of a lost original, so its settings are this recreation's choices.
- **Scoring:** predictions are clipped to 0-100 µM, the calibrated range.

## Files

| File | Purpose |
|---|---|
| `shared.py` | Data loading, fold assignments and scoring, shared by all three models |
| `modeling.py` | The Transformer and its preprocessing |
| `peak_alignment.py` | Reference-guided peak alignment, not used in the manuscript |
| `run_plsr_svr.py` | PLSR-SVR results, saved to `Output/PLSR-SVR/` |
| `run_plsr.py` | Plain PLSR results, saved to `Output/PLSR/` |
| `run_ann.py` | ANN results, saved to `Output/ANN/` |
| `run_predictions.py` | Held-out predictions of all three models, saved to `Output/Predictions/` |
| `run_summary.py` | The numbers reported in the manuscript, from the saved predictions, saved to `Output/Summary.json` |
| `run_tuning_curves.py` | Error against PLS components and epochs, saved to `Output/Tuning curves/` |
| `run_learning_curve.py` | Error against the number of training compositions, saved to `Output/Learning curves/` |
| `make_figures.py` | All figures, saved to `Output/Figures/` |

Add `--align` to `run_plsr_svr.py` or `run_ann.py` for the alignment variant, saved in an `alignment/` subfolder.

## Figures

| File in `Output/Figures/` | In the manuscript |
|---|---|
| `Workflow scheme.png` | Scheme 1 |
| `Spectra grids.png` | Figure 2 |
| `Predictions PLSR-SVR.png` | Figure 3 |
| `Error curve PLSR-SVR.png` | Figure 4 |
| `Extra samples PLSR-SVR.png` | Figure 5 |
| `Predictions ANN.png` | Figure A1 |
| `Error curve ANN.png` | Figure A2 |
| `Predictions PLSR.png` | Figure A3 (held-out predictions from the same fits as Table A1) |
| `Error curve PLSR.png` | Figure A4 (1–15 components, with the median fold-specific selection marked) |
| `Peak alignment steps.png`, `Peak alignment problems.png` | Not used |

Figure 1, the calibration of the single compounds, is not made here.

For the plain PLSR figures, run `python run_plsr.py`, `python run_tuning_curves.py --model PLSR` and `python make_figures.py --model PLSR`. Figure A3 and Table A1 use the component count that minimized mean inner-validation RMSE for each outer training set. The dashed line in Figure A4 summarizes those 50 selections.

## Reproducing the results

```bash
pip install numpy scipy scikit-learn skorch torch matplotlib joblib

python run_plsr_svr.py
python run_plsr_svr.py --align
python run_plsr.py
python run_ann.py
python run_ann.py --align
python run_predictions.py
python run_summary.py
python run_tuning_curves.py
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
