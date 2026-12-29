# ACP-HybridXStack

**A local Windows predictor for anticancer peptides.** Enter one peptide or a batch of FASTA records to obtain an ACP probability, a predicted class and a breakdown of how five feature groups contributed to each prediction. Inference runs on your computer.

[Quick start](#quick-start) · [Example FASTA](frontend/assets/examples.fasta) · [Datasets](#datasets) · [Model](#model) · [Setup and troubleshooting](#setup-and-troubleshooting) · [Citation](#citation)

## Quick start

Use **64-bit Windows (x64)**. With an empty cache, setup downloads about **22.81 GB** of model files and a **2.45 GB** PyTorch package. Allow extra space for Python, installed dependencies and temporary files. To store the models on another drive, [choose the cache folder](#model-cache) before installing.

1. **Download** the complete repository using **Code → Download ZIP** and extract it to a short, writable path.
2. **Install once.** Double-click `Install.bat` and wait for `Installation complete`. The installer sets up Python 3.11 and the project environment, verifies cached files and downloads missing dependencies and model files.
3. **Launch.** Double-click `Start_Predictor.bat`. Keep the console open while using the predictor. Subsequent launches use the installed environment and local models.

### Try the four examples

Choose **Batch FASTA → Examples → All four examples**. Select a result to see its feature contributions. This opens saved ACP997 results immediately. To compute new results for the same sequences, click **Run predictions**.

![Four saved ACP997 predictions with DCTPep01827 selected and its five feature contributions shown below](docs/predictor.png)

The two middle rows illustrate how the classifier makes a decision. The saved score for **DCTPep01827** is **55.00%**, just above the cutoff of approximately **54.94%**. **B8FJY6 · 270** scores **54.83%**, just below it. The classifier compares unrounded probabilities against the [frozen threshold](checkpoints/model.json). A score must strictly exceed the threshold to receive the ACP label.

## Predict your own sequences

| Input mode | How to use it |
| --- | --- |
| **Single sequence** | Paste a sequence and select **Run prediction**. |
| **Batch FASTA** | Paste FASTA text or select **Upload**. Use **Run predictions**, then select any row to inspect it. The [example file](frontend/assets/examples.fasta) shows the expected format. |

Each sequence must contain **5–1,022 residues** from the 20 standard amino acids. The app converts letters to uppercase and ignores whitespace. Gaps and chemical annotations are unsupported. Use up to **500 records** per submission, **1 MiB** per uploaded file and **256 printable characters** per FASTA header.

The first prediction can take several minutes. Each submission loads ProstT5 and DPLM-2 in sequence. Submitting multiple records together shares this loading time.

**Feature contributions** shows how each group shifts the final logit. Teal bars increase the score and orange bars decrease it. The bar lengths are in logit units. For example, the five contributions for DCTPep01827 plus the intercept give a logit of about 0.2006, which maps to 55.00% after applying the sigmoid function.

**Export CSV** saves the current results, including the input IDs and sequences, final and base classifier probabilities, threshold, class, five contributions and intercept. The `Source` column distinguishes saved examples from local inference. IDs starting with a spreadsheet formula character receive a leading apostrophe.

**History** retains up to 30 result sets in the current window. Export any results you need before refreshing or closing the window. Refreshing during inference discards the pending result.

Predictions are computational estimates for research use. Experimental confirmation is required to establish anticancer activity.

## Datasets

The links below open the original FASTA files used in the experiments. Counts refer to the assigned class labels. The predictor can run without loading these datasets.

| Dataset | Role | Positive | Negative | Total |
| --- | --- | ---: | ---: | ---: |
| Train Set | Training and cross-validation | [2,945](datasets/Train/Train_P.fasta) | [8,835](datasets/Train/Train_N.fasta) | 11,780 |
| ACP997 | Independent test | [997](datasets/ACP997/ACP997_P.fasta) | [2,991](datasets/ACP997/ACP997_N.fasta) | 3,988 |
| ACP135 | Public benchmark | [135](datasets/ACP135/Test_1_P.fasta) | [360](datasets/ACP135/Test_1_N.fasta) | 495 |
| ACP99 | Public benchmark | [194](datasets/ACP99/Test_2_P.fasta) | [194](datasets/ACP99/Test_2_N.fasta) | 388 |

ACP135 and ACP99 use the complete benchmark files from [HyperACP](https://doi.org/10.1371/journal.pcbi.1013489). To verify the files, compare their SHA-256 digests with [SHA256SUMS](datasets/SHA256SUMS).

## Model

**Neighborhood-Weighted Quota Oversampling (NWQO)** allocates synthetic training samples according to the class composition of each positive sample's neighborhood. The predictor uses the trained classifiers and performs no resampling at inference.

**Blockwise Attribution XStacking (BA-XStacking)** combines three base classifiers through their contributions across five feature groups.

| Stage | Computation |
| --- | --- |
| [Sequence representation](predictor/features/extract.py) | Combine 700 selected ProstT5 and DPLM-2 features with 470 CTDD and CKSAAGP descriptors and 1,100 positional features (POS) for 2,270 inputs. |
| [Blockwise attribution](predictor/attribution.py) | Compute five grouped Shapley values for each of XGBoost, RABIT and DoC using 16 background samples. |
| [Classification](predictor/models/stack.py) | Feed the 15 standardized attributions to logistic regression. The chart groups the weighted terms by feature source. |

DPLM-2 uses the first 512 residues. For longer inputs, the [pooling code](predictor/features/pooling.py) preserves the experiment's inclusion of the end token. The other feature branches use the full submitted sequence.

## Setup and troubleshooting

<details>
<summary>Installation files and offline checks</summary>

[Install.bat](Install.bat) checks for uv 0.11.13 and downloads a verified project-local copy from PyPI if needed. It uses uv to find or provision Python 3.11 and install the [locked dependencies](uv.lock) in `.venv` without changing the system PATH.

The [model manifest](checkpoints/model.json) identifies six bundled checkpoint files and pins the encoder revisions. The installer checks [file sizes and SHA-256 digests](scripts/encoder_files.json) for `Rostlab/ProstT5`, `airkingbd/dplm2_3b` and the vocabulary from `airkingbd/dplm2_650m`.

After installation, the following command checks local files without downloading anything. Run it in Command Prompt from the project folder.

```bat
.venv\Scripts\python.exe -B scripts\install_assets.py --check-only
```

</details>

### Model cache

To use another drive or reuse a Hugging Face cache, create `local.json` next to `Install.bat` before installation. Point it to the folder containing the `models--...` directories and keep the same setting for prediction.

```json
{
  "hf_cache": "D:/Models/hub"
}
```

The lookup order is `ACP_HF_CACHE` → `hf_cache` in `local.json` → `HF_HUB_CACHE` → the `hub` folder under `HF_HOME`. The default path is `%USERPROFILE%\.cache\huggingface\hub`.

### Common issues

| Issue | What to do |
| --- | --- |
| Download interrupted | Restore the connection and rerun `Install.bat`. Completed files are reused. Checking large files can take several minutes. |
| Checksum mismatch | For cached weights, move the affected file aside or choose a clean cache and rerun setup. For a bundled checkpoint, extract a complete copy of the project. |
| Incompatible Python environment | Extract the project into a fresh folder and run `Install.bat` there. |
| Desktop window unavailable | The window uses pywebview and Microsoft Edge WebView2 Runtime. Open the local URL printed in the console or use the browser command below. |

<details>
<summary>Browser mode and device selection</summary>

Run this command in the project folder to start the local server without opening a desktop window.

```bat
.venv\Scripts\python.exe -B app.py --no-browser
```

Open the address printed in the console. The server listens on `127.0.0.1`, tries port 8765 first and handles one submission at a time. Keep the port private. Close the console when finished. In desktop mode, closing the window stops the server after the current request finishes.

The tested configuration uses an NVIDIA GPU. To request CPU execution, run `set ACP_DEVICE=cpu` in Command Prompt before launching `Start_Predictor.bat` from that same prompt. Numerical results can vary across devices, especially near the cutoff. CPU equivalence has not been established.

</details>

## Citation

If you use this predictor or the associated datasets, cite the accompanying manuscript *ACP-HybridXStack: Anticancer Peptide Prediction via Neighborhood-Weighted Quota Oversampling and Blockwise Attribution XStacking*. Please also cite [Zhang et al. (2025)](https://doi.org/10.1371/journal.pcbi.1013489) when using ACP135 or ACP99.

The local DPLM-2 encoder follows the checkpoint's `dplm_esm` configuration and adapts [ByProt inference code](predictor/features/esm.py) under its [Apache license](predictor/features/ByProt-LICENSE). Descriptor grouping and column order follow iFeatureOmegaCLI 1.0.2. The interface uses [Lucide icons](frontend/assets/lucide-LICENSE.txt).
