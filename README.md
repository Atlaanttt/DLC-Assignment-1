# CIC-IDS2017 intrusion detection
Abylaikhan Malikuly | Deep Learning in Cybersecurity | Assignment 1

Open `DLC_A1.ipynb` for the executed experiment. The six sections run in order. Only the last section deliberately leaks information.

## Files and data

Run commands from the repository root. Keep the traffic files in `data/`. The dataset is excluded from Git and Moodle.

The recorded run uses all eight CIC-IDS2017 CSV files from [the Kaggle mirror](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset). The original CIC archive download stalled. The supplied `mirror.sha256` identifies the exact mirror ZIP used here. It is independent of the publisher's MD5. The following PowerShell commands reproduce the input layout.

```powershell
New-Item -ItemType Directory -Force data
Copy-Item MachineLearningCSV.md5 data/
curl.exe -fL "https://www.kaggle.com/api/v1/datasets/download/chethuhn/network-intrusion-dataset" -o data/mirror.zip
```

Alternatively, on the [CIC dataset page](https://www.unb.ca/cic/datasets/ids-2017.html) choose Download this dataset, then CIC-IDS-2017/CSVs. Save MachineLearningCSV.zip and MachineLearningCSV.md5 in `data/`. Leave the archive compressed. The notebook prefers the official ZIP if present. It verifies the digest before reading. The publisher's checksum lists the older name MachineLearningCVE.zip. On Linux or Git Bash run the following from the root.

```bash
(cd data && sed 's/MachineLearningCVE.zip/MachineLearningCSV.zip/' MachineLearningCSV.md5 | md5sum -c -)
python verify.py
```

The second command checks the official MD5. If both ZIPs are present it also compares the eight CSVs using SHA-256. Reproducing the recorded run only requires the mirror and the included reference checksum.

## Environment and execution

I used Windows, Python 3.13.15, Intel Core i3-1220P, 16 GB RAM, NVIDIA GeForce RTX 2050 (4 GB) and PyTorch 2.15.0+cu132. The notebook also supports CPU execution. For the same CUDA build, install torch==2.15.0 from the cu132 index before the rest of the requirements.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute DLC_A1.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=3600
```

Alternatively, select the environment as the Python kernel in a Jupyter notebook editor and run all cells once. Allow about 9 minutes (measured 519 seconds) on similar hardware. First-time installation and downloads are separate. CPU training can take longer.

## Reproducibility

- Python, NumPy, scikit-learn and the primary MLP use 42. The additional PyTorch runs use 43 and 44. Timing and floating-point results can vary with hardware.
- CSV members are sorted by filename. Rows are numbered from zero after concatenation. `split_indices.npz` stores train, validation and test indices. The notebook checks each array before fitting. Use the original data order.
- AP means average precision. Thresholds maximise validation F1. The comparison uses the prespecified seed 42. All predictions for clean error analysis are reused from a single test pass.
- The notebook regenerates the audit, learning curve, per-epoch log, metrics and error examples under `results/`. Checkpoints are written locally for each seed. Source traffic and model weights are excluded from the repository.
- The IEEE conference report source is in `report/`. Compile `main.tex` in Overleaf with XeLaTeX. Screenshots appear only in Appendix A. Appendix B records assistance and contributions. The Moodle ZIP contains an exported Git log.
