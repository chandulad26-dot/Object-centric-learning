# Object-centric learning with developmental constraints — Phase 1

Phase 1 (Task 1): get **STEVE** (Singh et al., NeurIPS 2022) running at **64x64** input using the authors'
code, train it on a dataset from the authors' repo (**MOVi-A**), and report **FG-ARI**.

Code is the official implementation (https://github.com/singhgautam/steve, `master` + `evaluate` branches:
`steve.py`, `dvae.py`, `transformer.py`, `utils.py`, `train.py`, `ari.py` are unmodified).
Added by me: `download_movi.py` (downloads and resizes to 64x64, saves masks), `eval_fgari.py`
(checkpoint-format-agnostic FG-ARI eval + sample images), `run_phase1.sh`.

## Run

```bash
pip install -r requirements.txt
bash run_phase1.sh            # download -> train -> evaluate
# on Kaggle: re-run the same command after a session timeout; train.py resumes from logs/.../checkpoint.pt.tar
```
Useful env vars: `EPOCHS` (default 100), `TRAIN_VIDEOS` (default 1000), `BATCH` (default 24), `LEVEL` (a–e).

Step by step:
```bash
python download_movi.py --level a --split train      --out_path data/train --max_videos 1000
python download_movi.py --level a --split validation --out_path data/eval  --with_masks
python train.py --image_size 64 --data_path 'data/train/*' --log_path logs/movi_a_64 \
       --checkpoint_path logs/movi_a_64/checkpoint.pt.tar --epochs 100
python eval_fgari.py --model_path logs/movi_a_64/checkpoint.pt.tar --data_path 'data/eval/*' --image_size 64
tensorboard --logdir logs/    # loss curves, reconstructions, slot attention maps
```

## Setup details
- Model/optimiser: STEVE defaults (15 slots, slot size 192, 8-block decoder, vocab 4096, Adam, warmup + exponential decay);
  only `--image_size 64` changed (the code switches to a stride-1 encoder CNN at 64x64).
- Data: MOVi-A from the Kubric bucket (128x128 source, resized to 64x64; masks resized nearest-neighbour).
  Train split: first `TRAIN_VIDEOS` videos (train.py further splits 70/15/15 train/val/test by video folder; the 70% is used for training, 15% for model selection).
  Evaluation: official MOVi-A `validation` split (held out from training).
- Metric: FG-ARI (authors' `ari.py`): background (instance 0) pixels excluded, argmax over slot attention masks,
  ARI computed per 6-frame clip over all frames jointly (as in the authors' `eval_fgari_video.py`).
- Seed 0, single run.

## Results
| Dataset | Input | Epochs | Train videos | FG-ARI (val split) |
|---|---|---|---|---|
| MOVi-A | 64x64 | _fill in_ | _fill in_ | _fill in_ |

Sample segmentations are written to `results/movi_a_64/samples_t*.png` (row = clip; first column input, then one column per slot).
(Not required for Phase 1.)

## Notes / deviations
- Training length reduced from the paper's 200k steps because of Kaggle limits.
- `eval_fgari.py` reimplements the dataset reader (one `*_seg.png` instance map per frame instead of 25 binary mask PNGs) to save disk; the metric code is the authors'.
