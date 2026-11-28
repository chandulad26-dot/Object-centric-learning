"""Download MOVi videos (+ optional segmentation masks) and store them resized to --out_size.

Training data : python download_movi.py --level a --split train      --out_path data/train
Eval data     : python download_movi.py --level a --split validation --out_path data/eval --with_masks

Frames are saved as {t:08}_image.png. With --with_masks, the instance-id map of each frame is saved
as {t:08}_seg.png (uint8, 0 = background, 1..N = objects), resized with nearest-neighbour.
"""
import os
import argparse
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--out_path', default='data/train')
p.add_argument('--level', default='a')                 # MOVi-A .. MOVi-E
p.add_argument('--split', default='train')             # train | validation
p.add_argument('--version', default='1.0.0')
p.add_argument('--src_size', type=int, default=128)    # resolution available on the Kubric bucket
p.add_argument('--out_size', type=int, default=64)     # resolution the model is trained at
p.add_argument('--with_masks', action='store_true')
p.add_argument('--max_videos', type=int, default=-1)   # -1 = all; useful to limit disk on Kaggle
args = p.parse_args()

ds = tfds.load(f"movi_{args.level}/{args.src_size}x{args.src_size}:{args.version}",
               data_dir="gs://kubric-public/tfds")
os.makedirs(args.out_path, exist_ok=True)

for b, rec in enumerate(tfds.as_numpy(ds[args.split])):
    if 0 <= args.max_videos <= b:
        break
    d = os.path.join(args.out_path, f"{b:08}")
    os.makedirs(d, exist_ok=True)
    for t in range(rec['video'].shape[0]):
        Image.fromarray(rec['video'][t]).resize((args.out_size,) * 2, Image.BILINEAR) \
             .save(os.path.join(d, f"{t:08}_image.png"))
        if args.with_masks:
            seg = rec['segmentations'][t, ..., 0].astype(np.uint8)
            Image.fromarray(seg).resize((args.out_size,) * 2, Image.NEAREST) \
                 .save(os.path.join(d, f"{t:08}_seg.png"))
    if b % 50 == 0:
        print('saved video', b, flush=True)
