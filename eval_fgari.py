"""FG-ARI evaluation of a trained STEVE model (uses the authors' ARI implementation in ari.py)."""
import os, glob, argparse
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.utils as vutils

from steve import STEVE
from ari import evaluate_ari


class SegVideoDataset(Dataset):
    """Chunks each video into non-overlapping clips of ep_len frames; returns (video, one-hot masks)."""
    def __init__(self, root, ep_len, num_segs):
        self.ep_len, self.num_segs, self.clips = ep_len, num_segs, []
        for d in sorted(glob.glob(root)):
            ims = sorted(glob.glob(os.path.join(d, '????????_image.png')))
            for i in range(0, len(ims) - ep_len + 1, ep_len):
                self.clips.append(ims[i:i + ep_len])
        self.to_t = transforms.ToTensor()

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        vid, msk = [], []
        for path in self.clips[i]:
            vid.append(self.to_t(Image.open(path).convert('RGB')))
            seg = torch.from_numpy(np.array(Image.open(path.replace('_image', '_seg'))).astype(np.int64))
            msk.append((seg[None] == torch.arange(self.num_segs)[:, None, None]).float().unsqueeze(1))  # N,1,H,W
        return torch.stack(vid), torch.stack(msk)                                                       # T,C,H,W / T,N,1,H,W


p = argparse.ArgumentParser()
p.add_argument('--model_path', required=True, help='best_model.pt or checkpoint.pt.tar from train.py')
p.add_argument('--data_path', default='data/eval/*')
p.add_argument('--out_dir', default='eval_out')
p.add_argument('--image_size', type=int, default=64)
p.add_argument('--img_channels', type=int, default=3)
p.add_argument('--ep_len', type=int, default=6)
p.add_argument('--batch_size', type=int, default=16)
p.add_argument('--num_workers', type=int, default=2)
p.add_argument('--num_segs', type=int, default=25)
p.add_argument('--num_vis', type=int, default=8)
# model args (defaults = STEVE defaults)
p.add_argument('--num_iterations', type=int, default=2)
p.add_argument('--num_slots', type=int, default=15)
p.add_argument('--cnn_hidden_size', type=int, default=64)
p.add_argument('--slot_size', type=int, default=192)
p.add_argument('--mlp_hidden_size', type=int, default=192)
p.add_argument('--num_predictor_blocks', type=int, default=1)
p.add_argument('--num_predictor_heads', type=int, default=4)
p.add_argument('--predictor_dropout', type=int, default=0.0)
p.add_argument('--vocab_size', type=int, default=4096)
p.add_argument('--num_decoder_blocks', type=int, default=8)
p.add_argument('--num_decoder_heads', type=int, default=4)
p.add_argument('--d_model', type=int, default=192)
p.add_argument('--dropout', type=int, default=0.1)
args = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(args.out_dir, exist_ok=True)

model = STEVE(args)
sd = torch.load(args.model_path, map_location='cpu')
model.load_state_dict(sd['model'] if 'model' in sd else sd)   # accepts both file types
model = model.to(dev).eval()

ds = SegVideoDataset(args.data_path, args.ep_len, args.num_segs)
dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
print(f'{len(ds)} clips of {args.ep_len} frames')

scores, vis_done = [], False
with torch.no_grad():
    for video, true_masks in dl:
        video = video.to(dev)
        _, attns_vis, pred = model.encode(video)               # pred: B,T,K,1,H,W
        # drop background (index 0) -> foreground-only ARI; flatten (T,H,W) into one pixel axis
        gt = true_masks.permute(0, 2, 1, 3, 4, 5)[:, 1:].flatten(start_dim=2)
        pr = pred.permute(0, 2, 1, 3, 4, 5).flatten(start_dim=2).cpu()
        ari = evaluate_ari(gt, pr)                              # mean over batch
        scores += [ari] * video.shape[0]
        if not vis_done:                                        # save a few qualitative samples
            n = min(args.num_vis, video.shape[0])
            for t in (0, args.ep_len - 1):
                tiles = torch.cat((video[:n, t, None], attns_vis[:n, t]), 1).flatten(end_dim=1).cpu()
                vutils.save_image(tiles, f'{args.out_dir}/samples_t{t}.png', nrow=args.num_slots + 1, pad_value=0.8)
            vis_done = True

fg = 100 * float(np.mean(scores))
print(f'FG-ARI = {fg:.2f}')
with open(os.path.join(args.out_dir, 'fgari.txt'), 'w') as f:
    f.write(f'FG-ARI {fg:.4f}\nmodel {args.model_path}\nclips {len(ds)}\n')
