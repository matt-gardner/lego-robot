"""CONTROL for probe_where.py: the same reader, features, states and splits, asked for something plainly visible: which way the told piece's long side lies as the hand sees it (0-180 degrees, across the line of sight). If a place answers this but not the needed turn, the features show the piece and "lost" is about the turn; if not, this reader cannot learn from so few states and its "lost" means nothing.
usage: probe_control.py WEIGHTS [EPOCHS]      a guess at random is 45 degrees off in the median; the told box alone gives a part of it ("nothing")."""
import hashlib
import sys
import time

import numpy as np
import torch

from probe_where import OUT, Reader, label


def main():
    name, epochs, device = label(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20, 'mps'
    about, true = np.load(OUT / f'{name}-about.npz'), np.load(OUT / f'{name}-true.npy').astype(float)[..., :3]
    piles, side = about['pile'], torch.tensor(about['side'])
    middle = np.median(true.mean(1), 0)
    sight = int(np.abs(middle).argmax())
    flat = np.delete(true, sight, axis=2)
    flat = flat - flat.mean(1, keepdims=True)
    values, axes = np.linalg.eigh(np.einsum('nki,nkj->nij', flat, flat) / flat.shape[1])
    long, angle = np.sqrt(values[:, 1] / values[:, 0]), np.arctan2(axes[:, 1, 1], axes[:, 0, 1])
    keep = np.flatnonzero(long > 1.5)
    print(f'pieces lie about {np.round(middle, 1)} cm from the hand, line of sight = axis {sight}; {len(keep)} of {len(piles)} states with a clear long side (1.5 times or more)', flush=True)
    wanted = torch.tensor(np.c_[np.cos(2 * angle), np.sin(2 * angle)], dtype=torch.float32)
    side = (side - side.mean(0)) / (side.std(0) + 1e-3)
    fold = np.array([int(hashlib.sha256(f'probe {p}'.encode()).hexdigest(), 16) % 5 for p in piles])
    for key in ('nothing', 'true', 'encoder', 'joined', 'language', 'read 11'):
        seen = np.zeros((len(piles), 1, 1), np.float16) if key == 'nothing' else np.load(OUT / f'{name}-{key.replace(" ", "")}.npy', mmap_mode='r')
        guess, own, began = np.zeros((len(piles), 2)), [], time.time()
        for held in range(5):
            train, test = keep[fold[keep] != held], keep[fold[keep] == held]
            some = torch.tensor(np.asarray(seen[train[::4]], np.float32))
            mean, spread = some.mean((0, 1)).to(device), (some.std((0, 1)) + 1e-4).to(device)
            torch.manual_seed(held)
            net, pick = Reader(side.shape[1], seen.shape[1], seen.shape[2]).to(device), np.random.default_rng(held)
            steps = max(epochs * len(train) // 64, 300)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            course = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
            ask = lambda i: net(side[i].to(device), (torch.tensor(np.asarray(seen[i], np.float32)).to(device) - mean) / spread)[:, :2]
            for _ in range(steps):
                i = np.sort(pick.choice(train, 64, replace=False))
                loss = (ask(i) - wanted[i].to(device)).pow(2).sum(1).mean()
                opt.zero_grad(), loss.backward(), opt.step(), course.step()
            net.eval()
            with torch.no_grad():
                for low in range(0, len(test), 128):
                    guess[test[low:low + 128]] = ask(test[low:low + 128]).cpu()
                mine = np.concatenate([ask(train[low:low + 128]).cpu() for low in range(0, 512, 128)])
            own.append(np.median(off(mine, angle[train[:512]])))
        wrong = off(guess[keep], angle[keep])
        print(f'{key:9} off in the median {np.median(wrong):4.1f} deg, within 12 deg {np.mean(wrong < 12):.0%}, within 20 deg {np.mean(wrong < 20):.0%} | on its own piles {np.mean(own):.1f} deg | {time.time() - began:.0f} s', flush=True)
    print('CONTROL OVER')


def off(two, angle):
    apart = np.abs(np.degrees(np.arctan2(two[:, 1], two[:, 0]) / 2 - angle)) % 180
    return np.minimum(apart, 180 - apart)


if __name__ == '__main__':
    main()
