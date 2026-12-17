"""Two paths: independent curve prediction and a shared pair model with language supervision."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score
from torch import nn

from .protocol import signs


def sentences(mode):
    """2 train families, 1 validation, 2 unseen. Each group contains 4 x 3 assertions."""
    quantity = "法向力增量" if mode == "increment" else "法向力读数"
    cond = [
        f"推进到0.4毫米的{quantity}",
        f"推进到1.2毫米的{quantity}",
        "0.0至0.4毫米区间的平均力增长率",
        "0.8至1.2毫米区间的平均力增长率",
    ]
    result = []
    for family in range(5):
        group = []
        for q in cond:
            group.append(
                [
                    [f"{q}，A小于B", f"{q}，A与B接近", f"{q}，A大于B"],
                    [f"比较{q}，B更大", f"比较{q}，两者近似相等", f"比较{q}，A更大"],
                    [
                        f"按{q}来看，较小的是A",
                        f"按{q}来看，差别很小",
                        f"按{q}来看，较小的是B",
                    ],
                    [
                        f"就{q}而言，A低于B",
                        f"就{q}而言，A和B相近",
                        f"就{q}而言，A高于B",
                    ],
                    [
                        f"B大于A，比较的是{q}",
                        f"B和A大致一样，比较的是{q}",
                        f"B小于A，比较的是{q}",
                    ],
                ][family]
            )
        result.append(group)
    return np.array(result)


def text_features(text, encoder, device):
    flat = text.ravel().tolist()
    if encoder:
        from sentence_transformers import SentenceTransformer

        z = SentenceTransformer(encoder, device=str(device)).encode(
            flat, normalize_embeddings=True
        )
    else:
        z = (
            HashingVectorizer(
                analyzer="char",
                ngram_range=(1, 3),
                n_features=1024,
                alternate_sign=False,
            )
            .transform(flat)
            .toarray()
            .astype("float32")
        )
    return torch.tensor(z.reshape(*text.shape, -1), device=device, dtype=torch.float32)


class Compare(nn.Module):
    def __init__(self, n_features, n_text):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Linear(n_features, 48), nn.LayerNorm(48), nn.GELU()
        )
        self.temporal = nn.Sequential(nn.Conv1d(48, 48, 3, padding=1), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(48 * 6, 64), nn.GELU(), nn.Linear(64, 48))
        self.score = nn.Linear(48, 1, bias=False)
        self.tie = nn.Linear(48, 1)
        self.txt = nn.Linear(n_text, 48)
        self.register_buffer("starts", torch.tensor([0, 0, 0, 8]))
        self.register_buffer("ends", torch.tensor([4, 12, 4, 12]))
        self.task = nn.Embedding(4, 48)

    def encode(self, x):
        h = self.frame(x)
        return h + self.temporal(h.transpose(1, 2)).transpose(1, 2)

    def forward(self, x, i, j, text, blind=False):
        # Four neutral queries, with no direction or answer in the visual branch.
        h = self.encode(x)
        if blind:
            z = h.mean(1, keepdim=True).expand(-1, 4, -1)
            t = self.task.weight[[0, 0, 2, 2]]
            u = z
        else:
            z = h[:, self.ends]
            u = h[:, self.starts]
            t = self.task.weight
        dz = z[i] - z[j]
        du = u[i] - u[j]
        common = [(z[i] + z[j]) / 2, dz.abs(), du.abs(), t.expand(len(i), -1, -1)]
        ab = self.mix(torch.cat([dz, du, *common], -1))
        ba = self.mix(torch.cat([-dz, -du, *common], -1))
        direction = self.score(ab - ba).squeeze(-1)
        tie = self.tie((ab + ba) / 2).squeeze(-1)
        logits = torch.stack([-direction, tie, direction], -1)
        v = F.normalize(ab, dim=-1)
        bank = F.normalize(self.txt(text), dim=-1)
        # Each family has a full candidate bank; same truths across families aren't negatives.
        align = torch.einsum("bqd,fkd->bfqk", v, bank.flatten(1, 2)) / 0.07
        return logits, direction, align


def language_logits(align):
    return torch.stack([align[:, :, k, 3 * k : 3 * k + 3] for k in range(4)], dim=2)


def macro(y, p):
    return float(
        np.mean(
            [
                f1_score(a, b, labels=[-1, 0, 1], average="macro", zero_division=0)
                for a, b in zip(y.T, p.T)
            ]
        )
    )


def fit(x, d, delta, eps, bank, seed, epochs, batch, variant, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = x.device
    train = np.where(d.split == "train")[0]
    val = np.where(d.split == "val")[0]
    i, j = [torch.as_tensor(d[c].to_numpy(), device=dev) for c in ["i", "j"]]
    scale = np.maximum(delta[train].std(0), 1.0e-5)
    norm = torch.as_tensor(delta / scale, device=dev, dtype=x.dtype)
    y = signs(delta, eps)
    labels = torch.as_tensor(y + 1, device=dev, dtype=torch.long)
    net = Compare(x.size(-1), bank.size(-1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    best = -1.0
    history = []
    blind = variant == "no_condition"
    for e in range(epochs):
        net.train()
        order = rng.permutation(train)
        epoch_loss = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            # Encode unique trajectories only. No cross-sample normalisation.
            ids, inv = torch.unique(torch.cat([i[idx], j[idx]]), return_inverse=True)
            a, b = inv.chunk(2)
            logits, reg, al = net(x[ids], a, b, bank[:2], blind)
            lab = labels[idx]
            loss = F.cross_entropy(
                logits.flatten(0, 1), lab.flatten()
            ) + 0.5 * F.smooth_l1_loss(reg, norm[idx])
            if variant in ("aligned", "coded", "permuted"):
                target = (lab + 3 * torch.arange(4, device=dev))[:, None, :].expand(
                    -1, 2, -1
                )
                loss = loss + 0.3 * F.cross_entropy(
                    al.reshape(-1, 12), target.reshape(-1)
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            epoch_loss += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            logits, _, al = net(x, i[val], j[val], bank[2:3], blind)
            pred = logits.argmax(-1).cpu().numpy() - 1
            score = macro(y[val], pred)
        history.append(dict(epoch=e + 1, loss=epoch_loss / len(train), val_f1=score))
        if score > best:
            best = score
            state = copy.deepcopy(net.state_dict())
            best_epoch = e + 1
        if e + 1 - best_epoch >= 5:
            break
    net.load_state_dict(state)
    net.eval()
    torch.save(
        dict(
            weights=state,
            scale=scale.tolist(),
            best_epoch=best_epoch,
            features=x.size(-1),
            text_dim=bank.size(-1),
            variant=variant,
        ),
        out / f"{variant}.pt",
    )
    return net, history, scale


@torch.inference_mode()
def predict(net, x, d, bank, scale, blind=False):
    i, j = [torch.as_tensor(d[k].to_numpy(), device=x.device) for k in ("i", "j")]
    logits, reg, al = net(x, i, j, bank, blind)
    a = language_logits(al).argmax(-1).cpu().numpy() - 1
    return (
        logits.argmax(-1).cpu().numpy() - 1,
        reg.cpu().numpy() * scale,
        a,
        al.cpu().numpy(),
    )
