"""The fitted head reshaped by what the frames show: surface direction, outline with hair, relative depth.

.venv-scene: refine.py FOLDER
"""

import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, time, numpy as np, torch
from scipy.sparse import coo_matrix, diags

from scene.split import kept_out

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(6)
dev = "mps"
d = w = sys.argv[1]
STEPS = 500
t0 = time.time()
h, S = np.load(w + "/head.npz"), np.load(w + "/shape.npz")
I = w + "/"
P, Z = np.load(I + "poses.npz"), np.load(I + "marks.npz")
cams = [str(c) for c in P["cams"]]
N0 = 11248
F = h["F"][(h["F"] < N0).all(1)]
V, B = h["V"][:N0], h["basis"][:, :N0]


def split(V, F, B):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    m = inv.reshape(3, -1).T + len(V)
    half = lambda a: np.concatenate([a, (a[..., u[:, 0], :] + a[..., u[:, 1], :]) / 2], -2)
    return half(V), np.concatenate([np.c_[F[:, 0], m[:, 0], m[:, 2]], np.c_[F[:, 1], m[:, 1], m[:, 0]], np.c_[F[:, 2], m[:, 2], m[:, 1]], m]), half(B)


# the model's surface has seams of doubled vertices; joined, so that they cannot open
_, one, inv = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True)
V, B, F = V[one], B[:, one], inv.ravel()[F]
F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
V, F, B = split(V, F, B)
n = len(V)
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
A.data[:] = 1
A = diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
L = A.tocoo()
T = lambda a, t=torch.float32: torch.tensor(np.asarray(a), dtype=t, device=dev)
li, lj, lw = T(L.row, torch.long), T(L.col, torch.long), T(L.data)
mean = lambda x: torch.zeros_like(x).index_add(0, li, x[lj] * lw[:, None])
v0, f, b = T(V), T(F, torch.long), T(B)
s = v0.clone()
for _ in range(12):
    s = mean(s)  # the average person's lines and folds go; the video puts this person's back
view = S["view"]
keys = h["keys"][view]
fr = list(h["frames"])
co = T(h["coef"][[fr.index(i) for _, i in keys]])
R, t = T(h["Rc"][view]), T(h["Tc"][view])
K = [Z[cams[j] + "_k"] for j, _ in keys]
fo = [P["focal"][j] for j, _ in keys]
k1 = T([P["k1"][j] for j, _ in keys])
box = S["box"].reshape(-1, 2, 3)
fx = T([[k[0, 0] * q * a[0, 0], k[1, 1] * q * a[1, 1]] for k, q, a in zip(K, fo, box)])
cx = T([[k[0, 2] * a[0, 0] + a[0, 2], k[1, 2] * a[1, 1] + a[1, 2]] for k, a in zip(K, box)])
inside = []  # only what lies in the picture, not the crop's padding
for (j, _), a in zip(keys, box):
    W, H = Z[cams[j] + "_size"]
    g = a[0, 0]
    x, y = np.meshgrid(np.arange(512), np.arange(512))
    X_, Y_ = (x - a[0, 2]) / a[0, 0], (y - a[1, 2]) / a[1, 1]
    inside.append((X_ > 6) & (Y_ > 6) & (X_ < W - 6) & (Y_ < H - 6))
inside = np.array(inside)
nm, dp, fg = T(S["normal"].astype(np.float32)), T(S["depth"]), T(S["front"].astype(np.float32) * inside)
m = len(view)
import cv2

calm = T(np.array([cv2.erode(a.astype(np.uint8), np.ones((9, 9), np.uint8)) for a in inside]).astype(np.float32))


def show(x, q, dr, dt):
    a, o = dr[q], torch.zeros((), device=dev)
    r = R[q] + torch.stack([torch.stack([o, -a[2], a[1]]), torch.stack([a[2], o, -a[0]]), torch.stack([-a[1], a[0], o])]) @ R[q]
    y = x @ r.T + t[q] + dt[q]
    u = y[:, :2] / y[:, 2:]
    return y, u * (1 + k1[q] * (u**2).sum(1, keepdim=True)) * fx[q] + cx[q]


def norm(y):
    a = torch.linalg.cross(y[f[:, 1]] - y[f[:, 0]], y[f[:, 2]] - y[f[:, 0]], dim=1)
    g = torch.zeros_like(y).index_add(0, f[:, 0], a).index_add(0, f[:, 1], a).index_add(0, f[:, 2], a)
    return torch.nn.functional.normalize(g, dim=1)


def look(a, u):
    return torch.nn.functional.grid_sample(a[None], (u / 256 - 1)[None, None], align_corners=False, padding_mode="border")[0, :, 0].T


def seen(y, u, g):
    c = (u / 6).long().clamp(0, 85)
    i = c[:, 1] * 86 + c[:, 0]
    z = torch.full((86 * 86,), 1e6, device=dev).scatter_reduce(0, i, y[:, 2], "amin")
    z = -torch.nn.functional.max_pool2d(-z.view(1, 1, 86, 86), 3, 1, 1).view(-1)
    face = -(g * torch.nn.functional.normalize(y, dim=1)).sum(1)
    return ((y[:, 2] < z[i] + 0.12) & (face > 0.15) & (u > 3).all(1) & (u < 508).all(1)).float() * face.clamp(0, 1), face


hold = np.flatnonzero([bool(kept_out(int(i))) for _, i in keys])  # by the instant: both cameras see the same face
train = [q for q in range(m) if q not in hold]
if len(train) < 4:
    raise SystemExit("too few views of the head to learn from")
zero = torch.zeros(m, 3, device=dev)
own = lambda D, q: s + D + torch.einsum("k,kvc->vc", co[q], b)
# which way the learned normals point, found from the fitted head rather than assumed
C = torch.zeros(3, 3, device=dev)
sg = None
for q in train:
    y, u = show(own(v0 - s, q), q, zero, zero)
    g = norm(y)
    if sg is None:
        sg = 1.0 if (g * y).sum(1)[(y[:, 2] < y[:, 2].quantile(0.2))].mean() < 0 else -1.0
    g = g * sg
    w, _ = seen(y, u, g)
    C += (g * w[:, None]).T @ look(nm[q], u)
c = (C / C.abs().max()).cpu().numpy()
way = T(np.sign(np.diag(c)))
print("vertices", n, "views", m, "normals against the head", c.round(2).tolist(), "way", way.tolist(), flush=True)
low = V[:, 1].max()
keep = T((V[:, 1] < np.percentile(V[:, 1], 88)).astype(np.float32))
D = (v0 - s).clone().requires_grad_(True)
dr, dt = zero.clone().requires_grad_(True), zero.clone().requires_grad_(True)
opt = torch.optim.Adam([{"params": [D], "lr": 2.5e-3}, {"params": [dr, dt], "lr": 4e-4}])
track = []
chin = float(np.percentile(h["X"][:, 1], 97))


def err(D, dr, dt):
    with torch.no_grad():
        out = []
        for q in range(m):
            y, u = show(own(D, q), q, dr, dt)
            g = norm(y) * sg
            w, _ = seen(y, u, g)
            w = w * (look(fg[q][None], u)[:, 0] > 0.9) * keep
            a = (g * look(nm[q], u) * way).sum(1).clamp(-1, 1)
            out.append(float((torch.acos(a) * w).sum() / w.sum()) * 57.3 if w.sum() >= 50 else np.nan)
        return np.array(out)


first = err(v0 - s, zero, zero)
for it in range(STEPS):
    for g_, r_ in zip(opt.param_groups, (2.5e-3, 4e-4)):
        g_["lr"] = r_ * 0.1 ** (it / STEPS)
    loss = 0
    for q in np.random.choice(train, 4, replace=False):
        y, u = show(own(D, q), q, dr, dt)
        g = norm(y) * sg
        with torch.no_grad():
            w, face = seen(y, u, g)
            on = look(fg[q][None], u)[:, 0]
            w = w * (look(calm[q][None], u)[:, 0] > 0.9) * (on > 0.9) * keep
            want = look(nm[q], u) * way
            want = torch.nn.functional.normalize(want, dim=1)
        if w.sum() < 50:
            continue  # nothing of this view to go by, and dividing by it would spoil all the others
        loss = loss + 1.0 * ((1 - (g * want).sum(1)) * w).sum() / w.sum()
        # relative depth, lined up on this view's own head, so that only its shape counts
        with torch.no_grad():
            zd = look(dp[q][None], u)[:, 0]
            a = torch.stack([zd, torch.ones_like(zd)], 1) * w[:, None].sqrt()
            sol = torch.linalg.solve((a.T @ a + 1e-6 * torch.eye(2, device=dev)).cpu(), (a.T @ (y[:, 2] * w.sqrt())).cpu()).to(dev)
            zt = zd * sol[0] + sol[1]
        loss = loss + 6.0 * (((y[:, 2] - zt).abs().clamp(max=0.25)) * w).sum() / w.sum()
        # the outline: rim points go to the edge of the person above the jaw, hair included
        with torch.no_grad():
            rim = torch.nonzero((face.abs() < 0.25) & (own(D, q)[:, 1] < chin * 0.55)).ravel()
            rim = rim[torch.randperm(len(rim), device=dev)[:2500]]
            e = fg[q] > 0.5
            ed = torch.nonzero(e[1:-1, 1:-1] & ~(e[2:, 1:-1] & e[:-2, 1:-1] & e[1:-1, 2:] & e[1:-1, :-2])).float().flip(1) + 1.5
            jaw = float(u[own(D, q)[:, 1] < chin * 0.55][:, 1].max())
            ed = ed[ed[:, 1] < jaw]
            ed = ed[calm[q][ed[:, 1].long(), ed[:, 0].long()] > 0.5]
            ed = ed[torch.randperm(len(ed), device=dev)[:700]]
        if len(rim) > 50 and len(ed) > 50:
            r = torch.cdist(ed, u[rim])
            r = r.min(1).values
            loss = loss + 0.012 * r.clamp(max=60).mean()
            off = torch.nonzero((on < 0.5) & (look(calm[q][None], u)[:, 0] > 0.9) & (own(D, q)[:, 1] < chin * 0.55)).ravel()
            if len(off) > 5:
                off = off[torch.randperm(len(off), device=dev)[:2500]]
                loss = loss + 0.012 * torch.cdist(u[off], ed).min(1).values.clamp(max=60).sum() / 2500
    x = s + D
    k = x - mean(x)
    lap = D - mean(D)
    loss = loss / 4 + 900 * (lap**2).sum(1).mean() + 250 * (k**2).sum(1).mean() + 40 * (dr**2).mean() + 40 * (dt**2).mean() + 0.3 * ((D - (v0 - s)) ** 2).sum(1).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 100 == 99:
        print(it + 1, "loss %.3f, %.0f s" % (loss.item(), time.time() - t0), flush=True)
last = err(D.detach(), dr.detach(), dt.detach())
print(
    f"{d}: surface direction off by, degrees: fitted head {np.nanmean(first):.1f} -> reshaped {np.nanmean(last):.1f}; views left out {np.nanmean(first[hold]):.1f} -> {np.nanmean(last[hold]):.1f}"
)
with torch.no_grad():
    cs, ws = [], []
    for q in range(m):
        y, u = show(own(D, q), q, dr, dt)
        g = norm(y) * sg
        w, _ = seen(y, u, g)
        w = w * (look(fg[q][None], u)[:, 0] > 0.95) * (look(calm[q][None], u)[:, 0] > 0.9)
        cs.append(look(T(S["image"][q][..., ::-1].astype(np.float32) / 255).permute(2, 0, 1), u) ** 2.2)
        ws.append(w**3 * (q not in hold))
    cs, ws = torch.stack(cs).cpu(), torch.stack(ws).cpu()
    q0 = int(ws.sum(1).argmax())
    gain = torch.ones(m, 3)
    col = cs[q0]
    for _ in range(6):
        for q in range(m):
            z = ws[q] * (ws.sum(0) > 0.3)
            gain[q] = (z[:, None] * col).sum(0) / ((z[:, None] * cs[q]).sum(0) + 1e-6)
        gain = gain / gain.log().mean(0).exp()
        a = cs * gain[:, None]
        col = (a * ws[..., None]).sum(0) / (ws.sum(0)[:, None] + 1e-6)
    r = 1 / (1 + ((a - col).norm(dim=2) / 0.06) ** 2) * ws
    col = (a * r[..., None]).sum(0) / (r.sum(0)[:, None] + 1e-6)
    have = (ws.sum(0) > 0.05).float()
    grey = cs.mean((0, 1))
    col = col / (col[have > 0].mean(0) / col[have > 0].mean()) * torch.tensor([1.22, 0.95, 0.83])
np.savez(
    d + "/own.npz",
    col=col.clamp(0, 1).numpy() ** (1 / 2.2),
    have=have.numpy(),
    V=(s + D).detach().cpu().numpy(),
    F=F,
    basis=B,
    dr=dr.detach().cpu().numpy(),
    dt=dt.detach().cpu().numpy(),
    V0=V,
    fx=fx.cpu().numpy(),
    cx=cx.cpu().numpy(),
    k1=k1.cpu().numpy(),
    sign=sg,
)
