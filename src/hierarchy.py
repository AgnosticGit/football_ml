"""Четырёхуровневая иерархическая модель, обучаемая поэтапно.

Уровень 1  EventEmbedding  - embedding для каждого из 177 кодов событий. Без расшифровки: шумоподавляющий
                             автоэнкодер на ячейках «матч x 10-минутный интервал» (коды, которые встречаются
                             вместе, получают близкие векторы).
Уровень 2  EventEncoder    - по ленте матча (10 интервалов x 177 кодов, коды заменяются embedding'ами уровня 1)
                             строит Match Embedding (64). Обучение: по ленте восстановить итоговую статистику ЭТОГО
                             ЖЕ матча (голы, угловые, xG, удары, владение). Лента нужна только у сыгранных матчей.
Уровень 3  TeamEncoder     - один общий GRU для всех команд: последние K=20 матчей команды (Match Embedding, их
                             статистика, сила соперника по рейтингам, давность) -> Team Embedding (64).
                             Обучение: по embedding предсказать голы/угловые команды в следующем матче.
Уровень 4  PredNet         - Team Embedding хозяев и гостей + контекст -> λ для 4 целей (потери Пуассона).

Каждый уровень учится на выходе предыдущего (веса предыдущего заморожены) и только на матчах строго до cutoff.
После обучения веса не меняются. Для новых матчей embedding'и пересчитываются заморозенными моделями из
обновлённой истории (refresh): Team Embedding матча берётся только из матчей, сыгранных раньше него.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import history as tm
import tabular as NN

ART = Path(__file__).resolve().parent.parent / "artifacts"   # веса и embedding'и (не входят в сдачу)
K = 20          # матчей истории команды
BINS = 10
D_CODE = 32     # размер embedding кода события
D_ME = 64       # размер Match Embedding
D_TE = 64       # размер Team Embedding (и скрытого слоя GRU)
L2_LAYERS = 2   # слоёв трансформера в Event Encoder
STATS = ["gf", "ga", "cf", "ca", "xgf", "xga", "shf", "sha", "sotf", "sota", "possf", "possa"]
MATCH_Y = ["gf", "ga", "cf", "ca", "xgf", "xga", "shf", "sha", "sotf", "sota", "possf"]  # с точки зрения хозяев
OWN4 = ["gf", "ga", "cf", "ca"]
CTX = ["h_games_before", "h_rest_days", "a_games_before", "a_rest_days",
       "g_att_h", "g_dfn_h", "g_att_a", "g_dfn_a", "g_n_h", "g_n_a",
       "c_att_h", "c_dfn_h", "c_att_a", "c_dfn_a", "c_n_h", "c_n_a",
       "g_loglam_h", "g_loglam_a", "c_loglam_h", "c_loglam_a", "month", "dow", "hour", "round", "league_type"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------------------------- данные
class World:
    """Таблица «команда-матч», история и признаки шагов на device. cutoff задаёт только нормировку."""

    def __init__(self, open_matches, X, ev_ids, ev_T, norm_cut, device):
        self.device = device
        t = tm.build_team_match(open_matches)
        self.t = t
        n = len(t)
        self.n = n
        st = t[STATS].astype("float64")
        fit = st[t.kickoff_utc < norm_cut]
        med = fit.median()
        f2 = fit.fillna(med)
        mu, sd = f2.mean(), f2.std().replace(0, 1)
        self.norm = dict(med=med.tolist(), mu=mu.tolist(), sd=sd.tolist())
        Z = ((st.fillna(med) - mu) / sd).clip(-5, 5).to_numpy("float32")
        isn = st.isna().to_numpy("float32")
        mid = t.match_id.to_numpy()
        ish = t.is_home.to_numpy()
        Xi = X.set_index("match_id").reindex(mid)
        rc = ["g_att", "g_dfn", "c_att", "c_dfn", "g_loglam", "c_loglam"]
        if "bg_att_h" in X.columns:
            rc += ["bg_att", "bg_dfn", "bc_att", "bc_dfn", "bg_loglam", "bc_loglam"]
        H = Xi[[f"{c}_h" for c in rc]].to_numpy("float32")
        A = Xi[[f"{c}_a" for c in rc]].to_numpy("float32")
        own, opp = np.where(ish[:, None], H, A), np.where(ish[:, None], A, H)
        R = np.nan_to_num(np.concatenate([own, opp], 1)).clip(-5, 5)
        F = np.concatenate([Z, isn, ish.astype("float32")[:, None], R], 1)
        self.nfs = F.shape[1]
        t0 = t.kickoff_utc.min()
        kd = ((t.kickoff_utc - t0).dt.total_seconds() / 86400).to_numpy("float32")
        self.kd_np = kd
        team = t.team_id.to_numpy()
        gb = t.games_before.to_numpy()
        order = np.lexsort((np.arange(n), team))
        start = np.searchsorted(team[order], team)
        hist = np.full((n, K), -1, dtype=np.int64)
        for k in range(K):
            r = gb - 1 - k
            ok = r >= 0
            hist[:, k] = np.where(ok, order[np.where(ok, start + r, 0)], -1)
        self.hist_np = hist[:, ::-1].copy()  # от старого к новому
        self.gb = gb
        self.ev_ids = np.asarray(ev_ids)
        evpos = pd.Series(np.arange(1, len(ev_ids) + 1), index=ev_ids).reindex(mid).fillna(0).astype(int)
        d = device
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(d)
        self.F, self.kd, self.hist, self.evi = T(F), T(kd), T(self.hist_np), T(evpos.to_numpy())
        self.ishome = T(ish.astype("float32"))
        self.Y3 = T(np.nan_to_num(t[OWN4].to_numpy("float32")))
        self.M3 = T((~t[OWN4].isna()).to_numpy("float32"))
        self.EV = T(np.concatenate([np.zeros((1,) + ev_T.shape[1:], np.float16), ev_T], 0))
        self.n_codes = ev_T.shape[2]
        self.pos_h = pd.Series(np.flatnonzero(ish), index=mid[ish])
        self.pos_a = pd.Series(np.flatnonzero(~ish), index=mid[~ish])
        self.ME = None
        self.TE = None
        # данные уровня 2: итоговая статистика матчей с лентой (с точки зрения хозяев)
        hr = t[ish].set_index("match_id")[MATCH_Y]
        self.Y2_raw = hr.reindex(ev_ids)
        self.t0 = t0
        kick = t[ish].set_index("match_id").kickoff_utc
        self.ev_ko = kick.reindex(ev_ids)

    def check(self, n_check=20000, seed=0):
        """Проверки на утечку: история только из прошлого, и embedding не зависит от самого матча."""
        rng = np.random.default_rng(seed)
        rows = rng.choice(self.n, min(n_check, self.n), replace=False)
        h = self.hist_np[rows]
        ok = h >= 0
        kd_h = np.where(ok, self.kd_np[np.where(ok, h, 0)], -1e9)
        assert (kd_h[ok] < np.broadcast_to(self.kd_np[rows][:, None], h.shape)[ok]).all(), "история содержит не прошлое"
        tid = self.t.team_id.to_numpy()
        assert (tid[np.where(ok, h, 0)][ok] == np.broadcast_to(tid[rows][:, None], h.shape)[ok]).all(), "чужая команда в истории"
        log(f"проверка истории: {ok.sum()} шагов у {len(rows)} строк, все строго раньше по времени, команда та же")


# --------------------------------------------------------------------------------------------- модели
class EventEmbedding(nn.Module):
    def __init__(self, n_codes, d=None):
        super().__init__()
        d = d or D_CODE
        self.E = nn.Parameter(torch.randn(n_codes, d) * 0.1)
        self.norm = nn.LayerNorm(d)
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, n_codes))

    def forward(self, x):
        return self.dec(torch.relu(self.norm(x @ self.E)))


class EventEncoder(nn.Module):
    def __init__(self, E, d=None, n_y=len(MATCH_Y), drop=0.1):
        super().__init__()
        d = d or D_ME
        self.register_buffer("E", E.clone())
        self.norm = nn.LayerNorm(E.shape[1])
        self.inp = nn.Linear(E.shape[1] + 2, d)
        self.pos = nn.Parameter(torch.randn(BINS, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, L2_LAYERS, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.head = nn.Linear(d, n_y)

    def embed(self, ev):
        x = torch.log1p(ev.float())
        z = self.norm(x @ self.E)
        tot = x.sum(-1, keepdim=True)
        h = self.inp(torch.cat([z, torch.log1p(tot), (tot == 0).float()], -1)) + self.pos
        h = self.tr(h)
        return self.out(torch.cat([h.mean(1), h.amax(1)], -1))

    def forward(self, ev):
        return self.head(self.embed(ev))


class TeamEncoder(nn.Module):
    def __init__(self, nfs, d_me=None, d=None, drop=0.1):
        super().__init__()
        d_me, d = d_me or D_ME, d or D_TE
        self.me = nn.Linear(d_me, 32)
        self.inp = nn.Linear(nfs + 3 + 32, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.out = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d + 1, 4)
        nn.init.zeros_(self.head.weight)
        self.head.bias.data = torch.tensor([0.3, 0.1, 1.6, 1.4])

    def embed(self, rows, td, W):
        valid = (rows >= 0).float()[..., None]
        r = rows.clamp(min=0)
        days = torch.log1p((td[:, None] - W.kd[r]).clamp(min=0))[..., None]
        ei = W.evi[r]
        has = (ei > 0).float()[..., None]
        me = torch.relu(self.me(W.ME[ei])) * has
        x = torch.cat([W.F[r], days, has, valid, me], -1) * valid
        x = self.drop(torch.relu(self.inp(x))) * valid
        _, h = self.gru(x)
        return self.out(h[0])

    def predict_own(self, te, ishome):
        return self.head(torch.cat([te, ishome[:, None]], 1))


class PredNet(nn.Module):
    def __init__(self, n_num, cat_sizes, d_te=None, emb_dim=8, hidden=(256, 128, 64), drop=0.2):
        super().__init__()
        d_te = d_te or D_TE
        self.embs = nn.ModuleList(nn.Embedding(s, emb_dim) for s in cat_sizes)
        self.te_drop = nn.Dropout(drop)
        dim = 3 * d_te + n_num + emb_dim * len(cat_sizes)
        layers = []
        for h in hidden:
            layers += [nn.Linear(dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(drop)]
            dim = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(dim, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, th, ta, x, xc, off):
        th, ta = self.te_drop(th), self.te_drop(ta)
        h = torch.cat([th, ta, th * ta, x] + [e(xc[:, i]) for i, e in enumerate(self.embs)], 1)
        return (self.out(self.body(h)) + off).clamp(-5, 4)


# --------------------------------------------------------------------------------------------- обучение
def masked_nll(eta, y, m):
    """Потери Пуассона; пропущенные цели (m=0) не участвуют."""
    return ((torch.exp(eta) - y * eta) * m).sum() / m.sum().clamp(min=1)


def run_epochs(net, n_train, bs, step_fn, val_fn, max_epochs, patience, lr, wd, name, verbose=True):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    dev = next(net.parameters()).device
    best, bad, state = 1e18, 0, None
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(n_train, device=dev)
        for i in range(0, n_train, bs):
            loss = step_fn(perm[i:i + bs])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = val_fn()
        if verbose:
            log(f"  {name} эпоха {ep + 1}: val {v:.4f}")
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return best


def train_l1(W, tr_idx, va_idx, steps=3000, bs=2048, seed=0):
    torch.manual_seed(seed)
    dev = W.device
    net = EventEmbedding(W.n_codes).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    tr, va = torch.from_numpy(tr_idx).to(dev), torch.from_numpy(va_idx).to(dev)

    def batch(idx):
        mi = idx[torch.randint(len(idx), (bs,), device=dev)]
        x = torch.log1p(W.EV[mi + 1, torch.randint(0, BINS, (bs,), device=dev)].float())
        return x, x * (torch.rand_like(x) > 0.2)

    for s in range(steps):
        x, xin = batch(tr)
        loss = ((net(xin) - x) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        l = [(net(xin) - x).pow(2).mean().item() for x, xin in (batch(va) for _ in range(10))]
        base = [(x - x.mean(0)).pow(2).mean().item() for x, _ in (batch(va) for _ in range(10))]
    log(f"уровень 1: ошибка восстановления на новых матчах {np.mean(l):.4f} (без модели {np.mean(base):.4f})")
    return net


def standardize_y2(W, tr_idx):
    Y = W.Y2_raw.copy()
    for c in ["gf", "ga", "cf", "ca", "shf", "sha", "sotf", "sota"]:
        Y[c] = np.log1p(Y[c].clip(lower=0))
    Y["possf"] = Y["possf"] / 100
    mu, sd = Y.iloc[tr_idx].mean(), Y.iloc[tr_idx].std().replace(0, 1)
    Z = ((Y - mu) / sd).clip(-6, 6)
    M = (~Z.isna()).to_numpy("float32")
    return Z.fillna(0).to_numpy("float32"), M


def train_l2(W, E, tr_idx, va_idx, seed=0, max_epochs=12):
    torch.manual_seed(seed)
    dev = W.device
    net = EventEncoder(E).to(dev)
    Z, M = standardize_y2(W, tr_idx)
    Z, M = torch.from_numpy(Z).to(dev), torch.from_numpy(M).to(dev)
    tr, va = torch.from_numpy(tr_idx).to(dev), torch.from_numpy(va_idx).to(dev)

    def loss_on(idx):
        e = net(W.EV[idx + 1])
        return (((e - Z[idx]) ** 2) * M[idx]).sum() / M[idx].sum().clamp(min=1)

    def val():
        return float(np.mean([loss_on(va[i:i + 2048]).item() for i in range(0, len(va), 2048)]))

    best = run_epochs(net, len(tr), 256, lambda b: loss_on(tr[b]), val, max_epochs, 3, 1e-3, 1e-4, "ур.2")
    base = float((Z[va] ** 2 * M[va]).sum() / M[va].sum())
    log(f"уровень 2: ошибка восстановления статистики матча по ленте {best:.3f} (без модели {base:.3f})")
    return net


def compute_me(l2, W):
    out = torch.zeros(len(W.ev_ids) + 1, D_ME, device=W.device)
    with torch.no_grad():
        for i in range(0, len(W.ev_ids), 4096):
            out[1 + i:1 + i + 4096] = l2.embed(W.EV[1 + i:1 + i + 4096])
    return out


def train_l3(W, cutoff, seed=0, max_epochs=10):
    torch.manual_seed(seed)
    dev = W.device
    net = TeamEncoder(W.nfs).to(dev)
    ko = W.t.kickoff_utc.to_numpy()
    sel = np.flatnonzero((ko < np.datetime64(cutoff)) & (W.gb >= 1))
    n_in = int(len(sel) * 0.15)
    tr, va = torch.from_numpy(sel[:-n_in]).to(dev), torch.from_numpy(sel[-n_in:]).to(dev)

    def loss_on(idx):
        te = net.embed(W.hist[idx], W.kd[idx], W)
        eta = net.predict_own(te, W.ishome[idx]).clamp(-5, 4)
        m = W.M3[idx]
        return ((torch.exp(eta) - W.Y3[idx] * eta) * m).sum() / m.sum()

    def val():
        return float(np.mean([loss_on(va[i:i + 4096]).item() for i in range(0, len(va), 4096)]))

    best = run_epochs(net, len(tr), 1024, lambda b: loss_on(tr[b]), val, max_epochs, 2, 2e-3, 1e-4, "ур.3")
    log(f"уровень 3: Poisson-потери прогноза «своих» голов и угловых по Team Embedding {best:.4f}")
    return net


def compute_te(l3, W):
    out = torch.zeros(W.n, D_TE, device=W.device)
    with torch.no_grad():
        for i in range(0, W.n, 4096):
            sl = slice(i, i + 4096)
            out[sl] = l3.embed(W.hist[sl], W.kd[sl], W)
    return out


def check_te_independent(l3, W, n=2000, seed=0):
    """Embedding строки не должен зависеть от её собственного матча (признаки, лента, результат)."""
    rng = np.random.default_rng(seed)
    rows_np = rng.choice(W.n, n, replace=False)
    inS = np.zeros(W.n + 1, bool)
    inS[rows_np] = True
    h = W.hist_np[rows_np]
    # строки, в чьей истории нет других подменяемых строк (иначе изменение законно: это прошлое матча)
    keep = ~inS[np.where(h >= 0, h, W.n)].any(1)
    rows = torch.from_numpy(rows_np).to(W.device)
    keep = torch.from_numpy(keep).to(W.device)
    with torch.no_grad():
        a = l3.embed(W.hist[rows], W.kd[rows], W)
        F0, e0, y0 = W.F[rows].clone(), W.evi[rows].clone(), W.Y3[rows].clone()
        W.F[rows] = torch.randn_like(F0) * 3
        W.evi[rows] = 0
        W.Y3[rows] = 99.0
        b = l3.embed(W.hist[rows], W.kd[rows], W)
        W.F[rows], W.evi[rows], W.Y3[rows] = F0, e0, y0
    err = (a - b)[keep].abs().max().item()
    assert err == 0.0, f"embedding зависит от собственного матча: {err}"
    log(f"проверка: Team Embedding {int(keep.sum())} строк не меняется при подмене признаков, ленты и результата самого матча (разница {err})")


# --------------------------------------------------------------------------------------------- иерархия
class Hier:
    def __init__(self, device="cuda", seeds=(0, 1, 2)):
        self.device = device
        self.seeds = seeds

    def fit_levels_123(self, W, cutoff):
        """Уровни 1-3 на матчах строго до cutoff. Возвращает W с рассчитанными ME и TE."""
        dev = W.device
        ko = W.ev_ko.to_numpy()
        ok = np.flatnonzero(ko < np.datetime64(cutoff))
        n_in = int(len(ok) * 0.15)
        tr_idx, va_idx = ok[:-n_in][np.argsort(ko[ok[:-n_in]])], ok[-n_in:]
        log(f"матчей с лентой для обучения: {len(tr_idx)} (+{len(va_idx)} для проверки), последний: {ko[ok].max()}")
        self.l1 = train_l1(W, tr_idx, va_idx)
        self.l2 = train_l2(W, self.l1.E.detach(), tr_idx, va_idx)
        for p in self.l2.parameters():
            p.requires_grad_(False)
        W.ME = compute_me(self.l2, W)
        self.l3 = train_l3(W, cutoff)
        for p in self.l3.parameters():
            p.requires_grad_(False)
        self.refresh(W)
        check_te_independent(self.l3, W)

    def refresh(self, W):
        """Пересчёт embedding'ов на новой истории БЕЗ дообучения (заморожённые модели)."""
        W.ME = compute_me(self.l2, W)
        W.TE = compute_te(self.l3, W)

    def fit_l4(self, W, train, feats=CTX, valid=None):
        dev = W.device
        self.prep = NN.Prep(feats, ("league_type",)).fit(train)
        tr = train.sort_values("kickoff_utc")
        n_in = int(len(tr) * 0.15)
        a, b = tr.iloc[:-n_in], tr.iloc[-n_in:]
        A, B = self._pack(W, a), self._pack(W, b)
        ya, ma = self._targets(a, dev)
        yb, mb = self._targets(b, dev)
        self.l4 = []
        for s in self.seeds:
            torch.manual_seed(s)
            net = PredNet(len(self.prep.num), self.prep.sizes()).to(dev)
            step = lambda i: masked_nll(net(*[t[i] for t in A]), ya[i], ma[i])
            val = lambda: float(np.mean([masked_nll(net(*[t[j:j + 2048] for t in B]), yb[j:j + 2048], mb[j:j + 2048]).item()
                                         for j in range(0, len(yb), 2048)]))
            best = run_epochs(net, len(ya), 512, step, val, 40, 5, 1e-3, 1e-4, f"ур.4 seed{s}", verbose=False)
            log(f"уровень 4 seed {s}: inner Poisson-потери {best:.4f}")
            self.l4.append(net)

    @staticmethod
    def _targets(df, dev):
        y = df[NN.TARGETS].to_numpy("float32")
        m = ~np.isnan(y)
        return torch.tensor(np.nan_to_num(y), device=dev), torch.tensor(m.astype("float32"), device=dev)

    def _pack(self, W, df):
        x, xc, off = self.prep.transform(df, W.device)
        ih = torch.from_numpy(W.pos_h.reindex(df.match_id.to_numpy()).to_numpy()).to(W.device)
        ia = torch.from_numpy(W.pos_a.reindex(df.match_id.to_numpy()).to_numpy()).to(W.device)
        return [W.TE[ih], W.TE[ia], x, xc, off]

    def predict(self, W, df):
        P = self._pack(W, df)
        with torch.no_grad():
            lam = np.mean([np.concatenate([torch.exp(n(*[t[i:i + 4096] for t in P])).cpu().numpy()
                                           for i in range(0, len(P[0]), 4096)]) for n in self.l4], 0)
        return {t: lam[:, i] for i, t in enumerate(NN.TARGETS)}

    # --- сохранение
    def save(self, W, tag, cutoff):
        d = ART / tag
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.l1.state_dict(), d / "level1_event_embedding.pt")
        torch.save(self.l2.state_dict(), d / "level2_event_encoder.pt")
        torch.save(self.l3.state_dict(), d / "level3_team_encoder.pt")
        torch.save([n.state_dict() for n in self.l4], d / "level4_prediction.pt")
        np.save(d / "code_embeddings.npy", self.l1.E.detach().cpu().numpy())
        np.save(d / "match_embeddings.npy", W.ME[1:].cpu().numpy().astype("float16"))
        np.save(d / "match_embedding_ids.npy", W.ev_ids)
        np.save(d / "team_embeddings.npy", W.TE.cpu().numpy().astype("float16"))
        W.t[["match_id", "team_id", "is_home"]].to_parquet(d / "team_embedding_keys.parquet")
        json.dump(dict(cutoff=str(cutoff), K=K, norm=W.norm, ctx=CTX), open(d / "meta.json", "w"))
        log(f"сохранено в {d}")
