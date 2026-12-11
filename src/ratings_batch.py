"""Пакетные рейтинги (Dixon-Coles с затуханием по времени, GPU).

В отличие от онлайн-рейтингов (ratings_online.py), которые обновляют команду один раз после матча и больше
не пересматривают, здесь каждые `refit_days` дней все рейтинги подбираются заново по ВСЕМ прошлым
матчам сразу (максимум правдоподобия Пуассона, L-BFGS). Матч получает рейтинги из последнего
пересчёта, сделанного строго до его начала, так что утечки нет. Старые матчи затухают с весом
exp(-возраст / tau_w). Это обновление признаков по сыгранным матчам, обучаемые веса сетей не меняются.

    log λ_хозяев = mu_дом[лига] + атака[хозяев] + S[лига хозяев] + защита[гостей] - S[лига гостей]
    log λ_гостей = mu_гост[лига] + атака[гостей] + S[лига гостей] + защита[хозяев] - S[лига хозяев]

S - сила домашней лиги команды (лига её самых частых матчей типа "league" до даты пересчёта).
Рейтинги команд стянуты к нулю гребневым штрафом reg (команды с малой историей остаются средними).
"""
import numpy as np
import pandas as pd
import torch

KINDS = {"g": ("home_goals_90", "away_goals_90"), "c": ("home_corners_90", "away_corners_90")}


def compute_batch_ratings(open_matches, tau_w=365.0, reg=3.0, reg_s=0.3, refit_days=7, start_days=60,
                          iters=30, device="cuda", kinds=("g", "c"), verbose=False):
    m = open_matches.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    n = len(m)
    codes, _ = pd.factorize(pd.concat([m.home_team_id, m.away_team_id]))
    hid, aid = codes[:n], codes[n:]
    nT = codes.max() + 1
    lid, _ = pd.factorize(m.league_id)
    nL = lid.max() + 1
    day = ((m.kickoff_utc - m.kickoff_utc.iloc[0]).dt.total_seconds() / 86400.0).to_numpy()
    is_league = (m.league_type == "league").to_numpy()
    Td = np.arange(start_days, day.max() + 2 * refit_days, refit_days)
    nF = len(Td)
    fit_idx = np.searchsorted(Td, day, side="right") - 1   # последний пересчёт T <= начала матча

    # домашняя лига команды на каждую дату пересчёта (инкрементально)
    cnt = {}
    dom = np.full(nT, -1)
    dom_all = np.full((nF, nT), nL, dtype=np.int32)
    ptr = 0
    for j, T in enumerate(Td):
        end = np.searchsorted(day, T, side="left")
        for x in range(ptr, end):
            if is_league[x]:
                for q in (hid[x], aid[x]):
                    c = cnt.setdefault(q, {})
                    c[lid[x]] = c.get(lid[x], 0) + 1
                    if dom[q] < 0 or c[lid[x]] > c[dom[q]]:
                        dom[q] = lid[x]
        ptr = end
        dom_all[j] = np.where(dom < 0, nL, dom)

    dev = device
    T_ = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
    H, A, Lg = T_(hid, torch.long), T_(aid, torch.long), T_(lid, torch.long)
    Dy = T_(day)
    out = {"match_id": m.match_id.to_numpy()}
    for k in kinds:
        hc, ac = KINDS[k]
        yh, ya = m[hc].to_numpy(float), m[ac].to_numpy(float)
        mh, ma = T_(~np.isnan(yh)), T_(~np.isnan(ya))
        Yh, Ya = T_(np.nan_to_num(yh)), T_(np.nan_to_num(ya))
        att = torch.zeros(nT, device=dev, requires_grad=True)
        dfn = torch.zeros(nT, device=dev, requires_grad=True)
        S = torch.zeros(nL + 1, device=dev, requires_grad=True)
        mu_h = torch.full((nL,), float(np.log(np.nanmean(yh[:20000]))), device=dev, requires_grad=True)
        mu_a = torch.full((nL,), float(np.log(np.nanmean(ya[:20000]))), device=dev, requires_grad=True)
        store = {q: np.zeros((nF, nT), np.float32) for q in ("att", "dfn", "n")}
        store["S"] = np.zeros((nF, nL + 1), np.float32)
        store["mu_h"] = np.zeros((nF, nL), np.float32)
        store["mu_a"] = np.zeros((nF, nL), np.float32)
        for j, T in enumerate(Td):
            ns = int(np.searchsorted(day, T, side="left"))
            w = torch.exp(-(T - Dy[:ns]) / tau_w)
            wh, wa = w * mh[:ns], w * ma[:ns]
            h, a, l = H[:ns], A[:ns], Lg[:ns]
            dm = T_(dom_all[j], torch.long)
            dh, da = dm[h], dm[a]
            tot = wh.sum() + wa.sum()
            opt = torch.optim.LBFGS([att, dfn, S, mu_h, mu_a], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                Sz = S * (torch.arange(nL + 1, device=dev) < nL)
                eh = mu_h[l] + att[h] + Sz[dh] + dfn[a] - Sz[da]
                ea = mu_a[l] + att[a] + Sz[da] + dfn[h] - Sz[dh]
                nll = (wh * (torch.exp(eh) - Yh[:ns] * eh)).sum() + (wa * (torch.exp(ea) - Ya[:ns] * ea)).sum()
                loss = (nll + reg * ((att ** 2).sum() + (dfn ** 2).sum()) + reg_s * (Sz ** 2).sum()) / tot
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                store["att"][j], store["dfn"][j] = att.cpu().numpy(), dfn.cpu().numpy()
                store["S"][j] = (S * (torch.arange(nL + 1, device=dev) < nL)).cpu().numpy()
                store["mu_h"][j], store["mu_a"][j] = mu_h.cpu().numpy(), mu_a.cpu().numpy()
                ne = torch.zeros(nT, device=dev)
                ne.index_add_(0, h, wh)
                ne.index_add_(0, a, wa)
                store["n"][j] = ne.cpu().numpy()
            if verbose and j % 20 == 0:
                print(f"  {k}: пересчёт {j + 1}/{nF}", flush=True)
        # рейтинги для каждого матча из последнего пересчёта до него
        ok = fit_idx >= 0
        fj = np.where(ok, fit_idx, 0)
        dmh, dma = dom_all[fj, hid], dom_all[fj, aid]
        Sh, Sa = store["S"][fj, dmh], store["S"][fj, dma]
        ah, aa = store["att"][fj, hid] + Sh, store["att"][fj, aid] + Sa
        dh_, da_ = store["dfn"][fj, hid] - Sh, store["dfn"][fj, aid] - Sa
        lam_h = np.exp(store["mu_h"][fj, lid] + ah + da_)
        lam_a = np.exp(store["mu_a"][fj, lid] + aa + dh_)
        for name, v in (("att_h", ah), ("dfn_h", dh_), ("att_a", aa), ("dfn_a", da_), ("lam_h", lam_h), ("lam_a", lam_a),
                        ("n_h", store["n"][fj, hid]), ("n_a", store["n"][fj, aid])):
            out[f"b{k}_{name}"] = np.where(ok, v, np.nan)
    return pd.DataFrame(out)
