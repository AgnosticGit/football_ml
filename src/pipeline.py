"""Итоговый конвейер: данные -> рейтинги -> четыре уровня сети -> прогноз.

Правила задачи: признаки только из матчей до начала прогнозируемого матча; обучение только на матчах до cutoff
(28.02.2026); на весне признаки и embedding'и обновляются сыгранными матчами, веса не переобучаются.
Рейтинги (онлайн и пакетные) и история команд читают только строго более ранние матчи (см. проверки в hierarchy.py).
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import events as FT
import model_table as MT
import hierarchy as H
import tabular as NN

TARGETS = NN.TARGETS
RATING_PARAMS = dict(league_strength=True)            # онлайн-рейтинги с силой лиги
BATCH_PARAMS = dict(tau_w=365.0, reg=10.0)            # пакетные рейтинги (Dixon-Coles, пересчёт раз в 7 дней)
OFFSET = ["bg_loglam_h", "bg_loglam_a", "bc_loglam_h", "bc_loglam_a"]
BATCH_COLS = [f"b{k}_{a}_{s}" for k in "gc" for a in ("att", "dfn", "lam", "n") for s in "ha"] + \
             [f"b{k}_loglam_{s}" for k in "gc" for s in "ha"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_inputs(data_dir="data"):
    """Читает основные данные и, если они есть, данные весны (data/spring)."""
    d = Path(data_dir)
    out = dict(core=pd.read_parquet(d / "core_matches.parquet"), hist=pd.read_parquet(d / "open_matches.parquet"),
               s_core=None, s_open=None, feed=d / "feed1_events.parquet", s_feed=None)
    sp = d / "spring"
    if (sp / "core_matches.parquet").exists():
        out["s_core"] = pd.read_parquet(sp / "core_matches.parquet")
        if (sp / "open_matches.parquet").exists():
            out["s_open"] = pd.read_parquet(sp / "open_matches.parquet")
    if (sp / "feed1_events.parquet").exists():
        out["s_feed"] = sp / "feed1_events.parquet"
    return out


def _naive_utc(df):
    """Время начала матча без часового пояса (UTC): так таблицы с поясом и без него можно объединять."""
    s = df["kickoff_utc"]
    if getattr(s.dt, "tz", None) is not None:
        df = df.assign(kickoff_utc=s.dt.tz_convert("UTC").dt.tz_localize(None))
    return df


def merge_matches(inp):
    """Единая таблица матчей: история + весна. При дублях побеждает версия из open_matches (в ней больше столбцов)."""
    parts = [_naive_utc(x) for x in [inp["hist"]] + [x for x in (inp["s_open"], inp["s_core"]) if x is not None]]
    m = pd.concat(parts, ignore_index=True).drop_duplicates("match_id", keep="first")
    core_ids = set(inp["core"].match_id) | (set(inp["s_core"].match_id) if inp["s_core"] is not None else set())
    return m.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True), core_ids


def get_events(inp, matches, cache_dir="features"):
    """Тензор событий основной ленты (из кэша или считаем) и, если есть, ленты весны."""
    kick = matches.set_index("match_id").kickoff_utc
    ids, T, codes = FT.load_or_build(inp["feed"], kick, cache_dir=cache_dir, log=log)
    if inp["s_feed"] is not None:
        log("лента весны найдена, считаю тензор")
        ids2, T2, _ = FT.build_tensor(inp["s_feed"], kick, codes=codes, log=log)
        keep = ~np.isin(ids2, ids)
        ids, T = np.concatenate([ids, ids2[keep]]), np.concatenate([T, T2[keep]])
    return ids, T


def fit_predict(matches, core_ids, target_ids, cutoff, ev_ids, ev_T, device="cpu", seeds=(0, 1, 2),
                save_tag=None):
    """Обучает все четыре уровня на матчах строго до cutoff и возвращает λ для target_ids."""
    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 1)
    X = MT.build_model_table(matches, core_ids, rating_params=RATING_PARAMS,
                             batch_params=dict(BATCH_PARAMS, device=device))
    for k in ("g", "c"):   # в первые дни пакетных рейтингов ещё нет: берём онлайн-рейтинги
        for s in "ha":
            X[f"b{k}_loglam_{s}"] = X[f"b{k}_loglam_{s}"].fillna(X[f"{k}_loglam_{s}"])
    log(f"рейтинги и таблица признаков готовы: {len(X)} матчей, {time.time() - t0:.0f} с")
    missing = set(target_ids) - set(X.match_id)
    assert not missing, f"нет в данных {len(missing)} целевых матчей"
    tz = X.kickoff_utc.dt.tz
    cut = pd.Timestamp(cutoff, tz=tz) if tz is not None else pd.Timestamp(cutoff)
    feats = H.CTX + ["g_lgd"] + BATCH_COLS
    old_off = list(NN.OFFSET_COLS)
    NN.OFFSET_COLS[:] = OFFSET
    try:
        W = H.World(matches, X, ev_ids, ev_T, cut, device)
        W.check()
        h = H.Hier(device, seeds)
        h.fit_levels_123(W, cut)
        train = X[(X.kickoff_utc < cut) & X[TARGETS].notna().any(axis=1)]
        log(f"уровень 4 учится на {len(train)} матчах до {cut.date()}")
        h.fit_l4(W, train, feats=feats)
        va = X.set_index("match_id").loc[list(target_ids)].reset_index()
        pred = pd.DataFrame(h.predict(W, va), index=va.match_id.to_numpy())
        if save_tag:
            h.save(W, save_tag, cut)
    finally:
        NN.OFFSET_COLS[:] = old_off
    log(f"готово за {time.time() - t0:.0f} с")
    return pred


def score(truth, pred):
    """Метрики из задания по матчам с известным результатом."""
    from sklearn.metrics import mean_absolute_error as mae, mean_poisson_deviance as dev
    t = truth.set_index("match_id").loc[pred.index]
    rows = {}
    for c in TARGETS:
        ok = t[c].notna().to_numpy()
        rows[c] = {"MAE": mae(t[c][ok], pred[c][ok]), "deviance": dev(t[c][ok], pred[c][ok].clip(lower=0.05)),
                   "в среднем: факт": t[c][ok].mean(), "в среднем: прогноз": pred[c][ok].mean()}
    for name, a, b in (("сумма голов", TARGETS[0], TARGETS[1]), ("сумма угловых", TARGETS[2], TARGETS[3])):
        ok = (t[a].notna() & t[b].notna()).to_numpy()
        rows[name] = {"MAE": mae(t[a][ok] + t[b][ok], pred[a][ok] + pred[b][ok])}
    return pd.DataFrame(rows).T.round(3)


def to_submission(pred, target_ids):
    out = pd.DataFrame({"match_id": list(target_ids),
                        "home_goals": pred.loc[list(target_ids), TARGETS[0]].to_numpy(),
                        "away_goals": pred.loc[list(target_ids), TARGETS[1]].to_numpy(),
                        "home_corners": pred.loc[list(target_ids), TARGETS[2]].to_numpy(),
                        "away_corners": pred.loc[list(target_ids), TARGETS[3]].to_numpy()})
    assert len(out) == len(set(target_ids)) and out.match_id.is_unique
    assert np.isfinite(out.iloc[:, 1:].to_numpy()).all() and (out.iloc[:, 1:] > 0).all().all()
    return out.astype({c: "float64" for c in out.columns[1:]})
