"""Тензор событий feed1: для каждого матча матрица «интервал времени x тип события».

Интервалы: 9 по 10 минут (0-89) и один 90+. Типов событий 177 (все коды feed1).
Перед подсчётом: убираем дубли (то же время, код, сторона) и события до начала матча.
Кэш (features/): feed1_event_tensor.npy (float16, [матчи, 10, 177]), feed1_event_ids.npy, feed1_event_codes.npy
и feed1_event_meta.json (размер исходного файла: при изменении файла тензор пересчитывается).
Правило кэша: файл есть и подходит - читаем, иначе считаем.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent  # корень проекта
OUT = ROOT / "features"
N_BINS = 10


def scan_ids_codes(feed_path):
    """Первый проход (только два столбца): какие матчи и какие коды событий есть в ленте."""
    f = pq.ParquetFile(feed_path)
    ids, codes = set(), set()
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["match_id", "event"])
        ids.update(pc.unique(t["match_id"]).to_pylist())
        codes.update(int(e[5:]) for e in pc.unique(t["event"]).to_pylist())
    return np.array(sorted(ids)), sorted(codes)


def build_tensor(feed_path, kick, codes=None, log=print):
    """kick: Series match_id -> kickoff_utc. Если codes не задан, берутся все коды ленты."""
    ids, found = scan_ids_codes(feed_path)
    codes = list(codes) if codes is not None else found
    lut = np.full(max(max(codes), max(found)) + 1, -1, dtype=np.int16)
    for i, c in enumerate(codes):
        lut[c] = i
    ko = kick.reindex(ids).to_numpy("datetime64[ns]")
    T = np.zeros((len(ids), N_BINS, len(codes)), dtype=np.float32)
    f = pq.ParquetFile(feed_path)
    for g in range(f.num_row_groups):
        d = f.read_row_group(g, columns=["match_id", "event_time", "minute", "event", "side"]).to_pandas()
        d = d.drop_duplicates(["match_id", "event_time", "event", "side"])
        mi = np.clip(np.searchsorted(ids, d.match_id.to_numpy()), 0, len(ids) - 1)
        ok = ids[mi] == d.match_id.to_numpy()
        et = d.event_time.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
        ok &= et >= ko[mi] - np.timedelta64(60, "s")  # события до начала матча отбрасываем
        mm = pd.to_numeric(d.minute.str.split(":", n=1).str[0], errors="coerce").fillna(-1).to_numpy()
        ok &= mm >= 0
        code = d.event.str[5:].astype(int).to_numpy()
        ci = lut[np.clip(code, 0, len(lut) - 1)]
        ok &= ci >= 0
        b = np.where(mm >= 90, N_BINS - 1, mm // 10).astype(int)
        key = pd.DataFrame({"m": mi[ok], "b": b[ok], "c": ci[ok]}).groupby(["m", "b", "c"]).size().reset_index(name="n")
        T[key.m.to_numpy(), key.b.to_numpy(), key.c.to_numpy()] += key.n.to_numpy()
        if (g + 1) % 40 == 0:
            log(f"  лента: {g + 1}/{f.num_row_groups} групп")
    return ids, T.astype(np.float16), np.array(codes)


def load_or_build(feed_path, kick, cache_dir=OUT, name="feed1_event", log=print):
    """Тензор основной ленты: из кэша, если он соответствует файлу, иначе считаем и сохраняем."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True, parents=True)
    paths = {k: cache_dir / f"{name}_{k}" for k in ("tensor.npy", "ids.npy", "codes.npy", "meta.json")}
    size = os.path.getsize(feed_path)
    if all(p.exists() for p in paths.values()) and json.load(open(paths["meta.json"]))["size"] == size:
        log(f"лента {name}: читаю кэш {paths['tensor.npy'].name}")
        return np.load(paths["ids.npy"]), np.load(paths["tensor.npy"]), np.load(paths["codes.npy"])
    log(f"лента {name}: кэша нет, считаю из {feed_path} (несколько минут)")
    ids, T, codes = build_tensor(feed_path, kick, log=log)
    np.save(paths["tensor.npy"], T)
    np.save(paths["ids.npy"], ids)
    np.save(paths["codes.npy"], codes)
    json.dump({"size": size}, open(paths["meta.json"], "w"))
    return ids, T, codes


def load():
    T = np.load(OUT / "feed1_event_tensor.npy")
    ids = np.load(OUT / "feed1_event_ids.npy")
    return ids, T
