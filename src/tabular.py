"""Подготовка табличных признаков для итоговой сети (уровень 4): пропуски, стандартизация, индексы категорий.

TARGETS - четыре цели, OFFSET_COLS - столбцы с логарифмом ожидания из рейтингов (база прогноза; pipeline
подменяет их на пакетные рейтинги).
"""
import numpy as np
import pandas as pd
import torch

TARGETS = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
OFFSET_COLS = ["g_loglam_h", "g_loglam_a", "c_loglam_h", "c_loglam_a"]
LOG1P_HINTS = ("rest_days", "games_before", "_n_h", "_n_a")


class Prep:
    """Подготовка признаков: заполнение пропусков медианой, стандартизация, индексы категорий."""

    def __init__(self, feats, cat_cols=("league_type",), id_col=None, min_count=30):
        self.cat_cols = list(cat_cols)
        self.id_col = id_col
        self.min_count = min_count
        self.num = [f for f in feats if f not in self.cat_cols and f != id_col]

    def _num(self, df):
        x = df[self.num].astype("float64").copy()
        for c in self.num:
            if any(h in c for h in LOG1P_HINTS):
                x[c] = np.log1p(x[c].clip(lower=0))
        return x

    def fit(self, df):
        x = self._num(df)
        self.med = x.median().fillna(0)
        x = x.fillna(self.med)
        self.mu, self.sd = x.mean(), x.std().replace(0, 1).fillna(1)
        self.maps = {}
        for c in self.cat_cols:
            self.maps[c] = {v: i + 1 for i, v in enumerate(sorted(df[c].astype(str).unique()))}
        if self.id_col:
            vc = df[self.id_col].value_counts()
            self.maps[self.id_col] = {v: i + 1 for i, v in enumerate(vc[vc >= self.min_count].index)}
        return self

    def sizes(self):
        return [len(m) + 1 for m in self.maps.values()]

    def transform(self, df, device):
        x = ((self._num(df).fillna(self.med) - self.mu) / self.sd).clip(-5, 5).to_numpy("float32")
        cats = [df[c].astype(str).map(self.maps[c]).fillna(0).astype("int64").to_numpy() for c in self.cat_cols]
        if self.id_col:
            cats.append(df[self.id_col].map(self.maps[self.id_col]).fillna(0).astype("int64").to_numpy())
        xc = np.stack(cats, 1) if cats else np.zeros((len(df), 0), "int64")
        off = df[OFFSET_COLS].to_numpy("float32")
        t = lambda a: torch.from_numpy(a).to(device)
        return t(x), t(xc), t(off)
