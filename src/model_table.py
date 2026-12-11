"""Итоговая таблица признаков для моделей (одна строка на матч из open_matches).

Объединяет: рейтинги (ratings_online.py, ratings_batch.py), скользящую форму и дни отдыха (history.py), контекст.
Все признаки известны до начала матча. Цели берутся из open_matches без изменений.
"""
import numpy as np
import pandas as pd

import history as tm
import ratings_batch as RB
import ratings_online as R

TARGETS = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
FORM_COLS = ("gf", "ga", "cf", "ca", "xgf", "xga", "shf", "sha")
FORM_WINDOWS = (5, 10)


AVAIL_COLS = ("cf", "xgf", "shf", "possf")  # статистика с большим числом пропусков


def build_model_table(open_matches: pd.DataFrame, core_ids, rating_params=None, batch_params=None) -> pd.DataFrame:
    """Одна строка на матч: форма команд, дни отдыха, онлайн и пакетные рейтинги, контекст, цели."""
    t = tm.build_team_match(open_matches, core_ids)
    form = tm.rolling_form(t, cols=FORM_COLS, windows=FORM_WINDOWS, avail_cols=AVAIL_COLS)
    fcols = [c for c in form.columns if c not in ("match_id", "team_id")]
    side = pd.concat([t[["match_id", "is_home", "games_before", "rest_days"]],
                      form[fcols]], axis=1)

    def part(is_home, prefix):
        d = side[side.is_home == is_home].drop(columns="is_home").set_index("match_id")
        return d.add_prefix(prefix)

    X = part(True, "h_").join(part(False, "a_"))

    rt = R.compute_ratings(open_matches, rating_params).set_index("match_id")
    X = X.join(rt)
    if batch_params is not None:   # пакетные рейтинги (ratings_batch.py)
        X = X.join(RB.compute_batch_ratings(open_matches, **batch_params).set_index("match_id"))
        for k in ("g", "c"):
            for s_ in ("h", "a"):
                X[f"b{k}_loglam_{s_}"] = np.log(X[f"b{k}_lam_{s_}"].clip(lower=0.05))
    # логарифмы ожиданий удобны линейным моделям
    for k in [k for k in R.KINDS if f"{k}_lam_h" in rt.columns]:
        for s in ("h", "a"):
            X[f"{k}_loglam_{s}"] = np.log(X[f"{k}_lam_{s}"].clip(lower=0.05))

    meta = open_matches.set_index("match_id")
    kick = meta.kickoff_utc
    X["month"] = kick.dt.month
    X["dow"] = kick.dt.dayofweek
    X["hour"] = kick.dt.hour
    X["round"] = meta["round"]
    X["league_id"] = meta.league_id
    X["league_type"] = meta.league_type.fillna("NA")
    X["league_country"] = meta.league_country.fillna("NA")
    X = X.join(meta[["kickoff_utc", *TARGETS]])
    X["is_core"] = X.index.isin(core_ids)
    return X.reset_index()
