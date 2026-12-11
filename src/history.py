"""Таблица «команда–матч» и скользящая форма команд.

Каждый матч из open_matches даёт две строки (хозяева и гости).
Все признаки «до матча» считаются строго по предыдущим строкам команды (shift).
"""
import numpy as np
import pandas as pd

# (имя в таблице «команда–матч», столбец для хозяев, столбец для гостей)
# «за» = то, что сделала сама команда, «против» = то, что сделал соперник
PAIRS = [
    ("gf", "home_goals_90", "away_goals_90"),
    ("cf", "home_corners_90", "away_corners_90"),
    ("xgf", "xg_h", "xg_a"),
    ("shf", "shots_h", "shots_a"),
    ("sotf", "sot_h", "sot_a"),
    ("possf", "poss_h", "poss_a"),
]


def build_team_match(open_matches: pd.DataFrame, core_ids=None) -> pd.DataFrame:
    """open_matches -> длинная таблица: 2 строки на матч, отсортирована по времени."""
    m = open_matches
    base = ["match_id", "kickoff_utc", "league_id", "league_type", "extra_time"]
    parts = []
    for side, opp in (("h", "a"), ("a", "h")):
        d = m[base].copy()
        d["team_id"] = m[f"{'home' if side == 'h' else 'away'}_team_id"].to_numpy()
        d["opp_id"] = m[f"{'home' if opp == 'h' else 'away'}_team_id"].to_numpy()
        d["is_home"] = side == "h"
        for name, h, a in PAIRS:
            own, other = (h, a) if side == "h" else (a, h)
            d[name] = m[own].to_numpy()
            d[name.replace("f", "a", 1) if name.endswith("f") else name + "_a"] = m[other].to_numpy()
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    # стабильный порядок: время, затем match_id, затем хозяева перед гостями
    t = t.sort_values(["kickoff_utc", "match_id", "is_home"], ascending=[True, True, False]).reset_index(drop=True)
    if core_ids is not None:
        t["is_core"] = t.match_id.isin(core_ids)

    g = t.groupby("team_id", sort=False)
    t["games_before"] = g.cumcount()
    prev_time = g.kickoff_utc.shift(1)
    t["rest_days"] = (t.kickoff_utc - prev_time).dt.total_seconds() / 86400
    # матчи одной команды с одинаковым временем не видят друг друга:
    # все строки такой группы получают значения первой строки группы
    first = _first_in_time_group(t)
    t["games_before"] = t.games_before.to_numpy()[first]
    t["rest_days"] = t.rest_days.to_numpy()[first]
    return t


def _first_in_time_group(t: pd.DataFrame) -> np.ndarray:
    """Для каждой строки: позиция первой строки той же (команда, время начала).
    Сохраняет NaN (в отличие от groupby.first, который пропускает пустые значения)."""
    gid = t.groupby(["team_id", "kickoff_utc"], sort=False).ngroup()
    pos = pd.Series(np.arange(len(t)))
    return pos.groupby(gid.to_numpy()).transform("min").to_numpy()


def rolling_form(t: pd.DataFrame, cols=("gf", "ga", "cf", "ca"), windows=(5, 10), avail_cols=(),
                 avail_window=10) -> pd.DataFrame:
    """Скользящие средние по прошлым матчам команды.

    shift(1) исключает текущий матч, а _first_in_time_group не даёт матчам команды
    с одинаковым временем начала видеть друг друга: в историю попадают только матчи
    строго раньше по времени.

    avail_cols: маски пропусков. Для каждого столбца <c>_av<окно> = доля прошлых матчей
    (из последних avail_window), где значение известно. NaN, если у команды нет истории.
    """
    out = t[["match_id", "team_id"]].copy()
    first = _first_in_time_group(t)
    g = t.groupby("team_id", sort=False)
    for c in cols:
        prev = g[c].shift(1)
        grp = prev.groupby(t.team_id, sort=False)
        for w in windows:
            v = grp.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            # результат groupby.rolling идёт в порядке команд, возвращаем исходный порядок строк
            out[f"{c}_r{w}"] = v.reindex(t.index).to_numpy()[first]
    for c in avail_cols:
        have = t[c].notna().astype(float)
        prev = have.groupby(t.team_id, sort=False).shift(1)  # NaN у первого матча команды
        v = prev.groupby(t.team_id, sort=False).rolling(avail_window, min_periods=1).mean()
        out[f"{c}_av{avail_window}"] = v.reset_index(level=0, drop=True).reindex(t.index).to_numpy()[first]
    return out
