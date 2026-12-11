"""Шаг 2: рейтинги атаки и защиты команд с поправкой на соперника.

Онлайн-модель Пуассона. Матчи идут строго по времени. Для каждого матча сохраняется
состояние рейтингов ДО его начала, затем рейтинги обновляются по результату.

    log λ_хозяев = mu_дом[лига] + атака[хозяев] + слабость_защиты[гостей]
    log λ_гостей = mu_гост[лига] + атака[гостей] + слабость_защиты[хозяев]

Если команда забила больше ожидаемого, её атака растёт, а слабость защиты соперника растёт.
Чем сильнее соперник, тем меньше ожидаемое число голов и тем сильнее прирост за тот же счёт.
Это и есть поправка на соперника.

Матчи с одинаковым временем начала считаются одновременными: снимки всей группы берутся
до обновления любого из них, поэтому они не видят друг друга.
"""
import numpy as np
import pandas as pd

KINDS = {"g": ("home_goals_90", "away_goals_90"), "c": ("home_corners_90", "away_corners_90")}

DEFAULTS = dict(
    tau=730.0,        # дней: за это время рейтинг затухает в e раз (к среднему по лиге)
    lr_min=0.03,      # минимальный шаг обучения команды
    lr_extra=0.5,     # добавка для команд с короткой историей: lr = lr_min + lr_extra / (n + 3)
    lr_league_min=0.01,
    err_clip=2.0,     # ограничение нормированной ошибки одного матча
    init_days=60,     # по первым N дням оцениваются стартовые средние лиги
    kinds=("g", "c"),         # что считаем: голы и угловые
    league_strength=False,    # сила домашних лиг команд в матчах между командами разных лиг
    lr_strength=0.01,
)


def compute_ratings(open_matches: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Возвращает по одной строке на match_id: рейтинги и ожидаемые значения до матча."""
    p = {**DEFAULTS, **(params or {})}
    m = open_matches.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    n = len(m)

    team_codes, _ = pd.factorize(pd.concat([m.home_team_id, m.away_team_id]))
    hid, aid = team_codes[:n], team_codes[n:]
    n_teams = team_codes.max() + 1
    lid, _ = pd.factorize(m.league_id)
    n_leagues = lid.max() + 1
    t = m.kickoff_utc.astype("int64").to_numpy()
    day = (m.kickoff_utc - m.kickoff_utc.iloc[0]).dt.total_seconds().to_numpy() / 86400.0
    early = day < p["init_days"]

    # домашняя лига команды = лига её последнего предыдущего матча типа "league" (-1, если такого ещё нет)
    dom_h, dom_a = np.full(n, -1), np.full(n, -1)
    dom = np.full(n_teams, -1)
    is_league = (m.league_type == "league").to_numpy()
    for x in range(n):
        dom_h[x], dom_a[x] = dom[hid[x]], dom[aid[x]]
        if is_league[x]:
            dom[hid[x]] = dom[aid[x]] = lid[x]
            dom[hid[x]], dom[aid[x]] = lid[x], lid[x]

    out = {"match_id": m.match_id.to_numpy()}
    for k, (hc, ac) in KINDS.items():
        if k not in p["kinds"]:
            continue
        strength = np.zeros(n_leagues)
        yh, ya = m[hc].to_numpy(float), m[ac].to_numpy(float)
        mu_h = np.full(n_leagues, np.log(np.nanmean(yh[early])))
        mu_a = np.full(n_leagues, np.log(np.nanmean(ya[early])))
        mu_n = np.zeros(n_leagues)
        att, dfn = np.zeros(n_teams), np.zeros(n_teams)
        last = np.zeros(n_teams)
        games = np.zeros(n_teams)

        r = {f"{k}_{c}": np.full(n, np.nan) for c in
             ("att_h", "dfn_h", "att_a", "dfn_a", "lam_h", "lam_a", "n_h", "n_a")}
        lgd = np.zeros(n)

        i = 0
        while i < n:
            j = i
            while j < n and t[j] == t[i]:
                j += 1
            d = day[i]
            # 1. снимки до обновления (для всей группы с одним временем)
            for x in range(i, j):
                h, a, l = hid[x], aid[x], lid[x]
                fh, fa = np.exp(-(d - last[h]) / p["tau"]), np.exp(-(d - last[a]) / p["tau"])
                ah, dh, aa, da = att[h] * fh, dfn[h] * fh, att[a] * fa, dfn[a] * fa
                r[f"{k}_att_h"][x], r[f"{k}_dfn_h"][x] = ah, dh
                r[f"{k}_att_a"][x], r[f"{k}_dfn_a"][x] = aa, da
                if p["league_strength"] and dom_h[x] >= 0 and dom_a[x] >= 0 and dom_h[x] != dom_a[x]:
                    lgd[x] = strength[dom_h[x]] - strength[dom_a[x]]
                r[f"{k}_lam_h"][x] = np.exp(mu_h[l] + ah + da + lgd[x])
                r[f"{k}_lam_a"][x] = np.exp(mu_a[l] + aa + dh - lgd[x])
                r[f"{k}_n_h"][x], r[f"{k}_n_a"][x] = games[h], games[a]
            # 2. обновление по результатам группы
            for x in range(i, j):
                if np.isnan(yh[x]) or np.isnan(ya[x]):
                    continue
                h, a, l = hid[x], aid[x], lid[x]
                for q in (h, a):  # затухание применяем один раз за момент времени
                    f = np.exp(-(d - last[q]) / p["tau"])
                    att[q] *= f
                    dfn[q] *= f
                    last[q] = d
                lh, la = r[f"{k}_lam_h"][x], r[f"{k}_lam_a"][x]
                eh = np.clip((yh[x] - lh) / max(lh, 1.0), -p["err_clip"], p["err_clip"])
                ea = np.clip((ya[x] - la) / max(la, 1.0), -p["err_clip"], p["err_clip"])
                lr_h = p["lr_min"] + p["lr_extra"] / (games[h] + 3)
                lr_a = p["lr_min"] + p["lr_extra"] / (games[a] + 3)
                att[h] += lr_h * eh
                dfn[a] += lr_a * eh
                att[a] += lr_a * ea
                dfn[h] += lr_h * ea
                lr_l = max(p["lr_league_min"], 1.0 / (mu_n[l] + 20))
                if p["league_strength"] and dom_h[x] >= 0 and dom_a[x] >= 0 and dom_h[x] != dom_a[x]:
                    step = p["lr_strength"] * 0.5 * (eh - ea)
                    strength[dom_h[x]] = np.clip(strength[dom_h[x]] + step, -1.0, 1.0)
                    strength[dom_a[x]] = np.clip(strength[dom_a[x]] - step, -1.0, 1.0)
                mu_h[l] += lr_l * eh
                mu_a[l] += lr_l * ea
                mu_n[l] += 1
                games[h] += 1
                games[a] += 1
            i = j
        if p["league_strength"]:
            r[f"{k}_lgd"] = lgd
        out.update(r)
    return pd.DataFrame(out)
