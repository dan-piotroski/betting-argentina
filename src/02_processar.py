"""
02_processar.py

Processa toda a cadeia de features a partir dos dados brutos coletados:
  [1] Normaliza statistics (JSONs -> statistics.parquet)
  [2] Gera features por time/evento (pivot + metricas compostas)
  [3] Calcula rolling features por time (janelas 3 e 5, com shift)
  [4] Extrai targets dos incidents (gols, resultado, btts, over/under)
  [5] Monta dataset_modelagem.parquet (rolling + targets)

Uso:
  python src/02_processar.py

Pre-requisito: python src/01_coletar.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
import json
import pandas as pd

BASE_DIR      = Path(__file__).resolve().parents[1]
RAW_SOFA_DIR  = BASE_DIR / "data" / "raw" / "sofascore_batch"
PROC_DIR      = BASE_DIR / "data" / "processed" / "sofascore"
MAP_DIR       = BASE_DIR / "data" / "processed" / "mapping"
FEAT_DIR      = BASE_DIR / "data" / "features"

PROC_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR.mkdir(parents=True, exist_ok=True)

SEP = "=" * 70

FEATURE_KEYS = [
    "ballPossession", "bigChanceCreated", "bigChanceMissed", "bigChanceScored",
    "totalShotsOnGoal", "shotsOnGoal", "shotsOffGoal", "blockedScoringAttempt",
    "totalShotsInsideBox", "totalShotsOutsideBox", "cornerKicks", "fouls",
    "yellowCards", "redCards", "passes", "accuratePasses", "finalThirdEntries",
    "accurateLongBalls", "accurateCross", "duelWonPercent", "groundDuelsPercentage",
    "aerialDuelsPercentage", "totalTackle", "interceptionWon", "ballRecovery",
    "totalClearance", "goalkeeperSaves",
]

DERIVED_KEYS = [
    "shots_on_target_ratio", "big_chance_conversion", "pass_accuracy",
    "cross_per_final_third_entry", "defensive_actions",
]

WINDOWS = [3, 5]

TARGET_COLS = [
    "home_goals", "away_goals", "total_goals", "home_win", "away_win", "draw",
    "btts", "over_0_5", "over_1_5", "over_2_5", "over_3_5",
    "under_0_5", "under_1_5", "under_2_5", "under_3_5", "own_goals_count",
]


# ---------------------------------------------------------------------------
# [1] Normalizar statistics
# ---------------------------------------------------------------------------

def _limpar_valor(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip().replace("%", "").replace(",", ".")
    try:
        return float(s)
    except Exception:
        return v


def normalizar_statistics():
    stats_dir = RAW_SOFA_DIR / "statistics"
    arquivos = sorted(stats_dir.glob("statistics_*.json"))
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum JSON em {stats_dir}\n"
            "Execute: python src/01_coletar.py"
        )

    rows = []
    erros, sem_all = 0, 0
    for path in arquivos:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            event_id = raw.get("event_id")
            stats_data = raw.get("data", {}).get("statistics", [])

            # Verifica se periodo "ALL" existe; avisa se ausente
            periodos = {b.get("period") for b in stats_data}
            if "ALL" not in periodos and stats_data:
                sem_all += 1

            for bloco in stats_data:
                period = bloco.get("period")
                for group in bloco.get("groups", []):
                    group_name = group.get("groupName")
                    for item in group.get("statisticsItems", []):
                        name, key = item.get("name"), item.get("key")
                        hv = item.get("homeValue") if item.get("homeValue") is not None else item.get("home")
                        av = item.get("awayValue") if item.get("awayValue") is not None else item.get("away")
                        rows += [
                            {"event_id": event_id, "period": period, "group_name": group_name,
                             "stat_name": name, "stat_key": key, "team_side": "home",
                             "display_value": item.get("home"), "numeric_value": _limpar_valor(hv)},
                            {"event_id": event_id, "period": period, "group_name": group_name,
                             "stat_name": name, "stat_key": key, "team_side": "away",
                             "display_value": item.get("away"), "numeric_value": _limpar_valor(av)},
                        ]
        except json.JSONDecodeError as e:
            erros += 1
            print(f"  [ERRO JSON] {path.name}: {e}")
        except Exception as e:
            erros += 1
            print(f"  [ERRO] {path.name}: {type(e).__name__}: {e}")

    if erros:
        print(f"  [!] {erros} arquivo(s) com erro — verifique os JSONs acima.")
    if sem_all:
        print(f"  [!] {sem_all} evento(s) sem periodo 'ALL' — serao filtrados em [2/5].")

    df = pd.DataFrame(rows)
    df.to_parquet(PROC_DIR / "statistics.parquet", index=False)
    print(f"  {len(arquivos)} JSONs -> {len(df)} linhas | {df['event_id'].nunique()} eventos")
    return df


# ---------------------------------------------------------------------------
# [2] Features por time/evento
# ---------------------------------------------------------------------------

def _carregar_mappings():
    # Le tanto os mappings regulares quanto os sofascore-only (temporadas 2022/2023)
    arquivos = sorted(
        list(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv")) +
        list(MAP_DIR.glob("mapping_sofascore_only_*.csv")),
        key=lambda p: p.stat().st_mtime,
    )
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum mapping em {MAP_DIR}\n"
            "Execute: python src/01_coletar.py"
        )

    dfs = []
    for path in arquivos:
        try:
            df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
            df = df[df["mapping_status"].isin(["matched", "matched_relaxed", "sofascore_only"])].copy()
            for col in ["sofa_event_id", "odd_match_id", "odd_match_key"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            if "odd_start_time_utc" in df.columns:
                df["odd_start_time_utc"] = pd.to_datetime(df["odd_start_time_utc"], errors="coerce", utc=True)
            dfs.append(df.dropna(subset=["sofa_event_id"]))
        except KeyError as e:
            print(f"  [ERRO] {path.name}: coluna ausente {e} — schema inesperado, arquivo ignorado.")
        except Exception as e:
            print(f"  [ERRO] {path.name}: {type(e).__name__}: {e}")

    combined = pd.concat(dfs, ignore_index=True).drop_duplicates("sofa_event_id", keep="last")
    print(f"  {len(arquivos)} arquivos de mapping | {len(combined)} eventos unicos")
    return combined


# Stats de porcentagem: medias entre periodos (nao podem ser somadas)
_PCT_KEYS = {"ballPossession", "duelWonPercent", "groundDuelsPercentage", "aerialDuelsPercentage"}


def _agregar_periodos_parciais(df_stats):
    """
    Fallback: quando 'ALL' ausente, agrega 1ST_HALF + 2ND_HALF.
    Stats de contagem -> soma; stats de porcentagem -> media.
    """
    events_with_all = set(df_stats[df_stats["period"] == "ALL"]["event_id"].dropna().unique())
    events_sem_all  = set(df_stats["event_id"].dropna().unique()) - events_with_all
    if not events_sem_all:
        return df_stats

    df_partial = df_stats[
        df_stats["event_id"].isin(events_sem_all) &
        df_stats["stat_key"].isin(FEATURE_KEYS) &
        df_stats["period"].notna()
    ].copy()
    df_partial["numeric_value"] = pd.to_numeric(df_partial["numeric_value"], errors="coerce")

    grp = ["event_id", "team_side", "stat_key", "stat_name", "group_name"]
    pct  = df_partial[df_partial["stat_key"].isin(_PCT_KEYS)]
    cnt  = df_partial[~df_partial["stat_key"].isin(_PCT_KEYS)]

    partes = []
    if not pct.empty:
        a = pct.groupby(grp)["numeric_value"].mean().reset_index()
        partes.append(a)
    if not cnt.empty:
        a = cnt.groupby(grp)["numeric_value"].sum().reset_index()
        partes.append(a)

    if not partes:
        return df_stats

    df_agg = pd.concat(partes, ignore_index=True)
    df_agg["period"]        = "ALL"
    df_agg["display_value"] = df_agg["numeric_value"].astype(str)
    print(f"  Fallback periodos parciais: {len(events_sem_all)} eventos sem 'ALL' agregados")
    return pd.concat([df_stats, df_agg], ignore_index=True)


def gerar_features_times(df_stats, df_map):
    # Agrega periodos parciais para eventos que nao possuem o bloco "ALL"
    df_stats = _agregar_periodos_parciais(df_stats)

    df = df_stats[
        (df_stats["period"] == "ALL") & df_stats["stat_key"].isin(FEATURE_KEYS)
    ].copy()
    df["numeric_value"] = pd.to_numeric(df["numeric_value"], errors="coerce")
    df["event_id"] = pd.to_numeric(df["event_id"], errors="coerce")

    base = df.pivot_table(
        index=["event_id", "team_side"], columns="stat_key",
        values="numeric_value", aggfunc="first",
    ).reset_index()
    base.columns.name = None

    for key in FEATURE_KEYS:
        if key not in base.columns:
            base[key] = pd.NA

    base["shots_on_target_ratio"]       = base["shotsOnGoal"] / base["totalShotsOnGoal"]
    base["big_chance_conversion"]       = base["bigChanceScored"] / base["bigChanceCreated"]
    base["pass_accuracy"]               = base["accuratePasses"] / base["passes"]
    base["cross_per_final_third_entry"] = base["accurateCross"] / base["finalThirdEntries"]
    base["defensive_actions"]           = (
        base["totalTackle"].fillna(0) + base["interceptionWon"].fillna(0)
        + base["ballRecovery"].fillna(0) + base["totalClearance"].fillna(0)
    )
    base = base.replace([float("inf"), -float("inf")], pd.NA)

    merged = base.merge(df_map, left_on="event_id", right_on="sofa_event_id", how="left")
    merged = merged[merged["sofa_status"].astype(str).str.lower().eq("finished")].copy()
    merged["start_time_utc"] = merged["odd_start_time_utc"]
    merged["team_id"] = merged.apply(
        lambda r: r.get("sofa_home_id") if r["team_side"] == "home" else r.get("sofa_away_id"), axis=1
    )
    merged["team_name"] = merged.apply(
        lambda r: r.get("sofa_home_team") if r["team_side"] == "home" else r.get("sofa_away_team"), axis=1
    )
    merged["odd_match_id"]  = pd.to_numeric(merged.get("odd_match_id"), errors="coerce")
    merged["odd_match_key"] = pd.to_numeric(merged.get("odd_match_key"), errors="coerce")

    merged.to_parquet(FEAT_DIR / "features_evento_time.parquet", index=False)
    merged.to_csv(FEAT_DIR / "features_evento_time.csv", sep=";", index=False, encoding="utf-8-sig")
    print(f"  {merged.shape[0]} linhas | {merged['event_id'].nunique()} eventos")
    return merged


# ---------------------------------------------------------------------------
# [3] Rolling features
# ---------------------------------------------------------------------------

def gerar_rolling(df_feat):
    cols = [c for c in FEATURE_KEYS + DERIVED_KEYS if c in df_feat.columns]
    df = df_feat.dropna(subset=["event_id", "team_id", "start_time_utc"]).copy()
    df["team_id"] = pd.to_numeric(df["team_id"], errors="coerce")
    # Garante float64 puro em todas as colunas de feature (pd.NA nao e suportado pelo rolling)
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df = df.sort_values(["team_id", "start_time_utc", "event_id"])

    group = df.groupby("team_id", group_keys=False)
    frames = []
    for window in WINDOWS:
        for col in cols:
            shifted = group[col].shift(1)
            g = shifted.groupby(df["team_id"])
            frames.append(g.rolling(window=window, min_periods=1).mean()
                          .reset_index(level=0, drop=True).rename(f"{col}_rolling_mean_{window}"))
            frames.append(g.rolling(window=window, min_periods=2).std()
                          .reset_index(level=0, drop=True).rename(f"{col}_rolling_std_{window}"))
            frames.append(g.rolling(window=window, min_periods=1).count()
                          .reset_index(level=0, drop=True).rename(f"{col}_rolling_count_{window}"))

    df_roll = pd.concat(
        [df.reset_index(drop=True), pd.concat(frames, axis=1).reset_index(drop=True)],
        axis=1,
    )
    df_roll.to_parquet(FEAT_DIR / "rolling_features_time.parquet", index=False)
    print(f"  Shape: {df_roll.shape} | {df_roll['team_id'].nunique()} times")
    return df_roll


# ---------------------------------------------------------------------------
# [4] Targets
# ---------------------------------------------------------------------------

def gerar_targets():
    inc_dir = RAW_SOFA_DIR / "incidents"
    arquivos = sorted(inc_dir.glob("incidents_*.json"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum JSON em {inc_dir}")

    rows = []
    for path in arquivos:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            event_id = raw.get("event_id")
            home_score = away_score = own_goals = 0
            for inc in raw.get("data", {}).get("incidents", []):
                if inc.get("incidentType") != "goal":
                    continue
                is_home = inc.get("isHome")
                own_goal = bool(
                    inc.get("ownGoal") or inc.get("isOwnGoal")
                    or inc.get("incidentClass") == "ownGoal"
                )
                if own_goal:
                    own_goals += 1
                    if is_home is True:
                        away_score += 1
                    elif is_home is False:
                        home_score += 1
                else:
                    if is_home is True:
                        home_score += 1
                    elif is_home is False:
                        away_score += 1
            total = home_score + away_score
            rows.append({
                "event_id": event_id,
                "home_goals": home_score, "away_goals": away_score, "total_goals": total,
                "home_win": int(home_score > away_score),
                "away_win": int(away_score > home_score),
                "draw":     int(home_score == away_score),
                "btts":     int(home_score > 0 and away_score > 0),
                "over_0_5": int(total > 0), "over_1_5": int(total > 1),
                "over_2_5": int(total > 2), "over_3_5": int(total > 3),
                "under_0_5": int(total <= 0), "under_1_5": int(total <= 1),
                "under_2_5": int(total <= 2), "under_3_5": int(total <= 3),
                "own_goals_count": own_goals,
            })
        except Exception as e:
            print(f"  Aviso: {path.name} ({e})")

    df = pd.DataFrame(rows).sort_values("event_id")
    df.to_parquet(FEAT_DIR / "targets.parquet", index=False)
    print(f"  {len(df)} eventos | gols contra: {int(df['own_goals_count'].sum())}")
    return df


# ---------------------------------------------------------------------------
# [5] Dataset de modelagem
# ---------------------------------------------------------------------------

def montar_dataset(df_roll, df_targets):
    df = df_roll.merge(df_targets, on="event_id", how="inner")
    rolling_cols = [c for c in df.columns
                    if "_rolling_mean_" in c or "_rolling_std_" in c or "_rolling_count_" in c]
    base_cols = ["event_id", "odd_match_id", "odd_match_key", "start_time_utc",
                 "team_id", "team_name", "team_side"]
    cols = [c for c in base_cols + rolling_cols + TARGET_COLS if c in df.columns]
    df_model = df[cols].sort_values(["start_time_utc", "event_id", "team_side"]).copy()
    df_model.to_parquet(FEAT_DIR / "dataset_modelagem.parquet", index=False)
    df_model.to_csv(FEAT_DIR / "dataset_modelagem.csv", sep=";", index=False, encoding="utf-8-sig")
    print(f"  Shape: {df_model.shape} | {df_model['event_id'].nunique()} eventos")
    cobertura = round(df_model["odd_match_id"].notna().mean() * 100, 1) if "odd_match_id" in df_model.columns else 0
    print(f"  Cobertura odd_match_id: {cobertura}%")
    return df_model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(SEP)
    print(" 02_PROCESSAR — Feature Engineering + Dataset")
    print(SEP)

    print("\n[1/5] Normalizando statistics...")
    df_stats = normalizar_statistics()

    print("\n[2/5] Gerando features por time/evento...")
    df_map = _carregar_mappings()
    df_feat = gerar_features_times(df_stats, df_map)

    print("\n[3/5] Calculando rolling features (janelas 3 e 5)...")
    df_roll = gerar_rolling(df_feat)

    print("\n[4/5] Gerando targets...")
    df_targets = gerar_targets()

    print("\n[5/5] Montando dataset de modelagem...")
    montar_dataset(df_roll, df_targets)

    print(f"\n{SEP}")
    print(" Arquivos gerados:")
    saidas = [
        (PROC_DIR / "statistics.parquet",           "statistics.parquet"),
        (FEAT_DIR / "features_evento_time.parquet", "features_evento_time.parquet"),
        (FEAT_DIR / "rolling_features_time.parquet","rolling_features_time.parquet"),
        (FEAT_DIR / "targets.parquet",              "targets.parquet"),
        (FEAT_DIR / "dataset_modelagem.parquet",    "dataset_modelagem.parquet"),
    ]
    for path, label in saidas:
        size = f"{path.stat().st_size / 1024:.0f} KB" if path.exists() else "?"
        print(f"   {label:<42} {size}")
    print(f"\n Proximo passo: python src/03_treinar.py")
    print(SEP)


if __name__ == "__main__":
    main()
