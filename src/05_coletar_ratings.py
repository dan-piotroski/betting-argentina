"""
05_coletar_ratings.py

Re-coleta lineups de jogos finalizados para obter ratings por jogador.
O endpoint /api/v1/event/{id}/lineups so inclui o campo statistics.rating
quando o jogo ja terminou. Os lineups coletados antes do jogo estao vazios.

Uso:
  python src\\05_coletar_ratings.py
  python src\\05_coletar_ratings.py --force    # re-coleta mesmo os que ja tem rating
  python src\\05_coletar_ratings.py --limite 100

Pre-requisito: python src\\01_coletar.py (lineups ja coletados)
Proximo passo:  python src\\06_elo_jogadores.py
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from pathlib import Path
from datetime import datetime
import argparse, json, time
import pandas as pd

BASE_DIR     = Path(__file__).resolve().parents[1]
RAW_SOFA_DIR = BASE_DIR / "data" / "raw" / "sofascore_batch"
MAP_DIR      = BASE_DIR / "data" / "processed" / "mapping"
STATE_DIR    = BASE_DIR / "state"

SOFASCORE_AUTH = STATE_DIR / "sofascore_auth.json"
SOFASCORE_HOME = "https://www.sofascore.com/pt"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.browser import criar_contexto, resolver_sessao, fetch_get

SEP = "=" * 70


def _tem_rating(event_id):
    """True se o lineup ja tem dados de rating para pelo menos 1 jogador."""
    path = RAW_SOFA_DIR / "lineups" / f"lineups_{event_id}.json"
    if not path.exists():
        return False
    try:
        raw  = json.loads(path.read_text(encoding="utf-8"))
        data = raw.get("data", {})
        for side in ["home", "away"]:
            for p in data.get(side, {}).get("players", []):
                stats = p.get("statistics", {})
                if stats and "rating" in stats:
                    return True
    except Exception:
        pass
    return False


def _carregar_eventos_finalizados():
    """Retorna lista de sofa_event_id de jogos finalizados com lineup existente."""
    dfs = []
    csvs = sorted(
        list(MAP_DIR.glob("mapping_oddspedia_sofascore_*.csv")) +
        list(MAP_DIR.glob("mapping_sofascore_only_*.csv")),
        key=lambda p: p.stat().st_mtime,
    )
    for csv in csvs:
        try:
            df = pd.read_csv(csv, sep=";", encoding="utf-8-sig")
            df = df[df["mapping_status"].isin(["matched", "matched_relaxed", "sofascore_only"])].copy()
            if "sofa_status" in df.columns:
                df = df[df["sofa_status"].astype(str).str.lower().str.strip() == "finished"]
            df = df.dropna(subset=["sofa_event_id"])
            df["sofa_event_id"] = pd.to_numeric(df["sofa_event_id"], errors="coerce").astype("Int64")
            dfs.append(df[["sofa_event_id"]].dropna())
        except Exception:
            pass

    if not dfs:
        return []
    combined = pd.concat(dfs).drop_duplicates("sofa_event_id")
    return [int(eid) for eid in combined["sofa_event_id"].tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force",   action="store_true",
                        help="Re-coleta mesmo lineups que ja tem rating")
    parser.add_argument("--limite",  type=int, default=None,
                        help="Maximo de eventos a coletar nesta execucao")
    args = parser.parse_args()

    print(SEP)
    print(" 05_COLETAR_RATINGS — Re-fetch de lineups com ratings")
    print(SEP)

    todos = _carregar_eventos_finalizados()
    print(f" Eventos finalizados mapeados: {len(todos)}")

    if args.force:
        pendentes = todos
    else:
        pendentes = [eid for eid in todos if not _tem_rating(eid)]

    print(f" Pendentes (sem rating)      : {len(pendentes)}")

    if args.limite:
        pendentes = pendentes[:args.limite]
        print(f" Limite aplicado             : {args.limite}")

    if not pendentes:
        print("\n Todos os lineups ja tem ratings. Use --force para re-coletar.")
        return

    from playwright.sync_api import sync_playwright
    print(f"\n Abrindo sessao Sofascore...")

    coletados = sem_jogadores = sem_rating = 0

    with sync_playwright() as pw:
        browser, context = criar_contexto(pw, SOFASCORE_AUTH, sofascore=True)
        page = context.new_page()
        page.goto(SOFASCORE_HOME, wait_until="domcontentloaded", timeout=90000)
        resolver_sessao(context, SOFASCORE_AUTH)

        for i, eid in enumerate(pendentes):
            resp = fetch_get(page, f"/api/v1/event/{eid}/lineups", sofascore=True)
            if resp.get("status") != 200:
                sem_jogadores += 1
                time.sleep(0.5)
                continue

            body = resp.get("body", {})
            data = body if isinstance(body, dict) else {}

            # Verifica se tem pelo menos 1 rating
            achou = False
            for side in ["home", "away"]:
                for p in data.get(side, {}).get("players", []):
                    if "rating" in p.get("statistics", {}):
                        achou = True
                        break

            path = RAW_SOFA_DIR / "lineups" / f"lineups_{eid}.json"
            path.write_text(
                json.dumps({"event_id": eid, "endpoint": "lineups",
                            "collected_at": datetime.now().isoformat(), "data": data},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if achou:
                coletados += 1
            else:
                sem_rating += 1

            if (i + 1) % 50 == 0:
                pct = (i + 1) / len(pendentes)
                print(f"  {i+1}/{len(pendentes)} ({pct:.0%}) — com rating: {coletados}  sem rating: {sem_rating}")

            time.sleep(0.6)

        context.storage_state(path=str(SOFASCORE_AUTH))
        browser.close()

    print(f"\n{SEP}")
    print(f" Concluido: {coletados} com rating | {sem_rating} sem rating | {sem_jogadores} erros HTTP")
    print(f" Proximo passo: python src\\06_elo_jogadores.py")
    print(SEP)


if __name__ == "__main__":
    main()
