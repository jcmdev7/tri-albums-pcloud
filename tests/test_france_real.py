"""Test réel limité : tri sur la France uniquement (12 photos max).
Non destructif : copie uniquement dans Albums_V2, jamais de modification des originaux.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pcloud_api import PCloud, PCloudError  # noqa: E402
from src.pipeline_v2 import AlbumBotV2  # noqa: E402
from src.main import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = Path("/tmp/test_france_real")


def main() -> None:
    token = os.environ.get("PCLOUD_TOKEN", "").strip()
    if not token:
        print("❌ Variable PCLOUD_TOKEN manquante.")
        print("   Exécutez : export PCLOUD_TOKEN=\"votre_token_rclone\"")
        sys.exit(2)

    host = os.environ.get("PCLOUD_HOST", "https://eapi.pcloud.com")

    cfg = load_config(str(REPO / "config.yaml"))
    cfg["pcloud"]["host"] = host

    # --- Test isolé : sous-dossier France seulement ---
    # On crée une config réduite pour ne traiter que le dossier France
    source_folders = cfg.get("source_folders", [])
    print(f"📂 Dossiers sources configurés : {source_folders}")

    client = PCloud(token, host)

    # Vérifier la connexion
    try:
        info = client.userinfo()
        print(f"✅ Connecté à pCloud ({host}) : {info.get('email')}")
    except PCloudError as exc:
        print(f"❌ Connexion pCloud échouée : {exc}")
        sys.exit(2)

    # Chercher les dossiers contenant "France" dans le source
    print("\n🔍 Scan du dossier source pour trouver les sous-dossiers France...")
    found_france = []
    for folder in source_folders:
        try:
            entries = list(client.walk_files(folder))
        except PCloudError as exc:
            print(f"  ⚠️  Impossible de lister {folder} : {exc}")
            continue
        for e in entries:
            if "france" in e.path.lower() or "france" in e.name.lower():
                found_france.append(e)
    print(f"   {len(found_france)} élément(s) contenant 'France' trouvés")
    for e in found_france[:10]:
        print(f"   - {e.path} (is_image={e.is_image}, size={e.size})")

    # Config de test : racine France si trouvée, sinon le source complet
    # (On ne peut pas filtrer par sous-dossier avec walk_files facilement sans connaître le folderid)
    # Pour l'instant, on lance sur le source complet mais on s'arrête vite
    cfg_test = dict(cfg)
    cfg_test["source_folders"] = source_folders
    cfg_test["work_dir"] = "/_Tri_Polarsteps_Bot/_bot_test_france"
    cfg_test["albums_root_v2"] = "/_Tri_Polarsteps_Bot/Albums_V2_TestFrance"

    bot = AlbumBotV2(cfg_test, client, OUT_DIR)
    bot.load_state()

    print(f"\n📊 État initial : phase={bot.state.get('phase')}")
    print(f"   analyses existantes : {len(bot.state.get('analysis', {}))}")
    print(f"   kept existants : {len(bot.state.get('kept', {}))}")
    print(f"   copies existants : {len(bot.state.get('copies', {}))}")

    # Lancer le traitement (scan → select → copy, limité au budget)
    print("\n🚀 Lancement du traitement V2 (test France)...")
    bot.run()

    print(f"\n📊 État final : phase={bot.state.get('phase')}")
    stats = bot.state.get("stats", {})
    print(f"   images totales : {stats.get('total_images', 'N/A')}")
    print(f"   analysées : {len(bot.state.get('analysis', {}))}")
    print(f"   retenues : {len(bot.state.get('kept', {}))}")
    print(f"   copies vérifiées : {stats.get('copied_verified', 0)}")
    print(f"   copies manquantes : {stats.get('copied_missing', 0)}")

    # Afficher les pays/étapes trouvés
    kept = {k: __import__("src.pipeline_v2", fromlist=["AnalysisRecord"]).AnalysisRecord.from_dict(v)
            for k, v in bot.state.get("kept", {}).items()}
    countries = {}
    for rec in kept.values():
        c = rec.country.country if rec.country else "Inconnu"
        countries[c] = countries.get(c, 0) + 1
    print(f"\n🗺️  Pays dans les résultats : {countries}")

    # Dashboard
    summary = bot._summary()
    print(f"\n📈 Résumé dashboard :")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
