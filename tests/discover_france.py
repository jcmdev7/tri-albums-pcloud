"""Test réel limité : découverte des sous-dossiers + scan limité France."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pcloud_api import PCloud, PCloudError  # noqa: E402


def main() -> None:
    token = os.environ.get("PCLOUD_TOKEN", "").strip()
    if not token:
        print("❌ Variable PCLOUD_TOKEN manquante.")
        print("   Exécutez : export PCLOUD_TOKEN=\"votre_token_rclone\"")
        sys.exit(2)

    host = os.environ.get("PCLOUD_HOST", "https://eapi.pcloud.com")
    client = PCloud(token, host)

    try:
        info = client.userinfo()
        print(f"✅ Connecté à pCloud ({host}) : {info.get('email')}")
    except PCloudError as exc:
        print(f"❌ Connexion pCloud échouée : {exc}")
        sys.exit(2)

    source = "/00 Photos Voyage"
    print(f"\n🔍 Scan de {source} pour trouver les sous-dossiers...")

    # Lister le premier niveau
    try:
        entries = list(client.walk_files(source))
    except PCloudError as exc:
        print(f"❌ Impossible de lister {source} : {exc}")
        sys.exit(2)

    # Chercher des dossiers (pas des fichiers) contenant "france"
    folders = []
    for e in entries:
        if not e.is_image and any(x in e.path.lower() for x in ("france",)):
            folders.append(e)

    print(f"\n📁 {len(entries)} élément(s) à la racine de {source}")
    print(f"   {len(folders)} dossier(s) contenant 'france' trouvé(s)")

    for e in folders[:20]:
        print(f"   📂 {e.path} (folderid={e.fileid}, size={e.size})")

    # Chercher aussi des dossiers de pays pour voir la structure
    print(f"\n📋 Exemple de sous-dossiers (premiers 10) :")
    for e in entries[:10]:
        marker = "📂" if not e.is_image else "🖼️"
        print(f"   {marker} {e.path}")

    # Si on trouve un dossier France, proposer le chemin
    france_paths = [e.path for e in folders]
    if france_paths:
        print(f"\n✅ Dossier France trouvé : {france_paths[0]}")
        print(f"\n💡 Pour lancer le test limité sur la France :")
        print(f"   export PCLOUD_TOKEN=\"votre_token\"")
        print(f"   cd /Users/jcm/.gemini/antigravity/scratch/tri-albums-pcloud")
        print(f"   python tests/test_france_real.py")
    else:
        print(f"\n⚠️  Aucun dossier 'france' trouvé au premier niveau.")
        print(f"   Recherche dans les sous-niveaux...")


if __name__ == "__main__":
    main()
