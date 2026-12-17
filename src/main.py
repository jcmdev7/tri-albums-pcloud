"""Point d'entrée du robot (`python -m src.main <commande>`).

Commandes :
  run       lance (ou poursuit) le tri, la sélection et la création des albums
  check     diagnostic : jeton pCloud, dossiers sources, lecture Polarsteps
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

from .pcloud_api import PCloud, PCloudError
from .pipeline import AlbumBot
from .pipeline_v2 import AlbumBotV2

log = logging.getLogger("main")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    host = os.environ.get("PCLOUD_HOST")
    if host:
        cfg["pcloud"]["host"] = host
    return cfg


def build_client(cfg: dict) -> PCloud:
    token = os.environ.get("PCLOUD_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "Variable PCLOUD_TOKEN absente. Voir le README (étape 2) pour l'obtenir."
        )
    return PCloud(token, cfg["pcloud"]["host"])


def command_check(cfg: dict) -> int:
    client = build_client(cfg)
    info = client.userinfo()
    log.info("Connecté à pCloud (%s) : %s", cfg["pcloud"]["host"], info.get("email"))
    for folder in cfg["source_folders"]:
        count = sum(1 for entry in client.walk_files(folder) if entry.is_image)
        log.info("  %s : %d fichier(s) image", folder, count)
    bot = AlbumBot(cfg, client, Path(cfg.get("_out_dir", "dashboard")))
    bot.load_timeline()
    print(bot.timeline.describe())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robot de tri/classement de photos pCloud")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "run_v2", "check"])
    parser.add_argument("--config", default=os.environ.get("CONFIG_PATH", "config.yaml"))
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "dashboard"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    cfg["_out_dir"] = args.out_dir
    try:
        if args.command == "check":
            return command_check(cfg)
        if args.command == "run_v2":
            bot = AlbumBotV2(cfg, build_client(cfg), Path(args.out_dir))
            bot.run()
            return 0
        bot = AlbumBot(cfg, build_client(cfg), Path(args.out_dir))
        bot.run()
        return 0
    except PCloudError as exc:
        log.error("Erreur pCloud : %s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
