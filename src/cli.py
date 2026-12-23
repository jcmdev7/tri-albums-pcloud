"""Point d'entrée CLI unique du robot V3."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .book_pdf_pro import build_books_for_countries_pro as build_books_for_countries
from .config import load_config
from .pcloud import PCloudClient
from .pipeline import PhotoSortPipeline


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robot de tri photos pCloud + Polarsteps (V3)")
    parser.add_argument("command", choices=["run", "status", "build-books"], default="run", nargs="?")
    parser.add_argument("--config", default=os.environ.get("CONFIG_PATH", "config.yaml"))
    parser.add_argument("--docs-dir", default=os.environ.get("DOCS_DIR", "docs"))
    parser.add_argument("--dashboard-dir", default=os.environ.get("DASHBOARD_DIR", "dashboard"))
    parser.add_argument("--country", default="", help="Filtrer sur un seul pays (build-books)")
    parser.add_argument("--photos-per-country", type=int, default=220, help="Nombre max de photos par pays (build-books)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    _setup_logging(args.verbose)
    cfg = load_config(args.config)
    token = os.environ.get("PCLOUD_TOKEN", "").strip()
    host = (os.environ.get("PCLOUD_HOST") or cfg["pcloud"]["host"]).strip()
    pc = PCloudClient(token=token, host=host)

    bot = PhotoSortPipeline(
        cfg=cfg,
        pc=pc,
        docs_dir=Path(args.docs_dir),
        dashboard_dir=Path(args.dashboard_dir),
    )
    try:
        if args.command == "run":
            bot.run()
        elif args.command == "status":
            db = bot.load_or_init_state()
            stats = db.summary_stats()
            print(f"Phase: {db.get_meta('phase')}")
            print(f"Analysées: {stats['analysed']} | Retenues: {stats['kept']} | Copiées: {stats['copied']} | Échecs: {stats['failed']}")
            for c in stats["countries"][:15]:
                print(f"  - {c['name']}: {c['kept']} retenues ({c['copied']} copiées)")
        elif args.command == "build-books":
            db = bot.load_or_init_state()
            res = build_books_for_countries(
                db=db,
                pc=pc,
                pcloud_host=host,
                target_per_country=max(10, int(args.photos_per_country)),
                only_country=args.country.strip() or None,
                highlights=cfg.get("book_highlights"),
                work_dir=cfg["work_dir"],
            )
            for item in res:
                print(
                    f"✅ {item['country']} : {item['selected']}/{item['total_in_country']} photos Best-of "
                    f"| PDF {item['pdf_pages']} pages ({item['pdf_size_mb']} Mo)"
                )
    finally:
        bot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
