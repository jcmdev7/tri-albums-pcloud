"""Suite de tests complète pour la refonte V3 (pCloud, SQLite, EXIF, Géo, Polarsteps, Tri, Web chiffré)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import config_fingerprint, load_config
from src.db import StateDB
from src.exif_vision import analyze_image_bytes, parse_date_from_filename
from src.geo import get_geo_engine
from src.pcloud import FileEntry, PCloudClient
from src.pipeline import PhotoSortPipeline
from src.polarsteps import parse_polarsteps_documents
from src.resolver import build_album_rel_dir, resolve_photo_location
from src.web_export import decrypt_vault_payload, encrypt_vault_payload


def _make_textured_jpeg(
    width: int = 1200,
    height: int = 900,
    seed: int = 1,
    exif_dt: str | None = None,
    gps: tuple[float, float] | None = None,
    camera_make: str | None = "Apple",
    camera_model: str | None = "iPhone 14",
    blur: bool = False,
    dark: bool = False,
) -> bytes:
    """Crée une vraie image JPEG en mémoire avec EXIF/GPS optionnels."""
    rng = np.random.default_rng(seed)
    if dark:
        arr = np.full((height, width, 3), 8, dtype=np.uint8)
    elif blur:
        # Image uniforme presque plate -> variance Laplacien ~0
        grad = np.linspace(110, 140, width, dtype=np.uint8)
        arr = np.tile(grad[None, :, None], (height, 1, 3))
    else:
        # Motif haute fréquence bien net et bien exposé
        base = rng.integers(60, 200, size=(height // 4, width // 4, 3), dtype=np.uint8)
        arr = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)[:height, :width]
        # Ajout de lignes contrastées pour une netteté franche
        arr[::12, :, :] = 30
        arr[:, ::12, :] = 225

    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    if camera_make:
        exif[271] = camera_make
    if camera_model:
        exif[272] = camera_model
    if exif_dt:
        exif[306] = exif_dt
        exif[0x8769] = {36867: exif_dt, 36881: "+00:00"}
    if gps is not None:
        lat, lon = gps
        lat_ref = "N" if lat >= 0 else "S"
        lon_ref = "E" if lon >= 0 else "W"

        def _dms(val: float):
            v = abs(val)
            d = int(v)
            m = int((v - d) * 60)
            s = round(((v - d) * 60 - m) * 60, 4)
            return (float(d), float(m), float(s))

        exif[0x8825] = {1: lat_ref, 2: _dms(lat), 3: lon_ref, 4: _dms(lon)}

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif.tobytes())
    return buf.getvalue()


class FakePCloud:
    """Simulation fidèle en mémoire de PCloudClient pour tester le pipeline complet."""

    def __init__(self, source_files: list[tuple[FileEntry, bytes]], polar_docs: list[tuple[FileEntry, bytes]]):
        self.source_files = {e.fileid: (e, b) for e, b in source_files}
        self.polar_docs = {e.fileid: (e, b) for e, b in polar_docs}
        self.storage: dict[tuple[str, str], bytes] = {}
        self.folders: dict[str, int] = {"/": 0}
        self.next_folder_id = 100
        self.next_file_id = 50000
        self.copied_files: dict[int, dict] = {}
        self.reset_calls: list[str] = []

    def walk_files(self, folder_path: str):
        prefix = folder_path.rstrip("/") + "/"
        if folder_path.startswith("/_Tri_Polarsteps_Bot/polarsteps"):
            for e, _ in self.polar_docs.values():
                if e.path.startswith(prefix):
                    yield e
            return
        for e, _ in self.source_files.values():
            if e.path.startswith(prefix):
                yield e

    def read_bytes(self, fileid: int) -> bytes:
        if fileid in self.source_files:
            return self.source_files[fileid][1]
        if fileid in self.polar_docs:
            return self.polar_docs[fileid][1]
        raise KeyError(fileid)

    def ensure_folder(self, path: str) -> tuple[str, int]:
        cleaned = "/" + "/".join(p for p in path.strip("/").split("/") if p)
        if cleaned not in self.folders:
            self.next_folder_id += 1
            self.folders[cleaned] = self.next_folder_id
        return cleaned, self.folders[cleaned]

    def reset_albums_folder(self, albums_root: str) -> tuple[str, int]:
        self.reset_calls.append(albums_root)
        self.copied_files.clear()
        return self.ensure_folder(albums_root)

    def upload_bytes(self, content: bytes, folder_path: str, filename: str) -> dict:
        self.storage[(folder_path.rstrip("/"), filename)] = content
        return {"result": 0}

    def download_bytes(self, folder_path: str, filename: str) -> bytes | None:
        return self.storage.get((folder_path.rstrip("/"), filename))

    def copy_file_to(self, source_fileid: int, target_folderid: int, target_name: str) -> dict:
        src_entry, _ = self.source_files[source_fileid]
        self.next_file_id += 1
        dest = {
            "fileid": self.next_file_id,
            "name": target_name,
            "size": src_entry.size,
            "hash": src_entry.hash,
            "folderid": target_folderid,
        }
        self.copied_files[self.next_file_id] = dest
        return dest

    def move_file_to(self, fileid: int, target_folderid: int, target_name: str) -> dict:
        rec = self.copied_files[fileid]
        rec["folderid"] = target_folderid
        rec["name"] = target_name
        return dict(rec)

    def get_or_create_folder_publink(self, folder_path: str) -> str:
        return "PUBLINK_TEST_CODE_123"


class TestGeoAndConfig(unittest.TestCase):
    def test_config_loads_and_protects_sources(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        self.assertEqual(cfg["albums_root"], "/_Tri_Polarsteps_Bot/Albums_V2")
        self.assertEqual(len(config_fingerprint(cfg)), 16)

    def test_reset_guard_refuses_protected_paths(self):
        pc = PCloudClient(token="dummy")
        for forbidden in ("/00 Photos Voyage", "/_Tri_Polarsteps_Bot/Albums", "/_Tri_Polarsteps_Bot/polarsteps_main", "/_Tri_Polarsteps_Bot/_bot"):
            with self.assertRaises(ValueError):
                pc.reset_albums_folder(forbidden)

    def test_download_bytes_returns_none_on_pcloud_2055(self):
        from src.pcloud import PCloudError
        pc = PCloudClient(token="dummy")
        pc.call = lambda *args, **kwargs: (_ for _ in ()).throw(PCloudError(2055, "File or folder not found."))
        self.assertIsNone(pc.download_bytes("/_Tri_Polarsteps_Bot/_bot", "state_v3.sqlite.gz"))

    def test_geocoder_special_cases(self):
        geo = get_geo_engine()
        # France & Norvège (ISO_A2 == -99 dans Natural Earth 110m -> doit marcher via ISO_A2_EH !)
        self.assertEqual(geo.country_from_coords(48.8566, 2.3522).code, "FR")
        self.assertEqual(geo.country_from_coords(59.9139, 10.7522).code, "NO")
        # Singapour (micro-État)
        self.assertEqual(geo.country_from_coords(1.3521, 103.8198).code, "SG")
        # Fidji / Taveuni (antiméridien)
        self.assertEqual(geo.country_from_coords(-16.83, -179.90).code, "FJ")
        # Japon + ville majeure Tokyo
        jp = geo.country_from_coords(35.6762, 139.6503)
        self.assertEqual(jp.code, "JP")
        city = geo.nearest_city(35.6762, 139.6503, country_code="JP")
        self.assertIsNotNone(city)
        self.assertEqual(city.name, "Tokyo")

    def test_folder_hints(self):
        geo = get_geo_engine()
        c1, p1 = geo.hint_from_folder_path("/00 Photos Voyage/105 SINGAPOUR/IMG_01.jpg")
        self.assertEqual((c1.code, p1), ("SG", "Singapour"))
        c2, p2 = geo.hint_from_folder_path("/00 Photos Voyage/101 Tam Coc (baie D Halong)/DSC001.jpg")
        self.assertEqual(c2.code, "VN")
        c3, p3 = geo.hint_from_folder_path("/00 Photos Voyage/108 BALI/IMG_99.jpg")
        self.assertEqual((c3.code, p3), ("ID", "Bali"))
        c4, _ = geo.hint_from_folder_path("/00 Photos Voyage/00 appareil photo/Nouvelle Zelande/P01.jpg")
        self.assertEqual(c4.code, "NZ")


class TestExifVisionAndCrypto(unittest.TestCase):
    def test_exif_gps_and_quality(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        jpg = _make_textured_jpeg(exif_dt="2020:01:15 10:20:30", gps=(21.0285, 105.8542))
        res = analyze_image_bytes(jpg, "IMG_1001.jpg", None, cfg["filters"])
        self.assertIsNone(res.tech_reject)
        self.assertEqual(res.taken_source, "exif")
        self.assertTrue(res.taken_at.startswith("2020-01-15T10:20:30"))
        self.assertAlmostEqual(res.gps_lat, 21.0285, places=2)
        self.assertAlmostEqual(res.gps_lon, 105.8542, places=2)
        self.assertIsNotNone(res.phash)
        self.assertGreater(res.quality_score, 30.0)

    def test_rejects_blur_and_dark_and_screenshot(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        blur_jpg = _make_textured_jpeg(blur=True)
        self.assertEqual(analyze_image_bytes(blur_jpg, "IMG_1.jpg", None, cfg["filters"]).tech_reject, "flou")
        dark_jpg = _make_textured_jpeg(dark=True)
        self.assertEqual(analyze_image_bytes(dark_jpg, "IMG_2.jpg", None, cfg["filters"]).tech_reject, "exposition")
        shot_jpg = _make_textured_jpeg(camera_make=None, camera_model=None)
        self.assertEqual(analyze_image_bytes(shot_jpg, "Screenshot_20230501.png", None, cfg["filters"]).tech_reject, "capture_ecran")

    def test_filename_date_parsing(self):
        dt, prec = parse_date_from_filename("IMG_20230412_091530.jpg")
        self.assertEqual(prec, "second")
        self.assertEqual(dt.strftime("%Y-%m-%d %H:%M:%S"), "2023-04-12 09:15:30")

    def test_vault_aes_gcm_roundtrip(self):
        payload = {"publink_code": "XYZ123", "photos": [[1, "2020-01-15 10:00:00", 0, 0, 0, 21.03, 105.85, 82.5, "Viêt Nam/2020-01 - Hanoi", "2020-01-15_100000_0001.jpg"]]}
        enc = encrypt_vault_payload(payload, "MonSecretSolide!")
        self.assertEqual(enc["alg"], "AES-256-GCM")
        self.assertNotIn("XYZ123", json.dumps(enc))
        dec = decrypt_vault_payload(enc, "MonSecretSolide!")
        self.assertEqual(dec, payload)
        with self.assertRaises(Exception):
            decrypt_vault_payload(enc, "MauvaisMotDePasse")


class TestPolarstepsAndResolver(unittest.TestCase):
    def test_pcloud_upload_date_never_forces_polarsteps(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        trip_json = json.dumps({
            "id": 42,
            "name": "Asie 2020",
            "all_steps": [{
                "id": 1,
                "display_name": "Hanoi",
                "start_time": 1578700800,  # 2020-01-11
                "location": {"lat": 21.0285, "lon": 105.8542, "country_code": "VN"},
            }],
        }).encode("utf-8")
        tl = parse_polarsteps_documents([("/polar/asie/trip.json", trip_json)])
        # Photo avec date d'upload pCloud (NON fiable) -> ne doit PAS être forcée au Viêt Nam
        dec = resolve_photo_location(
            source_path="/00 Photos Voyage/Vrac/DSC0001.jpg",
            taken_at="2020-01-11T12:00:00+00:00",
            taken_source="pcloud",
            gps_lat=None,
            gps_lon=None,
            timeline=tl,
            cfg=cfg,
        )
        self.assertIsNone(dec.country_name)
        self.assertEqual(dec.source, "unknown")
        self.assertEqual(build_album_rel_dir(dec.country_name, dec.city_name, dec.step_name, None, "pcloud"), "_A_verifier/Sans_date")

    def test_polarsteps_deduplicates_same_day_same_step(self):
        trip_json = json.dumps({
            "id": 99,
            "name": "Un tour d'Asie et +",
            "all_steps": [
                {"id": 1, "display_name": "Nong Prue Subdistrict", "start_time": 1675746000, "location": {"lat": 13.69, "lon": 100.75, "country_code": "TH"}},
                {"id": 2, "display_name": "Nong Prue Subdistrict", "start_time": 1675760400, "location": {"lat": 13.69, "lon": 100.75, "country_code": "TH"}},
            ],
        }).encode("utf-8")
        tl = parse_polarsteps_documents([("/polar/asie/trip.json", trip_json)])
        self.assertEqual(len(tl.steps), 1)
        self.assertEqual(tl.steps[0].name, "Nong Prue Subdistrict")


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_pipeline_with_resume_and_idempotence(self):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        cfg["runtime"]["flush_every_files"] = 2

        trip_json = json.dumps({
            "id": 101,
            "name": "Tour Asie",
            "all_steps": [
                {
                    "id": 1,
                    "display_name": "Hanoi",
                    "start_time": 1578700800,  # 2020-01-11T00:00:00Z
                    "location": {"lat": 21.0285, "lon": 105.8542, "country_code": "VN"},
                },
                {
                    "id": 2,
                    "display_name": "Kyoto",
                    "start_time": 1681257600,  # 2023-04-12T00:00:00Z
                    "location": {"lat": 35.0116, "lon": 135.7681, "country_code": "JP"},
                },
            ],
        }).encode("utf-8")
        locs_json = json.dumps({
            "locations": [
                {"lat": 21.0285, "lon": 105.8542, "time": 1578740400},  # 2020-01-11T11:00:00Z
                {"lat": 35.0116, "lon": 135.7681, "time": 1681290000},  # 2023-04-12T09:00:00Z
            ]
        }).encode("utf-8")

        img_hanoi_1 = _make_textured_jpeg(seed=10, exif_dt="2020:01:11 11:15:00")
        img_hanoi_burst = _make_textured_jpeg(seed=10, exif_dt="2020:01:11 11:15:02")  # même scène 2s après -> rafale
        img_kyoto = _make_textured_jpeg(seed=20, exif_dt="2023:04:12 09:05:00", gps=(35.0116, 135.7681))
        img_sg_folder = _make_textured_jpeg(seed=30)  # appareil photo sans GPS ni date, dans dossier Singapour
        img_blur = _make_textured_jpeg(blur=True)
        img_unknown = _make_textured_jpeg(seed=40)

        source_files = [
            (FileEntry(1, "IMG_1.jpg", "/00 Photos Voyage/Vrac/IMG_1.jpg", len(img_hanoi_1), "image/jpeg", "", "", 18446744073709551615), img_hanoi_1),
            (FileEntry(2, "IMG_1_copy.jpg", "/00 Photos Voyage/Vrac/IMG_1_copy.jpg", len(img_hanoi_1), "image/jpeg", "", "", 18446744073709551615), img_hanoi_1),  # doublon exact uint64 max
            (FileEntry(3, "IMG_2.jpg", "/00 Photos Voyage/Vrac/IMG_2.jpg", len(img_hanoi_burst), "image/jpeg", "", "", 1002), img_hanoi_burst),  # rafale
            (FileEntry(4, "IMG_3.jpg", "/00 Photos Voyage/Vrac/IMG_3.jpg", len(img_kyoto), "image/jpeg", "", "", 1003), img_kyoto),
            (FileEntry(5, "DSC_5.jpg", "/00 Photos Voyage/105 SINGAPOUR/DSC_5.jpg", len(img_sg_folder), "image/jpeg", "", "", 1004), img_sg_folder),
            (FileEntry(6, "BLUR.jpg", "/00 Photos Voyage/Vrac/BLUR.jpg", len(img_blur), "image/jpeg", "", "", 1005), img_blur),
            (FileEntry(7, "MYSTERE.jpg", "/00 Photos Voyage/Vrac/MYSTERE.jpg", len(img_unknown), "image/jpeg", "", "", 1006), img_unknown),
        ]
        polar_docs = [
            (FileEntry(901, "trip.json", "/_Tri_Polarsteps_Bot/polarsteps_main/asie/trip.json", len(trip_json), "application/json", "", "", 9001), trip_json),
            (FileEntry(902, "locations.json", "/_Tri_Polarsteps_Bot/polarsteps_main/asie/locations.json", len(locs_json), "application/json", "", "", 9002), locs_json),
        ]

        pc = FakePCloud(source_files, polar_docs)
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            dash_dir = Path(tmp) / "dashboard"

            # Run 1 complet
            bot1 = PhotoSortPipeline(cfg=cfg, pc=pc, docs_dir=docs_dir, dashboard_dir=dash_dir)
            try:
                bot1.run()
            finally:
                bot1.close()

            self.assertEqual(pc.reset_calls, ["/_Tri_Polarsteps_Bot/Albums_V2"])
            status = json.loads((docs_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["phase"], "done")
            self.assertEqual(status["totals"]["analysed"], 7)
            # Gardées : 1 Hanoi + 1 Kyoto + 1 Singapour + 1 Mystère (_A_verifier) = 4
            # Rejetées : 1 floue + 1 doublon exact + 1 rafale = 3
            self.assertEqual(status["totals"]["kept"], 4)
            self.assertEqual(status["totals"]["copied"], 4)
            self.assertTrue(status["vault_ready"])

            # Vérifier le code d'accès écrit sur pCloud et le déchiffrement du coffre web
            note = pc.download_bytes("/_Tri_Polarsteps_Bot/_bot", "code_acces_web.txt").decode("utf-8")
            access_code = [line.strip() for line in note.splitlines() if line.strip().startswith("VOYAGE-")][0]
            vault_enc = json.loads((docs_dir / "vault.enc.json").read_text(encoding="utf-8"))
            vault = decrypt_vault_payload(vault_enc, access_code)
            self.assertEqual(vault["publink_code"], "PUBLINK_TEST_CODE_123")
            self.assertEqual(len(vault["photos"]), 4)
            self.assertEqual(len(vault["steps"]), 2)
            self.assertEqual(len(vault["trace"]), 2)
            countries_in_vault = set(vault["dict"]["countries"])
            self.assertIn("Viêt Nam", countries_in_vault)
            self.assertIn("Japon", countries_in_vault)
            self.assertIn("Singapour", countries_in_vault)
            self.assertIn("_A_verifier", countries_in_vault)

            # Run 2 : recharge depuis SQLite gzippé sur pCloud -> idempotence stricte (0 nouveau reset, 0 nouvelle copie)
            copied_count_before = len(pc.copied_files)
            bot2 = PhotoSortPipeline(cfg=cfg, pc=pc, docs_dir=docs_dir, dashboard_dir=dash_dir)
            try:
                bot2.run()
            finally:
                bot2.close()
            self.assertEqual(len(pc.reset_calls), 1)
            self.assertEqual(len(pc.copied_files), copied_count_before)


class TestReclassifyIntelligence(unittest.TestCase):
    def test_reclassify_recovers_by_consensus_step_camera_and_visual_phash(self):
        from src.reclassify import analyze_and_reclassify
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")

        trip_json = json.dumps({
            "id": 200,
            "name": "Indonésie",
            "all_steps": [{
                "id": 10,
                "display_name": "Kelimutu",
                "start_time": 1680000000,
                "location": {"lat": -8.7667, "lon": 121.8167, "country_code": "ID"},
            }],
        }).encode("utf-8")
        tl = parse_polarsteps_documents([("/polar/id/trip.json", trip_json)])

        with tempfile.TemporaryDirectory() as tmp:
            db = StateDB(Path(tmp) / "test.sqlite")
            try:
                def ins(fid, path, **kw):
                    rec = {
                        "fileid": fid, "path": path, "name": path.rsplit("/", 1)[-1],
                        "size": 1000, "hash": str(fid * 10), "width": 1200, "height": 900,
                        "pcloud_created": "", "taken_at": None, "taken_source": "unknown",
                        "taken_precision": "unknown", "gps_lat": None, "gps_lon": None,
                        "camera": None, "phash": None, "sharpness": 100.0, "brightness": 120.0,
                        "clipped_ratio": 0.01, "megapixels": 1.08, "is_screenshot": 0, "is_document": 0,
                        "quality_score": 70.0, "tech_reject": None,
                        "country_code": None, "country_name": None, "city_name": None,
                        "step_name": None, "trip_name": None, "loc_source": "unknown",
                        "loc_confidence": "low", "loc_lat": None, "loc_lon": None,
                    }
                    rec.update(kw)
                    db.upsert_photo_scan(rec)
                    db.mark_kept(fid, "_A_verifier/Sans_date" if not rec["country_name"] else f"{rec['country_name']}/2023-03", rec["name"])
                    db.mark_copied(fid, 1000 + fid, rec["name"], str(fid * 10), 1000)

                # 3 photos prouvées dans le dossier "50 Excursion Bateau" -> consensus Indonésie
                for i in (1, 2, 3):
                    ins(i, f"/00 Photos Voyage/50 Excursion Bateau/P{i}.jpg",
                        country_code="ID", country_name="Indonésie", city_name="Labuan Bajo",
                        loc_source="exif_gps", gps_lat=-8.496, gps_lon=119.887,
                        taken_at="2023-04-01T10:00:00+00:00", taken_source="exif",
                        camera="Sony A7", phash="000000000000ffff")

                # Cas A : photo sans GPS ni date dans le même dossier "50 Excursion Bateau" -> folder_consensus
                ins(10, "/00 Photos Voyage/50 Excursion Bateau/WhatsApp_10.jpg")
                # Cas B : dossier nommé avec étape Polarsteps "Kelimutu" -> folder_polarsteps_step (ou alias)
                ins(11, "/00 Photos Voyage/77 Lever soleil Kelimutu/DSC11.jpg")
                # Cas C : même appareil photo 30 min après P1 -> camera_session
                ins(12, "/00 Photos Voyage/Vrac/DSC12.jpg",
                    camera="Sony A7", taken_at="2023-04-01T10:30:00+00:00", taken_source="exif")
                # Cas D : photo jumelle WhatsApp sans EXIF mais phash à distance 1 de P1 -> visual_phash_match
                ins(13, "/00 Photos Voyage/Vrac/WA_13.jpg", phash="000000000000fffe")
                # Cas E : photo vraiment orpheline -> reste dans _A_verifier + apparaît dans le diagnostic
                ins(14, "/00 Photos Voyage/00 Photos V appareil /ORPHELINE.jpg", phash="ffff0000ffff0000")
                db.commit()

                updates, diag, report = analyze_and_reclassify(db, tl)
                by_id = {u["fileid"]: u["row"] for u in updates}

                self.assertEqual(diag["before_count"], 5)
                self.assertEqual(diag["recovered_total"], 4)
                self.assertEqual(diag["remaining_count"], 1)
                self.assertEqual(by_id[10]["country_code"], "ID")
                self.assertEqual(by_id[10]["loc_source"], "folder_consensus")
                self.assertEqual(by_id[11]["country_code"], "ID")
                self.assertEqual(by_id[12]["country_code"], "ID")
                self.assertEqual(by_id[12]["loc_source"], "camera_session")
                self.assertEqual(by_id[13]["country_code"], "ID")
                self.assertEqual(by_id[13]["loc_source"], "visual_phash_match")
                self.assertIn("00 Photos V appareil", report)
            finally:
                db.close()

    def test_rx10_visual_clip_session_and_clock_offset(self):
        from src.rx10_visual import solve_orphans_visually
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")

        trip_json = json.dumps({
            "id": 300,
            "name": "Japon 2023",
            "all_steps": [{
                "id": 30,
                "display_name": "Kyoto",
                "start_time": 1681257600,  # 2023-04-12
                "location": {"lat": 35.0116, "lon": 135.7681, "country_code": "JP"},
            }],
        }).encode("utf-8")
        tl = parse_polarsteps_documents([("/polar/jp/trip.json", trip_json)])

        with tempfile.TemporaryDirectory() as tmp:
            db = StateDB(Path(tmp) / "rx10.sqlite")
            try:
                def ins(fid, path, **kw):
                    rec = {
                        "fileid": fid, "path": path, "name": path.rsplit("/", 1)[-1],
                        "size": 1000, "hash": str(fid * 10), "width": 1200, "height": 900,
                        "pcloud_created": "", "taken_at": None, "taken_source": "unknown",
                        "taken_precision": "unknown", "gps_lat": None, "gps_lon": None,
                        "camera": None, "phash": None, "sharpness": 100.0, "brightness": 120.0,
                        "clipped_ratio": 0.01, "megapixels": 1.08, "is_screenshot": 0, "is_document": 0,
                        "quality_score": 80.0, "tech_reject": None,
                        "country_code": None, "country_name": None, "city_name": None,
                        "step_name": None, "trip_name": None, "loc_source": "unknown",
                        "loc_confidence": "low", "loc_lat": None, "loc_lon": None,
                    }
                    rec.update(kw)
                    db.upsert_photo_scan(rec)
                    db.mark_kept(fid, "_A_verifier/2017-01" if not rec["country_name"] else f"{rec['country_name']}/2023-04 - Kyoto", rec["name"])
                    db.mark_copied(fid, 2000 + fid, rec["name"], str(fid * 10), 1000)

                # Photos de référence géolocalisées au Japon (2023-04-12) et au Cambodge (2023-03-01)
                for i in range(1, 5):
                    ins(i, f"/00 Photos Voyage/Japon/JP_{i}.jpg",
                        country_code="JP", country_name="Japon", city_name="Kyoto", step_name="Kyoto",
                        loc_source="exif_gps", gps_lat=35.0116, gps_lon=135.7681,
                        taken_at=f"2023-04-12T10:0{i}:00+00:00", taken_source="exif", camera="iPhone")
                for i in range(5, 9):
                    ins(i, f"/00 Photos Voyage/Cambodge/KH_{i}.jpg",
                        country_code="KH", country_name="Cambodge", city_name="Siem Reap", step_name="Siem Reap",
                        loc_source="exif_gps", gps_lat=13.3633, gps_lon=103.8564,
                        taken_at=f"2023-03-01T10:0{i}:00+00:00", taken_source="exif", camera="iPhone")

                # Session 1 RX10 : 8 photos bloquées en 2017-01-18 qui ressemblent visuellement à Kyoto !
                for i in range(101, 109):
                    ins(i, f"/00 Photos Voyage/00 appareil photo/DCIM1/100MSDCF/DSC0{i}.JPG",
                        taken_at=f"2017-01-18T10:{i - 100:02d}:00+00:00", taken_source="exif", camera="SONY DSC-RX10M4")

                # Session 2 RX10 (5h plus tard) : 4 photos totalement ambiguës (vecteur orthogonal -> doit rester A_verifier si pas d'offset, ou via offset si validé)
                db.commit()

                # Faux fetcher et faux embedder déterministes (vecteur [1,0,0] = Kyoto, [0,1,0] = Cambodge)
                def fake_thumbs(rows_to_dl, out_dir):
                    m = {}
                    for r in rows_to_dl:
                        p = out_dir / f"{r['fileid']}.jpg"
                        p.write_bytes(b"fake")
                        m[int(r["fileid"])] = p
                    return m

                def fake_embed(paths):
                    vecs = []
                    for p in paths:
                        fid = int(p.stem)
                        if fid in range(1, 5) or fid in range(101, 109):
                            v = np.array([0.98, 0.05, 0.19], dtype=np.float32)
                        else:
                            v = np.array([0.05, 0.98, 0.19], dtype=np.float32)
                        vecs.append(v / np.linalg.norm(v))
                    return np.vstack(vecs)

                updates, summary, report = solve_orphans_visually(
                    db, tl, cfg, pcloud_host="https://eapi.pcloud.com", publink_code="TEST",
                    embedder=fake_embed, thumb_fetcher=fake_thumbs,
                )
                self.assertEqual(summary["orphans_before"], 8)
                self.assertEqual(summary["recovered"], 8)
                self.assertEqual(summary["remaining"], 0)
                self.assertIsNotNone(summary["global_offset_days"])
                for u in updates:
                    self.assertEqual(u["row"]["country_code"], "JP")
                    self.assertTrue(u["new_dir"].startswith("Japon/2023-04"))
                self.assertIn("Session #01", report)
            finally:
                db.close()


class TestBookBuilderPro(unittest.TestCase):
    def test_best_of_selection_and_pdf_generation(self):
        from src.book_builder import build_books_for_countries, select_best_photos_for_country

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = StateDB(tmp_path / "books.sqlite")
            try:
                db.set_meta("pcloud_publink_code", "PUB_BOOK_TEST")
                rows_source = []
                img_files = {}
                for i in range(1, 15):
                    city = "Kyoto" if i <= 8 else "Tokyo"
                    lat, lon = (35.0116, 135.7681) if city == "Kyoto" else (35.6762, 139.6503)
                    day = f"2023-04-{10 + (i % 5):02d}"
                    jpg = _make_textured_jpeg(width=1200 if i % 3 else 900, height=900 if i % 3 else 1200, seed=500 + i)
                    entry = FileEntry(i, f"JP_{i}.jpg", f"/00 Photos Voyage/Japon/JP_{i}.jpg", len(jpg), "image/jpeg", "", "", 5000 + i)
                    rows_source.append((entry, jpg))
                    p = tmp_path / f"img_{i}.jpg"
                    p.write_bytes(jpg)
                    img_files[i] = p

                    db.upsert_photo_scan({
                        "fileid": i, "path": entry.path, "name": entry.name,
                        "size": len(jpg), "hash": str(5000 + i), "width": 1200 if i % 3 else 900, "height": 900 if i % 3 else 1200,
                        "pcloud_created": "", "taken_at": f"{day}T10:{i:02d}:00+00:00", "taken_source": "exif",
                        "taken_precision": "second", "gps_lat": lat, "gps_lon": lon,
                        "camera": "iPhone", "phash": f"{i:016x}", "sharpness": 120.0, "brightness": 125.0,
                        "clipped_ratio": 0.01, "megapixels": 1.08, "is_screenshot": 0, "is_document": 0,
                        "quality_score": 60.0 + i, "tech_reject": None,
                        "country_code": "JP", "country_name": "Japon", "city_name": city,
                        "step_name": city, "trip_name": "Japon", "loc_source": "exif_gps",
                        "loc_confidence": "high", "loc_lat": lat, "loc_lon": lon,
                    })
                    db.mark_kept(i, f"Japon/2023-04 - {city}", f"{day}_{i:04d}.jpg")
                    db.mark_copied(i, 50000 + i, f"{day}_{i:04d}.jpg", str(5000 + i), len(jpg))
                db.commit()

                # Sélection Best-of équilibrée (demande 10 sur 14 -> doit représenter Kyoto ET Tokyo)
                all_jp = [dict(r) for r in db.copied_photos()]
                sel = select_best_photos_for_country(all_jp, target_count=10)
                self.assertEqual(len(sel), 10)
                cities_sel = {r["city_name"] for r in sel}
                self.assertEqual(cities_sel, {"Kyoto", "Tokyo"})

                # FakePCloud étendu pour supporter copy_file_to depuis dest_fileid
                pc = FakePCloud(rows_source, [])
                for i, (e, jpg) in enumerate(rows_source, start=1):
                    pc.source_files[50000 + i] = (e, jpg)

                res = build_books_for_countries(
                    db=db,
                    pc=pc,
                    pcloud_host="https://eapi.pcloud.com",
                    target_per_country=10,
                    only_country="  japon ",
                    image_fetcher=lambda rows_in, out_dir: {int(r["fileid"]): img_files[int(r["fileid"])] for r in rows_in},
                    offline_map=True,
                )
                self.assertEqual(len(res), 1)
                self.assertEqual(res[0]["country"], "Japon")
                self.assertEqual(res[0]["selected"], 10)
                self.assertEqual(res[0]["copied_bestof"], 10)
                self.assertGreaterEqual(res[0]["pdf_pages"], 5)

                pdf_bytes = pc.download_bytes("/_Tri_Polarsteps_Bot/Livres_Photo_Pro/Japon", "Japon_Livre_Photo.pdf")
                self.assertIsNotNone(pdf_bytes)
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                self.assertGreater(len(pdf_bytes), 20_000)
            finally:
                db.close()

    def test_ai_curator_filters_boring_photos_and_keeps_diverse_winners(self):
        from src.ai_curator import curate_country_photos_ai

        rows = []
        for i in range(1, 13):
            rows.append({
                "fileid": i, "dest_fileid": 9000 + i, "kept": 1,
                "country_code": "JP", "country_name": "Japon", "city_name": "Kyoto",
                "taken_at": f"2023-04-12T10:{i:02d}:00+00:00", "taken_source": "exif",
                "quality_score": 70.0, "megapixels": 12.0,
            })

        def fake_thumbs(pool, out_dir):
            m = {}
            for r in pool:
                p = out_dir / f"{r['fileid']}.jpg"
                p.write_bytes(b"jpg")
                m[int(r["fileid"])] = p
            return m

        # 1..4 = belles photos uniques (proches du vecteur positif [1, 0, ...]),
        # 5..8 = photos ennuyeuses/panneaux (proches du vecteur négatif [0, 1, ...]),
        # 9..12 = doublons sémantiques quasi-identiques à photo 1
        def fake_img_emb(paths):
            vecs = []
            for p in paths:
                fid = int(p.stem)
                if fid in (1, 2, 3, 4):
                    v = np.zeros(8, dtype=np.float32)
                    v[0] = 0.85
                    v[fid] = 0.52  # chaque photo 1..4 a sa propre scène distincte
                elif fid in (5, 6, 7, 8):
                    v = np.array([0.05, 0.99, 0, 0, 0, 0, 0, 0], dtype=np.float32)
                else:
                    v = np.array([0.85, 0.52, 0, 0, 0, 0, 0, 0], dtype=np.float32)  # quasi-identique à fid=1
                vecs.append(v / np.linalg.norm(v))
            return np.vstack(vecs)

        def fake_txt_emb(texts):
            is_pos = any("breathtaking" in t for t in texts)
            v = np.array([1.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=np.float32) if is_pos else np.array([0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
            return np.tile(v, (len(texts), 1))

        chosen = curate_country_photos_ai(
            rows,
            target_count=4,
            image_embedder=fake_img_emb,
            text_embedder=fake_txt_emb,
            thumb_fetcher=fake_thumbs,
        )
        chosen_ids = {int(r["fileid"]) for r in chosen}
        self.assertEqual(chosen_ids, {1, 2, 3, 4})

    def test_highlights_7_july_and_favorites_are_guaranteed(self):
        from src.ai_curator import curate_country_photos_ai

        rows = []
        # 10 photos d'un jour normal (10 juillet) + 6 photos du 7 juillet (Anniversaire)
        for i in range(1, 11):
            rows.append({
                "fileid": i, "dest_fileid": 7000 + i, "dest_name": f"2023-07-10_{i:04d}.jpg",
                "kept": 1, "country_code": "ID", "country_name": "Indonésie", "city_name": "Ubud",
                "taken_at": f"2023-07-10T10:{i:02d}:00+00:00", "taken_source": "exif",
                "quality_score": 90.0, "megapixels": 12.0,
            })
        for i in range(11, 17):
            rows.append({
                "fileid": i, "dest_fileid": 7000 + i, "dest_name": f"2023-07-07_{i:04d}.jpg",
                "kept": 1, "country_code": "ID", "country_name": "Indonésie", "city_name": "Ubud",
                "taken_at": f"2023-07-07T18:{i:02d}:00+00:00", "taken_source": "exif",
                "quality_score": 55.0, "megapixels": 12.0,
            })

        highlights = [{"date": "07-07", "title": "Anniversaire de mon fils", "min_photos": 6}]
        chosen = curate_country_photos_ai(
            rows,
            target_count=10,
            highlights=highlights,
            favorite_names={"2023-07-10_0003.jpg"},
        )
        chosen_ids = {int(r["fileid"]) for r in chosen}
        # Toutes les 6 photos du 7 juillet sont garanties + le favori #3
        for bday_id in range(11, 17):
            self.assertIn(bday_id, chosen_ids)
        self.assertIn(3, chosen_ids)
        fav_row = next(r for r in chosen if int(r["fileid"]) == 3)
        self.assertTrue(fav_row.get("is_favorite"))

    def test_face_indexer_clusters_and_exports_to_vault(self):
        from src.face_indexer import _encode_embedding, index_faces_in_db
        from src.web_export import build_vault_payload

        with tempfile.TemporaryDirectory() as tmp:
            db = StateDB(Path(tmp) / "faces.sqlite")
            try:
                db.set_meta("pcloud_publink_code", "PUB_FACES")
                for i in range(1, 6):
                    db.upsert_photo_scan({
                        "fileid": i, "path": f"/src/P{i}.jpg", "name": f"P{i}.jpg",
                        "size": 1000, "hash": str(100 + i), "width": 1200, "height": 900,
                        "pcloud_created": "", "taken_at": f"2023-07-07T10:0{i}:00+00:00", "taken_source": "exif",
                        "taken_precision": "second", "gps_lat": -8.5, "gps_lon": 115.2,
                        "camera": "iPhone", "phash": f"{i:016x}", "sharpness": 120.0, "brightness": 120.0,
                        "clipped_ratio": 0.01, "megapixels": 1.08, "is_screenshot": 0, "is_document": 0,
                        "quality_score": 85.0, "tech_reject": None,
                        "country_code": "ID", "country_name": "Indonésie", "city_name": "Ubud",
                        "step_name": "Ubud", "trip_name": "Asie", "loc_source": "exif_gps",
                        "loc_confidence": "high", "loc_lat": -8.5, "loc_lon": 115.2,
                    })
                    db.mark_kept(i, "Indonésie/2023-07", f"P{i}.jpg")
                    db.mark_copied(i, 9000 + i, f"P{i}.jpg", str(100 + i), 1000)
                db.commit()

                # Faux détecteur : Personne A (vecteur [1,0,...]) sur photos 1,2,3 ; Personne B ([0,1,...]) sur 3,4,5
                vec_a = np.zeros(512, dtype=np.float32); vec_a[0] = 1.0
                vec_b = np.zeros(512, dtype=np.float32); vec_b[1] = 1.0

                class FakeDetector:
                    def detect(self, raw: bytes):
                        fid = int(raw.decode())
                        out = []
                        if fid in (9001, 9002, 9003):
                            out.append({"emb": _encode_embedding(vec_a), "score": 0.95, "area": 10000.0, "avatar": "data:image/jpeg;base64,AA=="})
                        if fid in (9003, 9004, 9005):
                            out.append({"emb": _encode_embedding(vec_b), "score": 0.92, "area": 9000.0, "avatar": "data:image/jpeg;base64,BB=="})
                        return out

                stats = index_faces_in_db(
                    db=db,
                    pcloud_host="https://eapi.pcloud.com",
                    publink_code="PUB_FACES",
                    detector=FakeDetector(),
                    image_bytes_fetcher=lambda did: str(did).encode(),
                )
                self.assertEqual(stats["scanned_now"], 5)
                self.assertEqual(stats["people_count"], 2)
                self.assertEqual(stats["tagged_photos"], 5)

                vault = build_vault_payload(db, "https://eapi.pcloud.com", "PUB_FACES")
                self.assertEqual(len(vault["faces"]["people"]), 2)
                self.assertEqual(len(vault["faces"]["photo_people"]["9003"]), 2)

                # Test apprentissage guidé : ajout d'une photo 6 de profil de Personne A (cosinus ~0.43, loupée au 1er passage)
                vec_a_profil = np.zeros(512, dtype=np.float32)
                vec_a_profil[0] = 0.43
                vec_a_profil[99] = 0.90  # profil différent -> trop loin de 0.46 seul, mais rattrapé par l'apprentissage (0.40) !
                db.upsert_face_scan(9006, [{"emb": _encode_embedding(vec_a_profil), "score": 0.88, "area": 6000.0, "avatar": ""}])
                db.commit()

                feedback = {
                    "renames": {"p1": "Célian"},
                    "merges": {},
                    "deleted": [],
                    "customPeople": [],
                    "photoAdds": {},
                    "photoRemoves": {"9002": ["p1"]},  # l'utilisateur retire une mauvaise photo
                }
                stats2 = index_faces_in_db(
                    db=db,
                    pcloud_host="https://eapi.pcloud.com",
                    publink_code="PUB_FACES",
                    recluster_only=True,
                    feedback=feedback,
                )
                self.assertEqual(stats2["scanned_now"], 0)  # mode recluster_only ne re-scanne rien
                vault2 = build_vault_payload(db, "https://eapi.pcloud.com", "PUB_FACES")
                celian = next(p for p in vault2["faces"]["people"] if p["name"] == "Célian")
                # Photo 9006 (profil) a été RETROUVÉE par l'IA, et photo 9002 (retirée) est restée exclue !
                self.assertIn(celian["id"], vault2["faces"]["photo_people"].get("9006", []))
                self.assertNotIn(celian["id"], vault2["faces"]["photo_people"].get("9002", []))
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
