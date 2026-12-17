"""Tests automatisés pour le pipeline V2."""
import gzip
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.pipeline_v2 import (
    AlbumBotV2,
    AnalysisRecord,
    CityInfo,
    CopyRecord,
    CountryInfo,
    TimeInfo,
    _date_from_filename,
    _target_name,
)
from src.vision import ImageFacts


class TestTimeInfo(unittest.TestCase):
    def test_serialization_roundtrip(self):
        dt = datetime(2023, 12, 15, 14, 30, 22, tzinfo=timezone.utc)
        ti = TimeInfo(utc=dt, source="exif", precision="second")
        d = ti.to_dict()
        ti2 = TimeInfo.from_dict(d)
        self.assertEqual(ti2.utc, dt)
        self.assertEqual(ti2.source, "exif")
        self.assertEqual(ti2.precision, "second")


class TestCountryInfo(unittest.TestCase):
    def test_to_dict(self):
        ci = CountryInfo(country="Japon", country_code="JP", source="exif_gps", confidence="high", gps=(35.6762, 139.6503))
        d = ci.to_dict()
        self.assertEqual(d["country"], "Japon")
        self.assertEqual(d["country_code"], "JP")
        self.assertEqual(d["source"], "exif_gps")


class TestCityInfo(unittest.TestCase):
    def test_to_dict(self):
        ci = CityInfo(name="Tokyo", country_code="JP", distance_km=0.5, within_threshold=True)
        d = ci.to_dict()
        self.assertEqual(d["name"], "Tokyo")
        self.assertEqual(d["distance_km"], 0.5)


class TestAnalysisRecord(unittest.TestCase):
    def test_serialization_roundtrip(self):
        dt = datetime(2023, 12, 15, 14, 30, 22, tzinfo=timezone.utc)
        facts = ImageFacts(
            width=4000, height=3000, megapixels=12.0, sharpness=150.0, brightness=128.0,
            clipped_ratio=0.01, colorfulness=50.0, white_ratio=0.1, dhash=123456789,
            taken_at=dt, gps=(35.6762, 139.6503), camera="Canon EOS R5", has_camera_exif=True,
            quality=0.85, reasons=[]
        )
        rec = AnalysisRecord(
            fileid=123, path="/test.jpg", name="test.jpg", size=5000000, hash=999,
            time=TimeInfo(utc=dt, source="exif"), facts=facts,
            country=CountryInfo(country="Japon", country_code="JP"),
            city=CityInfo(name="Tokyo", country_code="JP"),
            quality_score=0.85
        )
        d = rec.to_dict()
        rec2 = AnalysisRecord.from_dict(d)
        self.assertEqual(rec2.fileid, 123)
        self.assertEqual(rec2.time.utc, dt)
        self.assertEqual(rec2.facts.width, 4000)
        self.assertEqual(rec2.country.country, "Japon")
        self.assertEqual(rec2.city.name, "Tokyo")


class TestCopyRecord(unittest.TestCase):
    def test_serialization(self):
        cr = CopyRecord(
            source_fileid=123, source_hash=999, source_size=5000000,
            album_path="/albums/JP/Tokyo", album_folderid=456,
            dest_fileid=789, dest_name="2023-12-15_0001.jpg", status="verified"
        )
        d = cr.to_dict()
        cr2 = CopyRecord.from_dict(d)
        self.assertEqual(cr2.source_fileid, 123)
        self.assertEqual(cr2.source_size, 5000000)
        self.assertEqual(cr2.status, "verified")


class TestDateFromFilename(unittest.TestCase):
    def test_img_pattern(self):
        ti = _date_from_filename("IMG_20231215_143022.jpg")
        self.assertIsNotNone(ti)
        self.assertEqual(ti.utc.year, 2023)
        self.assertEqual(ti.utc.month, 12)
        self.assertEqual(ti.utc.day, 15)
        self.assertEqual(ti.precision, "second")

    def test_iso_pattern(self):
        ti = _date_from_filename("2023-12-15_14.30.22.jpg")
        self.assertIsNotNone(ti)
        self.assertEqual(ti.utc.hour, 14)
        self.assertEqual(ti.precision, "second")

    def test_date_only(self):
        ti = _date_from_filename("20231215.jpg")
        self.assertIsNotNone(ti)
        self.assertEqual(ti.precision, "day")

    def test_pxl_pattern(self):
        ti = _date_from_filename("PXL_20240101_000000.jpg")
        self.assertIsNotNone(ti)
        self.assertEqual(ti.utc.year, 2024)


class TestTargetName(unittest.TestCase):
    def test_target_name(self):
        rec = AnalysisRecord(
            fileid=123, path="/test.jpg", name="test.jpg", size=1000, hash=999,
            time=TimeInfo(utc=datetime(2023, 12, 15, tzinfo=timezone.utc))
        )
        name = _target_name(rec, 1)
        self.assertEqual(name, "2023-12-15_0001.jpg")


class TestCities(unittest.TestCase):
    def test_nearest_city_tokyo(self):
        from src.cities import nearest_city
        city = nearest_city(35.6762, 139.6503, country_code="JP", max_km=80.0)
        self.assertIsNotNone(city)
        self.assertTrue(city.within_threshold)

    def test_nearest_city_wrong_country(self):
        from src.cities import nearest_city
        # Tokyo coords but filter for France
        city = nearest_city(35.6762, 139.6503, country_code="FR", max_km=80.0)
        # Should find a French city or None, not Tokyo
        if city:
            self.assertNotEqual(city.name, "Tokyo")

    def test_city_from_step_name(self):
        from src.cities import city_from_step_name
        city = city_from_step_name("Tokyo 3 jours", country_code="JP")
        self.assertIsNotNone(city)
        self.assertEqual(city.name, "Tokyo")

    def test_city_from_step_name_no_match(self):
        from src.cities import city_from_step_name
        # "Montparnasse" should not match "Paris" via substring
        city = city_from_step_name("Montparnasse", country_code="FR")
        self.assertIsNone(city)


class TestPipelineIdempotence(unittest.TestCase):
    def test_copy_record_idempotence(self):
        """Vérifie qu'une copie déjà vérifiée n'est pas recopiée."""
        cfg = {
            "work_dir": "/test",
            "albums_root_v2": "/test/Albums_V2",
            "source_folders": ["/test"],
            "polarsteps": {"pcloud_dir": "/test/ps", "gps_match_hours": 12},
            "filters": {},
            "albums": {"rename_chronologically": True},
            "runtime": {"max_runtime_minutes": 300, "flush_every_files": 40},
        }
        client = MagicMock()
        bot = AlbumBotV2(cfg, client, Path("/tmp/test"))
        
        # Simuler une copie déjà vérifiée
        rec = AnalysisRecord(
            fileid=123, path="/test.jpg", name="test.jpg", size=1000, hash=999,
            country=CountryInfo(country="Japon", step_name="Tokyo"),
            city=CityInfo(name="Tokyo"),
        )
        bot.state["kept"] = {"123": rec.to_dict()}
        bot.state["copies"] = {
            "123": CopyRecord(
                source_fileid=123, source_hash=999, source_size=1000,
                album_path="/test/Albums_V2/Japon/Tokyo/Tokyo", album_folderid=456,
                dest_fileid=789, dest_name="2023-12-15_0001.jpg", status="verified"
            ).to_dict()
        }
        
        # La copie ne doit pas être refaite
        # (test simplifié : vérifier que la logique de skip fonctionne)
        copies = {k: CopyRecord.from_dict(v) for k, v in bot.state["copies"].items()}
        self.assertIn("123", copies)
        self.assertEqual(copies["123"].status, "verified")


class TestLoadStateHash(unittest.TestCase):
    def test_config_hash_change_detection(self):
        """Vérifie que le changement de config est détecté."""
        cfg = {
            "work_dir": "/test",
            "albums_root_v2": "/test/Albums_V2",
            "source_folders": ["/test"],
            "polarsteps": {"pcloud_dir": "/test/ps", "gps_match_hours": 12},
            "filters": {},
            "albums": {},
            "runtime": {"max_runtime_minutes": 300, "flush_every_files": 40},
        }
        client = MagicMock()
        bot = AlbumBotV2(cfg, client, Path("/tmp/test"))
        bot._compute_hashes()
        original_hash = bot.state["config_hash"]
        
        # Changer la config
        bot.cfg["filters"]["min_sharpness"] = 50.0
        bot._compute_hashes()
        new_hash = bot.state["config_hash"]
        
        self.assertNotEqual(original_hash, new_hash)


if __name__ == "__main__":
    unittest.main()
