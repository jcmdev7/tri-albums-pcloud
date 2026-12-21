"""Géocodage hors-ligne exact : polygones Natural Earth (shapely) + GeoNames + indices dossiers.

Gère proprement :
- Les pièges Natural Earth 110m (France/Norvège avec ISO_A2=-99 -> ISO_A2_EH).
- Les micro-États et îles (Singapour, Monaco, Vatican, Malte, Hong Kong, Macao, Maldives).
- L'antiméridien Pacifique (Fidji / Taveuni autour de ±180°).
- Les photos prises sur une plage ou un bateau (repli côtier <= 35 km sur la ville la plus proche).
- La reconnaissance des noms de pays et destinations phares dans les dossiers sources.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

ISO2_FR: dict[str, str] = {
    "AF": "Afghanistan", "AL": "Albanie", "DZ": "Algérie", "AD": "Andorre",
    "AO": "Angola", "AG": "Antigua-et-Barbuda", "AR": "Argentine", "AM": "Arménie",
    "AU": "Australie", "AT": "Autriche", "AZ": "Azerbaïdjan", "BS": "Bahamas",
    "BH": "Bahreïn", "BD": "Bangladesh", "BB": "Barbade", "BY": "Biélorussie",
    "BE": "Belgique", "BZ": "Belize", "BJ": "Bénin", "BT": "Bhoutan",
    "BO": "Bolivie", "BA": "Bosnie-Herzégovine", "BW": "Botswana", "BR": "Brésil",
    "BN": "Brunei", "BG": "Bulgarie", "BF": "Burkina Faso", "BI": "Burundi",
    "KH": "Cambodge", "CM": "Cameroun", "CA": "Canada", "CV": "Cap-Vert",
    "CF": "République centrafricaine", "TD": "Tchad", "CL": "Chili", "CN": "Chine",
    "CO": "Colombie", "KM": "Comores", "CG": "Congo", "CD": "RD Congo",
    "CR": "Costa Rica", "CI": "Côte d'Ivoire", "HR": "Croatie", "CU": "Cuba",
    "CY": "Chypre", "CZ": "Tchéquie", "DK": "Danemark", "DJ": "Djibouti",
    "DM": "Dominique", "DO": "République dominicaine", "EC": "Équateur", "EG": "Égypte",
    "SV": "Salvador", "GQ": "Guinée équatoriale", "ER": "Érythrée", "EE": "Estonie",
    "ET": "Éthiopie", "FJ": "Fidji", "FI": "Finlande", "FR": "France",
    "GA": "Gabon", "GM": "Gambie", "GE": "Géorgie", "DE": "Allemagne",
    "GH": "Ghana", "GR": "Grèce", "GD": "Grenade", "GT": "Guatemala",
    "GN": "Guinée", "GW": "Guinée-Bissau", "GY": "Guyana", "HT": "Haïti",
    "HN": "Honduras", "HU": "Hongrie", "IS": "Islande", "IN": "Inde",
    "ID": "Indonésie", "IR": "Iran", "IQ": "Irak", "IE": "Irlande",
    "IL": "Israël", "IT": "Italie", "JM": "Jamaïque", "JP": "Japon",
    "JO": "Jordanie", "KZ": "Kazakhstan", "KE": "Kenya", "KI": "Kiribati",
    "KP": "Corée du Nord", "KR": "Corée du Sud", "KW": "Koweït", "KG": "Kirghizistan",
    "LA": "Laos", "LV": "Lettonie", "LB": "Liban", "LS": "Lesotho",
    "LR": "Libéria", "LY": "Libye", "LI": "Liechtenstein", "LT": "Lituanie",
    "LU": "Luxembourg", "MK": "Macédoine du Nord", "MG": "Madagascar", "MW": "Malawi",
    "MY": "Malaisie", "MV": "Maldives", "ML": "Mali", "MT": "Malte",
    "MH": "Îles Marshall", "MR": "Mauritanie", "MU": "Maurice", "MX": "Mexique",
    "FM": "Micronésie", "MD": "Moldavie", "MC": "Monaco", "MN": "Mongolie",
    "ME": "Monténégro", "MA": "Maroc", "MZ": "Mozambique", "MM": "Myanmar",
    "NA": "Namibie", "NR": "Nauru", "NP": "Népal", "NL": "Pays-Bas",
    "NZ": "Nouvelle-Zélande", "NI": "Nicaragua", "NE": "Niger", "NG": "Nigeria",
    "NO": "Norvège", "OM": "Oman", "PK": "Pakistan", "PW": "Palaos",
    "PS": "Palestine", "PA": "Panama", "PG": "Papouasie-Nouvelle-Guinée", "PY": "Paraguay",
    "PE": "Pérou", "PH": "Philippines", "PL": "Pologne", "PT": "Portugal",
    "QA": "Qatar", "RO": "Roumanie", "RU": "Russie", "RW": "Rwanda",
    "KN": "Saint-Christophe-et-Niévès", "LC": "Sainte-Lucie", "VC": "Saint-Vincent",
    "WS": "Samoa", "SM": "Saint-Marin", "ST": "Sao Tomé-et-Principe",
    "SA": "Arabie saoudite", "SN": "Sénégal", "RS": "Serbie", "SC": "Seychelles",
    "SL": "Sierra Leone", "SG": "Singapour", "SK": "Slovaquie", "SI": "Slovénie",
    "SB": "Îles Salomon", "SO": "Somalie", "ZA": "Afrique du Sud", "SS": "Soudan du Sud",
    "ES": "Espagne", "LK": "Sri Lanka", "SD": "Soudan", "SR": "Suriname",
    "SZ": "Eswatini", "SE": "Suède", "CH": "Suisse", "SY": "Syrie",
    "TW": "Taïwan", "TJ": "Tadjikistan", "TZ": "Tanzanie", "TH": "Thaïlande",
    "TL": "Timor oriental", "TG": "Togo", "TO": "Tonga", "TT": "Trinité-et-Tobago",
    "TN": "Tunisie", "TR": "Turquie", "TM": "Turkménistan", "TV": "Tuvalu",
    "UG": "Ouganda", "UA": "Ukraine", "AE": "Émirats arabes unis", "GB": "Royaume-Uni",
    "US": "États-Unis", "UY": "Uruguay", "UZ": "Ouzbékistan", "VU": "Vanuatu",
    "VA": "Vatican", "VE": "Venezuela", "VN": "Viêt Nam", "YE": "Yémen",
    "ZM": "Zambie", "ZW": "Zimbabwe", "XK": "Kosovo", "HK": "Hong Kong",
    "MO": "Macao", "PR": "Porto Rico", "GL": "Groenland", "RE": "La Réunion",
    "GP": "Guadeloupe", "MQ": "Martinique", "GF": "Guyane française", "YT": "Mayotte",
    "NC": "Nouvelle-Calédonie", "PF": "Polynésie française", "WF": "Wallis-et-Futuna",
    "CK": "Îles Cook", "NU": "Niue",
}

ADM0_A3_TO_ISO2 = {
    "FRA": "FR", "NOR": "NO", "KOS": "XK", "SOL": "SO", "CYN": "CY",
}

# Alias courants (noms anglais, régions/îles/destinations très fréquentes dans les dossiers)
DESTINATION_ALIASES: dict[str, tuple[str, str | None]] = {
    "thailand": ("TH", None), "thailande": ("TH", None), "bangkok": ("TH", "Bangkok"),
    "chiang mai": ("TH", "Chiang Mai"), "chiang rai": ("TH", "Chiang Rai"),
    "phuket": ("TH", "Phuket"), "krabi": ("TH", "Krabi"), "koh lanta": ("TH", "Ko Lanta"),
    "koh tao": ("TH", "Ko Tao"), "koh samui": ("TH", "Ko Samui"), "sam roi yot": ("TH", "Sam Roi Yot"),
    "pran buri": ("TH", "Pran Buri"), "hua hin": ("TH", "Hua Hin"), "kanchanaburi": ("TH", "Kanchanaburi"),
    "pai": ("TH", "Pai"), "khao sok": ("TH", "Khao Sok"), "phi phi": ("TH", "Ko Phi Phi"),
    "koh phangan": ("TH", "Ko Pha Ngan"), "koh chang": ("TH", "Ko Chang"), "mae sai": ("TH", "Mae Sai"),
    "ayutthaya": ("TH", "Ayutthaya"), "sukhothai": ("TH", "Sukhothai"),
    "vietnam": ("VN", None), "viet nam": ("VN", None), "hanoi": ("VN", "Hanoï"),
    "tam coc": ("VN", "Tam Coc"), "ninh binh": ("VN", "Ninh Binh"), "hoa lu": ("VN", "Hoa Lu"),
    "baie d halong": ("VN", "Baie d'Halong"), "baie halong": ("VN", "Baie d'Halong"), "halong": ("VN", "Baie d'Halong"),
    "sapa": ("VN", "Sa Pa"), "ha giang": ("VN", "Ha Giang"), "hoi an": ("VN", "Hoi An"), "hue": ("VN", "Hué"),
    "da nang": ("VN", "Da Nang"), "phong nha": ("VN", "Phong Nha"), "nha trang": ("VN", "Nha Trang"),
    "dalat": ("VN", "Da Lat"), "mui ne": ("VN", "Mui Ne"), "mekong": ("VN", "Delta du Mékong"),
    "ho chi minh": ("VN", "Hô-Chi-Minh-Ville"), "saigon": ("VN", "Hô-Chi-Minh-Ville"),
    "mai chau": ("VN", "Mai Chau"), "cat ba": ("VN", "Cat Ba"), "phu quoc": ("VN", "Phu Quoc"),
    "singapore": ("SG", "Singapour"), "singapour": ("SG", "Singapour"),
    "indonesia": ("ID", None), "indonesie": ("ID", None), "bali": ("ID", "Bali"),
    "ubud": ("ID", "Ubud"), "denpasar": ("ID", "Denpasar"), "lombok": ("ID", "Lombok"),
    "flores": ("ID", "Flores"), "ruteng": ("ID", "Ruteng"), "maumere": ("ID", "Maumere"),
    "labuan bajo": ("ID", "Labuan Bajo"), "kelimutu": ("ID", "Kelimutu"), "nusa penida": ("ID", "Nusa Penida"),
    "java": ("ID", "Java"), "bromo": ("ID", "Mont Bromo"), "ijen": ("ID", "Kawah Ijen"),
    "yogyakarta": ("ID", "Yogyakarta"), "komodo": ("ID", "Komodo"), "gili": ("ID", "Îles Gili"),
    "new zealand": ("NZ", None), "nouvelle zelande": ("NZ", None), "auckland": ("NZ", "Auckland"),
    "whangarei": ("NZ", "Whangarei"), "ahipara": ("NZ", "Ahipara"), "bay of islands": ("NZ", "Bay of Islands"),
    "taupo": ("NZ", "Taupo"), "tongariro": ("NZ", "Tongariro"), "abel tasman": ("NZ", "Abel Tasman"),
    "wanaka": ("NZ", "Wanaka"), "tekapo": ("NZ", "Lac Tekapo"), "franz josef": ("NZ", "Franz Josef"),
    "queenstown": ("NZ", "Queenstown"), "wellington": ("NZ", "Wellington"), "rotorua": ("NZ", "Rotorua"),
    "christchurch": ("NZ", "Christchurch"), "milford": ("NZ", "Milford Sound"),
    "japan": ("JP", None), "japon": ("JP", None), "tokyo": ("JP", "Tokyo"),
    "kyoto": ("JP", "Kyoto"), "osaka": ("JP", "Osaka"), "nara": ("JP", "Nara"),
    "hiroshima": ("JP", "Hiroshima"), "miyajima": ("JP", "Miyajima"), "hatsukaichi": ("JP", "Miyajima"),
    "kanazawa": ("JP", "Kanazawa"), "takayama": ("JP", "Takayama"), "nikko": ("JP", "Nikko"),
    "kamakura": ("JP", "Kamakura"), "fuji": ("JP", "Mont Fuji"), "kawaguchiko": ("JP", "Mont Fuji"),
    "fukuoka": ("JP", "Fukuoka"), "nagasaki": ("JP", "Nagasaki"), "sapporo": ("JP", "Sapporo"),
    "hakone": ("JP", "Hakone"), "okinawa": ("JP", "Okinawa"), "koyasan": ("JP", "Mont Koya"),
    "sri lanka": ("LK", None), "colombo": ("LK", "Colombo"), "kandy": ("LK", "Kandy"),
    "ella": ("LK", "Ella"), "sigiriya": ("LK", "Sigiriya"), "galle": ("LK", "Galle"),
    "cambodia": ("KH", None), "cambodge": ("KH", None), "angkor": ("KH", "Siem Reap"),
    "siem reap": ("KH", "Siem Reap"), "phnom penh": ("KH", "Phnom Penh"),
    "battambang": ("KH", "Battambang"), "kampot": ("KH", "Kampot"), "sihanoukville": ("KH", "Sihanoukville"),
    "koh rong": ("KH", "Koh Rong"), "kep": ("KH", "Kep"),
    "laos": ("LA", None), "luang prabang": ("LA", "Luang Prabang"), "vientiane": ("LA", "Vientiane"),
    "vang vieng": ("LA", "Vang Vieng"), "pakse": ("LA", "Paksé"), "don det": ("LA", "4000 Îles"),
    "nong khiaw": ("LA", "Nong Khiaw"), "champasak": ("LA", "Champasak"),
    "malaysia": ("MY", None), "malaisie": ("MY", None), "kuala lumpur": ("MY", "Kuala Lumpur"),
    "penang": ("MY", "Penang"), "borneo": ("MY", "Bornéo"),
    "australia": ("AU", None), "australie": ("AU", None), "sydney": ("AU", "Sydney"),
    "melbourne": ("AU", "Melbourne"), "cairns": ("AU", "Cairns"), "brisbane": ("AU", "Brisbane"),
    "airlie beach": ("AU", "Airlie Beach"), "whitsundays": ("AU", "Whitsundays"),
    "gold coast": ("AU", "Gold Coast"), "byron bay": ("AU", "Byron Bay"), "fraser": ("AU", "Fraser Island"),
    "mackay": ("AU", "Mackay"), "gladstone": ("AU", "Gladstone"),
    "fiji": ("FJ", None), "fidji": ("FJ", None), "taveuni": ("FJ", "Taveuni"), "nadi": ("FJ", "Nadi"),
    "savusavu": ("FJ", "Savusavu"), "suva": ("FJ", "Suva"), "yasawa": ("FJ", "Îles Yasawa"),
    "coree": ("KR", None), "korea": ("KR", None), "busan": ("KR", "Busan"), "jeju": ("KR", "Jeju"),
    "gyeongju": ("KR", "Gyeongju"), "seogwipo": ("KR", "Seogwipo"), "suncheon": ("KR", "Suncheon"),
    "jeonju": ("KR", "Jeonju"), "yeongju": ("KR", "Yeongju"), "incheon": ("KR", "Incheon"),
    "polynesie": ("PF", None), "tahiti": ("PF", "Tahiti"), "moorea": ("PF", "Moorea"), "bora bora": ("PF", "Bora-Bora"),
    "nouvelle caledonie": ("NC", None), "noumea": ("NC", "Nouméa"),
    "portugal": ("PT", None), "lisbonne": ("PT", "Lisbonne"), "lisbon": ("PT", "Lisbonne"),
    "porto": ("PT", "Porto"), "madere": ("PT", "Madère"), "funchal": ("PT", "Funchal"),
    "spain": ("ES", None), "espagne": ("ES", None), "tenerife": ("ES", "Tenerife"),
    "canaries": ("ES", "Canaries"), "barcelone": ("ES", "Barcelone"), "madrid": ("ES", "Madrid"),
    "tunisia": ("TN", None), "tunisie": ("TN", None), "sousse": ("TN", "Sousse"), "djerba": ("TN", "Djerba"),
    "morocco": ("MA", None), "maroc": ("MA", None), "marrakech": ("MA", "Marrakech"),
    "italy": ("IT", None), "italie": ("IT", None), "rome": ("IT", "Rome"), "venise": ("IT", "Venise"),
    "greece": ("GR", None), "grece": ("GR", None), "athenes": ("GR", "Athènes"), "santorin": ("GR", "Santorin"),
    "france": ("FR", None), "paris": ("FR", "Paris"), "corse": ("FR", "Corse"),
    "united states": ("US", None), "etats unis": ("US", None), "usa": ("US", None),
    "new york": ("US", "New York"), "san francisco": ("US", "San Francisco"),
    "canada": ("CA", None), "montreal": ("CA", "Montréal"), "quebec": ("CA", "Québec"),
    "mexico": ("MX", None), "mexique": ("MX", None), "peru": ("PE", None), "perou": ("PE", None),
    "chile": ("CL", None), "chili": ("CL", None), "argentina": ("AR", None), "argentine": ("AR", None),
    "brazil": ("BR", None), "bresil": ("BR", None), "iceland": ("IS", None), "islande": ("IS", None),
    "norway": ("NO", None), "norvege": ("NO", None), "switzerland": ("CH", None), "suisse": ("CH", None),
    "uk": ("GB", None), "royaume uni": ("GB", None), "london": ("GB", "Londres"), "londres": ("GB", "Londres"),
    "scotland": ("GB", "Écosse"), "ecosse": ("GB", "Écosse"),
    "philippines": ("PH", None), "palawan": ("PH", "Palawan"), "cebu": ("PH", "Cebu"),
    "south korea": ("KR", None), "coree du sud": ("KR", None), "seoul": ("KR", "Séoul"),
    "taiwan": ("TW", None), "taipei": ("TW", "Taipei"), "hong kong": ("HK", "Hong Kong"),
    "china": ("CN", None), "chine": ("CN", None), "india": ("IN", None), "inde": ("IN", None),
    "nepal": ("NP", None), "katmandou": ("NP", "Katmandou"), "kathmandu": ("NP", "Katmandou"),
    "egypt": ("EG", None), "egypte": ("EG", None), "jordan": ("JO", None), "jordanie": ("JO", None),
    "reunion": ("RE", "La Réunion"), "la reunion": ("RE", "La Réunion"),
    "maurice": ("MU", "Maurice"), "mauritius": ("MU", "Maurice"),
}

# Boîtes englobantes exactes pour les micro-États et cas limites
MICRO_BOXES: list[tuple[float, float, float, float, str]] = [
    (1.15, 1.48, 103.58, 104.10, "SG"),       # Singapour
    (43.72, 43.76, 7.40, 7.45, "MC"),         # Monaco
    (41.898, 41.908, 12.445, 12.459, "VA"),   # Vatican
    (35.78, 36.10, 14.17, 14.58, "MT"),       # Malte
    (22.15, 22.56, 113.83, 114.44, "HK"),     # Hong Kong
    (22.10, 22.22, 113.52, 113.60, "MO"),     # Macao
    (-0.75, 7.15, 72.60, 73.80, "MV"),        # Maldives
    (-21.40, -20.85, 55.20, 55.85, "RE"),     # La Réunion
    (-20.55, -19.95, 57.30, 57.82, "MU"),     # Maurice
]


def normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "")
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", nfc) if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", stripped.casefold()).strip()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class GeoCountry:
    code: str
    name: str


@dataclass(frozen=True)
class GeoCity:
    name: str
    country_code: str
    lat: float
    lon: float
    population: int
    distance_km: float


class GeoEngine:
    """Moteur géographique hors-ligne basé sur Natural Earth + GeoNames."""

    def __init__(self) -> None:
        self._geoms: list[Any] = []
        self._codes: list[str] = []
        self._tree: STRtree | None = None
        self._cities: list[dict[str, Any]] = []
        self._cities_by_country: dict[str, list[dict[str, Any]]] = {}
        self._load_polygons()
        self._load_cities()
        self._country_aliases = self._build_country_aliases()

    def _load_polygons(self) -> None:
        path = ASSETS_DIR / "ne_110m_admin_0_countries.geojson"
        data = json.loads(path.read_text(encoding="utf-8"))
        for feat in data.get("features", []):
            props = feat.get("properties", {})
            code = str(props.get("ISO_A2") or "").upper()
            if not code or code == "-99":
                code = str(props.get("ISO_A2_EH") or "").upper()
            if not code or code == "-99":
                adm3 = str(props.get("ADM0_A3") or "").upper()
                code = ADM0_A3_TO_ISO2.get(adm3, "")
            if not code or code == "-99":
                continue
            geom = shape(feat["geometry"])
            self._geoms.append(geom)
            self._codes.append(code)
        self._tree = STRtree(self._geoms)

    def _load_cities(self) -> None:
        path = ASSETS_DIR / "cities_voyage.json"
        self._cities = json.loads(path.read_text(encoding="utf-8"))
        for city in self._cities:
            cc = str(city.get("country_code") or "").upper()
            if cc:
                self._cities_by_country.setdefault(cc, []).append(city)

    def _build_country_aliases(self) -> dict[str, tuple[str, str | None]]:
        aliases: dict[str, tuple[str, str | None]] = {}
        for cc, fr_name in ISO2_FR.items():
            norm = normalize_text(fr_name)
            if len(norm) >= 4:
                aliases[norm] = (cc, None)
        aliases.update(DESTINATION_ALIASES)
        return aliases

    def country_name(self, code: str | None) -> str | None:
        if not code:
            return None
        cc = code.strip().upper()
        return ISO2_FR.get(cc, cc)

    def country_from_text(self, text: str | None) -> GeoCountry | None:
        if not text:
            return None
        raw = text.strip()
        if len(raw) == 2 and raw.upper() in ISO2_FR:
            cc = raw.upper()
            return GeoCountry(code=cc, name=ISO2_FR[cc])
        norm = normalize_text(raw)
        if norm in self._country_aliases:
            cc, _ = self._country_aliases[norm]
            return GeoCountry(code=cc, name=ISO2_FR.get(cc, cc))
        return None

    def country_from_coords(self, lat: float, lon: float) -> GeoCountry | None:
        # 1. Antiméridien Fidji (Taveuni & îles Lau : évite la confusion Wallis-et-Futuna)
        if -21.5 <= lat <= -15.5 and (lon >= 176.5 or lon <= -178.0):
            return GeoCountry(code="FJ", name=ISO2_FR["FJ"])

        # 2. Micro-États / territoires insulaires
        for lat_min, lat_max, lon_min, lon_max, cc in MICRO_BOXES:
            if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                return GeoCountry(code=cc, name=ISO2_FR.get(cc, cc))

        # 3. Polygones Natural Earth via STRtree
        if self._tree is not None:
            pt = Point(lon, lat)
            for idx in self._tree.query(pt):
                if self._geoms[idx].contains(pt) or self._geoms[idx].touches(pt):
                    cc = self._codes[idx]
                    return GeoCountry(code=cc, name=ISO2_FR.get(cc, cc))

        # 4. Repli côtier (plage, île, bateau <= 35 km d'une ville GeoNames)
        nearest = self.nearest_city(lat, lon, country_code=None, max_km=35.0, min_pop=0)
        if nearest:
            cc = nearest.country_code
            return GeoCountry(code=cc, name=ISO2_FR.get(cc, cc))
        return None

    def nearest_city(
        self,
        lat: float,
        lon: float,
        country_code: str | None = None,
        max_km: float = 80.0,
        min_pop: int = 40000,
    ) -> GeoCity | None:
        pool = self._cities_by_country.get(country_code.upper(), []) if country_code else self._cities
        if not pool:
            return None

        def _search(min_population: int) -> GeoCity | None:
            candidates: list[tuple[float, dict[str, Any]]] = []
            # Pré-filtre rapide en degrés (~1° lat = 111 km)
            deg_margin = max_km / 100.0 + 0.5
            for c in pool:
                if int(c.get("population", 0)) < min_population:
                    continue
                clat = float(c["lat"])
                clon = float(c["lon"])
                if abs(clat - lat) > deg_margin:
                    continue
                # Gestion rapide de l'antiméridien en longitude
                dlon = abs(clon - lon)
                if dlon > 180.0:
                    dlon = 360.0 - dlon
                if dlon > deg_margin * 2.5 and abs(lat) < 70.0:
                    continue
                d = haversine_km(lat, lon, clat, clon)
                if d <= max_km:
                    candidates.append((d, c))
            if not candidates:
                return None

            candidates.sort(key=lambda x: x[0])
            best_dist, best = candidates[0]

            # Une grande métropole proche (<= 15 km et >= 5x plus peuplée, >= 500k hab)
            # absorbe ses arrondissements/banlieues (ex. Nakano -> Tokyo, Boulogne -> Paris).
            best_pop = int(best.get("population", 0))
            for d, c in candidates[1:]:
                if d > 15.0:
                    break
                pop = int(c.get("population", 0))
                if pop >= 500_000 and pop >= best_pop * 5:
                    best_dist, best, best_pop = d, c, pop

            return GeoCity(
                name=str(best.get("name_fr") or best["name"]),
                country_code=str(best["country_code"]).upper(),
                lat=float(best["lat"]),
                lon=float(best["lon"]),
                population=int(best.get("population", 0)),
                distance_km=round(best_dist, 2),
            )

        res = _search(min_pop)
        if res is None and min_pop > 0:
            res = _search(0)
        return res

    def hint_from_folder_path(self, full_path: str) -> tuple[GeoCountry, str | None] | None:
        """Extrait un indice de pays (et éventuellement de lieu) depuis le chemin du dossier source."""
        # On ignore le nom du fichier et le dossier racine générique ("00 Photos Voyage")
        parts = [p for p in full_path.strip("/").split("/")[:-1] if p]
        useful_parts = [p for p in parts if normalize_text(p) not in ("00 photos voyage", "00 appareil photo", "dcim", "recup")]
        if not useful_parts:
            return None

        # On examine du dossier le plus spécifique au plus général
        for part in reversed(useful_parts):
            norm = f" {normalize_text(part)} "
            # Recherche des clés les plus longues d'abord pour éviter les faux positifs courts
            for alias in sorted(self._country_aliases.keys(), key=len, reverse=True):
                if f" {alias} " in norm:
                    cc, place = self._country_aliases[alias]
                    return GeoCountry(code=cc, name=ISO2_FR.get(cc, cc)), place
        return None


@lru_cache(maxsize=1)
def get_geo_engine() -> GeoEngine:
    return GeoEngine()
