# Tri d’albums photos pCloud + Polarsteps & Carnet de Voyage Web (V3)

Robot autonome (GitHub Actions, **100 % gratuit**, Mac éteint) qui :
1. **Ne touche jamais aux originaux** (`/00 Photos Voyage` et exports Polarsteps en lecture seule).
2. **Analyse chaque photo** (EXIF, date, GPS, netteté, exposition, captures d’écran, documents, empreinte visuelle `imagehash` pHash).
3. **Croise avec Polarsteps + géocodage hors-ligne** (polygones *Natural Earth* via `shapely` + 36 172 villes *GeoNames* + indices dossiers) avec preuves strictes (`_A_verifier` en cas de doute).
4. **Trie et copie proprement** dans `/_Tri_Polarsteps_Bot/Albums_V2/<Pays>/<AAAA-MM - Ville_ou_Etape>/` (prêt pour monter un album photo, avec dédoublonnage exact et rafales).
5. **Génère une mini page web légère** (`docs/index.html`) avec :
   - **Carte interactive du parcours** (*Leaflet* + *Leaflet.markercluster* + tracé & étapes Polarsteps),
   - **Galerie de toutes les photos triées** (vignettes chargées à la volée depuis pCloud, visionneuse plein écran, sélection de **★ Favoris album** exportable en CSV),
   - **Suivi en direct du robot** (phase, progression, rejets, tableau par pays).

## Sécurité et confidentialité
- `docs/status.json` et `dashboard/data.json` ne contiennent **que des compteurs** (aucune photo, aucun lien).
- `docs/vault.enc.json` (parcours + catalogue photos + lien pCloud) est **chiffré en AES-256-GCM (PBKDF2-SHA256)**.
- Le code d’accès est soit votre secret GitHub `WEB_PASSWORD`, soit généré automatiquement une seule fois et enregistré dans votre pCloud :  
  `/_Tri_Polarsteps_Bot/_bot/code_acces_web.txt`.

## Activer la mini page web (GitHub Pages)
1. Sur GitHub → **Settings** → **Pages**.
2. Source : **Deploy from a branch** → Branche **`main`**, dossier **`/docs`** → **Save**.
3. Ouvrez l’URL GitHub Pages générée (ou mettez à jour votre Space Hugging Face avec `dashboard/index.html`).

## Lancer les tests en local
```bash
.venv/bin/python -m pytest -v
```
