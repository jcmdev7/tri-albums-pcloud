# Robot d'albums photos pCloud ↔ Polarsteps

Un robot **100 % gratuit** qui tourne **tout seul dans le cloud** (GitHub Actions),
**même quand votre Mac est éteint**, et qui prépare vos albums photo par pays à
partir de vos dossiers pCloud, en se servant de votre parcours Polarsteps pour la
chronologie.

Il ne supprime **jamais** rien : il **copie** les photos retenues dans des albums
propres. Vos dossiers d'origine restent intacts.

---

## Ce que fait le robot

1. **Analyse** chaque photo de vos dossiers sources pCloud.
2. **Écarte automatiquement** : photos floues, mal exposées (noires/brûlées),
   captures d'écran, documents/tickets, images trop petites (miniatures WhatsApp),
   doublons exacts et **rafales** (ne garde que la meilleure de la série).
3. **Classe par pays et par étape** en croisant la date de prise de vue (EXIF) avec
   votre chronologie **Polarsteps** — donc même une photo **sans GPS** est rangée
   dans le bon pays grâce à son horodatage.
4. **Crée les albums** dans pCloud (copie interne instantanée, sans re-upload) :
   ```
   /Albums_Par_Pays / Japon / 01_Tokyo / 2025-04-12_0001.jpg
   ```
5. **Reprend tout seul** là où il s'est arrêté (état sauvegardé dans pCloud), même
   après une coupure. Il tourne jusqu'à avoir traité 100 % des photos.

Un **tableau de bord web** (hébergé gratuitement sur Hugging Face) vous montre la
progression depuis votre téléphone.

> ⚠️ **Important sur Hugging Face** : en 2026, les Spaces « compute » (Gradio/Docker)
> ne sont plus gratuits. C'est pourquoi l'**exécution** se fait sur **GitHub Actions**
> (gratuit et illimité pour un dépôt **public**) et Hugging Face ne sert que de
> **tableau de bord statique** (gratuit). C'est le montage le plus fiable et le moins cher.

---

## Avant de commencer : ce qu'il vous faut

| Élément | Détail |
|---|---|
| Compte **GitHub** | Gratuit — [github.com/signup](https://github.com/signup) |
| Compte **Hugging Face** | Gratuit — [huggingface.co/join](https://huggingface.co/join) |
| Compte **pCloud Europe** | Le vôtre (le robot utilise `eapi.pcloud.com`) |
| **Export Polarsteps** | À télécharger (étape 1 ci-dessous) |
| un PC/Mac avec **Python 3.11+** | **uniquement** pour l'étape 2 (récupérer le jeton). Une seule fois. |

---

## Étape 1 — Télécharger vos données Polarsteps

1. Connectez-vous sur **polarsteps.com** (ou l'app).
2. **Paramètres → Télécharger vos données** (Download your data).
3. Vous recevez un **fichier ZIP**. Décompressez-le. À l'intérieur, on trouve
   notamment :
   - `user_data/trip/<voyage>/trip.json` — les étapes, dates, noms, textes ;
   - `locations.json` — la trace GPS du parcours ;
   - `user_data/user/user.json` — votre profil.
4. **Ne renommez pas** ces fichiers : le robot les reconnaît par leur contenu.

Vous les déposerez dans pCloud à l'**étape 6** (pas besoin de les copier tout de
suite).

---

## Étape 2 — Obtenir le jeton pCloud (une seule fois)

Le robot a besoin d'un **jeton d'accès** pour lire vos dossiers. On le crée via
OAuth 2.0 depuis votre Mac.

### 2a. Créer l'application pCloud

1. Allez sur **https://docs.pcloud.com/my_apps/** (connectez-vous).
2. **Create app** / **Créer une application**.
3. Remplissez :
   - **Nom** : par ex. `RobotAlbums`
   - **Region / Région** : **Europe** ✅ (important, votre compte est en Europe)
   - **Redirect URI** : `http://localhost:65432/`
     (pCloud peut vous demander de vous reconnecter pour enregistrer cette URL.)
4. Notez le **Client ID** et le **Client Secret**.

### 2b. Récupérer le jeton

Dans un terminal, à la racine de ce projet :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install requests
python scripts/pcloud_auth.py --client-id VOTRE_CLIENT_ID --client-secret VOTRE_CLIENT_SECRET --region eu
```

- Le navigateur s'ouvre, vous vous connectez à pCloud et vous **autorisez**.
- Le terminal affiche alors :

```
=== Votre jeton pCloud (secret GitHub PCLOUD_TOKEN) ===

xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

```

👉 **Copiez ce jeton** : il n'est affiché qu'une seule fois. C'est votre
`PCLOUD_TOKEN` (à saisir à l'étape 4).

---

## Étape 3 — Récupérer ce projet

Créez un **dépôt GitHub public** (les minutes Actions sont **illimitées gratuitement**
pour un dépôt public) puis envoyez-y ces fichiers.

**Option rapide (sans ligne de commande)** : sur github.com → **New repository** →
nom `robot-albums-photos` → **Public** → Create. Puis **Add file → Upload files** et
glissez tout le contenu du dossier `pcloud-album-bot` (les fichiers `src/`, `.github/`,
`dashboard/`, `scripts/`, `requirements.txt`, `config.example.yaml`, etc.).

**Option terminal** :

```bash
cd pcloud-album-bot
git init
git add .
git commit -m "Initialisation du robot d'albums photos"
git branch -M main
git remote add origin https://github.com/VOTRE_UTILISATEUR/robot-albums-photos.git
git push -u origin main
```

Ensuite, dans le dépôt GitHub, créez votre fichier de configuration personnel :
copiez `config.example.yaml` en **`config.yaml`** (bouton **Add file → Create new file**
nommé `config.yaml`) et adaptez au minimum ces deux lignes :

```yaml
source_folders:
  - "/Photos_a_trier"      # <- LE dossier pCloud contenant vos photos à trier
```

> Vous pouvez lister plusieurs dossiers. Laissez le reste par défaut pour l'instant.

---

## Étape 4 — Ajouter les secrets dans GitHub

Dans votre dépôt : **Settings → Secrets and variables → Actions**.

**Onglet « Secrets »** → **New repository secret** :

| Nom | Valeur |
|---|---|
| `PCLOUD_TOKEN` | le jeton obtenu à l'étape 2b |

**Onglet « Variables »** → **New repository variable** :

| Nom | Valeur |
|---|---|
| `PCLOUD_HOST` | `https://eapi.pcloud.com` (Europe) |

---

## Étape 5 — Lancer le robot

1. Onglet **Actions** du dépôt.
2. Si demandé, cliquez **I understand my workflows, go ahead and enable them**.
3. Sélectionnez le workflow **robot-albums-photos** → **Run workflow**.
4. Il tourne jusqu'à ~5 h 40 par exécution, **4 fois par jour** automatiquement
   (`0h, 6h, 12h, 18h` UTC). Vous pouvez **fermer l'onglet**, éteindre le Mac :
   le robot continue et reprend tout seul.

Chaque exécution publie la progression, que vous consultez à l'**étape 6**.

> **Vérifier la configuration avant de lancer** (optionnel, en local) :
> ```bash
> export PCLOUD_TOKEN="votre_jeton"
> export PCLOUD_HOST="https://eapi.pcloud.com"
> cp config.example.yaml config.yaml   # puis adaptez source_folders
> python -m src.main check
> ```
> Cela teste la connexion, compte les photos et affiche la lecture des données Polarsteps.

---

## Étape 6 — Y déposer l'archive Polarsteps

Dans pCloud, créez le dossier de travail et déposez-y **les fichiers JSON** issus de
l'export (étape 1) :

```
/Albums_Par_Pays/_bot/polarsteps/
```

Placez-y les `trip.json`, `locations.json` et `user.json` (le robot les lit tous, où
qu'ils soient dans ce dossier). Le robot relira automatiquement ces données à chaque
exécution pour rattacher chaque photo au bon pays / à la bonne étape.

> Sans ces fichiers, le robot classe quand même les photos **avec GPS** par pays, mais
> ne peut pas utiliser la chronologie Polarsteps pour celles **sans GPS**.

---

## Étape 7 — Tableau de bord Hugging Face (gratuit)

1. Sur **https://huggingface.co/new-space** : créez un **Space**.
2. **SDK** : choisissez **Static** (pas Gradio/Docker — c'est gratuit).
3. Créez le Space, puis ajoutez-y **`index.html`** (contenu du dossier `dashboard/`) :
   **Files → Add file → Upload files** (ou créez-le manuellement et collez le contenu).
4. Le tableau de bord doit lire votre fichier `data.json` publié par le robot.
   Dans `index.html`, repérez la ligne :

   ```js
   const DATA_URL = "./data.json";
   ```

   Remplacez-la par l'URL **brute** de votre dépôt GitHub :

   ```js
   const DATA_URL = "https://raw.githubusercontent.com/VOTRE_UTILISATEUR/robot-albums-photos/main/dashboard/data.json";
   ```

5. Enregistrez. Votre tableau de bord affiche désormais : progression, photos
   analysées/retenues/copiées, motifs d'écartement et répartition par pays.
   Ouvrable depuis votre téléphone, sans rien installer.

---

## Étape 8 — Une fois terminé : récupérer vos albums

Quand la phase passe à **Terminé**, vos albums sont dans pCloud :

```
/Albums_Par_Pays / <Pays> / <Étape> / AAAA-MM-JJ_0001.jpg
```

- Les photos sont **renommées chronologiquement** (`2025-04-12_0001.jpg`).
- **Aucun fichier d'origine n'a été touché** (tout est en copie).

### Régler la sélectivité (« Top N par pays »)

Par défaut (`top_per_country: 0`), **toutes** les belles photos sont gardées. Pour ne
garder qu'un album « type livre photo » (par ex. les 250 meilleures d'un pays), éditez
`config.yaml` :

```yaml
albums:
  top_per_country: 250
```

La sélection se fera selon un **score de qualité** interne (netteté, exposition,
richesse de la scène). ⚠️ Si des albums ont **déjà** été créés, réglez `albums.copy:
false` le temps d'un passage pour éviter de mélanger, ou repartez d'un dossier
`albums_root` neuf.

---

## Réglages utiles (`config.yaml`)

| Clé | Rôle | Défaut |
|---|---|---|
| `filters.min_sharpness` | Seuil de netteté. **Plus bas = on garde plus.** | `35.0` |
| `filters.min_megapixels` | Élimine les miniatures (WhatsApp, etc.) | `0.7` |
| `filters.drop_screenshots` | Écarter les captures d'écran | `true` |
| `filters.drop_documents` | Écarter documents/tickets | `true` |
| `filters.detect_bursts` | Ne garder que la meilleure d'une rafale | `true` |
| `filters.use_clip` | Score esthétique IA (nécessite `requirements-optional.txt`) | `false` |
| `albums.top_per_country` | Garder les N meilleures par pays (`0` = tout) | `0` |
| `albums.rename_chronologically` | Renommer `AAAA-MM-JJ_0001.jpg` | `true` |
| `albums.copy` | `false` = simulation (aucun fichier créé) | `true` |
| `polarsteps.gps_match_hours` | Tolérance pour rattacher une photo à un point GPS | `12` |
| `runtime.max_runtime_minutes` | Budget de temps par exécution | `300` |

---

## Questions fréquentes

**Est-ce vraiment gratuit ?**
Oui : GitHub Actions est illimité pour un dépôt public, Hugging Face Static Space est
gratuit, pCloud ne facture rien de plus (l'API est incluse ; seuls vos fichiers
comptent dans votre quota). Aucune carte bancaire requise.

**Faut-il garder mon Mac allumé ?**
Non. Seule l'étape 2 (récupérer le jeton pCloud) nécessite votre Mac, une seule fois.

**Mes photos RAW sont-elles gérées ?**
Les RAW (CR2, NEF, ARW…) sont **écartés** par défaut (`raw_non_supporte`) : ils ne sont
pas analysables de façon fiable. Exportez éventuellement une copie JPEG si besoin.

**Le robot modifie-t-il mes originaux ?**
Jamais. Il ne fait que **lire** et **copier**. La suppression des originaux reste votre
choix, manuel.

**Et si je veux la galerie web avec la carte du parcours ?**
Le tableau de bord (étape 7) montre déjà la répartition. Pour une galerie riche avec la
carte Polarsteps, dites-le : c'est une extension possible du même pipeline.

---

## Structure du projet

```
pcloud-album-bot/
├── .github/workflows/robot.yml   # le robot planifié (GitHub Actions)
├── dashboard/index.html          # tableau de bord (Hugging Face Static Space)
├── scripts/pcloud_auth.py        # autorisation OAuth pCloud (une fois)
├── src/
│   ├── main.py                   # point d'entrée (run / check)
│   ├── pcloud_api.py             # client API pCloud (non destructif)
│   ├── polarsteps.py             # lecture des données Polarsteps
│   ├── vision.py                 # analyse image (flou, doublons, captures…)
│   ├── pipeline.py               # scan → sélection → création des albums
│   ├── countries_fr.py           # codes pays → noms français
│   └── clip_score.py             # score esthétique IA (optionnel)
├── config.example.yaml           # configuration à copier en config.yaml
├── requirements.txt              # dépendances
└── requirements-optional.txt     # dépendances CLIP (optionnel)
```
