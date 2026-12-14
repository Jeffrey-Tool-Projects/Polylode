# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · **Français** · [Deutsch](README.de.md)

**Guide pas à pas (en anglais) :** [https://jeffrey-tool-projects.github.io/Polylode/](https://jeffrey-tool-projects.github.io/Polylode/)

Polylode extrait les modèles de personnages des jeux que vous avez installés — des *poly*gones tirés du *lode* (le filon) — et les écrit en
fichiers texturés et riggés qui s'ouvrent partout : glTF (`.glb`), FBX et Blender (`.blend`). C'est un programme de bureau Windows avec une
fenêtre, un aperçu qu'on tourne à la souris et une visionneuse de modèles.

| Jeu | Ce qu'il lit | Remarques |
|---|---|---|
| Arknights: Endfield | Tous les prefabs de personnages jouables | Les tables de ressources sont construites depuis votre installation à la première analyse (par lots vérifiés et reprenables), puis de nouveau après une mise à jour |
| Girls' Frontline 2: Exilium | Toutes les tenues des personnages jouables | Seules les racines avec leur propre maillage skinné et un squelette humain complet sont listées (ni animaux, ni accessoires, ni variantes vides). Depuis la 3.0, le prefab d'un personnage laisse ses maillages vides et son `RoleMeshRes` les nomme par chemin d'asset ; ils sont remis comme le jeu les trouve, par son catalogue Addressables, jamais par leur nom. Une tenue à pièces interchangeables est montrée telle que le jeu l'habille par défaut ; les autres versions et les niveaux de détail inférieurs sont masqués dans le FBX et le .blend (le .glb ne contient que ce qui est montré : Blender et la plupart des visionneuses ignorent le marquage masqué de glTF) |
| Wuthering Waves | Tous les modèles d'affichage des personnages jouables | Nécessite votre fichier de clés AES ; le lecteur Unreal (construit depuis `tools/wuwa_cli`) est fourni ; chaque section de matériau (cheveux, visage, buste…) est une pièce à part |
| Silver Palace | Tous les modèles de héros des personnages jouables (et scènes d'échange fournies par l'utilisateur) | Nécessite votre fichier de clés AES (et un fichier `.usmap` optionnel pour les propriétés sans version) ; utilise le lecteur Unreal fourni (`tools/wuwa_cli`) ; assemble corps, tête, cheveux et accessoires en un seul modèle, écrit les cartes glTF MRA/normales standard et inclut `.shaders` et les textures référencées (`texture_maps.json`) par défaut (`docs/silver_preview.md`) |
| Conversions existantes | Les modèles finis des dossiers `*_Converted` | Copiés après vérification du SHA-256 de chaque fichier |

## Captures d'écran

La fenêtre en anglais, prise pendant une vraie analyse et un vrai aperçu avec `tools/screenshots.py` (Girls' Frontline 2).

| | |
|---|---|
| ![Analyse d'une installation](../images/scan.png) | ![Un modèle et son aperçu](../images/preview.png) |
| *Analyse : chaque étape qui se compte a sa barre* | *La liste des modèles et l'aperçu, cadré sur le modèle* |
| ![La visionneuse](../images/viewer.png) | ![Paramètres](../images/settings.png) |
| *La visionneuse et le contenu du fichier* | *Paramètres : dossiers d'installation, outils, sortie et langue* |

## Fonctions

- **Analyser, cocher, exporter.** Chaque jeu a sa page : analysez l'installation, cherchez, cochez les modèles et exportez-les dans une file
  qui en convertit plusieurs à la fois (deux par défaut). Chaque analyse et chaque export tourne dans son propre processus : un convertisseur qui échoue n'emporte jamais la fenêtre.
- **Trouve vos installations.** Avant une analyse, il propose les copies trouvées dans vos bibliothèques Steam ; le dossier choisi peut être celui du
  jeu, celui du dessus ou un dossier dans ses données.
- **Trois formats, dont deux sans Blender.** `.glb` et FBX sont écrits par Polylode lui-même (squelette, maillages skinnés, shape keys, textures
  intégrées, transparence) ; `.blend` nécessite Blender. Si Blender est défini, chaque fichier y est relu pour vérification.
- **Un fichier compagnon pour chaque FBX.** À côté de `<nom>.fbx` se trouve `<nom>.islandlife.json` (schéma versionné) :
  la table des os humanoïdes du jeu et sa provenance (ou pourquoi il n'y en a pas), les valeurs natives de chaque
  matériau et chaque texture que le FBX n'intègre pas (copiée une fois dans `textures/`, avec son SHA-256 et son espace
  colorimétrique), le rôle de chaque emplacement de matériau et pourquoi une pièce masquée l'est (et, pour chaque modèle de GF2, si son prefab joue une timeline — le director d'une cinématique — et les pistes de la timeline sur le chemin de chaque pièce), où un matériau de Wuthering Waves qui dessine à la fois la peau et les vêtements dessine la peau (lu dans le shader compilé du jeu : le canal du masque ou la couleur de sommet et le seuil, ou — là où une carte d'ID décide — les valeurs de la carte qui sont de la peau), quels renderers de GF2 sont des armes (les matériaux de la table des armes), les expressions
  (shape keys, et les contrôles faciaux d'Endfield en poses d'os), les correctifs de pose de Wuthering Waves (les drivers RBF du squelette pour les shape keys de l'épaule, avec les tables de poids précalculées du jeu, et les poses des cheveux quand la tête tourne), ainsi que les identifiants, la version installée et
  les empreintes des fichiers sources. Ce que le jeu ne dit pas est noté comme manquant, jamais deviné.
  Il contient aussi les chaînes qui se balancent et leurs collisionneurs (`physics`) : le tissu d'os d'Endfield et les nœuds KawaiiPhysics de Wuthering Waves — racines, os, les paramètres du jeu et chaque collisionneur placé sur son os (`docs/sidecar_physics.md`).
- **Matériaux tels que les jeux les dessinent.** Découpes, transparence, calques de fard à paupières et de reflets des yeux sont écrits selon les règles
  lues dans les shaders de chaque jeu. Là où glTF/FBX ne peuvent pas mélanger un calque, son effet est cuit dans la texture en dessous ; le `.blend`
  garde de vrais calques. Pour Wuthering Waves, la couverture des découpes vient de l'exécution du shader compilé du jeu, et la fourrure en parallaxe est construite en couches de mèches. Les matériaux d'effet d'Endfield (ailes, lueurs) passent par le shader compilé du jeu et sont cuits, et les cartes d'émission sont écrites comme émission ; un matériau impossible à dessiner est rendu invisible et consigné, jamais dessiné en gris. Les yeux suivent le programme d'yeux de chaque jeu : le reflet de l'iris et le matcap d'Endfield et le programme d'yeux de GF2 sont cuits dans la texture de l'œil pour glTF/FBX (vu de face) ; les reflets des yeux de Wuthering Waves viennent de l'exécution du base pass compilé de l'œil, en une couleur de base éclairée et une émission non éclairée ; l'aperçu dessine les trois, et le fichier compagnon du FBX garde la carte non cuite et les valeurs du programme.
- **Aperçu avant export.** Sélectionnez une ligne et cliquez sur Aperçu (ou double-cliquez) : le modèle est converti en `.glb` dans un cache et
  affiché à côté de la liste — bouton gauche pour tourner, droit pour déplacer, molette pour zoomer. Les poses d'un personnage et ses
  expressions ont chacune leur menu, l'expression étant tenue par-dessus la pose. **Save GLB** enregistre directement le `.glb` d'origine en cache et **Convert again** le refait après une mise à jour du programme ou des fichiers du jeu. Les modèles de Silver Palace offrent également un mode d'aperçu des matériaux dédié (`docs/silver_preview.md`).
- **Visionneuse de modèles.** Liste tous les modèles du dossier de sortie et ouvre tout `.glb`, `.gltf`, `.fbx` ou `.obj` (déposé, choisi, ou passé
  en `Polylode.exe <fichier>` pour servir de programme « Ouvrir avec ») : vues de face, de dos, de côté et de dessus, fil de fer, fond clair ou
  sombre, intensité de la lumière et contenu d'un glTF. Les modèles listés peuvent être envoyés à la corbeille, plusieurs
  à la fois.
- **Partager sur Discord via GitHub Pages.** Discord n'affiche pas de modèle 3D : **Share on GitHub Pages…** de la
  visionneuse écrit le `.glb` affiché, ou chacun de ceux sélectionnés, dans votre propre site GitHub Pages, sous forme
  d'une page qui le fait tourner dans n'importe quel navigateur, les pousse en un seul commit et copie les liens ; collé
  dans Discord, un lien s'affiche en carte avec l'image du modèle.
- **Cinq langues.** English, 繁體中文, 简体中文, 日本語 et 한국어 ; il suit le système jusqu'à ce que vous en choisissiez une dans Paramètres, et le changement
  est immédiat.

## Téléchargement

Prenez le dernier `Polylode-<version>-windows-x64.zip` sur la page [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), décompressez-le où vous
voulez et lancez `Polylode.exe`. Il contient tout ce qu'il lui faut : AnimeStudio (pour Endfield), le lecteur Unreal (pour Wuthering Waves et Silver Palace), un runtime .NET 10, l'importateur glTF et un
OpenGL logiciel pour les ordinateurs sans pilote de GPU.

Configuration : Windows 10 ou 11, 64 bits. Blender 4.x ou 5.x uniquement pour `.blend`.

## Guide d'utilisation

La fenêtre existe en anglais, chinois, japonais et coréen ; ce guide nomme ses boutons comme la fenêtre anglaise les affiche.

### 1. Premier démarrage

Décompressez la release où vous voulez et lancez `Polylode.exe`. La fenêtre suit la langue de Windows ; choisissez-en
une autre dans **Settings → Language**, le changement est immédiat. Les paramètres sont enregistrés à la saisie et se
trouvent, avec tous les caches, dans `%LOCALAPPDATA%\Polylode`. Si vous avez utilisé l'extracteur lorsqu'il faisait
partie d'IslandLife, ses paramètres, les tables de ressources d'Endfield, l'index de GF2 et les stockages sont déplacés
au premier démarrage : rien n'est reconstruit.

### 2. Paramètres

- **Dossier de sortie** — où vont les exports, un dossier par modèle : `<sortie>\<jeu>\<id du modèle>\`.
- **Formats** — `.glb`, FBX et `.blend` ; cochez ceux que vous voulez.
- **Poses** et **Expressions** — les poses d'exposition d'un personnage et ses expressions (shape keys ; les commandes et
  préréglages du visage d'Endfield), écrites dans son `.glb` comme animations à part ; chacune peut être désactivée.
- **Character shading** — pour Silver Palace, **Silver Palace — include character shaders and textures** est activé par défaut : chaque export complet écrit aussi `<modèle>.shaders` (avec les textures référencées et `texture_maps.json`) et, si Blender est défini, un `.shaded.blend`. Pour Endfield, GF2 et Wuthering Waves, l'ombrage Blender reste désactivé sauf si coché (quelques minutes par modèle).
- **Exports at once** — combien de modèles la file d'export convertit côte à côte (1–4, deux par défaut).
- **Exécutable Blender** — facultatif. Nécessaire uniquement pour `.blend` ; s'il est défini, chaque `.glb` et FBX est
  aussi relu dans Blender pour vérification.
- **Dossiers d'installation** — peuvent rester vides : l'analyse demande chacun et propose les copies trouvées dans vos
  bibliothèques Steam. Le dossier peut être celui du jeu, celui du dessus ou un dossier dans ses données. Un ✓ marque un
  chemin qui existe.
- **Outils** — laissez-les vides pour utiliser ce que le programme embarque : AnimeStudio (Endfield), le lecteur Unreal (Wuthering Waves et Silver Palace) et le runtime .NET. Wuthering Waves et Silver Palace demandent aussi chacun votre **fichier de clés AES** (un JSON avec `mainKey` et `dynamicKeys` pour votre version du client ; Silver Palace accepte aussi un fichier de mappage `.usmap` optionnel) : leurs fichiers sont chiffrés, et la clé est la vôtre, pas quelque chose que le programme peut embarquer. Avant la première analyse, le premier aperçu ou export, il cherche un fichier de clés que vous avez déjà — à côté du programme, dans son dossier de données, dans le dossier d'installation et celui du dessus, dans Téléchargements, Documents et Bureau (en recherchant un nom contenant `silver` pour Silver Palace) — et ne le demande que s'il n'en trouve aucun.

### 3. Analyser

Ouvrez la page d'un jeu et cliquez sur **Scan install**. La barre sous la ligne d'état nomme l'étape et la compte quand
c'est possible. Ce que coûte une première analyse :

- **Arknights: Endfield** construit ses tables de ressources depuis l'installation : des dizaines de minutes, par lots.
  Fermer le programme en cours de route ne perd rien ; l'analyse suivante reprend.
- **Girls' Frontline 2** indexe les bundles (quelques minutes) et vérifie quelles racines sont des modèles de personnage.
- **Wuthering Waves** lit ses tables de personnages dans les archives.
- **Silver Palace** monte ses archives chiffrées avec CUE4Parse à l'aide de vos clés AES (et `.usmap` optionnel) et vérifie les maillages squelettiques de chaque personnage.

Les analyses suivantes réutilisent tout jusqu'à la mise à jour du jeu. Relancez une analyse après une mise à jour ; un
aperçu ou un export GF2 vous prévient si l'installation a changé depuis son analyse.

### 4. Aperçu

Choisissez une ligne — la recherche filtre par personnage, tenue ou id — et cliquez sur **Preview** ou double-cliquez.
Le premier aperçu d'un modèle le convertit (de quelques secondes à une minute, avec sa propre barre) ; ensuite,
sélectionner la ligne l'affiche aussitôt depuis le cache. Dans la vue : **glisser avec le bouton gauche** fait tourner,
**avec le droit** déplace, la **molette** zoome. Chaque modèle est cadré entier et centré au chargement.

Un personnage qui a des poses joue la première, et le menu **Pose** sous la vue passe de l'une à l'autre ; la vue cadre
chaque pose là où elle place le personnage. Ses expressions sont dans un menu **Expression** à part (« None » en tête) :
celle choisie est tenue par-dessus la pose, si bien qu'une pose et une expression se voient ensemble.

Un aperçu reste tel qu'il a été fait la première fois. **Save GLB** copie directement le `.glb` d'origine prévisualisé vers le fichier choisi. **Convert again** convertit à nouveau la ligne choisie — après une
mise à jour de Polylode ou du jeu — et remplace celui du cache une fois le nouveau prêt ; d'ici là, l'ancien est gardé.

### 5. Exporter

Cochez les modèles (la case **Select all** coche ou décoche toutes les lignes affichées par la recherche, et est
partiellement cochée quand certaines le sont) et cliquez sur **Export ticked models**. La file en bas en traite autant à
la fois que **Settings → Exports at once** le permet : ⏳ en attente, ▶ en cours, ✓ écrit, ✗ échec — le journal à côté
dit pourquoi, chaque ligne marquée de son modèle quand plusieurs tournent. La barre sous la file compte les modèles ;
celle d'en dessous montre l'étape d'un modèle en cours d'écriture. Fermer la fenêtre pendant un export demande d'abord confirmation.

### 6. Visionneuse

La visionneuse liste les modèles du dossier de sortie, les plus récents d'abord. **Open file…**, un fichier déposé sur
la fenêtre ou `Polylode.exe <fichier>` (pour servir de programme « Ouvrir avec ») affichent tout `.glb`, `.gltf`,
`.fbx` ou `.obj`. **Front**, **Back**, **Left**, **Right** et **Top** tournent le modèle ; **Wireframe**, le bouton de
fond et **Light** changent son rendu. Le panneau de droite liste ce que contient un glTF — maillages, sommets, os, shape
keys et le mélange de chaque matériau — et signale un fichier écrit selon d'anciennes règles, à exporter de nouveau.
**Delete…** envoie les modèles sélectionnés (Ctrl- ou Maj-clic en choisit plusieurs), leurs fichiers frères et leurs
dossiers de textures à la corbeille.

### 7. Partager sur GitHub Pages (pour Discord)

Discord ne peut pas afficher un modèle 3D : un `.glb` publié là n'est qu'un téléchargement. Polylode partage un modèle comme
une page à part sur un site GitHub Pages de votre propre compte GitHub ; la page fait tourner le modèle dans n'importe quel
navigateur, et son lien s'affiche dans Discord en carte avec l'image du modèle. Aucun clone ; seul un fichier de plus de 12 Mo demande Git installé, pour le pousser (l'API d'envoi de GitHub refuse les requêtes plus grandes).

1. Ouvrez un `.glb` dans la visionneuse, ou sélectionnez-en plusieurs (Ctrl- ou Maj-clic), et appuyez sur
   **Share on GitHub Pages…**. Il indique les adresses où les modèles seront publics et demande avant de continuer. Un
   autre partage peut commencer pendant qu'un premier tourne : ils écrivent le site chacun leur tour.
2. La première fois, il ouvre la page de connexion de GitHub dans votre navigateur et affiche un code court (déjà copié) :
   saisissez-le et autorisez Polylode. Il ne demande que `public_repo` (créer et écrire des dépôts publics) et garde
   l'autorisation sur cet ordinateur seulement, chiffrée pour votre utilisateur Windows. **Settings → GitHub account → Sign out**
   l'oublie ; dans GitHub, Settings → Applications la révoque.
3. Il crée le dépôt public `polylode-models` dans votre compte (une fois) et envoie `models/<nom>/` pour chaque modèle (le
   modèle, une image de carte de 1200×630 dessinée comme l'aperçu, et la page) avec la liste des modèles du site, en un
   seul commit.
4. Le lien est copié : `https://<compte>.github.io/polylode-models/models/<nom>/`. La première fois, si Pages n'est pas encore
   activé pour le dépôt, le message propose **Open Pages settings** : choisissez **Deploy from a branch**, `main`, `/ (root)`
   et Save, une seule fois. (L'activer depuis le programme demanderait l'accès à tous vos dépôts privés, ce qu'il ne demande pas.)
5. Pages met une ou deux minutes à se mettre à jour ; collez ensuite le lien dans Discord.

**Poses.** Un `.glb` exporté porte toutes les poses que jouent ses écrans de personnage : d'abord les poses tenues,
puis les transitions entre elles (les clips `ui` d'un personnage d'Endfield, décodés depuis l'installation la première
fois, en une demi-minute ; les clips hors combat d'une tenue de Girls' Frontline 2 — caserne, garde-robe, chambre, fin —,
nommés une fois au premier export, quelques minutes ; les clips `CommonAnim/UiAnim` d'un personnage de Wuthering Waves sur
son propre squelette, décodés avec le lecteur de cette version, un lecteur plus ancien les omet). L'aperçu et la page
partagée ont un menu **Pose** pour passer de l'une à l'autre, et la carte montre la première. **Settings → Poses** le
désactive. Les expressions (**Settings → Expressions**) sont listées à part, dans un menu **Expression**, et celle
choisie y est aussi tenue par-dessus la pose. Seules les clés dont une pose a besoin sont écrites (une clé est omise là où le
mouvement entre ses voisines reste dans 0,1 mm et 0,01°), si bien qu'un modèle d'une trentaine de poses reste bien
sous les 100 Mo par fichier de GitHub.

Vous avez déjà un site Pages ? Indiquez son clone local dans **Settings → GitHub Pages site folder** : le partage y commite
alors et pousse avec Git.

Vous avez supprimé le dossier d'un modèle sur GitHub ? **Update the site's list** dans la visionneuse réécrit la page
d'accueil et la liste à partir des modèles encore présents sur le site ; rien d'autre que ces fichiers n'est envoyé.

Seul un `.glb` peut être partagé, jusqu'à 100 Mo (la limite par fichier de GitHub) ; partager à nouveau un modèle remplace
sa page. Tout ce qui est partagé est public : les modèles viennent de jeux, assurez-vous d'avoir le droit de les partager.
Le dossier du programme lui-même est refusé comme site.

#### Faire tourner un modèle dans Discord (Discord Activity)

Une carte de lien dans Discord est une image : Discord ne laisse que quelques sites placer quelque chose de manipulable
dans une discussion. Une Discord Activity le permet : avec l'**Application ID** d'une application Discord dans
**Settings → Discord Activity**, la page d'accueil du site partagé est aussi l'Activity de cette application ; ouvrez-la
depuis le menu des Activities de Discord dans un salon vocal ou textuel, choisissez un modèle, puis faites-le tourner,
zoomez, changez ses poses et ses expressions et réglez sa lumière (**Light**). Configurez l'application une fois dans le Discord Developer Portal : **Activities → URL
Mappings**, la racine `/` vers `<compte>.github.io/polylode-models` (sans `https://`) ; puis **Activities → Settings →
Enable Activities** ; sous **Installation**, cochez User Install et Guild Install. Partagez de nouveau un modèle après
avoir saisi l'ID pour que la page d'accueil soit réécrite. Le site sert ses propres copies de la visionneuse 3D et de
l'Embedded App SDK de Discord (avec leurs licences) : une Activity n'atteint rien hors de son site.

### Dépannage

- **Une explication ou un sélecteur de fichier s'ouvre avant une analyse, un aperçu ou un export** — un outil indispensable à la conversion n'est pas défini et n'était pas là où le programme cherche. Pour Wuthering Waves et Silver Palace, c'est le fichier de clés AES : la fenêtre explique ce que c'est ; choisissez votre fichier de clés ou collez la clé (`0x` et 64 chiffres hexadécimaux, ou JSON), elle est enregistrée comme fichier de clés. Dans les deux cas, c'est retenu.
- **« …has not been set » ou « …is not there »** dans le journal — corrigez ce chemin dans **Settings**.
- **« This file's size could not be measured »** — la visionneuse n'a pas pu lire l'étendue du fichier (un FBX 7.5, par
  exemple) ; la vue est à l'origine, zoomez avec la molette.
- **Aucun `.blend` écrit** — indiquez l'exécutable Blender dans **Settings**.
- **« git push failed » lors d'un partage** — Git ne peut pas pousser vers le dépôt du site : connectez Git à GitHub (par
  exemple avec Git Credential Manager) et vérifiez que vous pouvez pousser depuis ce dossier. **« The site folder's origin is
  not a GitHub repository »** — le dossier doit être un clone d'un dépôt GitHub.
- **Autre échec** — le journal en bas garde chaque ligne affichée par l'analyse ou l'export.

## Compiler depuis les sources

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor          # la fenêtre depuis les sources
.venv\Scripts\python -m pytest tests                # tests
.venv\Scripts\python build.py --dotnet <dossier dotnet>   # dist\Polylode\Polylode.exe, puis son autotest
```

La compilation passe par Nuitka (un compilateur C est nécessaire : celui de Visual Studio), copie à côté du programme AnimeStudio, un runtime .NET 10
(`--dotnet`, par défaut `DOTNET_ROOT`) et l'OpenGL logiciel, puis lance `Polylode.exe --selftest`, qui charge chaque convertisseur, le QML de
l'aperçu et un vrai `.glb` ; s'il manque quoi que ce soit, la compilation échoue.

Le lecteur Unreal embarqué (pour Wuthering Waves et Silver Palace) est compilé par `tools/wuwa_cli/build.ps1` (voir son `README.md`) et passé à la compilation avec `--wuwa-reader` ; les workflows font les deux. `tools/screenshots.py` reprend les captures ci-dessus avec l'analyse et l'aperçu de la fenêtre elle-même.

## CI/CD

- **CI** (`.github/workflows/ci.yml`) — à chaque push et pull request vers `main` et `dev` : lint, tests et autotest sous Windows.
- **Release** (`.github/workflows/release.yml`) — à chaque push vers `main` : tests, compilation Nuitka avec l'autotest du programme empaqueté, et une
  GitHub Release avec le programme compressé.

Le travail se fait sur `dev` ; `main` est ce qui est publié.

## Organisation

```
polylode/extractor/      la fenêtre, les analyses, les tâches, l'aperçu, la visionneuse, les langues
polylode/endfield/       Arknights: Endfield — tables de ressources, conversion, scène FBX
polylode/gf2/            Girls' Frontline 2 — bundles, liste jouable, conversion, cuisson des calques des yeux
polylode/wuthering_waves/  Wuthering Waves — tables des rôles, assemblage des modèles d'affichage
polylode/silver_palace/    Silver Palace — lecture d'archives, assemblage des modèles de héros, conversion de scènes
polylode/interchange/    les écrivains glTF et FBX (sans Blender)
tools/                   scripts Blender, l'icône, la vérification par le SDK FBX, les sources du lecteur Unreal (WuWa et Silver Palace), AnimeStudio
tests/                   pytest
docs/                    captures, notes sur les outils, architecture, points ouverts, traductions du README
build.py, main.py        le programme empaqueté
```

## Licence et contenu

Le code de Polylode est sous GNU LGPL 2.1 (`LICENSE`) ; AnimeStudio, qu'il embarque, est sous MIT (`tools/AnimeStudio/LICENSE`). Polylode ne contient
aucun contenu de jeu : il convertit les fichiers des installations de votre propre ordinateur, et ce qu'il écrit y reste. Les captures montrent un modèle converti depuis l'installation de l'auteur. Ne l'utilisez qu'avec des
jeux que vous possédez et respectez leurs conditions.
