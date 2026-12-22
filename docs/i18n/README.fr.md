# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · **Français** · [Deutsch](README.de.md)

**[Télécharger la dernière version](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[Guide pas à pas (en anglais)](../guide.md)** ·
[Compiler depuis les sources](#compiler-depuis-les-sources)

## Description

Polylode lit les modèles de personnages des jeux installés sur votre PC et les écrit en fichiers texturés et riggés : glTF
(`.glb`), FBX et Blender (`.blend`). C'est un programme de bureau Windows : analysez un jeu, regardez un modèle en 3D, cochez
ceux que vous voulez et exportez-les.

[![Vidéo de présentation](../../Description/Images/intro_en.webp)](../../Description/Videos/intro_en.mp4)

**[▶ Voir la vidéo de présentation](../../Description/Videos/intro_en.mp4)** — De la recherche d'un jeu au fichier terminé, en une minute environ.

| | |
|---|---|
| ![Analyse d'une installation](../../Description/Images/scan.png) | ![La liste des modèles et l'aperçu 3D](../../Description/Images/preview.png) |
| *Analyse d'une installation* | *La liste des modèles et l'aperçu 3D* |
| ![Export de plusieurs modèles](../../Description/Images/export.png) | ![La visionneuse de modèles](../../Description/Images/viewer.png) |
| *Export de plusieurs modèles* | *La visionneuse de modèles* |

L'interface existe en anglais, chinois traditionnel, chinois simplifié, japonais et coréen. Cette page cite les libellés anglais.

## Jeux pris en charge

| Jeu | Ce que vous obtenez | Ce qu'il faut |
|---|---|---|
| Arknights: Endfield | Tous les personnages jouables | L'installation |
| Girls' Frontline 2: Exilium | Les tenues de tous les personnages jouables | L'installation |
| Wuthering Waves | Les modèles de présentation de tous les personnages jouables | L'installation et un fichier de clés AES |
| Silver Palace | Les modèles de tous les personnages jouables | L'installation et un fichier de clés AES ; le fichier `.usmap` est facultatif |
| Conversions existantes | Les modèles terminés des dossiers `*_Converted` | Ces dossiers ; chaque fichier est copié après vérification de son SHA-256 |

Polylode ne contient ni fichiers de jeu ni clés.

## Premiers pas

Il faut Windows 10 ou 11 en 64 bits. Blender 4.x ou 5.x n'est nécessaire que pour `.blend`.

1. **Téléchargez** `Polylode-<version>-windows-x64.zip` depuis
   [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), décompressez-le où vous voulez et lancez
   `Polylode.exe`. Rien n'est installé, et tout le nécessaire est dans le dossier.
2. **Trouvez vos jeux.** Ouvrez **Settings**, choisissez un dossier de sortie et cliquez sur **Find games in Steam**, ou
   sélectionnez vous-même l'installation.
3. **Analysez.** Ouvrez la page d'un jeu et cliquez sur **Scan install**. La première analyse d'un jeu est la plus longue ; la
   liste est conservée et réapparaît au démarrage suivant.
4. **Regardez l'aperçu.** Sélectionnez une ligne et cliquez sur **Preview**. Glissez avec le bouton gauche pour tourner, avec
   le droit pour déplacer, et utilisez la molette pour zoomer.
5. **Exportez.** Cochez les modèles et cliquez sur **Export ticked models**. Les fichiers sont dans
   `<dossier de sortie>\<jeu>\<id du modèle>\`.

## Utilisation

### Analyser

| Jeu | La première analyse |
|---|---|
| Arknights: Endfield | Construit un index de l'installation par lots : plusieurs dizaines de minutes. Vous pouvez l'arrêter à tout moment ; l'analyse suivante reprend |
| Girls' Frontline 2 | Indexe les fichiers du jeu : quelques minutes |
| Wuthering Waves | Lit les tables de personnages dans les archives |
| Silver Palace | Ouvre les archives chiffrées et vérifie les pièces de chaque personnage |

Les analyses suivantes réutilisent ce travail jusqu'à la mise à jour du jeu. **Stop scan** arrête une analyse en cours, et la
liste précédente reste jusqu'à la fin d'une nouvelle.

### Clés AES

Les archives de Wuthering Waves et de Silver Palace sont chiffrées. Polylode a besoin des clés de votre version du jeu : un
fichier JSON avec `mainKey` et `dynamicKeys`. Avant la première analyse, le premier aperçu ou le premier export, il en cherche
un à côté du programme, dans `%LOCALAPPDATA%\Polylode`, dans le dossier d'installation et celui du dessus, puis dans
Téléchargements, Documents et le Bureau. S'il n'en trouve pas, il vous demande de choisir un fichier ou de coller une clé.

La page de Wuthering Waves propose deux autres moyens : **Discover AES keys** cherche dans vos propres fichiers de jeu (toutes
les versions ne conviennent pas), et **Download public AES keys…** les récupère auprès d'un projet tiers si vous acceptez. Les
deux vérifient les clés sur votre installation avant de les enregistrer.

### Aperçu

Le premier aperçu d'un modèle le convertit, ce qui prend de quelques secondes à quelques minutes ; ensuite il s'ouvre aussitôt.
Les personnages qui ont des poses ou des expressions ont un menu pour chacune, et l'expression est maintenue sur la pose
choisie. **Shading** passe d'un éclairage de studio à une approximation du rendu du jeu. **Save GLB as…** enregistre le fichier,
et **Convert again** le refait après une mise à jour de Polylode ou du jeu.

### Exporter

La file et le journal s'ouvrent au début de l'export, et plusieurs modèles sont convertis à la fois (**Settings → Exports at
once**).

- **Stop all** et **Retry failed** agissent sur toute la file ; un clic droit sur une ligne n'agit que sur elle.
- Le journal dit pourquoi un modèle a échoué. Les autres continuent.
- Double-cliquez sur un modèle terminé pour l'ouvrir dans la visionneuse.

| Touche | Action | Touche | Action |
|---|---|---|---|
| Espace | Cocher les lignes sélectionnées | F5 | Analyser |
| Entrée | Aperçu | Ctrl+J | Afficher ou masquer la file et le journal |
| Ctrl+F | Rechercher | Ctrl+1 … Ctrl+9 | Changer de page |

### Regarder et partager

Le **Model viewer** liste les modèles de votre dossier de sortie et ouvre tout fichier `.glb`, `.gltf`, `.fbx` ou `.obj`. Déposez
un fichier n'importe où dans la fenêtre, ou choisissez `Polylode.exe` dans « Ouvrir avec ». Il offre des vues fixes, un affichage
filaire, un fond clair ou sombre et la liste de ce que contient un glTF.

**Share on GitHub Pages…** publie des fichiers `.glb` sous forme de pages web dans votre propre compte GitHub, où chacun peut
tourner le modèle dans son navigateur. Dans Discord, le lien s'affiche comme une carte avec l'image du modèle, et le site peut
aussi servir de Discord Activity. Tout ce que vous partagez est public : assurez-vous d'en avoir le droit. Les étapes sont dans
le [guide](../guide.md#share).

## Contenu des fichiers

| Format | Contient | Convient à |
|---|---|---|
| `.glb` | Les pièces que le jeu affiche, avec squelette, shape keys, poses, expressions et textures intégrées | Visionneuses web et tout logiciel 3D |
| FBX | Le même modèle avec ses pièces masquées (niveaux de détail inférieurs, autres versions d'une pièce), textures intégrées et un fichier de données `.islandlife.json` | Blender, Unity, Maya |
| `.blend` | Comme le FBX, avec les couches de matériaux conservées comme de vraies couches | Blender |

- Polylode écrit lui-même les `.glb` et les FBX. Si Blender est configuré, chaque fichier y est aussi relu pour contrôle.
- Les matériaux suivent les règles lues dans les shaders de chaque jeu : découpes, transparence, reflets des yeux et émission.
  Les effets que ces formats ne savent pas contenir sont intégrés aux textures.
- Le fichier `.islandlife.json` contient ce que le FBX ne peut pas porter : la table des os humanoïdes, les valeurs d'origine des
  matériaux, les chaînes oscillantes et leurs collisionneurs. Une valeur que le jeu ne donne pas est notée absente, jamais devinée.
- Les exports de Silver Palace comprennent aussi un dossier `.shaders` avec les textures et l'ombrage de personnage pour Blender.
  Pour les autres jeux, activez-le dans Settings.

## En cas de problème

| Ce que vous voyez | Que faire |
|---|---|
| Une boîte de dialogue demande un fichier avant une analyse, un aperçu ou un export | Un fichier nécessaire est introuvable. Pour Wuthering Waves et Silver Palace, c'est le fichier de clés AES : choisissez-le ou collez la clé |
| « … is not set » ou « … does not exist » | Corrigez ce chemin dans **Settings** |
| Pas de fichier `.blend` | Indiquez l'exécutable de Blender dans **Settings** |
| Le jeu a été mis à jour | Analysez-le de nouveau, et utilisez **Convert again** pour les anciens aperçus |
| Autre chose | Ouvrez **Queue and log** : toutes les lignes écrites par la tâche y sont |

Les paramètres et les caches sont dans `%LOCALAPPDATA%\Polylode`.

## Compiler depuis les sources

Il faut Windows et Python 3.14. Pour le programme empaqueté, il faut aussi le compilateur C++ de Visual Studio et un runtime
.NET 10.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # le lancer depuis les sources
.venv\Scripts\python -m pytest tests                      # tests
.venv\Scripts\python build.py --dotnet <dossier dotnet>   # dist\Polylode\Polylode.exe, puis son autotest
```

`build.py` remplace `dist\Polylode`. Le programme empaqueté a aussi besoin du lecteur Unreal Engine, à compiler d'abord avec
[`tools/wuwa_cli`](../../tools/wuwa_cli/README.md).

> [!WARNING]
> Si `silverpalace-keys.json` se trouve à côté de `build.py`, la compilation le copie en clair dans le paquet. Ne donnez ce
> paquet à personne.

Le travail se fait sur `dev`. Un push sur `main` compile et publie une version.

| Document (en chinois traditionnel) | Contenu |
|---|---|
| [docs/architecture.md](../architecture.md) | L'organisation du programme |
| [docs/tools.md](../tools.md) | Lignes de commande, dossiers, compilation et contrôles, et un index des autres notes |
| [docs/TODO.md](../TODO.md) | Ce qui reste à faire |

## Licence et contenu

Polylode est sous GNU LGPL 2.1 ([LICENSE](../../LICENSE)) ; l'AnimeStudio qu'il embarque est sous MIT
([tools/AnimeStudio/LICENSE](../../tools/AnimeStudio/LICENSE)). Il convertit les fichiers des installations de votre propre
ordinateur, et rien n'en sort sauf si vous le partagez. Ne l'utilisez qu'avec des jeux que vous possédez et respectez leurs
conditions. Les captures montrent des modèles convertis depuis les installations de l'auteur.
