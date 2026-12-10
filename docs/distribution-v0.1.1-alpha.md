# Distribution d’Olala XDNA2 v0.1.1-alpha

## Architecture retenue pour le candidat

Distribuer une **archive Linux x86_64 déplaçable** avec un moteur natif, une commande `olala`, le greffon Safe2 et les programmes AIE déjà compilés. Le même GGUF officiel Safe2 sert aux profils CPU et hybride. Il est téléchargé séparément et reste réutilisable entre versions. Cible initiale de qualification pour l’hybride, **Ubuntu 26.04, Krackan NPU6, noyau `7.0.0-48-generic`, firmware `1.1.2.64`**. Les profils existants sont des références. L’archive relogeable et son ABI restent à qualifier. [Profils et empreintes](../STATUS.md#profils-validés-sur-krackan) · [Qualification AMD](https://rocm.github.io/FastFlow-SDK/reference/hardware/)

Le format proposé est `olala-xdna2-0.1.1-alpha-linux-x86_64.tar.gz`. L’utilisateur peut décompresser et exécuter le dossier lui-même, ou demander au futur installateur de le placer dans un préfixe versionné. Ce modèle convient à un moteur lié dynamiquement à l’ABI de l’hôte et à un périphérique DRM déjà configuré. Un paquet `.deb` apporte surtout une intégration système. AppImage ajoute une couche d’exécution, et un conteneur doit encore recevoir les droits sur `/dev/accel`. L’archive reste le format principal pour l’alpha.

### Ce qu’exécutent les profils

| Élément | Nécessaire pour le CPU | Supplément pour XDNA 2 |
|---|---|---|
| Application | Lanceur `olala`, `llama-cli` pour le chat, `llama-server` pour l’API locale, bibliothèques privées de leur build GGML et llama.cpp | Même moteur, greffon `libolala-native-mamba.so` chargé à la demande |
| Modèle | GGUF Olala Q8_0 Safe2, tokenizer et template incorporés | Même fichier. Le greffon prépare les poids des projections sélectionnées à partir du GGUF. |
| Programmes | Aucun | Une paire XCLBIN + transaction pour chacune des formes M128, M256 et M512 avec le chemin adaptatif. En mode non adaptatif, le serveur pilote appelle M128 ou M512 sur les formes admissibles. |
| Bibliothèques hôte | Chargeur ELF, glibc, `libstdc++`, `libgcc_s`, `libgomp` pour OpenMP et OpenSSL 3 si la construction retenue le demande | `libhrx.so.0` dans l’arborescence privée. Pilote `amdxdna`, firmware compatible et ouverture `O_RDWR` du périphérique par la session de l’utilisateur. |

Le [lanceur Safe2 existant](../scripts/native-chat.sh) configure le greffon, le répertoire des programmes et le chemin adaptatif. Le [greffon](../src/native_hrx.cpp) appelle HRX et charge `.xclbin` et `.txn` directement. Il exécute la projection d’entrée Mamba éligible sur le NPU. La récurrence et le décodage restent sur le CPU. Le chemin standard Safe2 ne requiert ni travailleurs Python, ni conversion Q4NX, ni panneaux de poids distribués séparément. `olala doctor` doit expliquer qu’un profil NPU actif peut produire zéro dispatch sur un prompt court et que cela relève du seuil de préremplissage. Les journaux du moteur devront permettre de vérifier le déport effectif sur une entrée admissible. [Export des programmes IRON](../scripts/export-projections.py) · [Contrôle des accès](../scripts/check-accelerators.py)

**Construction chez le mainteneur.** Fork OVH `7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a`, patchs Safe2 et en-têtes GGML épinglés, CMake, GCC/C++, Python et FastFlow SDK 0.1.0 avec IRON, outils MLIR-AIE, Peano et assemblage XCLBIN. Enregistrer révisions, options, sources des objets AIE et empreintes des trois paires. Publier leur recette et les notices avec le produit si la publication est autorisée. Ces outils, ainsi que les corpus, bancs, activations, workers expérimentaux, HIP et Vulkan, restent dans le périmètre de construction ou de recherche. L’utilisateur ne les installe pas pour exécuter Safe2. [Recette actuelle](protocoles-experimentaux.md#déport-natif-multicouche) · [SDK autonome AMD](https://github.com/ROCm/FastFlow-SDK/releases/tag/fastflow-sdk-v0.1.0)

## Résultat de l’inventaire binaire

Inspection statique de `DT_NEEDED`, `DT_RUNPATH`, des versions de symboles et des options CMake. Les archives actuelles servent à dimensionner le candidat. Elles ne constituent pas une chaîne de livraison.

| Fichier ou fermeture de dépendances | Observation locale |
|---|---|
| CLI historique `.work/build-hybrid/bin/llama-cli` | 22 796 808 octets pour le binaire et ses bibliothèques privées transitives, hors liens et bibliothèques hôte. Le CLI tire aussi `libllama-server-impl.so`, `libmtmd.so` et OpenSSL 3. `LLAMA_CURL=OFF` ne supprime pas cette liaison OpenSSL. |
| Serveur du pilote `.work/bf16-boundary/build/bin/llama-server` | 20 806 840 octets pour la fermeture privée. Cette compilation configure `LLAMA_OPENSSL=OFF` et dépend d’une autre copie des bibliothèques GGML et llama.cpp. |
| ABI des deux fermetures | Exigences maximales observées `GLIBC_2.43`, `GLIBCXX_3.4.32`, `CXXABI_1.3.15`. GGML CPU et `models/olala.cpp` ont été compilés avec `-march=native`. Les exécutables et le greffon ont des `RUNPATH` absolus vers le dépôt de travail. |
| `libolala-native-mamba.so` et HRX | Le greffon de 52 576 octets lie `libggml-base.so.0`, `libggml-cpu.so.0` et `libhrx.so.0`. Le `libhrx.so.0.1.0` AMD de 14 910 953 octets ne déclare que des bibliothèques système, sans dépendance ELF à FLM, XRT ou Python. Son `RUNPATH` est déjà relatif. |
| Programmes Safe2 | Les six fichiers `mamba-fused-{128,256,512}.{xclbin,txn}` totalisent **376 031 octets**. Les autres formes, programmes latents et variantes de décodage sont dédiés aux profils expérimentaux. |

Construire CLI, serveur, GGML et greffon **ensemble** à partir d’une seule recette Safe2 gelée. Le greffon échange des `ggml_tensor` avec le moteur et un SONAME commun ne garantit pas la compatibilité des deux builds locaux. Installer des `RUNPATH` de type `$ORIGIN/../lib` pour les exécutables et `$ORIGIN` pour leurs bibliothèques, en préservant les liens SONAME privés. Le lanceur déduit son préfixe de son propre emplacement et résout les chemins du greffon et des programmes sans répertoire courant imposé. Contrôler aussi les dépendances chargées par `dlopen` et l’absence de repli sur d’autres bibliothèques GGML du système. La fermeture transitivement liée à OpenSSL est à recalculer selon les options du candidat. Le TLS des téléchargements relève de l’outil d’installation, séparément de l’API HTTP locale. [Résolution `$ORIGIN` et `DT_RUNPATH`](https://man7.org/linux/man-pages/man8/ld.so.8.html)

Première cible de build, ABI Ubuntu 26.04 et ISA explicite à choisir avec contrôle fonctionnel avant diffusion. **x86-64-v3** est une cible portable candidate pour la base CPU, avec variantes spécialisées seulement sous garde ISA et si leur comportement est requalifié. Il faut remplacer aussi l’option `-march=native` appliquée à `models/olala.cpp`. Les binaires actuels ne permettent pas de promettre le support d’Ubuntu 24.04 ni d’un autre CPU. Le passage à une ABI glibc antérieure demanderait une compilation sur cette base et une qualification séparée du pilote applicable. Le chargeur et glibc restent fournis par l’hôte.

## Contenu minimal et licences

```text
olala-xdna2-0.1.1-alpha/
  install                         futur lanceur d’installation locale
  bin/olala                       interface utilisateur
  bin/llama-cli
  bin/llama-server
  lib/                            fermeture privée commune et liens SONAME
    libolala-native-mamba.so
    libhrx.so.0                   fichier AMD inchangé ou lien vers son fichier versionné
  share/olala/programs/safe2/      trois paires mamba-fused-*.xclbin et *.txn
  share/olala/manifest.json        cible, hashes, tailles, provenance et modèle autorisé
  share/olala/licenses/           licences, notices et inventaire par composant
  README.txt                      démarrage rapide en français et anglais
```

| Composant | Base de redistribution examinée | Décision proposée |
|---|---|---|
| Projet et fork OVH llama.cpp/GGML | MIT aux révisions consultées. Le fork inclut notamment la notice JSON for Modern C++. | Distribuer les binaires avec leurs textes, le lien vers le fork épinglé, le jeu de patchs et les sources correspondantes. Inventorier toute dépendance effectivement embarquée. |
| HRX de FastFlow SDK 0.1.0 | Le paquet exact fournit `licenses/hrx-LICENSE`, Apache-2.0 avec exceptions LLVM. Runtime wheel `fastflow-sdk-runtime` déclare MIT et Apache-2.0 pour l’ensemble de son contenu. | Embarquer uniquement le runtime `libhrx.so.0` inchangé avec sa notice et celles applicables. Exclure les moteurs FLM, l’archive complète et les utilitaires secondaires. Le HRX SDK local dérive de `2a08124b4465b3fd917409f78aa28be04fa2fd0e`. |
| Programmes générés Safe2 | `export-projections.py` appelle `IRON GEMM(HIGHEST)`, pas le moteur FLM. `IRON-LICENSE` du wheel est Apache-2.0. Les sources GEMM MLIR-AIE examinées, dont `mm.cc` et `mm_aie2p.h`, indiquent Apache-2.0 avec exception LLVM et incluent l’AIE API. | Finaliser la provenance des objets, des en-têtes et du contenu généré dans chacun des trois XCLBIN/PDI et transactions, puis livrer les notices correspondantes. Les licences du compilateur et les conditions du code effectivement incorporé se vérifient séparément. |
| Précompilés FastFlowLM 1.0.14 dans l’archive AMD | `FastFlowLM-LICENSE_BINARY.txt` autorise la redistribution inchangée avec sa licence. Le kit source et les versions plus récentes ont leurs propres termes. | Hors du paquet Safe2. Une future extension BF16 MEDIUM vérifiera, pour chaque octet repris ou transformé, la licence de la version qui l’a fourni. |
| GGUF officiel | Apache-2.0 à la révision épinglée. L’éditeur publie `LICENSE` et `NOTICE`, qui crédite notamment le tokenizer Qwen. | Téléchargement direct OVHaiLLM par l’utilisateur, avec références et notices dans le catalogue. Une redistribution de poids ou dérivé conserverait les notices et indiquerait les changements. |
| Pilote, firmware et bibliothèques hôte | Pilote et firmware distribués par la plateforme, chacun avec ses propres termes. Les DSO système gardent leurs propres licences. | Utiliser l’installation existante. Les copies éventuelles de DSO système demanderaient un examen supplémentaire. |

Le runtime HRX examiné peut être séparé du paquet AMD sous ses propres conditions. L’archive SDK d’origine de 41 513 581 octets correspond au `SHA256SUMS` archivé, `d0be1721381d79c4148610c762e8af9d0a0a97f2abb94e8bf7d68f4002793aa9`. Le `libhrx` extrait a l’empreinte `748a8d1554b5e7059d0639a4a5b5263efc4f9a8fe30d393575c51d04c13c7c11`, identique sous les trois noms livrés. Garder source d’origine, version, SHA-256 et licence dans l’inventaire. Si le sous-ensemble HRX seul échoue à la qualification, le lot AMD intact peut servir de dépendance locale vérifiée. Le choix dépend de la fermeture réellement nécessaire. [Notices du dépôt](../THIRD_PARTY_NOTICES.md) · [Sources HRX](https://github.com/ROCm/hrx-system) · [Licence Apache](https://www.apache.org/licenses/LICENSE-2.0) · [Release AMD exacte](https://github.com/ROCm/FastFlow-SDK/releases/tag/fastflow-sdk-v0.1.0)

## Installation locale et vérification du modèle

Le futur installateur propose un préfixe utilisateur, par défaut `~/.local/opt/olala-xdna2`, ou `--prefix` pour un dossier choisi. Il vérifie l’archive avant extraction, installe dans un répertoire temporaire du même système de fichiers, puis active la version après validation des fichiers. Les versions partagent un cache de modèles par SHA-256 sous le préfixe. Une mise à jour conserve le modèle et une version précédente activable. Le lanceur peut être appelé par son chemin complet ou ajouté au `PATH` à l’initiative de l’utilisateur. Les réglages Ubuntu, les groupes, le pilote et le mode NPU relèvent de l’hôte. Un défaut d’accès NPU est annoncé par `doctor`. En mode `auto`, le profil CPU peut être choisi avant le chargement avec diagnostic explicite. `--backend npu` échoue clairement si un prérequis manque. Une erreur HRX pendant une requête doit remonter à l’utilisateur.

La confiance initiale repose sur une liste des sommes signée et une clé publique de projet obtenue par un canal officiel distinct de l’archive. La liste fixe le SHA-256 de l’archive et le manifeste inclus fixe ceux des fichiers et des ressources téléchargeables. La proposition de démarrage utilise OpenSSL CLI pour vérifier une signature détachée avant la première extraction. À l’installation, contrôler les chemins, les liens relatifs autorisés et les modes des entrées. Un verrou par préfixe protège l’installation et la bascule de version. Les outils hôte d’installation envisagés sont un shell, `tar`, `gzip`, `sha256sum`, `openssl` et un client HTTPS avec les certificats système pour le mode en ligne. L’exécution hors ligne utilise les fichiers déjà validés.

**Entrée catalogue Safe2 vérifiée sur l’API Hugging Face à la révision exacte**, sans téléchargement du modèle pendant cet audit.

| Champ | Valeur |
|---|---|
| Dépôt | `OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF` |
| Révision | `f0bade9a063e59c30c6418b1f1e38700a93fc6c9` |
| Nom | `Olala-v1.0-mini-7A1B-q8_0-safe2.gguf` |
| Taille | `6876038592` octets, environ 6,40 Gio |
| SHA-256 des octets GGUF | `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7` |
| URL | `https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/resolve/f0bade9a063e59c30c6418b1f1e38700a93fc6c9/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf` |

Le SHA-256 historique et l’OID LFS publié pour ce fichier concordent. Les fichiers `LICENSE` et `NOTICE` sont présents à la même révision. Pendant le téléchargement, conserver un `.part` dans le cache cible et reprendre uniquement si le serveur confirme une réponse partielle cohérente. Un serveur qui recommence au début impose de réinitialiser ce fichier. Vérifier la taille, calculer le SHA-256 intégral sur les octets écrits et activer le fichier par renommage atomique sous verrou. Un téléchargement incomplet ou dont la somme diffère ne devient jamais actif. Un `model import` hors ligne utilise exactement le même contrôle. L’`ETag` ou une redirection de l’hébergeur ne remplace pas le digest du manifeste. [Métadonnées du Hub](https://huggingface.co/api/models/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9) · [Carte du GGUF](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF) · [Documentation des révisions Hugging Face](https://huggingface.co/docs/huggingface_hub/package_reference/file_download)

### Interface proposée

Exemple pour le futur lot, avec l’archive, la liste signée et sa signature dans le dossier courant. `install` et `olala` sont les noms de l’interface à implémenter.

```bash
set -e
openssl dgst -sha256 -verify /chemin/de/confiance/olala-release.pub \
  -signature SHA256SUMS.sig SHA256SUMS
sha256sum --strict -c SHA256SUMS
tar -xzf olala-xdna2-0.1.1-alpha-linux-x86_64.tar.gz
cd olala-xdna2-0.1.1-alpha
prefix="$HOME/.local/opt/olala-xdna2"
./install --prefix "$prefix"
"$prefix/bin/olala" doctor
"$prefix/bin/olala" model pull safe2
"$prefix/bin/olala" chat --backend auto
"$prefix/bin/olala" serve --backend auto --host 127.0.0.1 --port 8080
```

`doctor` indique l’ABI, le modèle, le backend choisi et le résultat d’une tentative réelle d’ouverture du NPU. Le serveur écoute par défaut en local et fournit l’API du fork. L’usage CPU reste accessible avec `--backend cpu` et la demande explicite du NPU avec `--backend npu`. Les seuls réglages de cache et de fichiers ajoutés par l’application appartiennent à son préfixe.

## Points à fermer avant un candidat distribuable

1. **Sceller la construction Safe2.** Épingler le jeu de patchs minimal et ses en-têtes. Les builds historiques CLI et serveur sont des checkouts modifiés dont les ensembles de patchs ne sont pas identiques. Fixer la cible ISA et les options TLS, puis obtenir les empreintes des binaires et des programmes d’une compilation propre. Comparer les transactions et les PDI internes si le conteneur XCLBIN contient des métadonnées variables.
2. **Fermer la provenance juridique et binaire.** Relier chaque fichier livré à un composant, un commit ou une release, une licence et des notices. L’examen des notices de `mm.cc` et `mm_aie2p.h` est un indice précis pour Safe2, mais la nomenclature complète de l’image compilée reste à établir. Vérifier les bibliothèques et chargements implicites depuis une copie déplacée sans checkout ni SDK de compilation.
3. **Qualifier le préfixe et les profils.** Sur Krackan, vérifier le chargement CPU et le déport NPU réel avec ce binaire, les trois formes revendiquées, puis une réponse CLI et l’API HTTP locale. Vérifier aussi les cas périphérique indisponible, modèle partiel et mise à jour interrompue. Ces contrôles sont destinés à une étape ultérieure autorisée. Le pilote accepté et la campagne suspendue de 600 tâches gardent leur statut.

**English summary.** Ship a relocatable Linux x86_64 tarball with one patched Olala engine, a CPU mode, a Safe2 XDNA plug-in, the small HRX runtime and three precompiled program pairs. Fetch the pinned official Safe2 GGUF directly from OVHaiLLM and verify its byte length and SHA-256 before activation. End users need no compiler, IRON, Peano or Python runtime. Native host ABI and NPU access remain prerequisites. The current development builds have absolute RUNPATHs and nonportable CPU flags. A clean mixed CLI/server build, a complete AIE artifact license inventory and functional testing of the relocated bundle remain release gates. This document specifies the architecture only.
