# llama-xdna2

[English](README.en.md) · [Téléchargements et vérification](docs/telechargements-v0.1.2-alpha.md) · [v0.1.1-alpha publiée](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha)

**llama-xdna2** est un moteur d’inférence GGUF locale sous Linux, avec un backend hybride spécialisé AMD XDNA 2. **Olala**, le LLM d’OVHcloud, est le modèle spécifiquement optimisé. Le projet indépendant `olala-xdna2` utilise llama.cpp/GGML via le fork OVH.

[Préversion v0.1.2-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.2-alpha) · [Binaire CPU générique](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz) · [Binaire Krackan CPU/NPU](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz)

[1. Utilisateurs](#1-utilisateurs) · [2. Développeurs](#2-développeurs) · [3. Chercheurs](#3-chercheurs)

## 1. Utilisateurs

### Choisir une distribution

| Distribution | Prérequis et périmètre vérifié |
|---|---|
| `linux-x86_64-generic` · CPU | Linux x86-64, `/proc`, glibc 2.39 ou plus récente, `GLIBCXX_3.4.32`. Les commandes ont été vérifiées sur Krackan physique dans Ubuntu Base 24.04.5 isolé, sans accès NPU, avec Python 3.12. Sous QEMU utilisateur, le moteur a généré du texte avec `qemu64` sans AVX et `Haswell-noTSX` en AVX2 sans AVX-512. |
| `linux-x86_64-krackan` · CPU et hybride XDNA 2 | Krackan physique, AMD Ryzen AI 5 340, Ubuntu 26.04 x86-64, noyau `7.0.0-48-generic`, glibc 2.43, Python 3.14, Bash et `realpath`. Le mode hybride requiert le pilote `amdxdna`, le firmware `1.1.2.64` vérifié et un accès en lecture-écriture à `/dev/accel/accel0`. HRX et les images AIE sont fournis. |

Les deux lots utilisent le chargeur ELF x86-64, `libstdc++.so.6`, `libgcc_s.so.1` et `libgomp.so.1`. Le lot générique fonctionne sans HRX, NPU, NumPy ni `ml_dtypes`. Les essais QEMU couvrent la sélection des kernels et une génération courte. Les autres processeurs physiques restent hors du périmètre vérifié. Prévoir 6,40 Gio pour le GGUF Safe2 ou 12,66 Gio pour Olala BF16, en plus de la mémoire nécessaire au contexte. [Prérequis](PREREQUISITES.md) · [Qualification CPU générique](docs/validation-cpu-generic-v0.1.2-alpha.md)

### Vérifier et installer

Placer l’archive choisie, l’installateur, `SHA256SUMS`, sa signature et la clé publique dans le même dossier. Comparer l’empreinte SPKI de la clé avec celle du canal officiel déjà authentifié. Cette commande vérifie la signature avec OpenSSL, contrôle l’installateur et l’archive choisie, puis installe dans `~/.local`, sans sudo, clone Git ni compilation. La [page de téléchargement](docs/telechargements-v0.1.2-alpha.md) réunit les sept fichiers de la préversion.

```bash
archive=llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz
# archive=llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz

key=llama-xdna2-release-public.pem
expected_spki=ea494f3394a15759830da4d1880eb14c935418aff78317c3eef2b7b5628b1e41
actual_spki=$(openssl pkey -pubin -in "$key" -outform DER | sha256sum | awk '{print $1}')

test "$actual_spki" = "$expected_spki" &&
  openssl dgst -sha256 -verify "$key" -signature SHA256SUMS.sig SHA256SUMS &&
  checksums=$(awk -v archive="$archive" '
    $2 == "install-llama-xdna2.py" { ++installer; print }
    $2 == archive { ++binary; print }
    END { if (installer != 1 || binary != 1) exit 1 }
  ' SHA256SUMS) &&
  printf '%s\n' "$checksums" | sha256sum --strict -c - &&
  python3 install-llama-xdna2.py install --archive "$archive" \
    --checksums SHA256SUMS --signature SHA256SUMS.sig --public-key "$key"
```

`doctor` indique l’état CPU et NPU séparément. Le lot générique affiche le module GGML et renvoie `0` si le CPU est disponible ou `1` si ses prérequis échouent. Le lot Krackan renvoie `0` quand les deux backends sont disponibles, `2` quand seul le CPU est disponible et `1` si les prérequis CPU échouent.

```bash
export PATH="$HOME/.local/bin:$PATH"
llama-xdna2 --version
llama-xdna2 --help
llama-xdna2 doctor
```

### Première conversation

```bash
llama-xdna2 model pull olala:Q8_0
llama-xdna2 run olala:Q8_0 --backend cpu --reasoning disabled
```

Confirmer le téléchargement lorsqu’il est proposé, puis saisir par exemple « Quelle est la capitale de la France ? ». La réponse s’affiche en cours de génération. Poser ensuite une question de suivi ou saisir `/exit`. Sur le lot Krackan, après confirmation de l’accès au NPU par `doctor`, remplacer `--backend cpu` par `--backend hybrid --npu-profile safe2`. Si le GGUF manque, `run` peut aussi proposer lui-même le téléchargement.

### Choisir et gérer les modèles

| Commande | Usage |
|---|---|
| `llama-xdna2 model search` | Lister le catalogue. Ajouter un terme, par exemple `Q5`, pour filtrer. |
| `llama-xdna2 model list` | Lister les modèles installés. |
| `llama-xdna2 model pull olala:Q8_0` | Télécharger la variante épinglée, avec confirmation, reprise et contrôle de l’intégrité. |
| `llama-xdna2 model info olala:Q8_0` | Afficher l’architecture, la quantification, la taille, les empreintes, la licence et la compatibilité. |
| `llama-xdna2 model import /chemin/modele.gguf` | Ajouter un GGUF local au magasin. `--name mon-modele` lui donne un nom local. |
| `llama-xdna2 model remove olala:Q8_0` | Retirer le modèle après confirmation. La copie gérée est effacée à la suppression de sa dernière référence. Le fichier source importé reste à son emplacement. |

`run` et `chat` sont équivalents. Indiquer une référence du catalogue, un nom local ou `--model /chemin/modele.gguf`. Dans un terminal, `llama-xdna2 chat --backend cpu` ouvre le sélecteur. Les tours partagent leur historique et `/clear` le réinitialise. [Guide du gestionnaire GGUF](docs/gestionnaire-gguf-v0.1.1-alpha.md)

| Option | Effet |
|---|---|
| `--backend cpu\|hybrid` | Choix explicite du backend. Le mode hybride est réservé au lot Krackan et vérifie le modèle, le profil et l’accès au NPU. |
| `--context 4096` | Fenêtre de contexte, historique compris. Valeur par défaut de 4 096 tokens. |
| `--max-tokens 256` | Budget de génération par réponse, raisonnement compris. Par défaut, 256 tokens pour le chat et 8 pour le banc. |
| `--temperature 0.3` | Température d’échantillonnage. La température `0` sélectionne l’échantillonnage glouton. |
| `--reasoning disabled` | `default`, `disabled`, `enabled`, `low`, `medium` et `high` selon le template GGUF. |

### Matrice des modèles qualifiés

| Référence GGUF | Générique CPU | Krackan CPU | Krackan hybride |
|---|---|---|---|
| `olala:Q8_0` · Safe2 recommandé | Qualifié | Qualifié | `safe2` |
| `olala:BF16` | Qualifié | Qualifié | `bf16-highest`, `bf16-medium`, `bf16-resident` |
| `qwen3:1.7b-Q8_0` | Qualifié | Qualifié | `qwen3-qo` |
| `ministral-3:8b-Q8_0` · Instruct texte officiel | À vérifier | Qualifié | `ministral8b-qo` |
| `ministral-3:3b-Q8_0` · texte | À vérifier | À vérifier | Indisponible |
| `falcon-h1r:7b-Q8_0`, `falcon-h1r:7b-Q4_K_M` | À vérifier | À vérifier | Indisponible |
| `olala:Q5_K_M`, `olala:Q4_K_M` | À vérifier | À vérifier | Indisponible |

Les qualifications s’appliquent aux fichiers GGUF épinglés et aux configurations testées ci-dessus. Ministral 3B est une entrée distincte du 8B. Olala Q4_K_M n’a pas de GGUF officiel à la révision du catalogue. L’import d’un fichier local permet de l’essayer en CPU avec son statut affiché. [Catalogue, sources épinglées et preuves](catalog/gguf-v1.json)

### Sélectionner un profil NPU

Ajouter `--backend hybrid --npu-profile PROFIL` avec le GGUF correspondant. Safe2 est le profil par défaut lorsque `--backend hybrid` est demandé seul. Le moteur refuse les associations inadmissibles. La génération token par token utilise le CPU, de même que les opérations et lots hors du périmètre de délégation.

| Profil | Travail délégué sur les lots éligibles |
|---|---|
| `safe2`, `bf16-highest` | Projections d’entrée Mamba fusionnées, de 96 à 512 tokens, avec les images 128, 256 et 512. |
| `bf16-medium` | Projections d’entrée Mamba fusionnées par lots exacts de 512 tokens. |
| `bf16-resident` | Projections Wi et Wo et récurrence du mixer pour les lots de 128, 256 ou 512 tokens. La récurrence avance par fenêtres causales de 128. |
| `qwen3-qo`, `ministral8b-qo` | Projections d’attention Q et O par lots exacts de 512 tokens. |

```bash
llama-xdna2 run olala:BF16 --backend hybrid --npu-profile bf16-highest
llama-xdna2 chat qwen3:1.7b-Q8_0 --backend hybrid --npu-profile qwen3-qo
llama-xdna2 serve --model ministral-3:8b-Q8_0 --backend hybrid --npu-profile ministral8b-qo
```

Le seul profil qui requiert des dépendances Python supplémentaires est `bf16-resident`. Installer NumPy 2.5.3 et `ml_dtypes` 0.6.0 dans un environnement utilisateur et donner au besoin le chemin absolu de son interpréteur via `LLAMA_XDNA2_RESIDENT_PYTHON`. Le worker emploie les CPU logiques 0, 1, 2 et 4 selon l’affinité validée sur Krackan. Le premier lot délégué prépare en mémoire les poids Wi et Wo. [Commandes d’installation du profil résident](docs/validation-bf16-resident-v0.1.2-alpha.md#utilisation)

```bash
python3 -m venv "$HOME/.local/share/llama-xdna2/resident-venv"
"$HOME/.local/share/llama-xdna2/resident-venv/bin/python" -m pip install --only-binary=:all: numpy==2.5.3 ml_dtypes==0.6.0
export LLAMA_XDNA2_RESIDENT_PYTHON="$HOME/.local/share/llama-xdna2/resident-venv/bin/python"
llama-xdna2 run olala:BF16 --backend hybrid --npu-profile bf16-resident
```

### Servir Olala et connecter une application

Lancer le serveur natif compatible OpenAI. Il écoute sur `127.0.0.1` par défaut. **L’interface Web intégrée est indisponible dans v0.1.2-alpha.**

```bash
llama-xdna2 serve --model olala:Q8_0 --backend cpu --port 8080 --reasoning disabled
```

Dans un autre terminal :

```bash
curl --fail-with-body --no-buffer http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"olala:Q8_0","messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}],"max_tokens":24,"stream":true}'
```

Dans une application compatible OpenAI sur la même machine, choisir **Chat Completions**, renseigner l’URL de base `http://127.0.0.1:8080/v1` et l’identifiant `olala:Q8_0`. La configuration locale ci-dessus fonctionne sans clé API. La liste des modèles est disponible via `GET /v1/models`. Pour poursuivre une conversation, le client renvoie les messages précédents dans `messages`. `"stream": true` délivre les réponses en SSE. La température et le budget de génération du serveur peuvent être réglés dans chaque requête. [Guide des interfaces](docs/interface-v0.1.1-alpha.md)

### Banc court

```bash
llama-xdna2 bench --model olala:Q8_0 --backend cpu
llama-xdna2 bench --model olala:BF16 --backend hybrid --npu-profile bf16-medium
```

`bench` traite un seul prompt, avec 8 tokens générés par défaut et un plafond configurable de 32. Il affiche les débits de préremplissage et de génération. En hybride, il vérifie qu’un dispatch XDNA 2 a été observé. La seconde commande utilise le lot Krackan. MEDIUM, le mixer résident et les profils Q/O exigent un contexte de 1 024 tokens au minimum pour le banc. Les protocoles du parcours chercheurs documentent les mesures historiques.

### Mettre à jour ou désinstaller

Pour mettre à jour ou réinstaller, reprendre la procédure de vérification et d’installation ci-dessus avec le lot choisi et le même préfixe. L’installateur active le nouveau moteur après vérification et conserve la génération précédente.

Pour retirer le moteur :

```bash
python3 install-llama-xdna2.py uninstall
```

Pour changer de préfixe, ajouter par exemple `--prefix "$HOME/opt/llama-xdna2"` à `install` et à `uninstall`. La commande se trouve alors dans `$HOME/opt/llama-xdna2/bin`. Les modèles restent sous `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, indépendamment du préfixe et de la version des binaires.

## 2. Développeurs

Le parcours source utilise le dépôt Git, le fork de llama.cpp et le SDK de compilation épinglés. Configurer l’environnement depuis les [prérequis de construction](PREREQUISITES.md), puis suivre le [rapport du moteur portable](docs/moteur-portable-v0.1.1-alpha.md) pour reconstruire le CLI, le serveur et le greffon autour du même GGML.

```bash
bash scripts/build-portable-safe2.sh .work/rebuild-krackan
bash scripts/build-portable-generic.sh .work/generic-v0.1.2-alpha build
```

Le second script utilise la racine Ubuntu 24.04 locale décrite dans le [rapport CPU générique](docs/validation-cpu-generic-v0.1.2-alpha.md). Les [notices tierces](THIRD_PARTY_NOTICES.md) et les rapports de qualification documentent la redistribution. Le code du projet relève de la [licence MIT](LICENSE).

## 3. Chercheurs

- [Protocoles et commandes de reproduction](docs/protocoles-experimentaux.md) · [Méthodologie des bancs natifs](docs/methodologie-bancs-natifs.md) · [Résultats et profils](STATUS.md)
- [Guide TileControl avec mini-exemple et oracle](docs/tilecontrol-aie2p.md) · [Budget scientifique Wi et frontières de mesure](docs/budget-wi-aie2p.md)
- [Archive du précédent README bilingue](docs/history/README-before-user-guide.md) · [Dossier scientifique v0.1.0-alpha](docs/v0.1.0-alpha.md) · [Comparaison historique Olala/Qwen3](docs/comparaison-olala-qwen3-krackan.md)

Les dossiers de recherche réunissent les tableaux, graphiques et données de mesure historiques, avec les périmètres et limites de chaque protocole.

Les chiffres suivants proviennent du moteur de recherche sur Krackan. Sur Olala BF16, FastFlowLM MEDIUM a atteint **383,54 t/s en préremplissage M512**. Le mixer résident 8/24 a atteint **171,73 t/s sur 512 + 32** dans son essai apparié. Les campagnes ont des conditions et métriques propres. Les contrôles fonctionnels des binaires v0.1.2-alpha établissent leur compatibilité et ne produisent aucune nouvelle référence de débit. [Campagne MEDIUM](docs/bfp16-fastflowlm.md#modèle-complet-et-qualité) · [Campagne du mixer 8/24](docs/mamba-resident-projections.md)
