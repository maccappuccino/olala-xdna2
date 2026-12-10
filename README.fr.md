# llama-xdna2

[English](README.md) · [Télécharger le logiciel binaire](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz) · [Vérifier le lot](docs/telechargements-v0.1.1-alpha.md)

**llama-xdna2** est un moteur d’inférence locale spécialisé AMD XDNA 2 sous Linux. **Olala**, le LLM d’OVHcloud, est le modèle spécifiquement optimisé. Le projet `olala-xdna2` est indépendant du projet officiel llama.cpp et réutilise llama.cpp/GGML via le fork OVH.

**Plateforme qualifiée pour v0.1.1-alpha** · Krackan, AMD Ryzen AI 5 340, Ubuntu 26.04 x86_64, noyau `7.0.0-48-generic`. L’exécution hybride a été vérifiée avec le firmware NPU `1.1.2.64`. **Olala Q8_0 Safe2 est le seul modèle qualifié**, en CPU et en hybride.

Le [lot GitHub v0.1.1-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha) contient les archives, l’installateur, le manifeste SHA-256 et sa signature. Cette version est une alpha expérimentale.

[1. Utilisateurs](#1-utilisateurs) · [2. Développeurs](#2-développeurs) · [3. Chercheurs](#3-chercheurs)

## 1. Utilisateurs

### Prérequis d’exécution

- Python 3.11 ou plus récent pour l’installateur et la commande `llama-xdna2`, Bash et `realpath`.
- Chargeur ELF x86_64, glibc 2.43 ou plus récente, `libstdc++.so.6`, `libgcc_s.so.1` et `libgomp.so.1`.
- Pour le backend hybride, pilote `amdxdna` actif, firmware NPU qualifié et accès en lecture-écriture à `/dev/accel/accel0`. HRX et les images Safe2 sont dans le lot.
- Prévoir environ 6,40 Gio pour le GGUF Olala Q8_0 Safe2 dans le magasin de modèles. `sha256sum` sert à vérifier l’archive. `curl` est utile pour l’exemple HTTP, et OpenSSL CLI est requis seulement pour la vérification d’une signature détachée.

### Installer et vérifier

Placer l’archive et `install-llama-xdna2.py` dans le même dossier en les obtenant par un canal de confiance. Depuis ce dossier, vérifier l’archive puis installer dans `~/.local`. Les commandes s’utilisent sans clone Git, compilation ni sudo.

```bash
archive=llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz
digest=f905100313c08ddf0367b14e63421a4d0ed4e76f378c9e3c84c713bec63782fc
printf '%s  %s\n' "$digest" "$archive" | sha256sum --strict -c - &&
  python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"

llama-xdna2 --version
llama-xdna2 --help
llama-xdna2 doctor
```

`doctor` indique l’état CPU et NPU séparément. Le code de sortie est `0` si les deux sont disponibles, `2` si seul le CPU est disponible et `1` si les prérequis CPU échouent. [Détails de l’installateur et de la signature](docs/installateur-v0.1.1-alpha.md)

### Première conversation

```bash
llama-xdna2 model pull olala:Q8_0
llama-xdna2 run olala:Q8_0 --backend cpu --reasoning disabled
```

Confirmer le téléchargement lorsqu’il est proposé, puis saisir par exemple « Quelle est la capitale de la France ? ». La réponse s’affiche en cours de génération. Poser ensuite une question de suivi ou saisir `/exit`. Après confirmation de l’accès au NPU par `doctor`, remplacer `--backend cpu` par `--backend hybrid`. Si le GGUF manque, `run` peut aussi proposer lui-même le téléchargement.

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
| `--backend cpu\|hybrid` | Choix explicite du backend. Le mode hybride refuse un modèle non qualifié ou un NPU inaccessible. |
| `--context 4096` | Fenêtre de contexte, historique compris. Valeur par défaut de 4 096 tokens. |
| `--max-tokens 256` | Budget de génération par réponse, raisonnement compris. Par défaut, 256 tokens pour le chat et 8 pour le banc. |
| `--temperature 0.3` | Température d’échantillonnage. La température `0` sélectionne l’échantillonnage glouton. |
| `--reasoning disabled` | `default`, `disabled`, `enabled`, `low`, `medium` et `high` selon le template GGUF. |

Safe2 déporte sur le NPU les projections d’entrée Mamba fusionnées pour les lots de préremplissage éligibles de 96 à 512 tokens. Les lots courts, les autres opérations, la récurrence et le décodage utilisent le CPU. Le greffon affiche les dispatchs observés à la fermeture lorsqu’il a envoyé du travail au NPU.

### Compatibilité de la distribution portable

| Modèle | CPU | Hybride XDNA 2 |
|---|---|---|
| **Olala Q8_0 Safe2** | **Qualifié** | **Qualifié sur Krackan** |
| Olala BF16, Q5_K_M | À vérifier | À vérifier |
| Olala Q4_K_M | À vérifier | À vérifier |
| Qwen3 1.7B Q8_0 | À vérifier | Hors du greffon livré |
| Falcon H1R 7B Q8_0, Q4_K_M | À vérifier | Hors du greffon livré |
| Ministral 3 3B Q8_0 texte | À vérifier | Hors du greffon livré |

Olala Q4_K_M n’a pas d’archive GGUF officielle à la révision épinglée. Les autres GGUF locaux peuvent être essayés en CPU, avec un statut de compatibilité affiché. [Catalogue et révisions](catalog/gguf-v1.json)

### Servir Olala et connecter une application

Lancer le serveur natif compatible OpenAI. Il écoute sur `127.0.0.1` par défaut. **L’interface Web intégrée est indisponible dans v0.1.1-alpha.**

```bash
llama-xdna2 serve --model olala:Q8_0 --backend hybrid --port 8080 --reasoning disabled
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
llama-xdna2 bench --model olala:Q8_0 --backend hybrid
```

`bench` traite un seul prompt, avec 8 tokens générés par défaut et un plafond configurable de 32. Il affiche les débits de préremplissage et de génération. En hybride, il vérifie qu’un dispatch XDNA 2 a été observé. Les résultats scientifiques reproductibles utilisent les protocoles du parcours chercheurs.

### Mettre à jour ou désinstaller

Pour mettre à jour ou réinstaller, reprendre la procédure d’installation avec l’archive et l’empreinte de confiance du lot choisi, au même préfixe. L’installateur active le nouveau moteur après vérification et conserve la génération précédente.

```bash
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
```

Pour retirer le moteur :

```bash
python3 install-llama-xdna2.py uninstall
```

Pour changer de préfixe, ajouter par exemple `--prefix "$HOME/opt/llama-xdna2"` à `install` et à `uninstall`. La commande se trouve alors dans `$HOME/opt/llama-xdna2/bin`. Les modèles restent sous `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, indépendamment du préfixe et de la version des binaires.

## 2. Développeurs

Le parcours source utilise le dépôt Git, le fork de llama.cpp et le SDK de compilation épinglés. Configurer l’environnement depuis les [prérequis de construction](PREREQUISITES.md), puis suivre le [rapport du moteur portable](docs/moteur-portable-v0.1.1-alpha.md) pour reconstruire le CLI, le serveur et le greffon autour du même GGML.

```bash
bash scripts/build-portable-safe2.sh .work/rebuild-safe2
```

Les révisions, scripts, artefacts Safe2 et conditions de redistribution sont documentés dans le [rapport technique](docs/moteur-portable-v0.1.1-alpha.md) et les [notices tierces](THIRD_PARTY_NOTICES.md). Le code du projet relève de la [licence MIT](LICENSE).

## 3. Chercheurs

- [Protocoles et commandes de reproduction](docs/protocoles-experimentaux.md) · [Méthodologie des bancs natifs](docs/methodologie-bancs-natifs.md) · [Résultats et profils](STATUS.md)
- [Guide TileControl avec mini-exemple et oracle](docs/tilecontrol-aie2p.md) · [Budget scientifique Wi et frontières de mesure](docs/budget-wi-aie2p.md)
- [Archive du précédent README bilingue](docs/history/README-before-user-guide.md) · [Dossier scientifique v0.1.0-alpha](docs/v0.1.0-alpha.md) · [Comparaison historique Olala/Qwen3](docs/comparaison-olala-qwen3-krackan.md)

Les dossiers de recherche réunissent les tableaux, graphiques et données de mesure historiques, avec les périmètres et limites de chaque protocole.

[README public v0.1.0-alpha et résultats scientifiques](docs/history/readme-public-v0.1.0-alpha.fr.md) · [Graphique de débit](docs/krackan-performance.svg) · [Graphique énergétique](docs/krackan-energy.svg)
