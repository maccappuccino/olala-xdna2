# Candidat portable v0.1.2-alpha — Olala BF16 FastFlowLM MEDIUM

```bash
llama-xdna2 run olala:BF16 --backend hybrid --npu-profile bf16-medium
llama-xdna2 serve --model olala:BF16 --backend hybrid --npu-profile bf16-medium --port 8080
llama-xdna2 bench --model olala:BF16 --backend hybrid --npu-profile bf16-medium
```

Le profil utilise le GGUF BF16 officiel, le même que [BF16 IRON HIGHEST](validation-bf16-highest-v0.1.2-alpha.md). La sélection vérifie son identité à partir du catalogue et de l’empreinte SHA-256. MEDIUM délègue les 29 projections d’entrée Mamba fusionnées des lots de préremplissage de 512 tokens. Les fractions de lot, la récurrence, le MoE et le décodage sont exécutés sur CPU. Les commandes annoncent cette granularité, et le greffon affiche les dispatchs observés. `bench` impose au moins un lot de 512 et échoue s’il n’observe aucun dispatch.

Le greffon réutilise la même liaison HRX, le même ordre de tampons et la même sortie BF16 que le prototype M512. Le port hôte adapte l’empaquetage IRON et son codec BFP16 aux tenseurs BF16 GGML. Il effectue l’arrondi au pair, le réordonnancement des panneaux et le remplissage de 7 344 à 7 680 sorties. Il remplit le tampon HRX résident de chaque couche à sa première utilisation. Le logiciel n’a besoin d’aucun fichier de poids auxiliaire sur disque. Un contrôle CPU a reproduit chacun des 29 fichiers empaquetés du prototype, octet pour octet, soit 384 860 160 octets au total.

## Provenance et redistribution

L’[inventaire AIE](portable-medium-aie-provenance.json) relève les empreintes exactes de l’archive de recherche `.work/results/bf16-xdna.GaFCPU4I/packed/`. Le XCLBIN correspond au cache `627e8f98840da07258ca1740`, avec un PDI embarqué une seule fois. Le réassemblage des trois CDO archivés par Bootgen reproduit ce PDI octet pour octet. La transaction de préremplissage M512 correspond au cache `3e224f3ef1a8eb2aee8bc8da`, dont l’objet compilé et le module LLVM canonique sont identiques à ceux de l’image. Ce chemin utilise la transaction M512 du prototype, les autres transactions du cache correspondant à d’autres géométries.

L’audit a contrôlé 939 empreintes de dépendances, les 32 scripts de liaison et ELF de calcul. Chaque ELF présente les entrées attendues du module LLVM généré, du démarrage CRT et de l’objet `40143b456f528bfe_fused_mm_tile.o`, sans symbole externe non résolu. Cet objet provient de `fused_mm_tile.cc` et de ses en-têtes épinglés. Les fonctions liées effectuent l’initialisation de l’accumulateur, le produit et l’épilogue. Le nom FastFlowLM décrit la filiation de l’opérateur IRON. L’image auditée provient d’une compilation des sources publiées dans le SDK, et l’inventaire ne relève aucun XCLBIN propriétaire FastFlowLM ni bibliothèque FastFlowLM incorporés. [Manifeste officiel du SDK 0.1.0](https://github.com/ROCm/FastFlow-SDK/blob/fastflow-sdk-v0.1.0/manifests/versions.toml) · [Conditions officielles des binaires FastFlowLM](https://github.com/ROCm/FastFlowLM)

Les sources MLIR-AIE et le démarrage Peano relèvent d’Apache-2.0 avec exception LLVM. Le fichier utilitaire `aie_kernel_utils.h`, l’AIE API et le runtime AIE relèvent de MIT. Le code hôte IRON adapté relève d’Apache-2.0 et le codec MLIR-AIE d’Apache-2.0 avec exception LLVM. Le lot conserve les notices d’origine et ajoute [la notice MEDIUM](portable-medium-notices.txt) avec les attributions et le texte MIT de l’en-tête utilitaire. Les licences identifiées permettent la redistribution binaire avec ces notices. Les GGUF sont fournis séparément par leur éditeur.

## Méthode de qualification

Le candidat est installé dans un préfixe utilisateur vierge sous Bubblewrap. Le réseau extérieur et le dépôt de recherche sont absents de l’espace de noms. Les GGUF, le corpus et les logits CPU archivés sont montés en lecture seule. La passe CPU masque `/dev/accel`. La passe hybride expose le périphérique NPU. Les binaires d’inférence exécutent leur parcours installé et chargent les programmes depuis le préfixe. L’outil de perplexité est construit avec le moteur du candidat et charge les bibliothèques de l’installation.

Le contrôle numérique reprend `bf16.kld` (SHA-256 `ae648afabb2b92eba6611d6536f04e7597004e9f1b7ea50e35179e2aa3d5d0fb`), quatre blocs WikiText-2 de 512 tokens, six threads fixés aux CPU 0–5, Flash Attention, un slot et la même option de repacking. Cette archive contient les logits CPU de référence. La comparaison avec le MEDIUM historique porte sur ses statistiques enregistrées par bloc et agrégées.

Pour MEDIUM uniquement, le lanceur reprend `--ctx-checkpoints 0` de la [recette serveur de recherche](../scripts/xdna-server.sh). Le premier contrôle HTTP avait traité 512 tokens au total sans dispatch car le planificateur créait un checkpoint et les divisait en deux lots. Une fois les checkpoints désactivés pour ce profil, la même requête forme un lot M512 et exécute les 29 projections. La conversation interactive sur plusieurs tours reste fonctionnelle.

## Résultats

| Contrôle sur 4 blocs | Accord top-1 face aux logits CPU archivés | KLD moyenne | PPL recalculée | Dispatchs M512 |
|---|---:|---:|---:|---:|
| CPU portable | 100,000 % | −0,000001 | 10,956997 | 0 |
| MEDIUM de recherche, archivé | 98,333 % | 0,002489 | 10,966656 | 116 |
| MEDIUM portable | 98,333 % | 0,002489 | 10,966656 | 116 |

Les quatre lignes par bloc et la RMS d’écart de probabilité de 1,317 % concordent à la précision affichée. Le maximum KLD passe de 0,173937 à 0,173938, soit un écart de 0,000001. La valeur signée proche de zéro du comparateur CPU provient de la représentation numérique des scores archivés. Le compteur MEDIUM donne 29 couches résidentes, 116 dispatchs M512 et zéro aux tailles 1, 128 et 256.

En CPU et en hybride, `run` a retrouvé « Camille » au second tour. `chat` et le streaming de `serve` ont répondu « Paris ». Le serveur a traité les lots de 128, 256 et 512 tokens avec exactement deux tokens générés pour chacun. Les compteurs MEDIUM sont restés à zéro à 128 et 256 et ont enregistré 29 dispatchs à 512. La sélection hybride avec l’accélérateur masqué et l’association MEDIUM avec le GGUF Safe2 ont été refusées explicitement.

Les contrôles des profils existants ont retrouvé les compteurs attendus. Safe2 donne 29 dispatchs à chacune des capacités 128, 256 et 512. HIGHEST donne 29 M512. Qwen3 et Ministral donnent respectivement 28 et 34 M512 pour chacune de leurs projections Q et O. Leurs images et transactions concordent octet pour octet avec le lot portable précédent.

Après la réinstallation finale, le `bench` à 1 024 tokens de contexte a exécuté un seul lot NPU et retrouvé les 29 dispatchs. Le lot et les fichiers installés passent la vérification SHA-256. Les chemins ELF sont relatifs à `$ORIGIN` et le test de recherche de chemins absolus du dépôt dans les binaires et la paire MEDIUM ne renvoie rien. L’installation isolée suffit pour exécuter le profil avec le GGUF et l’accès au NPU.

Les contrôles ont été sérialisés sur Krackan (Ubuntu 26.04, noyau `7.0.0-48-generic`) avec Ubuntu Balanced et NPU Default. Les journaux du noyau ne contiennent aucune entrée sur les fenêtres surveillées, et le taint est resté à zéro. La signature et les empreintes des trois artefacts de v0.1.1-alpha ont été revérifiées.

Lot et journaux locaux sous `.work/bf16-medium-v0.1.2-alpha/`. SHA-256 de l’archive binaire locale `85a85a9d2fba8dd01943f055a09e1b6b38ae68701b417857ff9cadfa5abfe162`.
