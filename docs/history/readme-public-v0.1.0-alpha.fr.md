# olala-xdna2

[English](readme-public-v0.1.0-alpha.en.md)

olala-xdna2 est un projet communautaire d’exploitation et d’optimisation d’AMD XDNA 2 sous Linux. Il s’appuie sur llama.cpp et prend Olala mini 7A1B comme modèle de référence et priorité d’optimisation. Qwen3, Falcon H1R et Ministral 3 servent à vérifier dans quelle mesure le backend se généralise. Le projet est indépendant d’AMD, de ROCm et d’OVHcloud.

- Backend hybride CPU/NPU XDNA 2 pour llama.cpp.
- Optimisation du préremplissage d’Olala Mamba-3 MIMO MoE.
- Kernels natifs AIE2P, générateurs de graphes et soumission par HRX.
- Instrumentation matérielle TileControl réutilisable sans LLM.
- Recherche ouverte avec des versions épinglées, des contrôles appariés et des résultats négatifs documentés.

## Architecture et plateforme de référence

Le fork de llama.cpp conserve le graphe GGML, le tokenizer et l’état du modèle sur l’hôte. Un greffon sélectionne les projections prises en charge au préremplissage et lance les programmes AIE2P natifs sur le NPU via HRX. Le CPU exécute les autres opérations et le décodage token par token dans les profils hybrides mesurés. Les outils TileControl instrumentent les graphes AIE2P et rapportent les compteurs via les flux de l’array. Voir [l’architecture du backend](../xdna-engine.md) et [le guide TileControl](../tilecontrol-aie2p.md).

La plateforme validée est un Sapphire Edge IA avec AMD Ryzen AI 5 340 (Krackan), Radeon 840M et NPU AMD XDNA 2 de 32 tuiles de calcul, annoncé à 50 TOPS. Les essais utilisent Ubuntu 26.04.1 LTS, le noyau `7.0.0-44-generic`, `amdxdna`, le firmware NPU `1.1.2.64`, FastFlow SDK `0.1.0` et, pour les profils concernés, FastFlowLM `1.0.14`. Les comparaisons matérielles utilisent Ubuntu Balanced et NPU Default. Les [prérequis](../../PREREQUISITES.md) précisent les versions épinglées de llama.cpp, IRON, mlir-aie et du compilateur. La validation matérielle porte sur cette plateforme Krackan.

## Projection Wi native INT8

| Mesure jusqu’au retour de synchronisation HRX | Résultat |
|---|---:|
| 20 projections indépendantes chaînées dans une commande | **30,102 TOPS INT8 utiles** |
| Une projection isolée | **25,433 TOPS INT8 utiles à 454,174 µs** |
| Isolé, sortie INT16 lisible par le CPU (revalidation) | 20,963 TOPS INT8 utiles à 551,020 µs |
| Isolé, reconstruction BF16 comprise (revalidation) | 10,291 TOPS INT8 utiles à 1 122,465 µs |

Les deux ordres de passage du lot donnent 30,091 et 30,102 TOPS INT8 utiles. Le second atteint **60,20 %** des 50 TOPS nominaux. Le calcul du débit utile compte deux opérations par multiplication-accumulation sur M512 × K1536 × N7344 et exclut les colonnes de remplissage. Les deux chemins produisent une sortie INT16. Le lot retourne à la fin du chaînage. Un rejeu isolé distinct mesure 465,299 µs jusqu’au retour HRX, 551,020 µs jusqu’à l’INT16 lisible par le CPU et 1 122,465 µs jusqu’à la fin de la reconstruction BF16. Le [budget temporel Wi](../budget-wi-aie2p.md) et le [dossier de publication](../publication-v0.1.0-alpha.md) détaillent ces frontières et les contrôles bit à bit. Les mesures d’inférence ci-dessous s’expriment en tokens et en énergie SoC.

## Inférence sur Krackan

Chaque comparatif CPU/NPU utilise sa propre référence CPU avec le même GGUF. Les tableaux rapportent les médianes HTTP après chauffe avec 512 tokens d’entrée, 32 tokens générés, six cœurs physiques, Ubuntu Balanced et NPU Default. TTFT désigne la latence du premier token transmis et TPOT la durée par token généré. La puissance et l’énergie SoC sont mesurées à partir du capteur `power1_input` du pilote Radeon, dans le périmètre de ce capteur. Les protocoles détaillent les répétitions, la dispersion et la méthode de mesure. [Protocole Olala et Qwen3](../comparaison-olala-qwen3-krackan.md) · [Protocole Falcon et Ministral](../falcon-ministral-krackan.md)

### Profils Q8_0 et Safe2 appariés

| Modèle et backend | Prérempl. t/s | Décodage t/s | Mixte t/s | Tokens/J | J/token | SoC W | TTFT ms | TPOT ms | Écart mixte | Écart tokens/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Olala Safe2 CPU | 263,02 | 32,72 | 187,75 | 6,85 | 0,1459 | 27,44 | 1948,4 | 30,56 | — | — |
| Olala Safe2 CPU/NPU | 303,10 | 32,72 | **206,01** | **8,23** | 0,1215 | 25,03 | 1690,7 | 30,55 | **+9,7 %** | **+20,1 %** |
| Qwen3-1.7B Q8_0 CPU | 232,60 | 30,62 | 169,18 | 5,65 | 0,1769 | 29,94 | 2202,6 | 32,64 | — | — |
| Qwen3-1.7B Q8_0 CPU/NPU | 257,29 | 30,58 | 181,06 | 6,11 | 0,1637 | 29,64 | 1991,6 | 32,67 | +7,0 % | +8,0 % |
| Falcon H1R 7B Q8_0 CPU | 48,42 | 7,17 | 36,51 | 1,12 | 0,8965 | 32,76 | 10576,9 | 139,40 | — | — |
| Falcon H1R 7B Q8_0 CPU/NPU | 47,65 | 7,19 | 36,11 | 1,10 | 0,9062 | 32,73 | 10747,1 | 138,99 | **−1,1 %** | **−1,1 %** |
| Ministral 3 8B Instruct Q8_0 CPU | 47,32 | 6,87 | 35,48 | 1,08 | 0,9240 | 32,78 | 10820,2 | 145,61 | — | — |
| Ministral 3 8B Instruct Q8_0 CPU/NPU | 52,07 | 6,86 | 37,91 | 1,17 | 0,8558 | 32,44 | 9835,6 | 145,73 | +6,9 % | +8,0 % |

### Profils Olala BF16 appariés

| Backend | Prérempl. t/s | Décodage t/s | Mixte t/s | Tokens/J | J/token | SoC W | TTFT ms | TPOT ms | Écart mixte | Écart tokens/J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 294,93 | 22,28 | 173,71 | 8,50 | 0,1177 | 20,43 | 1737,9 | 44,89 | — | — |
| CPU/NPU IRON HIGHEST | 297,75 | 22,02 | 173,85 | 8,65 | 0,1156 | 20,10 | 1721,6 | 45,37 | +0,1 % | +1,8 % |
| CPU/NPU FastFlowLM MEDIUM | **343,51** | 22,09 | 188,07 | 9,45 | 0,1058 | 19,88 | 1491,8 | 45,27 | +8,3 % | +11,3 % |
| CPU/NPU mixer résident 8/24 M512 | 279,87 | 22,08 | 168,19 | **9,97** | 0,1003 | **16,73** | 1830,5 | 45,28 | −3,2 % | **+17,3 %** |

![Débit d’inférence mixte sur CPU et CPU/NPU](../krackan-performance.svg)

![Efficacité énergétique SoC sur CPU et CPU/NPU](../krackan-energy.svg)

Le chemin commun à Qwen3, Falcon et Ministral déporte les projections d’attention Q et O au préremplissage M512, avec 56, 88 et 68 soumissions par requête mesurée. Safe2 déporte 29 projections d’entrée Mamba. Olala compte environ 6,8 milliards de paramètres, dont environ 1 milliard actif par token. Qwen3 est un Transformer dense de 1,7 milliard de paramètres. Safe2 quantifie principalement en Q8_0 et préserve une précision supérieure pour certains tenseurs. Le backend hybride convertit les poids selon les besoins de ses kernels NPU. Chaque paire conserve ses propres poids et tokenizer. Les différences d’architecture, de tokenisation, de paramètres actifs et d’opérations déléguées limitent l’interprétation des débits absolus entre modèles. [Modèles et backends](../comparaison-olala-qwen3-krackan.md) · [Détails Falcon et Ministral](../falcon-ministral-krackan.md)

## Compatibilité et validation numérique

| Profil | Statut sur Krackan | Périmètre |
|---|---|---|
| Olala mini 7A1B Safe2 CPU et CPU/NPU | **Stable** | Référence CPU et préremplissage hybride validé sur 29 projections. Récurrence Mamba et décodage sur CPU. |
| Qwen3-1.7B Q8_0 CPU et CPU/NPU | Référence CPU / **hybride expérimental** | Le chemin Q/O M512 corrigé atteint des erreurs L2 échantillonnées maximales de 0,344 % (Q) et 0,439 % (O), et 98,235 % d’accord top-1 sur quatre blocs WikiText-2. |
| Falcon H1R 7B Q8_0 CPU et CPU/NPU | Référence CPU / **hybride non recommandé** | Erreur L2 échantillonnée maximale de 0,361 % et accord top-1 de 98,039 % sur deux blocs. Le débit mixte et l’efficacité diminuent en hybride. |
| Ministral 3 8B Instruct Q8_0 CPU et CPU/NPU | Référence CPU / **hybride expérimental** | Erreur L2 échantillonnée maximale de 0,395 % et accord top-1 de 99,412 % sur deux blocs. |
| Olala BF16 CPU, IRON HIGHEST, FastFlowLM MEDIUM et mixer résident | Référence CPU / **hybrides expérimentaux** | Contrôles de placement et contrôles numériques distincts pour chaque profil. Le mixer résident améliore l’efficacité et réduit le débit mixte dans cette charge. |
| Olala avec récurrence Mamba sur NPU au décodage | **Non recommandé** | Un banc apparié distinct atteint 16,76 t/s avec la récurrence sur NPU et 33,76 t/s avec la récurrence sur CPU. |

Le contrôle local des projections applique un seuil de 1 % sur l’erreur L2 échantillonnée pour Qwen3, Falcon et Ministral. Les contrôles de logits rapportent séparément l’accord top-1 et la divergence KL. Les contrôles bit à bit de Wi couvrent les sorties INT16 indépendantes et la reconstruction BF16 correspondante. Le profil NPU Qwen3 dans FastFlowLM utilise un paquet Q4_1 et son propre frontend. Le paquet pris en charge, les limites du GGUF Q8_0 et les témoins CPU Q4_1 sont documentés à part. [Validation Safe2](../protocoles-experimentaux.md) · [Validation Qwen3 hybride](../qwen3-hybride-xdna2.md) · [Contrôles BF16](../bfp16-fastflowlm.md) · [Étude Qwen3 avec FastFlowLM](../qwen3-npu-controle.md)

## Instrumentation matérielle TileControl

Le [générateur de paquets](../../scripts/tilecontrol_packet.py) et [l’exemple minimal](../../examples/tilecontrol/minimal.py) programment les compteurs AIE2P et retournent les valeurs de registre via les flux de l’array. Le guide décrit le choix des événements, les identifiants de réponse, les synchronisations, les contrôles analytiques, l’étalonnage croisé cœur/MemTile et l’encadrement par l’horloge hôte `CLOCK_MONOTONIC_RAW`. Le mini-exemple vérifie cinq comptes d’événements connus sans poids de modèle.

Sur le cœur (7,2), la fenêtre Wi couvre 604 955,5 cycles médians, dont 368 640 cycles d’émission de paquets matriciels, 129 674 cycles d’émission d’autres paquets et 106 641,5 cycles médians de stagnation groupée. Des mesures simultanées isolent les attentes mémoire et verrou. Les conflits de banques du module mémoire ont leur propre mesure. L’encadrement sur 20 Wi borne la fréquence moyenne du compteur dans cette fenêtre. La fréquence instantanée du Wi isolé et les coûts individuels du firmware restent inconnus. Le guide distingue les cycles du cœur, la vidange du Shim, les attentes de synchronisation, le retour HRX et les deux frontières de sortie hôte. [Méthodes et commandes TileControl](../tilecontrol-aie2p.md) · [Budget temporel](../budget-wi-aie2p.md)

## Installer, exécuter et reproduire

Suivre les [prérequis épinglés](../../PREREQUISITES.md) pour préparer les outils locaux, l’accès aux périphériques et les poids GGUF distribués séparément. Le [dossier de publication](../publication-v0.1.0-alpha.md) décrit le checkout propre, la reconstruction des PDI et les contrôles archivés. Après installation, exécuter depuis la racine du dépôt.

```bash
bash scripts/audit.sh
python3 -B scripts/check-accelerators.py npu
bash scripts/native-chat.sh --reasoning-effort low
bash scripts/baseline.sh cpu
bash scripts/native-bench.sh mamba-fused 0 36
```

Les deux dernières commandes lancent des bancs locaux. Pour reproduire les tableaux, suivre le [protocole HTTP](../comparaison-olala-qwen3-krackan.md). Sur un Krackan partagé, exécuter les mesures en série et utiliser le même verrou dans tous les checkouts. Cette commande reconstruit et exécute la sonde TileControl sans modèle avec l’environnement IRON épinglé.

```bash
export TMPDIR="$PWD/.work/tmp" NPU_CACHE_HOME="$PWD/.work/npu-cache"
mkdir -p "$TMPDIR" "$NPU_CACHE_HOME" .work/results
sdk=.work/iron/bin/python
lock=${OLALA_BENCH_LOCK:-"$PWD/.work/results/decode-state.lock"}
"$sdk" -B examples/tilecontrol/minimal.py build .work/tilecontrol-minimal
flock -w 120 "$lock" "$sdk" -B examples/tilecontrol/minimal.py run .work/tilecontrol-minimal
```

## Feuille de route

- Évaluer Olala Q4 et Q5, puis la quantification mixte 4/5/8/16 bits.
- Explorer la décompression locale sur AIE2P et réduire les transferts DDR.
- Accélérer le décodage et généraliser le backend XDNA 2.
- Étudier l’ordonnancement coordonné CPU/NPU/iGPU.
- Viser plus de 30 TOPS utiles sur une projection isolée et étudier les pistes vers 35 TOPS utiles.

## Crédits et licences

Le code propre au projet est sous [licence MIT](../../LICENSE). Les [notices tierces](../../THIRD_PARTY_NOTICES.md) recensent les conditions applicables aux dépendances et aux modèles. Merci aux contributeurs de llama.cpp et GGML, à OVHcloud pour Olala et son fork de llama.cpp, ainsi qu’aux contributeurs AMD et ROCm pour les outils et la documentation de programmation et d’instrumentation AIE2P. [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B) · [FastFlow SDK](https://rocm.github.io/FastFlow-SDK/) · [Événements AMD AIE-ML v2](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events) · [Instrumentation ROCm HRX](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#returning-counters-through-array-streams)
