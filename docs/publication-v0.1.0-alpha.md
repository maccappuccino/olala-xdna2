# Dossier de publication v0.1.0-alpha

olala-xdna2 est un projet communautaire indépendant consacré à AMD XDNA 2 sous Linux. Il s’appuie sur llama.cpp. Olala mini 7A1B Mamba-3 MIMO MoE est sa cible d’optimisation. Qwen3, Falcon H1R et Ministral 3 évaluent la portée du backend.

## Périmètre scientifique

| Frontière de mesure | Résultat sur Ryzen AI 5 340 Krackan |
|---|---|
| 20 projections Wi indépendantes dans une chaîne HRX | **30,102 TOPS INT8 utiles**, soit **60,20 %** du nominal NPU de 50 TOPS. L’autre ordre de lot donne 30,091 TOPS. |
| Projection Wi isolée synchronisée HRX | **25,433 TOPS utiles à 454,174 µs**, référence historique. Une revalidation distincte donne 24,825 TOPS à 465,299 µs. |
| Wi isolée avec sortie INT16 lisible par le CPU | **20,963 TOPS à 551,020 µs**, revalidation incluant l’invalidation du tampon. |
| Wi isolée avec reconstruction BF16 sur CPU | **10,291 TOPS à 1 122,465 µs**, revalidation incluant la remise à l’échelle. |
| Olala Safe2 hybride, HTTP 512 + 32 | **206,01 t/s mixtes**, **+9,7 %** de débit et **+20,1 %** de tokens/J SoC contre le même GGUF sur CPU. |
| Olala BF16 FastFlowLM MEDIUM | **343,51 t/s** en préremplissage. |
| Olala BF16 mixer résident 8/24 M512 | **9,97 tokens/J SoC**, **16,73 W**, **+17,3 %** d’efficacité et **−3,2 %** de débit mixte contre son CPU. |

[Budget Wi](budget-wi-aie2p.md) · [Dossier historique et reconstruction](v0.1.0-alpha.md) · [Données Wi](alpha-evidence.json)

## Inférence appariée HTTP 512 + 32

Chaque paire charge le même GGUF. Le protocole emploie six cœurs physiques, Balanced, NPU Default et des répétitions après chauffe. Les tokens/J et la puissance se rapportent au SoC. Safe2 combine Q8_0 et des tenseurs sélectionnés de précision supérieure.

| Modèle | Préremplissage CPU → hybride (t/s) | Décodage CPU → hybride (t/s) | Mixte CPU → hybride (t/s) | Énergie CPU → hybride (tokens/J SoC) | Statut hybride |
|---|---:|---:|---:|---:|---|
| Olala Safe2 | 263,02 → 303,10 | 32,72 → 32,72 | 187,75 → 206,01 | 6,85 → 8,23 | Stable dans son périmètre validé |
| Qwen3-1.7B Q8_0 | 232,60 → 257,29 | 30,62 → 30,58 | 169,18 → 181,06 | 5,65 → 6,11 | Expérimental, Q/O M512 |
| Falcon H1R 7B Q8_0 | 48,42 → 47,65 | 7,17 → 7,19 | 36,51 → 36,11 | 1,12 → 1,10 | Non recommandé, deux métriques mixtes en baisse |
| Ministral 3 8B Instruct Q8_0 | 47,32 → 52,07 | 6,87 → 6,86 | 35,48 → 37,91 | 1,08 → 1,17 | Expérimental, Q/O M512 |

Les README publient les joules par token, puissances, TTFT, TPOT et mesures BF16. Les validations des projections échantillonnées Q8_0 et des logits couvrent les conditions documentées par modèle. Les profils hybrides mesurés décodent sur CPU. Les différences de tokenizers, de paramètres actifs et d’opérateurs délégués limitent les comparaisons entre modèles. Le paquet FastFlowLM Qwen3 Q4_1 reste documenté avec ses propres artefacts et limites.

[Français](../README.fr.md) · [English](../README.md) · [Qwen3 hybride](qwen3-hybride-xdna2.md) · [Falcon et Ministral](falcon-ministral-krackan.md) · [Témoin FastFlowLM Q4_1](qwen3-npu-controle.md)

## Reproduction et distribution

Le [chapitre TileControl](tilecontrol-aie2p.md) présente l’encodeur, le retour par flux, les exemples sans LLM, le budget du cœur (7,2), les stagnations et les incertitudes de fréquence. Les [prérequis épinglés](../PREREQUISITES.md) et les [commandes de reconstruction](v0.1.0-alpha.md#commandes-de-construction-hors-mesure) permettent de partir d’un checkout propre. La preuve attendue inclut l’empreinte du PDI Wi et celle de sa transaction. Les contrôles matériels détaillent le rôle des entrées locales et du verrou partagé.

Les données compactes et les sources sont incluses. Les artefacts générés, modèles, corpus, journaux bruts et configurations locales sont exclus. L’archive historique et l’export public ont des identités distinctes. [Contrôles de l’export](audit-final-alpha.md) · [Notices](../THIRD_PARTY_NOTICES.md)
