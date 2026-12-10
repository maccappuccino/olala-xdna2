> Archive du README bilingue avant le guide utilisateur v0.1.1-alpha. Les mesures et prototypes ci-dessous décrivent les expérimentations historiques. La qualification de la distribution portable figure dans les guides [français](../../README.fr.md) et [anglais](../../README.md).

# Olala XDNA2

## Français

Le dépôt **olala-xdna2** développe **llama-xdna2**, un moteur GGUF indépendant du projet officiel llama.cpp. **Olala** est le modèle de référence optimisé. L’[installateur local v0.1.1-alpha](../installateur-v0.1.1-alpha.md) utilise les binaires Safe2 qualifiés sur Krackan.

Le [gestionnaire GGUF](../gestionnaire-gguf-v0.1.1-alpha.md) permet de consulter le catalogue, importer des modèles locaux et reprendre les téléchargements vérifiés.

Les [commandes d’inférence](../interface-v0.1.1-alpha.md) couvrent les conversations interactives, le serveur compatible OpenAI et un contrôle de débit court.

Ce projet vise à exécuter le LLM Olala mini 7A1B d’OVHcloud sur le NPU AMD XDNA 2. La machine de référence est un Sapphire Edge IA avec Ryzen AI 5 340 et Radeon 840M sous Ubuntu 26.04.

Le dossier local **v0.1.0-alpha** distingue **25,433 TOPS INT8 utiles** pour Wi M512 isolé jusqu’au retour HRX, et **30,102 TOPS utiles** en débit de 20 projections indépendantes chaînées. Les deux chemins produisent une sortie INT16. La visibilité CPU et la reconstruction BF16 ont leurs propres mesures. [Dossier d’arbitrage](../v0.1.0-alpha.md) · [Instrumentation TileControl](../tilecontrol-aie2p.md) · [Témoin CPU Qwen3](../qwen3-temoin.md)

Dans le banc historique sur Olala complet, le profil stable Safe2 atteint **305,15 ± 7,08 tokens/s en préremplissage**, 33,52 en génération et **209,65 tokens/s combinés** sur 512 + 32 tokens, contre 187,04 combinés sur CPU. Les 29 projections d’entrée Mamba sont déportées sur XDNA 2. La récurrence et la génération s’exécutent sur CPU.

Le banc historique du prototype BF16 FastFlowLM MEDIUM donne **383,54 tokens/s en préremplissage** à 512 tokens, avec 98,33 % d’accord top-1 sur WikiText-2 face au CPU BF16. En charge serveur distincte, FastFlowLM M128 et la tête Q8_0 atteignent **226,99 tokens/s agrégés**, **8,08 tokens/J SoC** et 403 ms de pause P95. Les 12 complétions concordent avec le contrôle CPU. [Mesures et profils](../../STATUS.md)

### Olala et Qwen3 sur Krackan

Médianes HTTP sur 512 + 32 après chauffe. Trois requêtes par profil Olala et six par bras Qwen3 Q8_0. Les ratios utilisent le même GGUF que leur propre CPU. Le profil hybride Qwen3 corrigé a franchi le contrôle numérique de 1 % sur Krackan. [Contrôle Qwen3 hybride](../qwen3-hybride-xdna2.md) · [Protocole, dispersion et données](../comparaison-olala-qwen3-krackan.md)

| Profil | Prérempl. t/s | Décodage t/s | Mixte t/s | t/J | J/token | SoC W | TTFT ms | TPOT ms | Mixte/CPU | t/J vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 Q8_0 CPU | 232,60 | 30,62 | 169,18 | 5,65 | 0,1769 | 29,94 | 2202,6 | 32,64 | 1,00× | 1,00× |
| Qwen3 Q8_0 hybride corrigé, Q et O M512 | 257,29 | 30,58 | 181,06 | 6,11 | 0,1637 | 29,64 | 1991,6 | 32,67 | 1,07× | 1,08× |
| Olala Safe2 CPU | 263,02 | 32,72 | 187,75 | 6,85 | 0,1459 | 27,44 | 1948,4 | 30,56 | 1,00× | 1,00× |
| Olala Safe2 hybride | 303,10 | 32,72 | 206,01 | 8,23 | 0,1215 | 25,03 | 1690,7 | 30,55 | 1,10× | 1,20× |
| Olala BF16 CPU | 294,93 | 22,28 | 173,71 | 8,50 | 0,1177 | 20,43 | 1737,9 | 44,89 | 1,00× | 1,00× |
| Olala BF16 IRON HIGHEST | 297,75 | 22,02 | 173,85 | 8,65 | 0,1156 | 20,10 | 1721,6 | 45,37 | 1,00× | 1,02× |
| Olala BF16 FastFlowLM MEDIUM hybride | 343,51 | 22,09 | 188,07 | 9,45 | 0,1058 | 19,88 | 1491,8 | 45,27 | 1,08× | 1,11× |
| Olala BF16 mixer résident 8/24 M512 | 279,87 | 22,08 | 168,19 | 9,97 | 0,1003 | 16,73 | 1830,5 | 45,28 | 0,97× | 1,17× |

```bash
bash scripts/audit.sh
```

Le script affiche les pilotes, le firmware et la visibilité des périphériques depuis la session courante. Consultez [les prérequis](../../PREREQUISITES.md) et [l’état des essais](../../STATUS.md).

Après l’installation locale, utilisez `bash scripts/native-chat.sh` sur l’hôte pour discuter avec Olala. Les scripts `baseline.sh` et `native-bench.sh` enregistrent les mesures sous `.work/results/`.

Vérifiez les droits depuis la session qui exécutera Olala avec `python3 -B scripts/check-accelerators.py both`.

Le décodeur NPU expérimental atteint 16,76 tokens/s avec 29 récurrences Mamba déportées, contre 33,76 tokens/s sur le CPU de contrôle. Le lanceur conserve le profil de préremplissage validé. Consultez le [diagnostic des dispatchs et de la résidence d’état](../xdna-engine.md).

HIP (`gfx1152`) et Vulkan restent disponibles comme alternatives expérimentales pour la Radeon 840M. Les comparaisons du modèle complet figurent dans [l’étude Radeon 840M](../radeon.md).

La campagne XDNA 2 couvre les tuiles entières INT8/INT4, la récurrence Mamba et une mesure reproductible de l’énergie SoC sur CPU et XDNA 2. Voir [les commandes de reproduction](../protocoles-experimentaux.md) et [l’état des essais](../../STATUS.md).

L’analyse CPU documente les instructions SIMD réellement utilisées, le placement Zen 5/Zen 5c et la bande passante de lecture. [Mesures CPU](../cpu-zen5.md)

Le format expérimental des experts INT8 part du BF16 officiel. Le banc détecte la géométrie XDNA 2 et mesure plusieurs placements sur Krackan. Strix Point et Strix Halo restent à valider sur matériel. [Poids et quantification XDNA 2](../quantification-xdna2.md)

Le profil BF16 expérimental déporte le préremplissage Mamba sur XDNA 2. Un banc séparé mesure le chevauchement CPU/NPU des experts routés. [Mesures BF16 et asynchrones](../asynchronisme-xdna2.md)

Le banc de requêtes indépendantes mesure le préremplissage XDNA 2 concurrent avec le décodage CPU et compare plusieurs tailles de lots. [Débit concurrent](../debit-concurrent.md)

Le serveur BF16 expérimental conserve chaque requête dans le même contexte entre préremplissage XDNA 2 et décodage GGML. [Serveur et ordonnanceur](../serveur-xdna2.md)

L’audit matériel mesure le rendement INT8 et BFP16 sur Krackan, et documente les fréquences rapportées et les conditions des essais énergétiques. [Audit XDNA 2](../audit-materiel-xdna2.md)

Le prototype FastFlowLM BFP16 pré-empaquette les poids Mamba et mesure le débit ainsi que les écarts de logits sur Olala complet. [Projections BFP16](../bfp16-fastflowlm.md)

Le replay en mode Performance compare CPU, Safe2, BF16, FastFlowLM et les microbancs en conservant les artefacts. [Mesures Performance sur Krackan](../performance-krackan.md)

Le budget AIE2P compare calcul local, débit sur l’array et trafic des projections Olala. [Budget de rendement](../budget-aie2p-olala.md)

## English

The **olala-xdna2** repository develops **llama-xdna2**, an independent GGUF engine derived from llama.cpp. **Olala** is the optimized reference model. The [v0.1.1-alpha local installer](../installateur-v0.1.1-alpha.md) uses the Safe2 binaries qualified on Krackan.

The [GGUF model manager](../gestionnaire-gguf-v0.1.1-alpha.md) browses the catalog, imports local models and resumes verified downloads.

The [inference commands](../interface-v0.1.1-alpha.md) cover interactive conversations, the OpenAI-compatible server and a short throughput check.

This project aims to run OVHcloud’s Olala mini 7A1B language model on AMD XDNA 2. The reference system is a Sapphire Edge IA with a Ryzen AI 5 340 and Radeon 840M running Ubuntu 26.04.

The local **v0.1.0-alpha** dossier reports **25.433 useful INT8 TOPS** for isolated Wi M512 through HRX synchronization and **30.102 useful TOPS** for a batch of 20 independent projections chained in one command. Both produce INT16 output. CPU visibility and BF16 reconstruction have separate measurements. [Release review](../v0.1.0-alpha.md) · [TileControl instrumentation](../tilecontrol-aie2p.md#english-guide) · [Qwen3 CPU control](../qwen3-temoin.md)

In the historical full-Olala benchmark, the stable Safe2 profile reaches **305.15 ± 7.08 prefill tokens/s**, 33.52 generation tokens/s and **209.65 combined tokens/s** on a 512 + 32 workload, versus 187.04 combined on CPU. XDNA 2 handles the input projections of all 29 Mamba layers. The CPU handles recurrence and generation.

The historical BF16 FastFlowLM MEDIUM benchmark reports **383.54 prefill tokens/s** at 512 tokens, with 98.33% top-1 agreement against BF16 CPU on WikiText-2. In a separate server workload, FastFlowLM M128 with a Q8_0 output head reaches **226.99 aggregate tokens/s**, **8.08 tokens per SoC joule** and a 403 ms P95 streaming gap. All 12 completions match the CPU control. [Measurements and profiles](../../STATUS.md)

### Olala and Qwen3 on Krackan

HTTP medians on 512 + 32 after warm-up. Three requests per Olala profile and six per Qwen3 Q8_0 arm. Ratios use the same GGUF as their respective CPU reference. The corrected Qwen3 hybrid profile passed the 1% numerical gate on Krackan. [Qwen3 hybrid control](../qwen3-hybride-xdna2.md) · [Protocol, variation and data](../comparaison-olala-qwen3-krackan.md)

| Profile | Prefill t/s | Decode t/s | Mixed t/s | t/J | J/token | SoC W | TTFT ms | TPOT ms | Mixed/CPU | t/J vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 Q8_0 CPU | 232.60 | 30.62 | 169.18 | 5.65 | 0.1769 | 29.94 | 2202.6 | 32.64 | 1.00× | 1.00× |
| Qwen3 Q8_0 corrected hybrid, Q and O M512 | 257.29 | 30.58 | 181.06 | 6.11 | 0.1637 | 29.64 | 1991.6 | 32.67 | 1.07× | 1.08× |
| Olala Safe2 CPU | 263.02 | 32.72 | 187.75 | 6.85 | 0.1459 | 27.44 | 1948.4 | 30.56 | 1.00× | 1.00× |
| Olala Safe2 hybrid | 303.10 | 32.72 | 206.01 | 8.23 | 0.1215 | 25.03 | 1690.7 | 30.55 | 1.10× | 1.20× |
| Olala BF16 CPU | 294.93 | 22.28 | 173.71 | 8.50 | 0.1177 | 20.43 | 1737.9 | 44.89 | 1.00× | 1.00× |
| Olala BF16 IRON HIGHEST | 297.75 | 22.02 | 173.85 | 8.65 | 0.1156 | 20.10 | 1721.6 | 45.37 | 1.00× | 1.02× |
| Olala BF16 FastFlowLM MEDIUM hybrid | 343.51 | 22.09 | 188.07 | 9.45 | 0.1058 | 19.88 | 1491.8 | 45.27 | 1.08× | 1.11× |
| Olala BF16 resident mixer 8/24 M512 | 279.87 | 22.08 | 168.19 | 9.97 | 0.1003 | 16.73 | 1830.5 | 45.28 | 0.97× | 1.17× |

```bash
bash scripts/audit.sh
```

The script reports drivers, firmware, and device visibility from the current session. See the [installation prerequisites](../../PREREQUISITES.md) and [experiment status](../../STATUS.md), currently in French.

After local installation, run `bash scripts/native-chat.sh` on the host to chat with Olala. The `baseline.sh` and `native-bench.sh` scripts save measurements to `.work/results/`.

Check device access from the session that will run Olala with `python3 -B scripts/check-accelerators.py both`.

The experimental NPU decoder reaches 16.76 tokens/s with all 29 Mamba recurrences offloaded, versus 33.76 tokens/s on the CPU control. The launcher retains the validated prefill profile. See the [dispatch and state residency analysis](../xdna-engine.md).

HIP (`gfx1152`) and Vulkan remain available as experimental Radeon 840M alternatives. See the [Radeon 840M evaluation](../radeon.md) for full-model comparisons.

The XDNA 2 experiments cover native INT8/INT4 tiles, Mamba recurrence, and reproducible SoC energy measurements on CPU and XDNA 2. See the [reproduction commands](../protocoles-experimentaux.md) and [experiment status](../../STATUS.md).

The CPU analysis covers the SIMD instructions used during inference, Zen 5/Zen 5c thread placement, and read bandwidth. [CPU measurements](../cpu-zen5.md)

The experimental INT8 expert format starts from the official BF16 weights. The benchmark detects the XDNA 2 geometry and measures several placements on Krackan. Strix Point and Strix Halo still require hardware validation. [Weights and XDNA 2 quantization](../quantification-xdna2.md)

The experimental BF16 profile offloads Mamba prefill projections to XDNA 2. A separate benchmark measures CPU/NPU overlap for routed experts. [BF16 and asynchronous measurements](../asynchronisme-xdna2.md)

The independent-request benchmark measures XDNA 2 prefill alongside CPU decoding and compares batch sizes. [Concurrent throughput](../debit-concurrent.md)

The experimental BF16 server keeps each request in the same context from XDNA 2 prefill through GGML decoding. [Server and scheduling](../serveur-xdna2.md)

The project code is [MIT-licensed](../../LICENSE). [Third-party notices](../../THIRD_PARTY_NOTICES.md) record the origins and terms of dependencies and weights.

The Krackan hardware audit measures INT8 and BFP16 operator throughput and documents driver clock readings and the power-profile test procedure. [XDNA 2 hardware audit](../audit-materiel-xdna2.md#english-summary)

The FastFlowLM BFP16 prototype pre-packs Mamba weights and measures full-model throughput and logit differences. [BFP16 projections](../bfp16-fastflowlm.md#english-summary)

The Performance-mode replay compares CPU, Safe2, BF16, FastFlowLM and microbenchmarks using the original artifacts. [Krackan Performance replay](../performance-krackan.md#english-summary)

The AIE2P budget compares tile-local compute, array throughput and data movement for Olala. [Efficiency budget](../budget-aie2p-olala.md#english-summary)
