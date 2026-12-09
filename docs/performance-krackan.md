# Replay énergétique Krackan en mode Performance

Le BIOS du Sapphire Edge IA est en Performance selon l’opérateur. Ubuntu et le NPU sont passés en Performance depuis SSH avant le replay. Le banc relève le profil Ubuntu et le mode DRM NPU au départ et après chaque groupe. Il ne demande aucun changement de mode. Les binaires, les deux GGUF, les images de récurrence et de projection, les poids FastFlowLM pré-empaquetés et la bibliothèque du contrôle SIMD MoE sont repris des essais précédents. Les entrées sont vérifiées par SHA-256 avant et après le replay. Les opérateurs Python IRON, GEMV et MoE utilisent l’environnement SDK 0.1.0 et son cache de compilation existant.

Les anciens relevés Balanced/Default et Performance/Default du contrôle BF16 512 + 32 avaient journalisé leurs profils. La série de précision, le FastFlowLM précédent, Safe2, GEMV, le décodage Mamba et le MoE fournissent des références historiques dont les modes n’étaient pas journalisés. Les différences avec ces séries décrivent la variabilité observée. La comparaison entre Performance/Default et Performance/Performance avec le même BF16 HIGHEST permet d’isoler le réglage NPU dans la mesure où les deux sessions conservent les mêmes conditions thermiques et la même charge hôte.

Les t/s proviennent de llama-bench. L’énergie SoC est intégrée sur la fenêtre de chaque répétition, puis divisée par les tokens d’entrée et de sortie pour les tests combinés. Le CPU est suivi via `cpuinfo_avg_freq` quand disponible, avec `scaling_cur_freq` comme autre lecture, et `k10temp` pour Tctl. Les fréquences MP-NPU/HCLK sont les valeurs déclarées par le pilote. Les microbancs donnent des latences et le débit utile pour le GEMM. Leur granularité ne suffit pas à estimer une énergie par opération comparable avec ce capteur SoC. Le NPU ne publie pas de température locale sur cet hôte.

## Modèle complet

| Profil | Préremplissage 512, t/s | 512 + 32, t/s | 512 + 32, ms | J SoC/token | CPU moyen, GHz | Pic Tctl, °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Safe2 CPU | 275,55 | 186,29 | 2 920 | 0,188 | 3,760 | 71,75 |
| Safe2 XDNA 2 + CPU | 302,00 | 204,11 | 2 665 | 0,172 | 3,529 | 71,25 |
| BF16 CPU | 316,19 | 179,22 | 3 035 | 0,192 | 3,995 | 69,75 |
| BF16 HIGHEST | 330,13–330,14 | 182,74–183,24 | 2 969–2 977 | 0,187–0,188 | 4,045–4,068 | 70,38 |
| BF16 MEDIUM | 360,93–363,32 | 191,72–191,90 | 2 835–2 838 | 0,179 | 4,036–4,042 | 70,38 |
| FastFlowLM BFP16 | 360,71–369,91 | 194,09–194,35 | 2 799–2 803 | 0,176–0,177 | 4,033–4,037 | 72,00 |

Pour Safe2, les lignes combinées viennent du passage énergétique dédié. Le passage historique à trois charges, rejoué complet, donne 186,23 t/s CPU et 204,75 t/s XDNA 2 sur 512 + 32, et respectivement 34,20 et 33,82 t/s en décodage de 32 tokens. Le préremplissage hybride rejoué se situe à −0,65 % du point de référence historique de 303,98 t/s.

À Ubuntu Performance, le contrôle antérieur NPU Default en BF16 HIGHEST donnait 180,43 t/s et 0,188 J/token. NPU Performance donne +1,3 à +1,6 % avec énergie comparable. Le CPU BF16, insensible au placement NPU pour son calcul, varie lui aussi de −2,4 % entre ces deux sessions (183,71 à 179,22 t/s). Cet ordre de grandeur empêche de conclure à un effet propre du mode NPU. La référence antérieure Balanced/Default HIGHEST donnait 182,43–183,05 t/s et 0,137 J/token. Performance/Performance consomme davantage dans ces sessions, pour un débit comparable. Le canal SoC ne permet pas de séparer la consommation CPU et NPU.

Dans la série Performance/Performance, FastFlowLM gagne environ 6,1 % en combiné face à HIGHEST et consomme environ 6 % de moins par token. Face à MEDIUM, le gain combiné est d’environ 1,3 % et la baisse d’énergie de 1 à 2 %. Les plages de débit de préremplissage FastFlowLM et MEDIUM se chevauchent sur deux passages. La comparaison de qualité n’a pas été répétée, les poids et les kernels étant identiques à ceux des [mesures de logits](bfp16-fastflowlm.md#modèle-complet-et-qualité).

## Opérateurs et décodage

Le pilote rapporte 1 267/1 800 MHz et le mode 3 sur les 2 120 échantillons, comme le couple de fréquences déclaré en Default. Le max Tctl observé pendant les microbancs est de 72,25 °C. L’énergie par appel GEMM est une estimation brute SoC intégrée sur environ 0,8 s d’appels consécutifs, sans soustraction du repos. Les workloads GEMV et MoE ont seulement quelques dizaines d’appels et ne donnent pas une fenêtre fiable pour attribuer une énergie à chacun.

| GEMM | Référence Default | Performance | Latence Performance | mJ SoC/appel | Tctl max |
| --- | ---: | ---: | ---: | ---: | ---: |
| IRON BF16 HIGHEST | 2,150 TFLOPS | 1,931 TFLOPS | 6,256 ms | 125,58 | 63,88 °C |
| IRON MEDIUM BFP16 | 4,333 TFLOPS | 4,029 TFLOPS | 2,998 ms | 54,97 | 62,25 °C |
| IRON INT8 | 6,023 TOPS | 6,160 TOPS | 2,789 ms | 45,51 | 60,00 °C |
| FastFlowLM BFP16 | 11,221 TFLOPS | 11,134 TFLOPS | 1,085 ms | 20,11 | 64,50 °C |

Le GEMM INT8 gagne 2,3 %. Les deux IRON flottants perdent respectivement 10,2 % et 7,0 %. FastFlowLM varie de −0,8 %. Le GEMV BF16 huit colonnes donne 183,97 µs en IRON et 100,01 µs avec HRX persistant, face à environ 184 et 96 µs dans l’essai historique. La L2 relative reste à 0,151 %.

| Safe2, décodage 12 tokens | Historique t/s | Performance t/s | ms/token | J SoC/token | CPU moyen, GHz | Pic Tctl, °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 33,76 | 33,83 | 29,56 | 0,897 | 4,057 | 68,00 |
| Mamba NPU avec miroir | 15,93 | 16,51 | 60,57 | 1,629 | 3,582 | 67,75 |
| Mamba NPU état persistant | 16,76 | 17,27 | 57,89 | 1,466 | 3,805 | 65,00 |

L’attente NPU persistante passe de 788,54 à 783,95 µs par pas de couche. Le CPU termine près de deux fois plus vite et dépense environ 39 % de joules SoC par token en moins que le décodage persistant. Le routage MoE et les sorties numériques sont restés identiques dans les contrôles. Sur le même Zen 5, le bloc MoE GGML CPU prend 80,78 µs et le mixte double tampon 217,96 µs, face à 94,49 et 215,18 µs dans l’essai précédent. Avec le pilote sur Zen 5c, les valeurs sont 94,16 µs CPU et 222,17 µs mixte, face à 222,87 et 228,92 µs auparavant. La forte variation du contrôle CPU entre sessions interdit d’en déduire un gain NPU lié au placement ou au mode. Le mixte reste plus lent dans les deux configurations.

Le replay a terminé avec Ubuntu Performance et NPU Performance, sans écriture de mode. Les journaux du replay se trouvent sous `.work/results/xdna-replay.pvu9GqAX/`. Le fichier `inputs.check` confirme les empreintes des artefacts et des GGUF.

## Intérêt d’un essai Turbo

Dans Linux v7.0, les modes HIGH (Performance côté SDK) et Turbo demandent le niveau DPM maximal. Turbo désactive le clock gating et le pilote refuse sa sélection si des contextes matériels sont actifs. Le NPU6 de Krackan partage la table plafonnée à 1 800 MHz HCLK. Turbo peut donc changer le coût des périodes courtes et espacées. Un gain de fréquence déclarée n’est pas attendu. L’essai pertinent est un A/B limité avec Ubuntu fixe, applications NPU fermées lors de la bascule, suivi de la latence GEMV et de la récurrence ainsi que du débit et des joules par token sur FastFlowLM 512 + 32. [Politique Linux XDNA](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_pm.c#L77) · [Table de fréquences](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/npu4_regs.c#L71)

## Reproduction

Utiliser les dossiers de référence locaux qui contiennent le binaire et les poids FastFlowLM de la première intégration et la bibliothèque GGML de l’essai MoE. Ce replay exige Ubuntu Performance et NPU Performance (3) par défaut. Les variables `EXPECT_UBUNTU` et `EXPECT_NPU_MODE` changent les valeurs attendues en lecture. [Commandes de réglage manuel et restauration](audit-materiel-xdna2.md#changements-manuels-de-profil-en-ssh)

```bash
FLM_REFERENCE="$PWD/.work/results/bf16-xdna.GaFCPU4I" \
MOE_REFERENCE="$PWD/.work/results/async-experts.bEXSJZID" \
bash scripts/xdna-power-replay.sh
```

[Référence Safe2](radeon.md) · [Précisions BF16 et BFP16](bfp16-fastflowlm.md) · [MoE asynchrone](asynchronisme-xdna2.md)

## Replay Turbo

Le mode Turbo a été sélectionné manuellement en SSH. Le replay conserve Ubuntu Performance, utilise le même manifeste d’entrées que la série NPU Performance et contrôle le mode 4 avant et après chaque groupe. Les séries se suivent sur le même hôte. Les répétitions internes encadrent la variabilité de chaque configuration. Il n’y a pas d’alternance entre modes, puisque les changements sont effectués hors du banc.

```bash
FLM_REFERENCE="$PWD/.work/results/bf16-xdna.GaFCPU4I" \
MOE_REFERENCE="$PWD/.work/results/async-experts.bEXSJZID" \
EXPECT_NPU_MODE=4 bash scripts/xdna-power-replay.sh
```

### Turbo comparé à Performance

| Profil | Préremplissage, Performance → Turbo (t/s) | 512 + 32, Performance → Turbo (t/s) | SoC, Performance → Turbo (J/token) | Pic Tctl Turbo |
| --- | ---: | ---: | ---: | ---: |
| Safe2 CPU | 275,55 → 275,05 | 186,29 → 185,32 | 0,188 → 0,189 | 70,75 °C |
| Safe2 XDNA 2 | 302,00 → 314,39 | 204,11 → 204,27 | 0,172 → 0,172 | 70,50 °C |
| BF16 CPU | 316,19 → 316,72 | 179,22 → 179,85 | 0,192 → 0,191 | 69,38 °C |
| BF16 HIGHEST | 330,13–330,14 → 339,84–340,25 | 182,74–183,24 → 185,81–185,95 | 0,187–0,188 → 0,186 | 69,50 °C |
| BF16 MEDIUM | 360,93–363,32 → 360,24–360,87 | 191,72–191,90 → 190,81–190,91 | 0,179 → 0,181 | 70,13 °C |
| FastFlowLM BFP16 | 360,71–369,91 → 367,40–369,16 | 194,09–194,35 → 193,53–193,57 | 0,176–0,177 → 0,179 | 71,25 °C |

Le Safe2 hybride gagne **4,1 % en préremplissage isolé**. Le décodage de 32 tokens mesuré dans le passage à trois charges recule de 33,82 à 32,68 t/s, et le débit combiné reste stable. HIGHEST gagne environ 3,0 % en préremplissage et 1,6 % en combiné. MEDIUM et FastFlowLM perdent environ 0,5 % et 0,3 % en combiné respectivement, avec une légère hausse de l’énergie. Sur les profils BF16 épinglés, les fréquences CPU moyennes observées en combiné sont de 3,99 à 4,03 GHz sous Turbo. Le suivi des six premières politiques cpufreq sur Safe2, exécuté sans affinité imposée, décrit ces cœurs et peut inclure des cœurs inactifs.

| Microbanc | Performance | Turbo |
| --- | ---: | ---: |
| GEMM IRON HIGHEST | 6 256 µs / 1,931 TFLOPS | 6 276 µs / 1,925 TFLOPS |
| GEMM IRON MEDIUM | 2 998 µs / 4,029 TFLOPS | 3 004 µs / 4,021 TFLOPS |
| GEMM INT8 | 2 789 µs / 6,160 TOPS | 2 717 µs / 6,323 TOPS |
| Projection FastFlowLM | 1 085 µs / 11,134 TFLOPS | 1 054 µs / 11,463 TFLOPS |
| GEMV IRON, huit colonnes | 183,97 µs | 172,93 µs |
| GEMV HRX persistant | 100,01 µs | 87,70 µs |
| Décodage Mamba avec miroir | 16,51 t/s / 1,629 J/token | 16,64 t/s / 1,630 J/token |
| Décodage Mamba persistant | 17,27 t/s / 1,466 J/token | 17,42 t/s / 1,501 J/token |
| Contrôle décodage CPU (12 tokens) | 33,83 t/s / 0,897 J/token | 34,01 t/s / 0,910 J/token |
| MoE mixte double tampon, même Zen 5 | 217,96 µs | 201,69 µs |
| MoE mixte double tampon, pilote Zen 5c | 222,17 µs | 206,41 µs |

Le GEMV HRX persistant réduit sa latence de 12,3 %. Les débits INT8 et FastFlowLM isolé progressent de 2,6 % et 3,0 %. L’énergie brute SoC par appel passe de 45,51 à 43,31 mJ en INT8 et de 20,11 à 20,40 mJ pour FastFlowLM. L’attente du pas Mamba persistant baisse de 783,95 à 768,01 µs, et son énergie par token augmente de 2,4 %. Le MoE mixte gagne autour de 7 % en latence. GGML seul reste nettement devant, à 85,69 µs sur le même Zen 5 et 94,44 µs avec pilote séparé.

Les **2 016 échantillons** du pilote rapportent le mode 4 et 1 267/1 800 MHz. Le NPU reste sans capteur thermique accessible et le Tctl a culminé à 73,63 °C pendant les microbancs. Turbo présente un intérêt pour Safe2 en préremplissage seul et pour le GEMV isolé. Performance conserve le meilleur compromis mesuré pour MEDIUM et FastFlowLM dans le scénario 512 + 32. Les contrôles finaux confirment Ubuntu Performance, NPU Turbo et des empreintes identiques aux entrées du replay Performance. Journaux sous `.work/results/xdna-replay.JczMH0gf/`.

## English summary

With Ubuntu and XDNA 2 both in Performance, the driver still reported 1,267/1,800 MHz. At 512 + 32 tokens, BF16 HIGHEST reached 182.74–183.24 tokens/s, MEDIUM 191.72–191.90 and packed FastFlowLM 194.09–194.35. GEMM INT8 rose from 6.023 to 6.160 TOPS, while persistent Mamba decoding and asynchronous MoE remained slower than GGML CPU. The observed change versus NPU Default is comparable to run-to-run CPU variation. Turbo keeps the maximum DPM level and disables clock gating in this driver, so a short alternating test is appropriate for dispatch latency. Original inference artifacts were reused and their checksums verified.

In Turbo mode, Safe2 prefill reached 314.39 tokens/s versus 302.00 in Performance. Packed FastFlowLM reached 193.53–193.57 combined tokens/s versus 194.09–194.35, with a small increase in SoC energy per token. Turbo reduced persistent HRX GEMV latency from 100.01 to 87.70 µs. Both modes reported the same driver clock pair, and all input checksums matched.

## Rejeu ABBA Safe2, 512 + 32

Sur Krackan à six cœurs, les deux passages CPU donnent 187,59 et 185,81 tokens/s. Les deux passages XDNA 2/CPU donnent 206,44 et 206,92 tokens/s, avec 116 dispatchs M512 par passage dont un préremplissage d’échauffement. Le rendement passe de 5,21–5,43 à 6,12–6,13 tokens/J SoC. Chaque passage mesure trois répétitions. Ce banc mesure le débit combiné et l’énergie, et le contrôle de sorties du serveur utilise une charge et un GGUF différents. Journaux `.work/results/xdna-energy.ccsDSZ42/`. Reproduction `REPEATS=3 bash scripts/xdna-energy-job.sh`.

**English.** The matched Safe2 512+32 energy run gives 185.81–187.59 tokens/s and 5.21–5.43 tokens/J on CPU, versus 206.44–206.92 tokens/s and 6.12–6.13 tokens/J with XDNA 2 prefill offload.
