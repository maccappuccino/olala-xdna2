# Audit matériel XDNA 2 sur Krackan

## Plateforme, fréquences et télémétrie

Sapphire Edge IA, Ryzen AI 5 340, PCI `1022:17f0` révision `0x20`, NPU6, noyau Ubuntu `7.0.0-44-generic`, firmware NPU `1.1.2.64`. Le BIOS est en Performance selon le relevé utilisateur. Sur l’hôte, power-profiles-daemon 0.30 indique Balanced, avec `amd_pstate` actif, et le pilote XDNA indique Default (0). Le pilote de profil plateforme d’Ubuntu est `placeholder`. [powerprofilesctl](https://manpages.ubuntu.com/manpages/tenacious/man1/powerprofilesctl.1.html) · [FastFlow SDK 0.1.0, interface CLI](https://rocm.github.io/FastFlow-SDK/runtime-cli/)

Le pilote annonce 8 colonnes et, par colonne, 4 tuiles de calcul AIE2P, 1 tuile mémoire et 1 interface. Les métadonnées déclarent 2 canaux DMA par tuile de calcul, 6 par tuile mémoire et 2 par interface. AMD annonce 50 TOPS pour ce processeur et 10 TOPS pour XDNA 1. [Ryzen AI 5 340](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-5-340.html) · [Tutoriel d’architecture AMD](https://www.amd.com/content/dam/amd/en/documents/products/processors/ryzen/ai/iron-for-ryzen-ai-tutorial-ipdps-2025.pdf)

Le NPU6 réutilise la table DPM du NPU4. Les couples MP-NPU/HCLK en MHz sont 396/792, 600/1 056, 792/1 152, 975/1 267 (deux niveaux), 1 056/1 408, 1 152/1 584, 1 267/1 800. Le pilote rapporte 1 267/1 800 au repos et sous charge, y compris pendant les références ci-dessous. Le périphérique peut être en D3hot au repos tout en déclarant ces valeurs. Elles donnent le niveau déclaré par le pilote, sans mesurer la fréquence effective de chaque AIE. Les champs de ressources indiquent 58 TOPS max/courants. Ils ne constituent pas une mesure de débit. [NPU6](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/npu6_regs.c) · [Table DPM](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/npu4_regs.c)

La requête de capteurs XDNA renvoie `ENODEV`. Les valeurs thermiques de la comparaison sont le Tctl de `k10temp`. L’intégration de puissance repose sur le canal SoC exposé par `amdgpu` et inclut le coût des autres charges du SoC pendant le test. La puissance du NPU seul, sa température locale, la fréquence effective et un éventuel bridage thermique des AIE restent à mesurer.

## Tuilage et instructions des projections Olala

Les images 128, 256 et 512 des profils Safe2 et BF16 natif utilisent 32 cœurs et déclarent 64 files `aie.objectfifo`. À 512 tokens, le noyau par cœur reçoit des blocs A et B de 4 096 BF16 chacun, soit 8 Kio par bloc, et un bloc C de 4 096 FP32, soit 16 Kio. Ces tailles décrivent les blocs du calcul. Les files, le double tampon et les piles s’ajoutent selon le placement du compilateur.

| Image locale 512 | `vmac.f` | `vmul.f` | `vconv.bf16.fp32` | `vconv.bfp16ebs8.fp32` |
| --- | ---: | ---: | ---: | ---: |
| `f7428b434892e1594975d7df`, stable HIGHEST | 64 | 8 | 8 | 0 |
| `932a756efe89f57901cc1416`, expérimental MEDIUM | 16 | 16 | 8 | 16 |

Les comptages sont statiques dans les objets de calcul des images exportées. MEDIUM active `AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16` et produit notamment `vconv.bfp16ebs8.fp32` suivie de `vmac.f`. Le chemin stable utilise la séquence HIGHEST sans conversion BFP16 observée. Le GGUF BF16 officiel fournit les poids BF16 directement, indépendamment de ce choix de calcul AIE. Les images stables sont inchangées.

Une sonde locale avec `aie::tile::cycles()` a échoué à l’édition de liens Peano (`get_cycles()` absent). Le placement statique confirme la couverture des tuiles. Il reste à mesurer les cycles actifs, les blocages de verrou/FIFO, l’occupation matricielle et vectorielle, les octets DDR effectifs et le recouvrement DMA. Le traçage événementiel AIE constitue la voie de mesure à valider avant d’attribuer les pertes à une unité. [Traçage MLIR-AIE](https://xilinx.github.io/mlir-aie/latest/programming_guide/section-4/section-4c/) · [Architecture et résidence de xdna-engine](xdna-engine.md)

## Références sur le NPU réel

HRX ABI 0.1.0 et opérateurs IRON locaux. Pour chaque opérateur, les tenseurs sont résidents côté hôte HRX. La médiane couvre l’appel hôte jusqu’à synchronisation, y compris les DMA internes. Le débit utile compte deux opérations par MAC, soit `2 × M × K × N`. Les volumes indiquent les buffers liés. L’erreur L2 relative porte sur un échantillon de sorties par rapport à NumPy.

| Opérateur | M × K × N | Médiane | Débit utile | Erreur | Buffers liés |
| --- | --- | ---: | ---: | ---: | ---: |
| AMD IRON BF16 HIGHEST | 512 × 1 536 × 7 680 | 5,618 ms | 2,150 TFLOPS | 0,158 % | 31,50 Mio |
| AMD IRON BFP16 MEDIUM, accumulateur FP32 | 512 × 1 536 × 7 680 | 2,788 ms | 4,333 TFLOPS | 0,954 % | 31,50 Mio |
| AMD IRON INT8 vers INT32 | 2 048 × 2 048 × 2 048 | 2,852 ms | 6,023 TOPS | exacte sur l’échantillon | 24,00 Mio |
| FastFlowLM ProjectionGEMM, poids BFP16 empaquetés | 512 × 1 536 × 7 680 | 1,076 ms | 11,221 TFLOPS | 1,069 % | 21,66 Mio |

L’INT8 mesuré représente **12,0 % des 50 TOPS annoncés** pour ce GEMM précis. La projection FastFlowLM est **5,22×** plus rapide que HIGHEST à dimensions identiques. Elle réunit une représentation de poids plus compacte, un autre tuilage et un autre pipeline. Les mesures ne séparent pas les contributions de ces choix. Les débits flottants ont leur propre périmètre et sont rapportés en TFLOPS. Le test FastFlowLM couvre un opérateur, avec contrôle d’erreur échantillonné. Le compilateur signale une réutilisation de descripteurs DMA avant attente explicite. Les résultats publiés par ryzen-npu-linux sur Strix Point (6,65 TOPS INT8 et 4,64 TFLOPS BF16 via BFP16) donnent un point de comparaison avec une autre plateforme et un autre environnement. [MLIR-AIE](https://github.com/Xilinx/mlir-aie) · [Opérateurs AMD FastFlow](https://rocm.github.io/FastFlow-SDK/reference/operators/) · [Tests Strix Point](https://github.com/Jonas-Augustinus-Linus/ryzen-npu-linux/blob/main/docs/MLIR-AIE.md)

Dans Olala complet, les deux projections de 29 couches représentent environ 327,1 millions de MAC utiles par token. À 357–358 t/s en préremplissage BF16, cela correspond à environ 0,234 TFLOPS de projections par seconde de traitement du modèle complet. Ce débit intègre les opérations hôte et les frontières entre couches. Le candidat prioritaire est le placement de poids BFP16 empaquetés sur ces mêmes projections, avec contrôle des logits et mesures de bout en bout avant toute intégration. Le GEMM carré INT8 ne valide pas les petits lots ou le GEMV des experts. [Contrôle BF16 et phases hôte](asynchronisme-xdna2.md)

## Matrice énergétique

Olala officiel `Olala-v1.0-mini-7A1B-bf16.gguf`, six cœurs logiques 0–5, 512 tokens d’entrée puis 32 générés, une chauffe et trois répétitions. CPU GGML pour le décodage dans les deux cas. XDNA 2 exécute 29 projections fusionnées par préremplissage. Le binaire, la bibliothèque native et les images AIE ont été vérifiés par SHA-256 avant et après. Le débit combiné vient de llama-bench (moyenne ± écart type). Les débits par phase sont des estimations dérivées des temps de progression. L’énergie SoC et la fréquence CPU sont des médianes par répétition. La température est le maximum Tctl échantillonné.

| Ubuntu / NPU / placement | Combiné t/s | Préremplissage estimé t/s | Décodage estimé t/s | GHz CPU | Tctl max | W SoC | J SoC/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced / Default / CPU | 175,40 ± 5,22 | 302,31 | 22,11 | 3,284 | 67,75 °C | 26,09 | 0,151 |
| Balanced / Default / XDNA 2 + CPU | 183,05 ± 5,44 | 326,25 | 22,13 | 3,277 | 69,25 °C | 24,76 | 0,137 |
| Balanced / Default / XDNA 2 + CPU, contrôle séparé | 182,43 ± 4,28 | 325,13 | 22,11 | 3,276 | 65,13 °C | 24,72 | 0,137 |

La série appariée donne +4,4 % de débit combiné et environ −8,8 % de joules SoC par token avec le préremplissage XDNA 2. Le contrôle hybride séparé retrouve le même ordre de grandeur. Les pics Tctl varient entre les deux séries hybrides. Le gain est indicatif pour ce scénario de trois répétitions.

Ubuntu refuse Power Saver via l’action Polkit `org.freedesktop.UPower.PowerProfiles.switch-profile`. Performance relève de cette même action et la première série s’est arrêtée avant de tenter sa bascule. Les quatre écritures NPU (`powersaver`, `balanced`, `performance`, `turbo`) ont été refusées par le pilote. FastFlow SDK indique que `DRM_AMDXDNA_SET_STATE` requiert les privilèges root sur cet hôte. La relecture a confirmé **Ubuntu Balanced et NPU Default (0)** après les deux séries. Balanced/Default est la référence éprouvée et le classement des profils reste à établir.

Les journaux locaux sont `.work/results/xdna-hardware.nBtDXjY9/`, `.work/results/xdna-power.igk8IsPl/` et `.work/results/xdna-power.FsSGNi5B/`. Ils restent hors Git. Les profils Safe2 (303,98 t/s au préremplissage) et BF16 existants sont préservés. Strix Point et Strix Halo restent à valider sur matériel.

## Reproduction et retour arrière

Voir les [prérequis d’audit](protocoles-experimentaux.md#audit-matériel-et-profils-énergétiques). Le banc enregistre les modes initiaux dans `original.log`, vérifie avant et après chaque mesure et restaure les réglages via un gestionnaire EXIT/INT/TERM. Après une coupure ou un SIGKILL, vérifier les modes et utiliser les valeurs enregistrées pour une restauration manuelle depuis une session habilitée. Sur l’hôte mesuré, les valeurs à restaurer sont `balanced` et `default`.

```bash
ff=.work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow
powerprofilesctl get
"$ff" powermode
# Si les valeurs diffèrent de original.log, avec autorisation et droits locaux
powerprofilesctl set balanced
"$ff" powermode default
powerprofilesctl get
"$ff" powermode
```

Utiliser le CLI `fastflow powermode` pour relever le mode. Le lanceur de modèle `flm` a son propre choix `--pmode` et peut changer le mode pendant un essai.

Un relevé ultérieur via `--measure-current` a constaté **Ubuntu Performance et NPU Default**, avec 183,71 t/s CPU et 180,43 t/s en hybride, 0,205 et 0,188 J SoC/token, et un Tctl maximal de 69,00 et 75,25 °C respectivement. Ce relevé est issu d’une session distincte des contrôles Balanced. Le banc a vérifié les mêmes empreintes et les modes sont restés Performance/Default pendant cette mesure. Journal local sous `.work/results/xdna-power.2bJRXF5s/`.

## Changements manuels de profil en SSH

Depuis une session d’administration SSH sur le Sapphire. FastFlow SDK 0.1.0 modifie le mode du NPU via le pilote DRM. `powerprofilesctl` modifie séparément le profil Ubuntu. Mesurer un seul changement à la fois pour l’attribuer au bon composant. Seules les commandes de bascule utilisent `sudo`. Le benchmark tourne sous le compte habituel et consigne les profils, fréquences, températures et joules SoC par token.

```bash
# Depuis la racine du dépôt.
ff="$PWD/.work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow"
initial_ubuntu=$(powerprofilesctl get)
printf 'Ubuntu initial = %s\n' "$initial_ubuntu"
"$ff" powermode
bash scripts/xdna-power-job.sh --measure-current

# Série Ubuntu, conserver le mode NPU initial pendant les trois essais.
sudo powerprofilesctl set power-saver
bash scripts/xdna-power-job.sh --measure-current
sudo powerprofilesctl set balanced
bash scripts/xdna-power-job.sh --measure-current
sudo powerprofilesctl set performance
bash scripts/xdna-power-job.sh --measure-current
sudo powerprofilesctl set "$initial_ubuntu"

# Série NPU, conserver Ubuntu Balanced pendant les cinq essais.
sudo powerprofilesctl set balanced
for mode in default powersaver balanced performance turbo; do
    sudo "$ff" powermode "$mode" || break
    bash scripts/xdna-power-job.sh --measure-current || break
done

# Restaurer les valeurs relevées au départ. Remplacer default si le relevé diffère.
sudo "$ff" powermode default
sudo powerprofilesctl set "$initial_ubuntu"
powerprofilesctl get
"$ff" powermode
```

La commande demandée `sudo fastflow powermode performance` fonctionne si FastFlow est déjà dans le PATH de sudo. Sur l’installation locale, la commande exacte est `sudo "$PWD/.work/fastflow/fastflow-sdk-linux-x86_64/bin/fastflow" powermode performance`. La commande Ubuntu correspondante est `sudo powerprofilesctl set performance`. Les deux ensemble permettent de mesurer ce couple. Restaurer les deux valeurs initiales et les relire ensuite. [Commandes FastFlow SDK](https://rocm.github.io/FastFlow-SDK/runtime-cli/) · [powerprofilesctl](https://manpages.ubuntu.com/manpages/tenacious/man1/powerprofilesctl.1.html)

## English summary

The Ryzen AI 5 340 driver exposes 32 AIE2P compute tiles and reports 1,267/1,800 MHz at idle and under load. These values reflect driver state. Effective AIE clocks, stalls and NPU-local temperature and power remain unmeasured. On the NPU, the AMD INT8 reference delivered 6.023 TOPS, or 12.0% of the advertised 50 TOPS for this workload. At the Olala projection shape, IRON BF16 delivered 2.150 TFLOPS, IRON with BFP16 delivered 4.333 TFLOPS and the FastFlowLM packed-BFP16 projection delivered 11.221 TFLOPS. Disassembly confirms the BFP16 conversion in the experimental MEDIUM build. The stable profile retains HIGHEST.

With Ubuntu Balanced and NPU Default, official BF16 Olala delivered 175.40 tokens/s on CPU and 183.05 tokens/s with XDNA 2 prefill and CPU decoding, at 0.151 and 0.137 SoC J/token respectively. OS policy prevented changing the Ubuntu profile, and the driver denied all NPU mode writes. Both original settings were verified afterwards. No profile ranking is available. The [reproduction and recovery procedure](#reproduction-et-retour-arrière) applies to both series. These results validate Krackan only.
