# Image résidente Wi, récurrence et Wo dans Olala

Sur Krackan, le même PDI contient désormais les projections et le consommateur Mamba causal. Trois transactions IRON distinctes l'utilisent par la même CU `MLIR_AIE`. La transition Wo était encore présente à contexte constant avec deux PDI autonomes. Cette expérience élimine ce changement d'image tout en gardant la correction FP32 des 32 angles et 48 pas, la publication S/K/V/phase et le rendez-vous GGML local dans le mode expérimental. [Mesure de la transition Wo](mamba-mixer-coordination.md#chargement-dimages-dans-un-contexte-partagé)

## Placement et contrôle des artefacts

Le dispositif IRON est `npu2`. FastFlowLM réutilise les colonnes 0 à 3 et les lignes de calcul 2 à 5 pour Wi et Wo. La récurrence occupe les colonnes 4 à 7 et les lignes 2 à 4, plus le RMS partagé sur la tuile (5,5). Le compilateur produit 29 cœurs configurés sur 32. Cette valeur dénombre le placement. Les transactions s'exécutent successivement et la valeur ne mesure pas l'occupation temporelle. Les 48 têtes gardent trois groupes de seize têtes, à quatre voies et quatre vagues par groupe au lieu de huit voies et deux vagues. Chaque opérateur garde sa géométrie M128 et son ABI de BO.

Les huit objets AIE de récurrence et l'objet FastFlowLM ont les mêmes empreintes que les références. L'empaquetage des poids EBS8 de Wi et Wo du GGUF est identique octet pour octet sur la couche 0 après recalcul. Les transactions font 83 904 octets (Wi), 15 768 (récurrence) et 18 448 (Wo). `--check-against-image` qualifie les deux dernières pour l'image compilée avec la première. Le XCLBIN porte l'empreinte `a2fb6b85470f47ef640009ba0e497e242be413f970bce35f1726643f18b86082`. Le compilateur signale des transferts DMA dont l'attente ou la libération n'est pas prouvée statiquement. La parité et les tests répétés qualifient les séquences du protocole ci-dessous. [Sélection des séquences dans aiecc](https://github.com/Xilinx/mlir-aie/blob/main/tools/aiecc/README.md)

## Contrôle numérique et attente Wo

Deux séquences réelles intercalent préremplissage M128 et GGML à 257 tokens. Les 29 couches totalisent 116 appels, dont 58 reprises après GGML. Les dix rangées de logits FP32 et les six sauvegardes d'état concordent octet pour octet avec le mixer à images séparées. La PPL du flux de contrôle est identique (22,12017710277484). Les huit observations autour de Wi, récurrence et Wo voient un seul contexte matériel, sur les huit colonnes.

À 516 tokens par séquence, le Validateur indépendant confirme **232 appels sur les 29 couches, dont 174 reprises après GGML**. Les 24 rangées de logits et les 16 sauvegardes d'état concordent octet pour octet avec le mixer à images séparées aux frontières communes. La PPL du parcours intercalé est identique (14,46424712812163).

La synchronisation Wo donne **0,285 ms** de médiane (0,250 à 0,313 ms) et la soumission CPU 20,4 µs. Les mesures historiques plus ciblées donnaient **2,389 ms** dans le mixer séparé et **2,402 ms** avec deux PDI chargés dans un contexte unique. Les charges de diagnostic diffèrent. Dans l'image résidente, les 87 appels sans initialisation de couche donnent les médianes de **0,648 ms** sur Wi, **1,365, 1,356 et 1,351 ms** sur les trois groupes de récurrence et **0,287 ms** sur Wo. Le service mural du worker est de **7,349 ms** en médiane. Le premier groupe de récurrence rejoint la cadence des deux suivants. Le temps HRX englobe l'exécution et les synchronisations.

## Comparaisons sur Olala complet

Deux ABBA indépendants sur 512 + 32, même GGUF Olala v1.0-mini-7A1B BF16 et six cœurs physiques. Face au mixer à images séparées, les deux bras conservent le rendez-vous GGML local, l'attente passive limitée au processus worker et les microbatches M128. La comparaison porte sur toute l'architecture, y compris le passage de huit à quatre colonnes par opérateur. IRON HIGHEST garde la forme M512. Les compteurs de chaque passage incluent la chauffe, avec 232 M128 ou 58 M512 sur 29 couches.

| Série ABBA | Profil | Préremplissage (s) | Décodage (s) | Total (s) | Débit (t/s) | Tokens/J SoC |
|---|---|---:|---:|---:|---:|---:|
| Images séparées / résidente | Mixer images séparées | 2,470 | 1,439 | 3,909 | 139,20 | 5,66 |
| Images séparées / résidente | Mixer résident | 2,242 | 1,438 | 3,679 | 147,92 | 6,48 |
| IRON / résidente | IRON HIGHEST | 1,447 | 1,435 | 2,882 | 188,74 | 5,73 |
| IRON / résidente | Mixer résident | 2,153 | 1,446 | 3,599 | 151,18 | 6,67 |

Face au mixer séparé, les deux paires gagnent 359 et 98 ms de préremplissage. La moyenne baisse de **228 ms (9,2 %)** et l'efficacité énergétique progresse de **14,6 %**. Face à IRON, l'image résidente coûte encore **706 ms** en préremplissage et délivre **16,3 % de tokens/J supplémentaires**. Les deux appariements donnent le même signe sur le temps et l'efficacité énergétique. Les deux passages par bras bornent la précision. Le temps de première réponse serveur et les cycles d'activité des unités AIE2P restent hors de ce périmètre. Conserver cette image derrière l'option expérimentale.

Le budget instrumenté du préremplissage, le test d'entrelacement Wi–récurrence et le contrôle à 1 025 tokens par séquence sont décrits dans le [suivi du PDI résident](mamba-resident-budget.md).

## Reproduction

Le [générateur IRON](../scripts/mamba-resident-image.py) utilise le même GGUF et les bundles `.work/results/bf16-boundary.k9sofr3A/shared` et `.work/results/flm-mixer-output/bundle`. Compiler hors créneau matériel et utiliser les caches et répertoires temporaires du dépôt.

```bash
work="$PWD/.work"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export NPU_CACHE_HOME="$work/mamba-wave-pipeline/cache"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"
flock -w 120 "$work/results/decode-state.lock" "$work/iron/bin/python" -B \
  scripts/mamba-resident-image.py --waves 4 \
  --artifacts "$work/mamba-live/resident-4x4" \
  --model "$work/models/Olala-v1.0-mini-7A1B-bf16.gguf" \
  --input-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
  --output-bundle "$work/results/flm-mixer-output/bundle"
export OLALA_RESIDENT_IMAGE_DIR="$work/mamba-live/resident-4x4"
bash scripts/mamba-live-job.sh --resident-quality
bash scripts/mamba-live-job.sh --resident-quality 516
bash scripts/mamba-live-job.sh --resident-abba
bash scripts/mamba-live-job.sh --resident-iron
```

Compiler le hook expérimental une fois avec `scripts/build-mamba-live.py`. Le job garde les mesures sous le verrou du dépôt. Les diagnostics sont dans `.work/mamba-live/runs/Ujxqp1UG` à 257 tokens et `g8Ce46uH` à 516, avec les références de parité `g6wQTBUQ/512-a` et `wf6oezGH/live-516`. Les journaux ABBA sont dans HnWu1ZIK et spiKVj7X. Le build et les deux campagnes ont été contrôlés indépendamment.

**English summary.** One IRON PDI keeps the FastFlow Wi/Wo projections on four columns and the causal Mamba recurrence on four other columns. The three transactions use one hardware context. The first Wo now waits about 0.285 ms in the two-sequence diagnostic, with bit-identical logits and recurrent states on the tested Olala prefixes.
