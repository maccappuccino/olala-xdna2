# Mixer Mamba Olala avec phase sélective

La référence mono-couche reste le [mixer expérimental à 16,38 ms](mamba-bc-local-aie.md#mixer-complet-apparié) sur trois fenêtres M128, quatre threads de préparation et huit voies AIE. Les nouvelles comparaisons conservent les microtuiles 2×2 et les états portés. Les acquisitions utilisent exclusivement Olala v1.0-mini-7A1B BF16 sur Krackan.

## Transition de la récurrence vers Wo

Les projections Wi et Wo ont la même image XCLBIN et des transactions distinctes. Les essais historiques à deux exports `REUSE` et `CREATE` restent écartés. Le nouveau contrôle garde l'exécutable Wo et ses BO intacts et change la soumission des trois commandes.

| ABBA à sorties Wo BF16 identiques | Contrôle | Candidat |
|---|---:|---:|
| Commandes Wo série → ERT_CMD_CHAIN, publication identique | 3 021,990 µs | 2 889,870 µs |
| Publication intégrale → entrées seules, chaîne identique | 2 883,961 µs | 2 743,322 µs |

À soumissions séparées, le premier Wo dure **2 390,033 µs en attente**, avec environ 5,7 µs pour l'enregistrement et 14,2 µs pour la soumission. Les deux attentes suivantes sont proches de 0,194 ms. La chaîne réduit le nombre de soumissions et les données de poids restent résidentes. La publication porte uniquement sur les trois entrées fraîchement écrites par le CPU. Les sorties intégralement écrites sur le NPU sont invalidées après la barrière HRX. Les 132 et 141 µs sont deux gains locaux appariés avec des contrôles distincts. Le coût initial persiste dans l'attente du runtime. La mesure ne permet pas de départager rechargement du contexte, planification et opérations du pilote dans cet intervalle. [Banc de transition](../scripts/mamba-output-transition.py) · [FastFlowLM Dev Kit et HRX](https://github.com/ROCm/FastFlowLM/blob/main/flm-dev-kit/README.md)

Un troisième ABBA exécute Wo sur GGML CPU dès qu'une fenêtre a livré son readout, pendant le traitement NPU des fenêtres suivantes. Face à Wo en file HRX, le mixer passe de **16,835 à 19,123 ms** sur trois M128. Les deux paires régressent. Les durées de récurrence HRX passent de 8,372 à 10,606 ms dans cette comparaison. L'état, la phase et les clés concordent bit à bit. L'écart de sortie Wo est inférieur à 0,185 % L2. Garder Wo sur HRX dans ce placement à quatre cœurs. [Banc Wo CPU](../scripts/mamba-output-cpu.py)

## Précision des sorties d'angles et de pas

Le criblage reprend l'idée de conserver la précision sur les composantes dont la sensibilité est mesurée. Dans la projection dynamique de la couche, **32 colonnes d'angles** sont communes à toutes les têtes, aux indices 7 312 à 7 343 inclus. Dans la projection statique, **48 colonnes de pas `dt_raw`** sont aux indices `128 + 131 × tête`. `dt_raw` alimente la phase et les coefficients de décroissance, ce qui impose de réutiliser le même pas corrigé aux deux endroits. [Sélection et calibration Unsloth](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md)

Écart absolu maximal sur les composantes cos/sin de la phase à 384 tokens, face à la projection GGML native et à phase calculée par le même oracle.

| Couche | Projection NPU seule | 32 angles corrigés | 48 pas corrigés | 80 sorties FP32 requantifiées en BF16 |
|---|---:|---:|---:|---:|
| 0 | 0,396 | 0,321 | 0,305 | 0,351 |
| 17 | 0,686 | 0,053 | 0,691 | 0,047 |
| 35 | 0,836 | 0,655 | 0,781 | 0,229 |

Les pires phases non corrigées du criblage se situent sur la tête 34 et la colonne 7 341 en couche 0, la tête 31 et la colonne 7 340 en couche 17, puis la tête 35 et la colonne 7 321 en couche 35. Les deux familles restent sensibles à des degrés différents selon la couche.

Les 80 résultats conservés en FP32 reproduisent bit à bit les sorties correspondantes des projections GGML complètes dans ce criblage. Corriger les deux familles ramène à zéro l'écart de phase de l'oracle à projections corrigées. Parmi les 7 344 sorties utiles, 80 représentent 1,09 %. Ce GEMM compact garde **240 Kio de poids BF16** et produit directement **40 Kio de résultats FP32 par M128**. Le chemin standard GGML convertit l'activation d'entrée pour le produit BF16 et accumule vers FP32. Le coût isolé médian de la projection compacte est **55,8 µs** par M128 avec quatre cœurs. Dans le mixer, le coût mural de la tâche compacte sur trois fenêtres est de 0,60 à 0,65 ms, avec concurrence. Le producteur démarre ce travail pendant les projections Wi sur le NPU et attend 1,3 à 1,5 µs à la jointure médiane. Le panneau FP32 est consommé directement lors de la production des paquets privés. Le BO principal de projection conserve son format BF16. [Banc de sensibilité](../scripts/mamba-phase-selective.py) · [Producteur privé](../src/mamba_private_host.cc)

## Passage à plusieurs couches et contextes

Les contrôles ABBA utilisent le mixer complet jusqu'à la sortie Wo FP32, poids Olala de la couche, état initial nul et trois M128 successifs. Les entrées capturées sont disponibles avant le lot. La seconde fixture de la couche 17 utilise les lignes 128–511 de la capture, traitées comme un nouveau contexte de rejeu à état initial nul. Les mixers ne réinjectent pas leurs sorties dans les couches suivantes. Les médianes de 40 lots par passage sont prises sur les cœurs physiques 0, 2, 4 et 1. L'énergie est l'intégrale de la puissance brute SoC dans chaque passage, avec échantillonnage à 100 ms. Le tableau donne la médiane des deux résultats de chaque bras.

| Couche et première ligne | GGML / CPU–NPU, ms | GGML / CPU–NPU, ktokens/s de couche | GGML / CPU–NPU, tokens/J SoC de couche | Écart L2 max Wo | Écart max cos/sin face à GGML |
|---|---:|---:|---:|---:|---:|
| 0, 0 | 28,46 / 15,78 | 13,49 / 24,33 | 519 / 982 | 0,261 % | 2,36 × 10⁻⁵ |
| 17, 0 | 29,90 / 15,79 | 12,84 / 24,33 | 476 / 952 | 1,473 % | 1,87 × 10⁻⁵ |
| 35, 0 | 29,54 / 16,01 | 13,00 / 23,98 | 487 / 954 | 1,398 % | 3,75 × 10⁻⁵ |
| 17, 128 | 30,07 / 15,84 | 12,77 / 24,24 | 479 / 951 | 1,530 % | 1,63 × 10⁻⁵ |

Les états FP32 du mixer corrigé diffèrent au plus de 1,43 % L2 par tête face au GGML complet. Les artefacts de timing et d'énergie sont locaux. Les passages hybrides donnent de 857 à 1 076 tokens/J SoC de couche, avec une dispersion visible entre les blocs. Les mesures d'énergie et de sortie ne couvrent que ces mixers sur captures. Elles ne donnent pas les tokens/J, les logits ou le taux de décodage d'Olala complet. NumPy reste hors chronométrage.

Le temps HRX mesuré occupe environ 77 à 78 % du temps mural du mixer multi-couches. Ce rapport couvre les soumissions, les DMA et les attentes, et son dénominateur inclut l'hôte. Les projections Wi isolées à chaud donnent 6,83 à 7,21 TFLOPS utiles. Wo donne environ 5,92 à 6,22 TFLOPS utiles au périmètre des commandes série directes à image chaude. Les 30–35 TOPS INT8 utiles et 17,7–20,6 TFLOPS BFP16 restent des repères. L'activité des unités AIE2P demande des compteurs ou une trace compatible avec le placement de l'image effective, qui n'ont pas été relevés dans cette campagne.

## Contrat de raccordement au moteur Olala

Le point de raccordement est `build_olala_m_mixer_real`, de l'activation F32 `cur` à `mixer_out`, avant le résidu géodésique. Le chemin expérimenté couvre uniquement la forme M128 des couches récurrentes dont les trois poids sont BF16. Les projections d'un lot peuvent être anticipées uniquement quand leurs activations sont prêtes à cette couche. Sur la récurrence d'une même séquence, la fenêtre suivante attend la publication de la précédente. Le moteur doit indexer l'état par couche, identité de séquence et position. Une réinitialisation, une copie de contexte et une bifurcation de séquence sont des événements de gestion du cache, pas des réinitialisations implicites du mixer.

La forme de production doit pouvoir conserver l'état FP32, les clés BF16, le dernier V et la rotation complexe sans alias avec un autre contexte. Le rejeu présent garde la dernière ligne BF16 de Wi pour reconstruire son V de bord. Pour faire cohabiter le backend expérimental avec le décodage GGML ou une fenêtre de forme différente dans une même séquence, le bloc doit importer et exporter explicitement `S`, `K`, `V` et la phase. La représentation GGML porte l'angle en FP32, tandis que le graphe AIE porte `cos/sin`. Une conversion et son coût de publication doivent être qualifiés avant d'autoriser ces transitions. Les opérations existantes de cache GGML et l'attache du résidu et du MoE restent la frontière du test d'intégration.

Le premier test dans le moteur nécessite une option expérimentale isolée, peu de couches récurrentes sélectionnées, le même GGUF et un contrôle ABBA du même binaire. Les traces doivent vérifier le nombre de dispatchs par couche et par séquence, les transitions M128 vers la voie GGML et une réinitialisation entre requêtes. Les comparaisons portent sur le débit de préremplissage et de décodage, les tokens/J SoC, les logits, le taux top-1 et KL sur des prompts indépendants. Les tests de captures, qui démontrent les formes et leurs coûts, précèdent ce raccordement.

## Raccordement expérimental dans Olala complet

Le budget temporel explique le retournement par rapport au rejeu groupé et chiffre l'effet des attentes OpenMP dans le graphe complet. [Budget du mixer intégré](mamba-mixer-budget.md)

`OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER` désigne le socket local d'un worker dédié à un processus Olala. Le graphe intercepte une seule séquence BF16 de forme M128 par microbatch. Les autres formes, dont le décodage, continuent par GGML. Les poids préconditionnés, les exécutables et les BO sont mis en cache par couche. Le cache récurrent de GGML reste propriétaire de l'état par séquence et par couche. À chaque M128, sa rangée source est importée, avec sélection par les indices de cache de GGML. La publication remplace la rangée de destination après succès. La télémétrie distingue les départs, les M128 consécutifs vérifiés par CRC et les imports après GGML.

Le pont transporte S en FP32, arrondit K et V en BF16 à l'entrée AIE et représente la phase en cos/sin. Au retour, il déplie S en FP32, étend K et V et publie l'angle en FP32 avec `atan2`. Le dernier V est reconstruit depuis le X de la dernière ligne BF16 et les poids MIMO FP32. Les 32 angles et les 48 pas de chaque token sont reprojetés avec les poids BF16 d'origine et conservés en FP32. Le transfert via le fichier mappé représente 5 025 792 octets logiques par appel de couche, soit 139,0 Mio pour les 29 couches d'un M128. Ce volume décrit l'interface hôte et ne mesure pas un trafic DDR. Le worker actuel attend la réponse et sert une connexion à la fois. Une erreur de communication arrête le chemin expérimental avant publication de l'état.

### Débit, latence et énergie

Même GGUF Olala v1.0-mini-7A1B BF16, six cœurs physiques 0 à 5, cache KV F16 et Flash Attention. Le témoin hybride est la projection IRON HIGHEST des 29 couches avec récurrence CPU. Les bras CPU et IRON acceptent le prompt en un microbatch. Le candidat et son témoin CPU de forme utilisent M128. Deux passages par bras, chiffres moyens sur le travail combiné. Les témoins proviennent de la série alternée initiale. Après correction de l'amorçage, seul le candidat a été rejoué, avec les mêmes charges et réglages. L'énergie est l'intégrale du capteur SoC à 100 ms sur les intervalles chronométrés de `llama-bench`, après chauffe. Le profil Ubuntu Balanced et le mode NPU Default ont été lus séparément.

| Profil | 128 + 32 t/s | Latence s | Tokens/J SoC | 512 + 32 t/s | Latence s | Tokens/J SoC |
|---|---:|---:|---:|---:|---:|---:|
| CPU GGML natif | 80,74 | 1,982 | 3,69 | 177,56 | 3,065 | 5,07 |
| CPU GGML, microbatch 128 | 83,41 | 1,918 | 4,29 | 166,57 | 3,266 | 5,34 |
| IRON HIGHEST | 84,18 | 1,901 | 3,77 | 188,45 | 2,887 | 5,77 |
| Mixer CPU/NPU M128 amorcé | 68,27 | 2,345 | 3,23 | 122,24 | 4,451 | 4,81 |

Sur 512 + 32, le préremplissage estimé par marqueurs atteint 169,82 t/s avec le mixer, contre 280,76 pour le témoin CPU de même forme et 353,54 pour IRON. Le décodage repasse sur GGML et donne 22,29 t/s contre 22,19 pour le témoin de même forme. Les deux contrôles CPU à 128 ont la même configuration, ce qui donne une indication de dispersion. L'échantillon ne permet pas de publier des percentiles de latence. Les traces du worker confirment 232 appels sur les 29 couches par passage à 512, chauffe comprise, dont 174 M128 consécutifs avec CRC concordant. Cette mesure inclut les synchronisations et les conversions hôte. Elle ne contient pas de compteurs d'occupation AIE2P ni de rendement matriciel de la chaîne. Les TFLOPS Wi/Wo mesurés sur projections isolées restent au périmètre des rejeux.

### Logits et perplexité

Deux extraits WikiText-2 par longueur. CPU et candidat utilisent la même géométrie M128. IRON utilise M128 à 256 et M512 à 512. Les journaux vérifient 116 et 58 dispatchs pour les deux témoins IRON, sur les 29 couches.

| Contexte | Profil | PPL | KLD face au CPU | Accord top-1 |
|---|---|---:|---:|---:|
| 256 | CPU | 13,8120 | — | — |
| 256 | IRON | 13,6775 | 0,002105 | 98,819 % |
| 256 | Mixer CPU/NPU amorcé | 13,7834 | 0,002605 | 97,638 % |
| 512 | CPU | 10,9901 | — | — |
| 512 | IRON | 10,9955 | 0,000886 | 98,627 % |
| 512 | Mixer CPU/NPU amorcé | 10,9124 | 0,002160 | 97,451 % |

La variation de PPL demeure dans l'incertitude d'échantillonnage. L'amorçage réduit la KLD initiale de 0,013250 à 0,002605 et de 0,005644 à 0,002160 aux deux longueurs. IRON garde une meilleure proximité avec GGML.

### Séquences intercalées et état récurrent

Deux extraits distincts alternent dans un même contexte. Chaque séquence alterne préremplissage M128 et un token GGML. À 384 tokens, les 116 demandes M128 se répartissent en 58 départs et 58 reprises après GGML. À 516 tokens, les comptes sont 232, 58 et 174 respectivement. Les 29 couches interviennent dans chaque fenêtre. Les captures GGML de S/K/V/phase ont lieu après synchronisation et hors chronométrage. La phase est comparée modulo 2π.

| Tokens par séquence | Profil | S L2 | K L2 | V L2 | Phase RMS rad | Top-1 aux frontières |
|---|---|---:|---:|---:|---:|---:|
| 384 | IRON | 0,057 % | 0,147 % | 0,204 % | 0,100 | 15/16 |
| 384 | Mixer CPU/NPU amorcé | 0,354 % | 0,315 % | 0,388 % | 0,159 | 15/16 |
| 516 | IRON | 0,057 % | 0,207 % | 0,316 % | 0,132 | 23/24 |
| 516 | Mixer CPU/NPU amorcé | 0,450 % | 0,369 % | 0,388 % | 0,223 | 23/24 |

Les quatre colonnes d'état donnent le maximum des écarts agrégés sur 29 couches à chaque frontière. Les écarts relatifs d'une couche isolée peuvent être plus grands sur les faibles normes locales. Sur les logits FP32 sélectionnés, le mixer amorcé donne un écart L2 agrégé de 4,26 % à 384 et de 4,66 % à 516, avec des KLD moyennes de 0,004589 et 0,002746. La PPL du flux intercalé est de 18,717 et 14,464 face à 18,678 et 14,461 sur CPU. Ce flux force les cibles pour tous les tokens et diffère de la fenêtre d'évaluation de `llama-perplexity`. Le candidat initial non amorcé avait atteint 5,120 % sur S, 10,002 % sur V et 1,003 rad RMS pour la phase à 516.

Après amorçage, les huit sauvegardes des deux séquences aux frontières communes 128, 129, 257 et 258 sont identiques octet pour octet entre les longueurs 384 et 516. Face au CPU à 516, la phase présente une pointe individuelle de 3,132 rad. Les maxima L2 relatifs propres à une seule couche sont de 58,9 % sur S, 46,3 % sur K et 15,9 % sur V. Le Validateur indépendant a confirmé les transitions et la reproductibilité, ainsi que ces écarts résiduels. L'option demeure expérimentale.

Le Validateur indépendant a confirmé les compteurs, les comparaisons et une anomalie dès le premier M128, avant le passage par GGML. Pour le même préfixe de la première séquence, les états CPU et IRON publiés en position 128 sont identiques entre les contextes 384 et 516. Dans le candidat initial, l'état de la couche 0 concorde bit à bit et le premier écart d'état apparaît à la couche 1. La seconde séquence est reproductible à cette frontière.

### Amorçage par couche du Wo

Trois redémarrages du worker, dont deux avec la même capacité de contexte, isolent un résultat Wo froid variable à la couche 0 malgré les mêmes CRC de l'activation, de Wi, du readout et de l'état exporté. Un Wo neutre unique rend la couche 0 reproductible et déplace la divergence vers le premier Wo de la couche 1. Le worker expérimental amorce donc Wo sur les BO de chaque couche avec un readout nul, lors de sa première admission. Chaque amorçage a produit une sortie nulle dans le contrôle. Sur deux séquences de 257 tokens, dix rangées de logits FP32 et les six sauvegardes des états sont identiques octet pour octet entre deux redémarrages et deux capacités de contexte (512 et 768). Le runtime sous-jacent n'a pas été modifié. L'amorçage traite la reproductibilité, et le délai de 2,39 ms observé dans l'ancien banc de transition relève d'une mesure distincte.

Journaux locaux `.work/mamba-live/runs/gjm2Q0bg` pour les départs froids, `qU702wyc` pour l'amorçage unique et `g6wQTBUQ` pour l'amorçage par couche. Les deux modes peuvent être isolés avec `--trace-boundary` et `--trace-prime`. Les temps de ces diagnostics avec CRC et dumps sont exclus de la comparaison des performances.

### Reproduction dans le moteur

`python3 -B scripts/build-mamba-live.py` produit le hook, les bibliothèques natives du pont et le conducteur qualité dans un environnement isolé sous `.work/mamba-live`. Réutiliser les bibliothèques et images du rejeu. Lancer `bash scripts/mamba-live-job.sh --bench`, puis `--ppl` et `--state`. Chaque commande prend le verrou matériel du dépôt. Le comparateur `scripts/mamba-live-compare.py` apparie les sorties du conducteur par séquence et position, hors chronométrage.

Journaux locaux `.work/mamba-live/runs/mUXqcOoN` pour la performance initiale, `YbvDslkB` pour les témoins de perplexité et `arLBzRXe` pour les témoins d'état. La validation finale du candidat après amorçage se trouve dans `wf6oezGH`. Pour 256 tokens, `iron-256-ub128.log` est le contrôle validé. Le premier essai IRON en M256 est retombé sur GGML.

## Reproduction du rejeu multi-couches

Réutiliser les environnements et images du [mixer complet](mamba-bc-local-aie.md#reproduction-du-mixer), la bibliothèque du [criblage sélectif](../scripts/mamba-phase-selective.py) et le producteur privé compilé avec `-DOLALA_PRIVATE_AVX512 -lmvec`. Exécuter le [comparateur mixer](../scripts/mamba-layer-compare.py) sous le verrou matériel avec `--layer 0|17|35 --windows 3 --samples 40 --warmup 3 --cpus 0 2 4 1 --selective-phase both --selective-library .work/mamba-phase-selective/libmamba-phase-selective.so --output-chain --energy`. Reprendre `m_00_00_in.bin` pour la couche 0 et les fichiers `block_17_in.bin` et `block_35_in.bin` de la même capture M512 pour les autres couches. Utiliser `--first-token 128` pour la seconde fixture de la couche 17. Les archives de gains et biais sont calculées depuis le GGUF à l'initialisation si `--parameter-archive` est omis. Les journaux sont `.work/mamba-selective/mixer-{0,17,35,17-offset}.log`, `.work/mamba-phase-selective/sensitivity.log`, `.work/mamba-v-simd/output-transition-{queue,publication}.log` et `.work/mamba-selective/output-cpu.log`.

**English summary.** Reprojecting 32 angles and 48 dt values from the original BF16 weights and retaining their FP32 outputs limits phase error to 3.76 × 10⁻⁵ on the captured layer replays. The experimental Olala engine now runs all 29 Mamba layers with reversible M128 and GGML state handoff. A zero-input Wo command on each layer's fresh buffers removes the observed cold-output variability in the repeated two-sequence diagnostic. The full model remains slower than the six-core CPU and IRON baselines, so the hook remains opt-in.
