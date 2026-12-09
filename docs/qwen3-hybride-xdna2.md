# Qwen3 Q8_0 avec le moteur hybride Olala

Le contrôle mesure Qwen3-1.7B Q8_0 sur Krackan avec le même GGUF et le même exécutable CPU dans les deux bras. Le bras hybride délègue les projections Q et O des 28 couches au préremplissage M512. K, V, FFN, cache, attention, tête de sortie et décodage sont calculés par le chemin CPU existant. Les résultats FastFlowLM Q4_1 restent dans le [comparatif technique](comparaison-olala-qwen3-krackan.md).

## Raccordement

Le [script du contrôle](../scripts/build-qwen3-hybrid-probe.py) prépare une bibliothèque llama isolée et une copie du greffon HRX sous `.work/qwen-hybrid`. Le constructeur GGML insère le nœud natif existant pour des tenseurs Q8_0 contigus K2048 × N2048 nommés `attn_q.weight` ou `attn_output.weight`, une activation F32 contiguë M512 et aucune adaptation LoRA. Le greffon utilise deux instances du même lanceur de projection, afin que Q et O aient des poids résidents distincts dans chaque couche. Chaque instance emploie la même image IRON HIGHEST M512 × K2048 × N2048, spécialisée par le générateur GEMM utilisé pour Safe2. Poids Q8_0 déquantifiés et activations sont convertis en BF16 dans le greffon. La sortie BF16 est convertie en FP32 pour le graphe hôte. Les sources de kernels, le moteur Olala et ses profils stables ont gardé leurs empreintes. [Greffon commun](../src/native_hrx.cpp) · [Générateur des profils Olala](../scripts/export-projections.py)

Ce contrôle est distinct du rejeu INT8 M256 de la projection Q de la couche 0. Le rejeu validait la sortie INT16 jusqu’à la frontière HRX et le raccordement ci-dessus utilise le chemin BF16 du moteur hybride complet. [Projection INT8 archivée](qwen3-npu-controle.md#une-projection-q-réelle-avec-le-noyau-int8-olala)

## Protocole et couverture

Les bras CPU–hybride–hybride–CPU chargent le GGUF officiel Q8_0 SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`. À chaque redémarrage du serveur, une chauffe et trois requêtes HTTP 512 + 32 utilisent les mêmes tokens dans les deux bras. Les réglages sont Balanced et NPU Default, sous le verrou Krackan, avec les cœurs physiques 0 à 5 et six threads CPU. Les résultats regroupent les six requêtes retenues par bras. Le TTFT, le débit mixte et l’énergie sont mesurés sur la fenêtre HTTP d’après le même protocole que pour Safe2. [Harnais commun](../scripts/compare-krackan-stream.py) · [Frontières des mesures](comparaison-olala-qwen3-krackan.md#conditions-et-frontières-de-mesure)

Les compteurs HRX confirment 112 commandes M512 pour Q et autant pour O par bloc hybride, soit 56 par requête, chauffe comprise. Les compteurs de génération M1 sont à zéro. Pour une requête, les projections déléguées représentent **120,259 milliards de MAC utiles**. C’est **17,12 % des MAC des couches linéaires au préremplissage** et **15,91 % sur la requête mixte**. Ces ratios incluent les sept matrices par couche, la tête de sortie de vocabulaire 151 936 et la réduction au dernier token avant le FFN de la dernière couche au préremplissage. Le mixte ajoute 31 évaluations CPU à un token pour produire les 31 sorties suivantes. En incluant les produits utiles de l’attention causale QK et AV, les fractions sont **16,76 %** et **15,56 %**. Les normalisations, activations, conversions et transferts sont hors du dénominateur MAC. Les fractions dérivent des formes du graphe et des commandes observées.

## Débit, latence et énergie avant correction

| Qwen3 avec le même GGUF Q8_0 | Prérempl. t/s | Décodage t/s | Mixte HTTP t/s | Tokens/J SoC | J/token | SoC W | TTFT ms | TPOT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 231,89 | 30,57 | 168,85 | 5,63 | 0,1775 | 29,98 | 2 209,4 | 32,69 |
| CPU/NPU, Q et O | 258,37 | 30,56 | 181,48 | 6,09 | 0,1642 | 29,73 | 1 984,3 | 32,70 |

Les deux paires donnent **+7,1 à +7,9 % en débit mixte** et **+7,8 à +8,9 % en tokens/J**. Tctl au départ des requêtes retenues est de 52,125 à 55,375 °C sur CPU et de 51,75 à 54,0 °C en hybride. Les deux blocs hybrides vérifient chacun 224 dispatchs M512 et zéro M1. [Données par requête, empreintes et compteurs](qwen3-hybride-evidence.json)

| Hybride face à son CPU | Prérempl. | Décodage | Mixte HTTP | Tokens/J SoC | J/token | TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 Q8_0, Q et O | +11,4 % | −0,03 % | +7,5 % | +8,1 % | −7,5 % | −10,2 % |
| Olala Safe2, Wi Mamba | +15,2 % | +0,01 % | +9,7 % | +20,1 % | −16,8 % | −13,2 % |

Olala Safe2 gagne davantage dans la série HTTP de référence. Ces bras délèguent des projections différentes. Safe2 délègue **167,491 milliards de MAC utiles** par préremplissage M512 sur 29 projections d’entrée fusionnées. Qwen3 en délègue **120,259 milliards** sur 56 appels. Le nombre de commandes, la géométrie des GEMM et le coût CPU des opérations qui restent sur l’hôte diffèrent. De plus, la récurrence Mamba et le MoE d’Olala restent sur CPU dans Safe2. Cette expérience vérifie la portabilité du chemin de délégation et ses gains à deux frontières concrètes. Elle n’isole pas une difficulté intrinsèque de Mamba-3 MIMO MoE face à un Transformer. [Référence Safe2](comparaison-olala-qwen3-krackan.md#résultats)

## Validation numérique

Le vérificateur de projections du greffon a arrêté la passe à **4,064 % d’erreur L2 relative échantillonnée** sur une projection O, au-dessus du seuil existant de **1 %**. Le contrôle distinct sur les logits du modèle complet, sans arrêt sur seuil local, donne **0,002495 ± 0,000606 de divergence KL moyenne** et **97,941 ± 0,445 % d’accord top-1** sur les quatre blocs WikiText-2 raw.

Le contrôle **CPU contre son propre fichier de logits** donne 100 % d’accord top-1 et une KL moyenne de 0,000001. Le champ `PPL(base)` du comparateur vaut 14,943 et son champ `PPL(Q)` vaut 15,543, même dans ce contrôle CPU. Ce décalage invalide la hausse de 3,66 % précédemment attribuée au profil hybride. Sur le même champ `PPL(Q)`, l’hybride Q/O donne 15,490 face à 15,543 sur CPU, soit −0,35 % sur ce corpus. Le défaut de projection reste le critère bloquant.

### Tentatives de stabilisation

| Variante | Validation à 1 % |
|---|---|
| Q seule, O sur CPU, entrées converties en BF16 | Échec reproduit à **2,036 %** sur Q couche 0. Une autre passe diagnostique a terminé les 112 dispatchs avec **0,348 %** au maximum. |
| Q seule avec le réglage existant `OLALA_XDNA2_ACT_Q8=1` | Échec à **1,275 %** sur Q. |

Sur le cas en échec Q couche 0, le produit de référence FP64 des tampons réellement préparés pour le NPU s’écarte de **0,110 %** du produit des opérandes sources. La sortie NPU s’écarte de **2,045 %** du produit de ces mêmes tampons. Les deux erreurs sont normalisées par la norme de la référence source sur les lignes et colonnes échantillonnées. Le dépassement se manifeste après la préparation BF16. Le diagnostic ne sépare pas encore le calcul du GEMM, le placement DMA et la visibilité hôte. Aucun seuil n’a été assoupli. Le profil reste expérimental.

La passe de localisation ci-dessous reprend ce contrôle avec les tampons BF16 capturés. Journaux des variantes Q seule sous `.work/qwen-hybrid-q`.

## Capture, rejeu et correction de la première ligne de C

Le défaut reproduit en couche 0 laisse **32 mots BF16 à zéro aux indices 0 à 31 de C**. Les **1 048 544 autres mots** de la sortie Q capturée sont identiques au rejeu. Le contrôle apparié Q/O sans correction reproduit le même motif sur O. Sur la première ligne du tenseur O, l’erreur L2 relative face au produit FP64 des tampons est de 8,01 %. Elle est de 0,191 % après exclusion des 32 premiers mots.

Les opérandes BF16 capturés ont été rejoués dans trois processus HRX, huit appels consécutifs par processus. Le premier utilise la séquence normale `dispatch → synchronize → invalidate`. Le deuxième écrit et publie une sentinelle dans C avant le dispatch. Le troisième appelle explicitement `hrx_stream_flush` avant la synchronisation. Les 24 sorties sont identiques octet pour octet et les opérandes sont inchangés. Pour la projection Q capturée, l’erreur L2 globale du rejeu face au produit FP64 des mêmes tampons est de **0,167 %**. Les indices du vérificateur de projection donnent **0,241 %**, face à **2,045 %** dans la sortie intégrée en échec. Aucun mot sentinelle ne reste dans C.

La correction initialise et publie avec `hrx_buffer_flush_range` les **64 premiers octets** de C avant le dispatch, dans le greffon expérimental Qwen uniquement. Le code garde la synchronisation et l’invalidation après le dispatch. La forme du défaut et la réussite du contrôle apparié associent l’écart à la visibilité de la première ligne de C dans le chemin intégré. Le rejeu démontre que le GEMM sait calculer ces valeurs avec les mêmes octets. L’origine interne de la ligne à zéro dans le runtime ou la gestion de cache reste ouverte.

Deux processus du contrôle corrigé Q/O ont terminé chacun 224 dispatchs M512 sur quatre blocs WikiText-2 avec le seuil de 1 % actif. Erreurs L2 échantillonnées maximales **0,344 % pour Q** et **0,439 % pour O** dans les deux passages. L’accord top-1 est de **98,235 %**, la KL moyenne de **0,002419** et la perplexité de la même fenêtre de **15,508**, face à **15,543 sur CPU**. Les journaux et les tampons restent locaux dans `.work/qwen-hybrid-replay`.

### Validation de l’artefact corrigé

La bibliothèque corrigée a passé un nouveau lot CPU–NPU–NPU–CPU. Chaque serveur exécute une chauffe puis trois requêtes 512 + 32, avec 56 dispatchs M512 par requête hybride et génération CPU. Le greffon de la recette corrigée repasse le contrôle WikiText-2 avec le seuil de 1 % actif et retrouve les mêmes valeurs numériques que les deux essais de correction.

| Qwen3 Q8_0 | Prefill t/s | Decode t/s | Mixte HTTP t/s | Tokens/J SoC | J/token | SoC W | TTFT ms | TPOT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 232,60 | 30,62 | 169,18 | 5,65 | 0,1769 | 29,94 | 2202,6 | 32,64 |
| Hybride corrigé | 257,29 | 30,58 | 181,06 | 6,11 | 0,1637 | 29,64 | 1991,6 | 32,67 |

Les deux paires donnent +7,0 à +7,1 % en débit mixte et +7,8 à +8,2 % en tokens/J. Le profil corrigé est validé pour ce périmètre sur Krackan avec un slot, un préremplissage M512, le GGUF Q8_0 identifié et les réglages Balanced/NPU Default. [Mesures compactes et empreintes](qwen3-hybride-evidence.json)

**English summary.** Both arms used the same Q8_0 GGUF and CPU binary. The existing BF16 HRX path offloaded Q and O at M512 across 28 layers, covering 16.76% of useful matrix MACs in prefill and 15.56% of the mixed request when causal attention is included. Hybrid execution improved mixed HTTP throughput by 7.5% and SoC tokens/J by 8.1%. Decode remained on CPU. The CPU self-check exposed the perplexity baseline discrepancy. The uncorrected projection gate also failed with Q alone and with the existing Q8 activation setting. The corrected path passed the 1% gate and retained 7.0% higher mixed HTTP throughput and 8.0% higher SoC tokens/J than its CPU reference in the matched benchmark.


## Reproduction

Le mode `OLALA_XDNA2_QWEN3_SQUARE_PREFILL=q` limite le déport à Q. L’option `--output .work/qwen-hybrid-q` isole la compilation du diagnostic. Réutiliser `.work/qwen-hybrid/programs` pour garder la même image.

Le script de construction réutilise les objets du fork préparé dans `.work/bf16-boundary/build`, avec son `compile_commands.json` et son script d’édition de liens CMake. Il recompile la seule unité hôte de construction du graphe et la copie du greffon. L’exécution de `--image-only` sous le Python du SDK spécialise l’image IRON avec son compilateur. Appliquer le verrou matériel pour la spécialisation si le SDK interroge le NPU. Les paramètres et le jeu de tests sont ceux du [banc HTTP](comparaison-olala-qwen3-krackan.md#reproduction).

Construire le greffon corrigé avec `python3 -B scripts/build-qwen3-hybrid-probe.py --output .work/qwen-hybrid-replay/corrected --prime-output`. Réutiliser les images de `.work/qwen-hybrid/programs` et substituer le dossier `corrected/bin` aux chemins du greffon et de la bibliothèque isolée ci-dessous.

Activer la bibliothèque isolée pour **les deux bras** via `LD_LIBRARY_PATH=.work/qwen-hybrid/bin:.work/bf16-boundary/build/bin`. Pour le bras hybride, ajouter `OLALA_XDNA2_QWEN3_SQUARE_PREFILL=1`, `OLALA_XDNA2_NATIVE_LIBRARY` pointant sur `libolala-qwen-control.so` dans le même dossier `bin`, `OLALA_XDNA2_NATIVE_PROGRAMS` vers `programs` et `OLALA_XDNA2_NATIVE_PROFILE=1`. Reprendre `llama-server` du fork préparé et lancer le harnais sous le verrou `.work/results/decode-state.lock`. Pour le contrôle numérique, `llama-perplexity` utilise le même contexte 512 et compare quatre blocs WikiText-2 raw sur les mêmes cœurs. Réserver `OLALA_XDNA2_NATIVE_VERIFY=1` à ce contrôle. Les journaux, les poids et les artefacts compilés restent sous `.work`.
