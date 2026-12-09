# Serveur Olala BF16 sur CPU et XDNA 2

## Transition d’une requête

Le serveur expérimental utilise le fork OVH `7c8d1e7` compilé sous `.work/bf16-xdna/` et le GGUF BF16 officiel. Un seul modèle et un seul contexte cible hébergent les séquences du serveur. L’identifiant du slot désigne la même séquence pendant le prompt, la première prédiction et le décodage. Le module XDNA 2 ne remplace que les projections d’entrée des couches Mamba pour les lots de préremplissage admissibles. Les états Mamba et le KV restent dans le contexte GGML. Cette transition n’introduit aucun appel de sérialisation, de chargement ou de transfert de cache. Le banc désactive les checkpoints et la réutilisation des prompts. Les activations des projections déportées sont toujours transférées via HRX.

Le batching continu de llama-server admet les nouveaux prompts pendant qu’il génère pour les slots actifs. Dans le chemin expérimental, l’ordonnanceur sépare les tokens générés de la portion de prompt avant de soumettre les deux graphes à `ctx_tgt`. Le premier graphe exécute le lot de décodage en GGML CPU. Le deuxième peut utiliser HRX pour les projections Mamba. La séparation évite de déporter les tokens de décodage à cause de la taille totale d’un lot mixte. Les deux graphes s’exécutent successivement dans ce scénario. Le banc précédent, qui utilise deux contextes pour des requêtes indépendantes, mesure une autre stratégie de parallélisme. [Banc de requêtes indépendantes](debit-concurrent.md)

| Politique | Présence de décodage et travail de prompt dans le même tour |
|---|---|
| `stock` | Ordonnancement du fork OVH. |
| `throughput` | Décodage CPU puis préremplissage, sans réduire le plafond du lot de 512. |
| `adaptive` | Décodage CPU puis au plus 256 tokens de prompt avec une séquence en génération, ou 128 avec deux séquences ou plus. Sans génération active, le plafond reste à 512. |
| `latency` | Plafond de 128 tokens de prompt dès qu’une séquence génère. Réglage disponible, sans mesure séparée dans cette campagne. |

Le seuil du chemin XDNA 2 reste de 96 tokens, avec les images 128, 256 ou 512. Les fragments plus petits sont exécutés sur CPU dans le même contexte. L’ordonnanceur expérimental est limité aux complétions texte ordinaires du lanceur. Le stock reste disponible pour les usages spéciaux. Ce réglage consulte la charge au début d’un tour. Il n’assure pas une échéance stricte ni un minimum énergétique en ligne.

## Mesures via l’API du serveur

Krackan, six cœurs physiques, quatre slots et prompts numériques issus de `/tokenize`. Le serveur traite deux requêtes de 64 tokens de prompt et 64 tokens générés, puis reçoit deux requêtes de 768 tokens de prompt et 24 tokens générés dès que les premières ont commencé à produire. Le banc mesure trois rafales par profil après un échauffement séparé. Il désactive le cache des prompts, utilise un décodage glouton et conserve les horodatages des événements SSE. La latence de premier token des requêtes tardives inclut la file d’attente. Le débit agrégé compte prompts et génération. Le maximum est calculé par rafale sur les intervalles SSE des deux premiers flux, puis la médiane des trois maxima est rapportée. Une sortie UTF-8 peut regrouper plusieurs tokens dans ses événements.

| Modèle BF16 et politique | Débit agrégé | Débit de génération | Premier token, prompts tardifs | P95 des intervalles SSE initiaux | Pire intervalle médian | SoC J/token |
|---|---:|---:|---:|---:|---:|---:|
| GGML CPU, stock | 203,83 t/s | 19,50 t/s | 4,18 s | 332 ms | 1,64 s | 0,1443 |
| GGML CPU, débit | 204,99 t/s | 19,61 t/s | 4,18 s | 150 ms | 1,65 s | 0,1445 |
| XDNA 2, débit | 211,75 t/s | 20,25 t/s | 3,93 s | 338 ms | 1,58 s | 0,1341 |
| GGML CPU, adaptatif | 198,67 t/s | 19,00 t/s | 4,30 s | 477 ms | 0,53 s | 0,1480 |
| XDNA 2, adaptatif | 206,38 t/s | 19,74 t/s | 4,06 s | 444 ms | 0,50 s | 0,1357 |

Face au CPU avec la même politique, XDNA 2 améliore le débit agrégé de 3,3 % en mode débit et de 3,9 % en mode adaptatif. Le capteur SoC indique respectivement 7,2 % et 8,3 % d’énergie en moins par token. Ce capteur ne mesure pas l’alimentation secteur. Avec XDNA 2, le mode adaptatif réduit fortement le pire blocage observé et augmente le P95, car les pauses deviennent plus courtes mais plus fréquentes. Le débit agrégé recule de 2,5 % face au mode débit.

Les quatre requêtes terminent dans leurs slots sans troncature. Le texte et les identifiants de tokens envoyés par SSE correspondent au contrôle CPU stock pour les 12 complétions de chaque variante. Le contrôle qualité couvre ces prompts et ce réglage glouton. Le RSS maximal est d’environ 13,22 Gio dans chaque série. Cette mesure de processus se lit séparément des 652,5 Mio de poids BF16 résidents dans les tampons HRX.

Les traces comptent 14 tours mixtes séparés en deux graphes en mode débit NPU et 38 en mode adaptatif NPU sur les trois rafales. Les fragments de 128 tokens ont dominé sous charge adaptative. Le mode débit totalise 406 dispatchs HRX et le mode adaptatif 1 102, y compris les 29 dispatchs d’échauffement chacun. Cette différence fixe une limite à l’intérêt des très petits fragments. Chaque taille expose la même dépendance de couche et relie de nouveau les poids résidents aux projections. La réduction du pire intervalle est donc un compromis de planification, pas une accélération du noyau. Données dans `.work/results/xdna-server.659uuj0q/` et `.work/results/xdna-server.kcc5xpuw/`.

## Optimisation de la sortie BF16

Un plugin isolé a remplacé l’élargissement générique BF16 vers F32 par un dépaquetage AVX2. L’ISA est vérifiée à l’exécution et le chemin est compilé uniquement pour cette expérience. Sur quatre passages alternés de préremplissage 512, le dépaquetage a pris 677–721 µs par dispatch en AVX2 et 693–758 µs dans les contrôles génériques. Le débit global varie de 331 à 339 t/s avec AVX2 et de 329 à 357 dans les contrôles, tandis que le temps de soumission et d’attente dérive de 5,0 à 7,5 ms par projection. Le gain global reste indémontré. Le serveur conserve la conversion existante. Les sorties HRX lues en mémoire et réécrites en FP32 représentent encore le même volume pour les vues Mamba. [Mesures locales](history/status-2026-12-08.md)

La prochaine cible est de diminuer le nombre d’octets relus ou de réduire les frontières du graphe. Le premier candidat est la consommation directe de l’intermédiaire dans le bloc Mamba, sous réserve d’une comparaison de logits et du coût de reprise CPU. Le GEMV quantifié isolé et le déport BF16 de trois experts en asynchrone ont déjà été comparés à GGML SIMD. Le serveur garde le MoE sur le CPU. [Mesures MoE et asynchronisme](asynchronisme-xdna2.md)

## Portée de la version expérimentale

Le serveur écoute uniquement sur `127.0.0.1`. Le moteur et les scripts de référence Safe2 et BF16 restent disponibles. Les mesures matérielles portent sur Krackan. Le partitionnement AIE du plugin reste celui du programme choisi à la compilation. Strix Point et Strix Halo exigent une validation des ressources et des performances avant toute déclaration de compatibilité. [Commandes de reproduction](protocoles-experimentaux.md#serveur-bf16-expérimental)

## FastFlowLM sur la charge mixte

Le backend expérimental `flm` réutilise le bundle BF16 standard 256/512 avec un seul jeu de poids résidents. L’adaptatif historique découpe la charge mixte en phases de 128 tokens qui empruntent la voie historique. Le mode `flm-adaptive256` produit 348 projections FastFlowLM de 256 tokens après échauffement. Sur deux rafales de quatre requêtes, il obtient 221,79 tokens/s contre 209,72 pour le NPU historique et 200,33 pour le CPU. L’énergie SoC est de 0,13383 J/token contre 0,14260 pour le NPU historique. Le TTFT des prompts tardifs baisse de 3,99 à 3,37 s, tandis que le P95 des pauses de streaming passe de 446 à 725 ms. Les huit complétions correspondent au contrôle CPU.

The experimental 256-token scheduling policy improves aggregate throughput and SoC energy per token in this four-request workload. It also raises the early streams' P95 token gap. The historical server policy remains the baseline for latency.

Avec la même limite adaptative de 128 tokens, le mode `flm-adaptive128` exécute ces blocs dans l’image 256 en complétant les activations par des zéros. Il obtient 214,22 tokens/s, 0,13815 J SoC/token, un TTFT tardif de 3,82 s et un P95 de pause de streaming de 425 ms. Le NPU adaptatif historique donne respectivement 209,72 tokens/s, 0,14260 J/token, 3,99 s et 446 ms. Les huit complétions concordent avec le CPU. Ces deux rafales désignent un compromis à confirmer sur une charge plus variée.

L’image 128 dédiée à quatre rangées réduit la projection isolée d’environ 20 %, avec la même disposition de poids. Sur trois rafales, le serveur reste à 213,80 t/s et 0,12967 J/token, contre 215,71 t/s et 0,13002 J/token pour le remplissage à 256. Le P95 passe de 428,05 à 424,51 ms. Les douze complétions des deux profils concordent avec le contrôle CPU. Le microbanc gagne encore 59 µs avec les activations résidentes, sans validation supplémentaire sur le chemin serveur.

## Image dédiée à 128 tokens et tête Q8_0

L’image BFP16 dédiée répartit les 128 tokens sur quatre rangées de 32 lignes. La projection isolée passe d’environ 730 à 583 µs face à l’image 256 remplie à zéro. Les deux modes ont 100 % d’accord top-1 sur quatre blocs WikiText-2 et un débit serveur proche. Le bundle conserve un seul jeu de 29 tenseurs de poids résidents pour les trois formes.

La tête de sortie Q8_0 est convertie directement depuis le modèle BF16. Les autres tenseurs, dont ceux des projections déportées, sont identiques à l’octet près. Dans le même serveur FastFlowLM 128, elle améliore le débit de 213,80 à 226,99 tokens/s, le P95 de pause de 425 à 403 ms et l’énergie SoC de 0,12967 à 0,12370 J/token. Les douze complétions des trois rafales concordent avec le contrôle CPU. Le test WikiText-2 donne un KLD de 0,000019 et un accord top-1 de 99,608 % contre le CPU BF16.

The dedicated 128-token image reduces isolated projection latency, with no decisive standalone server throughput gain. Quantizing only the CPU output head to Q8_0 improved the measured hybrid server's throughput by 6.2% and reduced SoC energy per token by 4.6%. The BF16 model remains the reference.

## Budget du chemin critique sur Olala complet

Le contrôle chaud GGML sur le BF16 officiel attribue 28,6 % du décodage au MoE fusionné, 21,3 % à la projection d'entrée Mamba, 17,6 % à la tête de sortie et 3,5 % à la récurrence. En préremplissage hybride M128, les produits d'experts représentent 30,0 % et la récurrence 22,1 %. Ces parts viennent de graphes complets instrumentés et dépendent du modèle et de la taille de lot. La tête Q8_0 du profil serveur réduit déjà le poste de sortie. Journaux `.work/results/bf16-boundary.kQzcnb3F/`.

À temps constant sur les autres postes, diviser par deux le temps MoE donnerait au plus **+16,7 % en décodage BF16** et **+17,6 % en préremplissage M128** dans ce profil. Diviser par deux la récurrence donnerait **+1,8 % en décodage** et **+12,4 % en préremplissage**. Ce sont des bornes par phase, hors trafic et synchronisation supplémentaires. Supprimer la totalité de l'attente HRX seule, 29 × 578 µs par lot M128 de 446,5 ms, plafonnerait le gain de préremplissage à **+3,9 %**. Les panneaux Q/K isolés ne fournissent aucune estimation directe de débit serveur.

Le serveur expérimental journalise sous `SERVER_TRACE=1` les appels de graphe par phase et taille. Le rapport `phase_calls_including_warmup` inclut l'échauffement M512. Les durées s'arrêtent au retour normal de l'appel, avec les synchronisations déjà présentes dans le serveur. Le banc ne rajoute aucune barrière. Les durées incluent les opérations hôte exécutées pendant l'appel et ne mesurent pas l'occupation du NPU.

### English summary

The whole-model BF16 profile puts fused MoE at 28.6% of decode time and Mamba recurrence at 3.5%. On hybrid M128 prefill, expert matmuls account for 30.0% and recurrence for 22.1%. Halving expert work could raise phase throughput by up to 16.7–17.6% in the measured profiles. Eliminating the entire measured HRX projection wait could add at most 3.9% to M128 prefill throughput. The opt-in server trace records wall time per graph call and batch size without forcing a synchronization. It includes warm-up calls and records host-observed duration.

Les trois rafales instrumentées à six cœurs totalisent 13,84 s d'appels de préremplissage après exclusion de l'appel d'échauffement M512 et environ 10,55 s d'appels de génération, avec au plus une courte génération d'échauffement incluse. Les 37 appels M128 durent 347,3 ms en moyenne. En reportant l'attente HRX du profil M128, son recouvrement intégral n'économiserait qu'environ 0,62 s sur ces trois rafales. Le test vise donc en priorité les poids et le travail hôte des experts sur le chemin critique.

Sur la comparaison d'affinité, le contrôle à six cœurs atteint 207,88 tokens/s et 0,13438 J SoC/token contre 203,22 tokens/s et 0,13943 J/token à cinq cœurs. La série instrumentée à six cœurs atteint 226,04 tokens/s et 0,12186 J/token. Cette dispersion impose des contrôles appariés avant d'attribuer un petit écart à un changement de code. Les trois séries reproduisent les douze complétions du contrôle CPU.

Across three instrumented bursts, the server spent 13.84 s in prefill calls after excluding the M512 warm-up call, and approximately 10.55 s in generation calls. Fully hiding the estimated HRX wait for the 37 M128 calls would save roughly 0.62 s in this workload. The six-core profile remains the control. All measured runs reproduced the 12 reference completions.

## Localité des experts BF16

Le compteur `OLALA_MOE_ROUTE_TRACE=1` utilise les sélections du moteur. Il lit le tri par expert de `MUL_MAT_ID` en préremplissage et le comptage du MoE fusionné en génération. Le JSON du banc agrège les routes, les experts distincts et les octets de poids théoriques par chemin et taille de lot. Les deux matrices d’un expert apparaissent comme deux opérations du graphe et comme une opération fusionnée en décodage. Le rapport entre les octets par route et les octets par expert distinct borne la réutilisation possible. Il ne mesure pas le trafic DDR. Activer la trace sur un passage dédié pour éviter que les écritures du journal influencent les comparaisons.

L’essai BF16 inverse les deux boucles internes du graphe pour réutiliser une ligne de poids sur les activations déjà associées au même expert. La variante AVX-512 BF16 charge chaque vecteur de poids pour deux produits scalaires et garde deux accumulateurs FP32 par résultat, dans l’ordre du noyau GGML. Les lots impairs et les longueurs hors du domaine vectoriel gardent le produit scalaire GGML en fin de groupe.

### Reproduction

Utiliser la compilation Flm BF16 M128 et les artefacts vérifiés du serveur. Les bibliothèques expérimentales sont chargées via `LD_PRELOAD` sur chaque commande de banc.

```bash
export TMPDIR="$PWD/.work/tmp" CCACHE_DISABLE=1
python3 -B scripts/build-moe-locality.py
python3 -B scripts/build-moe-locality.py --paired-dot

export SERVER_FLM_BUNDLE="$PWD/.work/results/bf16-boundary.k9sofr3A/shared"
export SERVER_FLM_MODEL="$PWD/.work/results/bf16-mixed.H7LM4TFO/Olala-v1.0-mini-7A1B-bf16-head-q8.gguf"
overlay="$PWD/.work/bf16-boundary/moe-locality-pair/libggml-cpu.so.0"
reference="$PWD/.work/results/xdna-server.kahf6kfo/flm-adaptive128native.json"
run=(bash scripts/xdna-server-bench-job.sh --profile flm-adaptive128native --reference "$reference")

LD_PRELOAD="$overlay" OLALA_MOE_ROUTE_TRACE=1 "${run[@]}" --repeats 1
LD_PRELOAD="$overlay" "${run[@]}"
LD_PRELOAD="$overlay" OLALA_MOE_REUSE_ROWS=1 "${run[@]}"
```

Utiliser le répertoire `moe-locality` pour mesurer l’ordre des boucles avec le produit scalaire GGML. Pour comparer le rendement, alterner contrôle, variante, variante, contrôle avec les mêmes cœurs et le même GGUF.

### English summary

The routing trace counts real expert selections in the graph and fused CPU MoE paths by batch size. The graph experiment consumes a BF16 weight row across multiple activations that share its expert. The AVX-512 BF16 variant shares register loads across two dot products and preserves the reference accumulation order. Run tracing separately from the paired throughput and SoC energy measurements.

Après compilation avec `--paired-dot`, `SERVER_MOE_PAIRED_DOT=1` active la variante dans le lanceur Flm. Le banc accepte `--prefill-corpus .work/corpus/wiki.test.raw` pour tirer deux prompts longs de passages distincts. Sur cette charge le contrôle apparié passe de 192,14 à 196,32 tokens/s et de 8,08 à 8,20 tokens par joule SoC. Le test de logits WikiText-2 donne 100 % d’accord top-1 face au même GGUF sans noyau pair.

After building with `--paired-dot`, set `SERVER_MOE_PAIRED_DOT=1` to enable the experimental Flm path. On two distinct long WikiText-2 prompts, the paired comparison improved full-model throughput from 192.14 to 196.32 tokens/s and SoC efficiency from 8.08 to 8.20 tokens/J. The WikiText-2 logits comparison reached 100% top-1 agreement with the same GGUF.

## Convergence sur le modèle complet

Sur la trace WikiText-2 du serveur à six cœurs, les douze passages mixtes M128 prennent en médiane 431,1 ms de préremplissage puis 58,8 ms de génération. Sur les treize passages mixtes, masquer intégralement le second appel représente un scénario idéal à +8,60 % de débit sur la rafale observée. Masquer seulement l’attente HRX M128, estimée à partir d’un profil séparé, donne +2,21 %. La chaîne BFP16 sur image persistante doit donc libérer du temps CPU de préparation et de récurrence avant d’évaluer le chevauchement avec le décodage. Comparer ensuite la chaîne intégrée en séquentiel et en concurrence dans des séries appariées. Lorsque l’énergie SoC est disponible, le résumé expose `soc_tokens_per_j` comme médiane des rapports par rafale.

On the six-core WikiText-2 server trace, the twelve mixed M128 ticks take a median of 431.1 ms for prefill followed by 58.8 ms for decode. Across all thirteen mixed ticks, ideal overlap of the second call would increase burst throughput by 8.60%. Hiding only the M128 HRX wait estimated from a separate profile would yield 2.21%. First measure the host work released by the persistent BFP16 projection-to-recurrence chain. Then compare sequential and concurrent execution of that chain in matched runs. When SoC energy is available, the summary reports `soc_tokens_per_j` as the median of the per-burst ratios.

Le test matériel de la chaîne commune valide la projection M128 et les deux fragments d’une tête Mamba sur 32 tokens. Avec les coefficients de rotation entrelacés par token, l’erreur L2 relative face au contrôle FP32 est de 0,156 % sur la lecture et de 0,196 % sur l’état. Les médianes HRX à chaud sont de 752 µs avec préparation privée CPU et de 848 µs avec préparation V et SiLU–MIMO sur AIE. Le contrôle Olala complet rejoué séparément donne 194,69 tokens/s et 8,27 tokens/J SoC sur trois rafales et confirme 1 073 dispatchs M128.

The hardware test validates the M128 projection and both fragments of one Mamba head over 32 tokens. With rotation coefficients interleaved by token, relative L2 error against the FP32 reference is 0.156% for the readout and 0.196% for the state. Warm median HRX time is 752 µs with host preparation and 848 µs with V and SiLU–MIMO prepared on AIE. The separate full-model control reaches 194.69 tokens/s and 8.27 tokens/J SoC over three bursts, with 1,073 confirmed M128 dispatches.

`--mamba-prepare-qk --route-recurrence --route-heads 48` traite les 48 têtes d’une couche sur deux voies et 24 vagues avec une projection M128. Sur 32 tokens, la préparation privée côté AIE ramène les opérandes envoyés de 2,68 à 1,92 Mo et la somme de la préparation hôte et de HRX de 9,27 à 6,98 ms. La chaîne reste expérimentale. Le temps par couche motive un placement plus parallèle et la consommation des opérandes directement depuis la projection.

`--mamba-prepare-qk --route-recurrence --route-heads 48` processes all heads of one layer in 24 waves across two lanes after one M128 projection. On 32 tokens, AIE private preparation reduces the operand payload from 2.68 to 1.92 MB and the sum of host preparation and HRX time from 9.27 to 6.98 ms. The layer timing motivates wider placement and consuming operands directly from the projection.

Avec `--route-lanes 4 --route-private-on-core --route-direct-private`, les tuiles mémoire regroupent B/C, X/Z et les autres flux avant leur distribution aux cœurs. Les 48 têtes passent en 12 vagues. Sur 32 tokens, HRX mesure 3,71 ms et la préparation des opérandes privés 0,38 ms. Les X/Z sont prélevés par DMA dans le tampon de projection de la même image. Les rotations Q/K, les coefficients de récurrence et les poids MIMO sont fournis séparément par l’hôte dans ce banc.

With `--route-lanes 4 --route-private-on-core --route-direct-private`, memory tiles group B/C, X/Z and the other streams before distributing them to the cores. All 48 heads run in 12 waves. On 32 tokens, HRX takes 3.71 ms and host sidecar preparation takes 0.38 ms. DMA reads X/Z from the projection buffer within the same image. The benchmark supplies Q/K rotations, recurrence coefficients, and MIMO weights separately from the host.

Pour `--route-tokens 128`, l’état FP32 reste dans un tampon L1 par fragment. Les lectures et l’état terminal sortent par paquets sur un flux DMA commun. Sur la capture Olala M128 réelle, l’image prend 12,01 ms HRX avec X/Z directs et 6,40 ms avec V et portes pré-empaquetés. Les erreurs L2 maximales face à FP32 sont de 0,392 % sur les lectures et de 0,385 % sur l’état. Le budget de couche du contrôle Olala motive l’arrêt de l’intégration de cette partition.

For `--route-tokens 128`, FP32 state stays in a per-fragment L1 buffer. Readouts and terminal state leave in packets over one DMA stream. On a real Olala M128 capture, HRX takes 12.01 ms with direct X/Z and 6.40 ms with prepacked V and gates. Maximum relative L2 errors against FP32 are 0.392% for readouts and 0.385% for state. The Olala control's per-layer budget rules out integrating this partition.

Le contrôle expérimental utilise FastFlowLM M128, les experts BF16 avec partage des chargements AVX-512 et la tête Q8_0. Le banc WikiText-2 tire deux prompts longs de passages distincts. Pour reproduire la variante qui quantifie aussi les experts, exporter localement le GGUF à partir du BF16 officiel.

```bash
bash scripts/bf16-mixed-job.sh --head-and-experts --export-only
bash scripts/bf16-mixed-job.sh --head-and-expert-up --export-only
```

Le second export conserve les projections descendantes des experts en BF16 et convertit seulement les 36 projections montantes et la tête en Q8_0. Le lanceur Flm accepte les deux fichiers vérifiés via `SERVER_FLM_MODEL`.

The second export preserves BF16 down projections and converts only the 36 expert up projections and the output head to Q8_0. The Flm launcher accepts either verified file through `SERVER_FLM_MODEL`.

Dans la série ABBA, la variante limitée aux projections montantes donne 210,80 contre 196,14 tokens/s (+7,47 %) et 7,48 contre 7,69 tokens/J SoC (−2,70 %). La pause P95 passe de 504,5 à 470,7 ms. Le TTFT tardif passe de 4,44 à 4,16 s. Les 32 complétions concordent et le contrôle de logits atteint 98,529 % d’accord top-1 pour une KLD de 0,002164.

In the ABBA series, quantizing only the expert up projections gives 210.80 versus 196.14 tokens/s (+7.47%) and 7.48 versus 7.69 SoC tokens/J (−2.70%). The P95 pause falls from 504.5 to 470.7 ms and late TTFT from 4.44 to 4.16 s. All 32 completions match, and the logit check gives 98.529% top-1 agreement and a KLD of 0.002164.

Le banc `scripts/request-overlap-job.sh --flm-m128 --profile serial-npu-b2 --profile overlap-npu-b2` soumet un préremplissage de 512 tokens en quatre micro-lots M128. Il utilise un modèle partagé entre les deux contextes et vérifie les dispatchs FastFlowLM. Définir `OVERLAP_FLM_BUNDLE` et, pour tester un GGUF mixte vérifié, `OVERLAP_MODEL`. Les masques `--prefill-cpus` et `--decode-cpus` servent à comparer les deux affectations de cœurs physiques distincts.

The `--flm-m128` overlap benchmark submits a 512-token prefill in four M128 microbatches. Both contexts share the model, and the benchmark verifies FastFlowLM dispatches. Set `OVERLAP_FLM_BUNDLE` and use `OVERLAP_MODEL` for a verified mixed GGUF. Set disjoint physical cores with `--prefill-cpus` and `--decode-cpus` to compare the two assignments.

Par défaut, le banc choisit un CPU logique par cœur physique dans l’affinité autorisée. Quand deux classes de fréquences maximales se distinguent d’au moins 15 %, les cœurs aux fréquences les plus élevées prennent le préremplissage. Si les fréquences sont absentes ou ambiguës, le banc répartit les cœurs physiques en deux groupes équilibrés. Les options `--prefill-cpus`, `--decode-cpus` et `--serial-cpus` permettent de fixer les masques. Le banc enregistre la sélection dans `affinity.json`.

By default, the benchmark chooses one logical CPU per physical core within the allowed affinity. When two maximum-frequency tiers differ by at least 15%, the higher-frequency cores handle prefill. If the frequency data is missing or ambiguous, the benchmark divides the physical cores into two balanced groups. Override the masks with `--prefill-cpus`, `--decode-cpus`, and `--serial-cpus`. The chosen placement is recorded in `affinity.json`.

L’option expérimentale `--prefill-lead 1` attend la fin d’un lot M128 avant de démarrer le décodage concurrent. Sur le Ryzen de test, elle ramène le préremplissage de 3,06 à 2,76 s et repousse le premier résultat décodé de 56 à 676 ms. Cette option sert à étudier le compromis d’ordonnancement.

The experimental `--prefill-lead 1` option starts concurrent decode after the first M128 batch completes. On the test Ryzen, it cuts prefill from 3.06 to 2.76 s while delaying the first decoded result from 56 to 676 ms. The option is available for scheduling experiments.

`--decode-window-ms 15` donne la priorité au premier pas de décodage. Aux frontières M128 suivantes, le banc attend le prochain pas si le dernier résultat de décodage date d’au moins 15 ms. Il mesure le nombre de lots différés et l’attente cumulée. Le réglage agit à l’admission d’un lot.

`--decode-window-ms 15` prioritizes the first decode step. At later M128 boundaries, the benchmark waits for the next step if the previous decode result is at least 15 ms old. It reports the number of deferred batches and their cumulative wait. This setting acts when admitting each batch.

Sur trois répétitions, cette attente cumule 111 ms en médiane et ramène le débit de 197,71 à 192,05 tokens/s, avec un P95 de décodage de 66,2 ms contre 65,5. Avec quatre cœurs mixtes au préremplissage et deux au décodage, le préremplissage descend à 2,38 s contre 3,08 s en affinité automatique. Le débit baisse à 181,89 tokens/s et le P95 de décodage monte à 77,5 ms. Le placement automatique reste la référence expérimentale.

Over three repetitions, the gate adds a median 111 ms of waiting. Throughput drops from 197.71 to 192.05 tokens/s, and the decode gap P95 rises from 65.5 to 66.2 ms. Assigning four mixed cores to prefill and two to decode lowers prefill latency from 3.08 to 2.38 s. Throughput falls to 181.89 tokens/s and the decode gap P95 rises to 77.5 ms. Automatic affinity remains the experimental baseline.

Avec le GGUF à projections montantes Q8_0, l’affectation du préremplissage aux Zen 5 et du décodage aux Zen 5c atteint 198,11 tokens/s et 8,19 tokens/J, contre 168,03 et 6,87 sur le contrôle séquentiel. Le préremplissage passe de 1,36 à 3,07 s et les intervalles P95 de décodage de 48,0 à 66,2 ms. Les logits finaux concordent bit pour bit. Ce résultat concerne deux contextes dans le banc asynchrone.

With Q8_0 expert up projections, assigning prefill to Zen 5 and decode to Zen 5c reaches 198.11 tokens/s and 8.19 tokens/J versus 168.03 and 6.87 for the serial control. Prefill latency rises from 1.36 to 3.07 s, and the P95 decode gap from 48.0 to 66.2 ms. Final logits match bit for bit. This result comes from two contexts in the overlap benchmark.

Le fichier produit est vérifié tenseur par tenseur et utilisable par `SERVER_FLM_MODEL`. Le serveur BFP16 avec experts Q8_0 en montée et Q6_K en descente passe de 197,92 à 211,71 tokens/s dans la série appariée. Le coût SoC monte de 0,12055 à 0,13790 J/token. La KLD face au modèle de contrôle est de 0,002850 et l'accord top-1 de 97,451 %.

`SERVER_FLM_SHORT128=1 SERVER_FLM_PREFILL64=1` avec `flm-adaptive128native` limite les lots de préremplissage concurrents à 64 dans le régime adaptatif. Le NPU utilise le même exécutable M128 pour M64 et M128. La pause P95 d'un flux en cours passe d'environ 499 à 347 ms. Les requêtes longues attendent davantage leur premier token et le débit agrégé baisse. Ce profil reste expérimental.

The whole-model comparison uses the same BFP16 NPU bundle and the same corpus. Adding Q8_0/Q6_K experts improves aggregate throughput by 7% and increases SoC energy per token by 14%. M64 scheduling on the existing M128 image shortens pauses on the active decode stream at the cost of aggregate throughput and late-prompt TTFT.

Après `bash scripts/xdna-server.sh --build-flm`, `SERVER_FLM_ROW_MAJOR=1` expose la sortie BF16 N7680 par des vues de lignes au noyau Mamba in-place. Les logits WikiText-2 concordent à la précision affichée et le débit du serveur reste dans la plage des contrôles. Cette disposition fournit l’interface de travail pour le consommateur AIE. Le tampon HRX est encore copié vers le graphe GGML.

`SERVER_FLM_ROW_MAJOR=1` preserves FastFlowLM's BF16 row layout at the in-place Mamba interface. WikiText-2 quality matches the control at reported precision, and full-model throughput remains within the control spread. The current path still copies from HRX to the GGML graph.

`SERVER_DECODE_THREADS` fixe le budget des phases de génération déjà séparées par l'ordonnanceur expérimental. Le préremplissage conserve `SERVER_THREADS`. À quatre ou trois threads de décodage et six de préremplissage, le débit et les tokens/J diminuent sur la rafale testée. Ce réglage donne un contrôle pour l’étude de la concurrence avec des contextes séparés.

`SERVER_DECODE_THREADS` changes the CPU thread budget only during the separated generation phase. With six prefill threads, reducing decode to four or three lowers both throughput and tokens/J in the measured workload.

Les 36 matrices de sortie du mélangeur représentent 9,8 % du temps GGML sur la rafale instrumentée. Le Q8_0 y produit des logits non finis. Le Q6_K, exporté par `bash scripts/bf16-mixed-job.sh --head-and-mixer-q6 --export-only`, passe de 198,90 à 200,10 tokens/s et de 0,13078 à 0,12672 J/token. Son accord top-1 est de 97,157 %. Le profil de référence conserve ces matrices en BF16.

The 36 mixer-output matrices account for 9.8% of profiled GGML operator time. Q8_0 produces non-finite logits there. Q6_K yields only a small whole-model throughput change and reduces top-1 agreement to 97.157%, so the reference keeps these matrices in BF16.

### Empaquetage hôte du prototype de récurrence

Le parcours causal prépare les panneaux dans l’ordre DMA colonne, bloc, paire de rangées. Sur 32 activations Olala de la couche 0 projetées sur CPU et arrondies en BF16, le chemin qui prépare V/SiLU–MIMO sur le cœur AIE réduit le temps médian d’empaquetage hôte de 5,793 à 4,611 ms avec la conversion BF16 standard. Les 5 019 648 octets transmis, zones réservées aux signaux comprises, concordent bit pour bit avec l’empaquetage précédent. Ce contrôle CPU conserve le même volume DMA et ne mesure pas l’exécution des noyaux AIE.

The causal prototype writes the recurrence input directly in DMA order. A paired CPU check using 32 captured Olala activations and CPU-projected BF16 values reduced host packing time from 5.793 to 4.611 ms for the on-core V/SiLU–MIMO layout. The complete input buffer matched byte for byte. Device execution and whole-model throughput, latency, quality and SoC energy remain to be measured with the accelerator exposed to the session.

### Lecture DMA des bandes B/C

Ajouter `--direct-projection` au banc `scripts/quantized-tile-job.sh --mamba-prepare-qk`, avec la capture Olala, le GGUF BF16 officiel et le bundle FastFlowLM M128. Le banc compare les 192 panneaux à ceux du même noyau alimenté par l’empaquetage CPU. La variante lit les bandes B/C dans le tampon de projection N7680 et traite quatre blocs de huit tokens par soumission. Les images à une et huit têtes par groupe compilent et les quatre descripteurs reproduisent l’ordre d’index du contrôle. La phase de rotation reste fournie par le CPU. La résidence des panneaux entre les opérations AIE et l’exécution du banc sur le matériel restent à valider.

The opt-in Q/K benchmark uses strided DMA to read B/C directly from the N7680 projection buffer. One dispatch covers four eight-token blocks for each head group. The compiler produced images for both supported group sizes, and the four descriptor access orders matched host packing. The hardware comparison checks all 192 panels against the host-packed input path.

Ajouter aussi `--common-image` avec huit têtes par groupe pour vérifier la projection complète et les panneaux des quatre premières têtes dans une seule soumission. La projection occupe les quatre premières colonnes et Q/K les quatre dernières. La séquence compilée attend les vidanges de projection avant de relire le tampon DDR partagé. Le banc contrôle les deux sorties bit pour bit sur le NPU.

The common-image check pairs a four-column M128 projection with four Q/K heads in one dispatch. The compiled sequence waits for the projection drains before reading the shared DDR buffer. The hardware check compares the full projection and 16 panels with the separate-dispatch control.

Avec `--recurrence-layout`, le producteur écrit les 4 096 valeurs de Q puis les 5 120 valeurs de K attendues par la récurrence. Le premier bloc reçoit une clé entrante nulle et les suivants réutilisent la dernière clé du bloc précédent depuis la SRAM locale. Le banc compare les panneaux à un contrôle CPU et rejoue la soumission pour vérifier la réinitialisation de la clé entrante. La compilation et le contrôle de disposition CPU passent. L’exécution matérielle reste en attente.

The recurrence-layout option emits the two tiled spans expected by the consumer. Each core carries the last key from one block to the next in local SRAM and resets the carry at the start of each dispatch. This variant still writes its output to DDR for comparison before wiring it to the recurrence core.

Le banc `--mamba-prepare-qk --route-recurrence` utilise le même GGUF, la même capture et le même bundle M128. Il distribue les panneaux Q/K de la première tête aux deux fragments de récurrence par FIFO sur AIE. L’option `--route-private-on-core` réduit les entrées privées et prépare V et SiLU–MIMO dans les cœurs de récurrence. Les deux variantes compilent. Les descripteurs compilés confirment deux vidanges d’état et de lecture et aucun aller-retour DDR pour Q/K. Le test d’exécution compare les sorties à la récurrence FP32 sur 32 tokens de la capture. Il reste à exécuter avec le NPU disponible.

The routed benchmark streams Q/K for one head directly to both recurrence fragments. The optional on-core V/SiLU–MIMO path reduces private operand traffic. Both images compile and the host operand buffers match the packed control. Device validation and whole-model performance remain pending.

### Ordonnancement CPU des experts

Le banc conserve FastFlowLM M128, la tête et les montées d’experts Q8_0, les descentes BF16, le seuil de MoE fusionné à huit tokens et les noyaux pairs. Il utilise six cœurs, Ubuntu Balanced et NPU Default.

La file par expert entier s’applique aux produits groupés M128. En ABBA avec deux rafales WikiText-2 par passage, elle donne 214,95 contre 204,29 tokens/s, 7,34 contre 7,40 tokens/J SoC, 446 contre 475 ms de pause P95 et 3 962 contre 4 232 ms de TTFT tardif. Les 32 complétions concordent et chaque passage compte 696 dispatchs M128 après échauffement. Les deux contrôles donnent 212,65 et 195,94 tokens/s. La compilation de l’expérience de décodage a chevauché le dernier contrôle, ce qui exclut l’attribution de l’écart brut à la file. Les trois passages sans compilation donnent 214,95 tokens/s en moyenne pour la file et 212,65 pour le contrôle. Les exports de logits KLD de quatre blocs WikiText-2 sont identiques octet pour octet. Chaque parcours exécute 464 dispatchs M128, journal `.work/results/moe-expert-queue-quality.M82YtV4D/`. La variante reste expérimentale. Journaux `.work/results/moe-expert-queue.vW42FqO8/` et `.work/results/xdna-server.{4zzr3cg2,vpy06hho,m76yvsuf,dd8iz9r4}/`.

La série BAAB donne 216,44 contre 205,43 tokens/s en moyenne brute. La compilation du noyau Mamba a chevauché les deux derniers passages. La paire sans compilation mesure 215,28 contre 214,69 tokens/s et 7,39 contre 7,55 tokens/J. Elle conserve les huit complétions par passage et 725 dispatchs M128. Le gain significatif reste à établir. Journal `.work/results/moe-expert-queue-baab.4MGdxm53/`.

Le second essai attribue chaque route du MoE fusionné en décodage à un seul thread, qui enchaîne montée, ReLU² et descente. Il évite la barrière entre montée et descente en mode résident et conserve le chemin de pagination. En ABBA, la variante donne 209,54 contre 213,86 tokens/s, 7,30 contre 7,56 tokens/J SoC, 470 contre 460 ms de pause P95 et 4 168 contre 4 085 ms de TTFT tardif. Les 32 complétions concordent et chaque passage compte 696 à 725 dispatchs M128. Variante écartée. Journaux `.work/results/moe-fused-expert-pairs.0ywUSPVB/` et `.work/results/xdna-server.{vterig6w,7e7mgc_m,8i20sced,yysxmrco}/`.

Pour reproduire, utiliser la session hôte avec accès au NPU et un environnement de compilation local configuré selon les [prérequis](../PREREQUISITES.md). Les deux options de compilation créent des bibliothèques séparées.

```bash
python3 -B scripts/build-moe-locality.py --paired-dot --q8-paired-dot --expert-queue
python3 -B scripts/build-moe-locality.py --paired-dot --q8-paired-dot --fused-expert-pairs

export SERVER_FLM_BUNDLE="$PWD/.work/results/bf16-boundary.k9sofr3A/shared"
export SERVER_FLM_MODEL="$PWD/.work/results/bf16-mixed.d93NiB66/Olala-v1.0-mini-7A1B-bf16-head-q8-experts-q8-up.gguf"
export OLALA_FUSED_MOE_MAX_T=8 OLALA_MOE_REUSE_ROWS=1 OLALA_MOE_REUSE_Q8=1 SERVER_TRACE=1

# Choisir la bibliothèque et l’option pour la série ABBA.
variant=expert-queue
toggle=OLALA_MOE_EXPERT_QUEUE
# Pour la fusion en décodage, utiliser fused-expert-pairs et OLALA_MOE_FUSE_EXPERT_PAIRS.
export LD_PRELOAD="$PWD/.work/bf16-boundary/moe-locality-pair-q8-$variant/libggml-cpu.so.0"
for condition in A B B A; do
    unset "$toggle"
    if [[ $condition == B ]]; then export "$toggle=1"; fi
    bash scripts/xdna-server-bench-job.sh --profile flm-adaptive128native --repeats 2 \
        --prefill-corpus .work/corpus/wiki.test.raw \
        --reference .work/results/xdna-server.vsgsw1tv/flm-adaptive128native.json
done
```

## Préremplissage partagé entre branches

Le fork OVH sait exécuter une seule fois un prompt et copier l’état du modèle vers les slots enfants via `n_cmpl`. Ce découpage garde le chemin FastFlowLM pour les projections Mamba et les états récurrents dans GGML. Il supprime le préremplissage redondant sur toutes les couches, y compris les experts. La réutilisation de contextes dans SGLang motive le levier, et Olala demande de conserver à la fois le KV et l’état récurrent à la position exacte du branchement. Le chemin documenté Vitis AI EP cible des modèles ONNX partitionnés et ne fournit pas de mesure pour cette charge GGUF. [SGLang](https://arxiv.org/abs/2312.07104) · [AMD Ryzen AI Software](https://ryzenai.docs.amd.com/en/latest/modelrun.html) · [FastFlow SDK](https://rocm.github.io/FastFlow-SDK/serve/index.md)

Le premier criblage ABBA compare quatre appels simultanés concurrents avec un appel à quatre branches. Deux extraits WikiText-2 de 768 tokens, 24 tokens générés par branche, cache des prompts désactivé et six cœurs. La médiane de la durée de rafale passe de 10,78 à 3,42 s et le TTFT médian de 5,72 à 2,03 s. Les 32 complétions gloutonnes concordent. Les passages partagés exécutent 145 dispatchs de projection, échauffement inclus, face à 870–928 pour les appels indépendants. La première collecte n’encadrait pas la fin de chaque mesure et ses valeurs d’énergie sont absentes. Le rapport 3,15× concerne des prompts entièrement identiques avec départ concurrent. Les prompts à préfixe partiel ou distincts constituent des charges séparées. Journal `.work/results/shared-prefill.n3v5s4xz/`.

La seconde série ABBA compare, dans un seul appel HTTP par rafale, un tableau de quatre prompts identiques à un prompt avec `n_cmpl=4`. Elle confirme le gain à travail servi égal. Le rendement ci-dessous compte uniquement les tokens générés et inclut le coût du préremplissage dans le temps et l’énergie.

| Olala complet sur Krackan | Quatre prompts | Préremplissage partagé |
| --- | ---: | ---: |
| Durée médiane des quatre complétions | 10,861 s | 3,403 s |
| TTFT médian sur les quatre flux | 5,439 s | 2,013 s |
| Tokens générés/s | 8,84 | 28,21 |
| Énergie SoC médiane par rafale | 378,52 J | 112,20 J |
| Tokens générés/J SoC | 0,254 | 0,861 |
| Dispatchs NPU par passage, échauffement inclus | 957 | 145 |

Les 32 complétions gloutonnes concordent. Les mesures couvrent deux extraits WikiText-2 et quatre branches de 24 tokens. Les dispatchs comptent aussi le calibrage et leurs tailles diffèrent. Journal `.work/results/shared-prefill.d48i2mkz/`.

### Piste pour les prompts sans préfixe réutilisable

La trace Olala à experts montants Q8_0 donne 40,4 ms pour un appel de génération à un token et 63,5 ms à quatre tokens, avec respectivement trois et 34 échantillons. Ces lots proviennent de séquences concurrentes. Pris comme proxy pour une vérification spéculative d’une séquence avec trois propositions, ils exigent en moyenne plus de 0,57 proposition acceptée par appel avant de payer recherche et restauration. Un surcoût total de 10 ms élève le seuil à 0,82. Le fork expose des proposeurs n-grammes et la restauration de l’état cible pour les contextes récurrents. La vérification groupée sur une seule séquence, le surcoût réel de restauration, le taux d’acceptation et la concordance avec le glouton doivent être mesurés séparément. Éviter d’entraîner ou de télécharger un modèle de brouillon avant ce criblage. [Décodage spéculatif](https://arxiv.org/abs/2211.17192) · Trace locale `.work/results/xdna-server.70p1q4pu/` (journal local `../.work/results/xdna-server.70p1q4pu/`)

**English.** Sharing one prefill across four completions reuses the whole target-model state and keeps FastFlowLM projection offload. The preliminary screen applies to identical prompts. For unrelated prompts, the observed one-token and four-token generation timings give a speculative-decoding screening threshold of about 0.57 accepted proposals per verification before overhead. The concurrent-sequence trace is a proxy for verification cost.

Pour rejouer la comparaison par un seul appel HTTP dans chaque condition, reprendre `SERVER_FLM_BUNDLE`, `SERVER_FLM_MODEL` et les réglages `OLALA_*` de la série MoE ci-dessus, avec `LD_PRELOAD` pointant sur `.work/bf16-boundary/moe-locality-pair-q8/libggml-cpu.so.0`. Lancer la commande depuis la session hôte autorisée et la racine du dépôt.

```bash
export TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export NPU_CACHE_HOME="$PWD/.work/cache/npu"
flock -w 180 "$PWD/.work/results/decode-state.lock" python3 -B scripts/bench-shared-prefill.py
```

Le premier passage `LLAMA_ARG_SPEC_TYPE=ngram-simple` sur la rafale à prompts distincts a déclenché des propositions, mais le garde `!spec` désactive le découpage adaptatif des graphes du serveur. Le contrôle effectue 348 dispatchs FastFlowLM M128 après calibrage. La variante effectue uniquement les 29 dispatchs FastFlowLM du calibrage et le banc l’invalide. Certaines projections ont utilisé l’autre image NPU, comme l’indique le compteur natif. Aucun gain du décodage spéculatif ne peut être attribué à cette comparaison. Journaux `.work/results/xdna-server.{r1uu9r3c,6u5e58n6}/`.

### Préfixe commun et suffixes distincts

Le prototype `scripts/patch-shared-prefill.py` réutilise la copie d’état du fork avant de soumettre les suffixes à GGML. Il s’active explicitement avec `olala_share_prefix: true` sur un tableau de prompts dans `/completion`. L’essai exclut la spéculation, LoRA et les requêtes multimodales. Le banc ajoute `--prefix-tokens 640` ou `--prefix-tokens 512` à la commande de rejeu.

Avec 640 tokens partagés et des suffixes distincts de 128 tokens, les enfants n’évaluent que le suffixe. En ABBA, la durée de rafale passe de 10,85 à 4,79 s et l’énergie SoC de 378,95 à 159,38 J. Le contrôle reproduit 16/16 complétions, contre 6/16 pour le groupe partagé. Le banc valide la réduction du calcul et expose un écart de qualité qui bloque l’adoption. Journal `.work/results/shared-prefill.ly1kbm2j/`.

**English.** The partial-prefix prototype copies the live hybrid state before processing distinct suffixes. At a 640-token shared boundary, the batch ran in 4.79 s instead of 10.85 s, but only 6 of 16 greedy completions matched the independent reference.

À 512 tokens partagés, la durée de rafale passe de 10,89 à 5,91 s et l’énergie de 380,46 à 207,12 J. Les mesures appariées donnent 10/16 complétions concordantes, contre 16/16 pour le contrôle. Les premières divergences surviennent aux tokens générés 8, 11 et 16, aux mêmes positions dans les deux passages partagés. La mesure seule ne sépare pas les écarts liés aux formes de lots des effets du partage d’état. Le partage partiel reste expérimental et désactivé par défaut. Journal `.work/results/shared-prefill.r8v09yn6/`.

Avec le découpage par phases rétabli dans le prototype local, la variante n-gramme exécute bien FastFlowLM après le calibrage et conserve les quatre complétions gloutonnes. Le passage apparié donne 195,99 contre 213,95 tokens/s, 6,58 contre 6,84 tokens/J SoC, et une pause P95 de 530 contre 468 ms. Les deux flux qui proposent des tokens en acceptent 58 et 15, mais la trace contient 36 appels de génération à un token, contre un pour le contrôle. La comparaison porte sur une rafale par condition. L’activation globale demeure écartée pour cette charge. Journaux `.work/results/xdna-server.{flcm63xy,0yl5ramq}/`, patch local `.work/tmp/patch-spec-phase.py`.

## Banc complet CPU et FastFlowLM sur le même GGUF

Krackan, Ubuntu Balanced et NPU Default, six cœurs, quatre slots. La série ABBA compare deux passages CPU et deux FastFlowLM M128, à deux rafales par passage. Les deux utilisent le même binaire serveur, la tête et la montée Q8_0, la descente BF16 et les noyaux experts pairs. Chaque rafale comporte deux prompts de 64 tokens suivis de 64 tokens générés, puis deux prompts WikiText-2 distincts de 768 tokens suivis de 24 tokens générés. Les médianes proviennent des quatre rafales par condition.

| Olala complet | CPU | CPU + NPU |
| --- | ---: | ---: |
| Débit agrégé, prompt et génération | 198,78 t/s | 208,49 t/s |
| Débit de génération sur toute la rafale | 19,01 t/s | 19,94 t/s |
| Rendement SoC, prompt et génération | 6,42 tokens/J | 7,27 tokens/J |
| Pause P95 des premiers flux | 511 ms | 469 ms |
| TTFT tardif | 4,519 s | 4,164 s |
| Durée de rafale | 9,256 s | 8,826 s |
| Concordance des complétions face au premier contrôle CPU | 16/16 | 12/16 |
| Dispatchs M128 après échauffement, par passage | 0 | 696 |

La même requête tardive diverge au septième token à chaque rafale NPU. La hausse de débit de 4,9 % et de rendement de 13,1 % s’accompagne de cet écart de qualité. Le réglage expérimental reste distinct de Safe2. Journaux `.work/results/olala-complete.CAt1caFy/` et `.work/results/xdna-server.{avx5oz0q,6twvko47,7kn46mj_,_105u640}/`.

Le contrôle CPU s’obtient par `SERVER_FLM_CPU_CONTROL=1` avec le même lanceur et la même base GGUF. Le banc vérifie l’absence de compteurs NPU pour ce contrôle. Rejouer les conditions `1 0 0 1` avec `--profile flm-adaptive128native --repeats 2 --prefill-corpus .work/corpus/wiki.test.raw` et passer le fichier JSON du premier contrôle via `--reference` aux trois passages suivants.

**English.** With the same GGUF and server binary, the four-burst comparison gives 208.49 versus 198.78 tokens/s, and 7.27 versus 6.42 tokens/J with FastFlowLM M128. One late request diverges consistently at generated token seven, giving 12/16 matching greedy completions.

À GGUF identique sur quatre blocs WikiText-2 de 512 tokens, le contrôle des logits relève 98,235 % d’accord top-1 et une KLD moyenne de 0,002541. La PPL vaut 11,0215 sur CPU et 10,9716 sur FastFlowLM. Le rejeu FastFlowLM confirme 464 dispatchs M128. Ce test fournit des scores à contexte forcé. Il complète la concordance sur les générations libres du serveur.

Le diagnostic séparé du partage partiel à 512 tokens relève les probabilités avant échantillonnage. Aux trois premières divergences, les deux chemins classent les mêmes deux candidats en tête dans l’ordre inverse. Les marges CPU entre eux valent 0,00684, 0,00417 et 0,04083 en log-probabilité. Le premier écart de chaque séquence est donc une inversion parmi des candidats proches sur cette charge. Cela ne permet pas de trancher entre la copie d’état et le changement de composition des lots. Journal `.work/results/shared-prefill.oyfpxy8g/`.

Dans une paire instrumentée distincte du banc de débit, la divergence du serveur au septième token inverse les deux mêmes candidats. Le CPU préfère le token `16194` au token `4982` de 0,0258 en log-probabilité. Le NPU préfère `4982` de 0,1350. Le troisième candidat est identique. Ce diagnostic reproduit les sorties rapportées avec et sans instrumentation. Journaux `.work/results/xdna-server.{mgbg_s7f,r5nze8ir}/`.

## Précision de projection à GGUF identique

La série ABBA compare FastFlowLM MEDIUM empaqueté à IRON HIGHEST natif, avec le même serveur, le même GGUF mixte et le même ordonnanceur adaptatif. Chaque passage traite deux rafales WikiText-2 distinctes. Les deux chemins exécutent les 29 projections sur le NPU. Les compteurs distinguent les dispatchs FastFlowLM empaquetés des dispatchs IRON natifs.

| Olala complet | MEDIUM | HIGHEST |
| --- | ---: | ---: |
| Débit agrégé | 209,72 t/s | 207,72 t/s |
| Rendement SoC | 7,27 tokens/J | 7,04 tokens/J |
| Pause P95 | 468 ms | 483 ms |
| TTFT tardif | 4,140 s | 4,293 s |
| Complétions identiques au contrôle CPU | 12/16 | 12/16 |
| Accord top-1 sur quatre blocs WikiText-2 | 98,235 % | 98,725 % |
| KLD moyenne | 0,002541 | 0,001783 |

HIGHEST améliore l’accord des logits et garde le même taux de concordance en génération libre dans ce banc. Le contrôle utilise `SERVER_FLM_HIGHEST_CONTROL=1`. Journaux `.work/results/olala-precision-server.O2FqfH5T/`.

Limiter le déport MEDIUM aux 12 premières couches du modèle laisse dix projections Mamba sur le NPU et améliore l’accord top-1 à 98,824 % avec une KLD de 0,002027. À 24 couches et 20 projections, l’accord donne 98,137 % et la KLD 0,002325. Sur deux rafales par condition, les dix projections donnent **203,88 t/s et 6,75 tokens/J** contre **210,89 t/s et 7,37 tokens/J** pour les 29 projections. Les deux donnent 6/8 complétions concordantes. Le contrôle `SERVER_FLM_LAYER_LIMIT=12` exige dix couches résidentes et confirme 240 dispatchs M128 après échauffement. Écarter cette répartition statique pour ce profil. Journaux `.work/results/xdna-server.{7ou2nn3e,3iefpyz0}/` et les deux contrôles KLD dans la campagne de précision.

**English.** IRON HIGHEST improves logit agreement from 98.235% to 98.725% with the same GGUF, but both NPU profiles match 12 of 16 greedy completions. Keeping just the first ten Mamba projections on XDNA 2 also improves top-1 agreement while reducing measured throughput and efficiency.

## Descente d’experts creuse après ReLU²

Capture CPU sur 128 tokens réels WikiText-2 et six experts routés par token, même GGUF mixte que le banc serveur. Les couches 0, 17 et 35 donnent respectivement 55,3 %, 87,3 % et 92,1 % de zéros exacts après ReLU². En regroupant toutes les activations d’un expert, les blocs K de huit valeurs entièrement nuls représentent 18,0 %, 19,2 % et 41,5 %. À K32 ces proportions tombent à 8,7 %, 1,7 % et 16,8 %. Le flux de descente demande donc un pavage fin pour exploiter cette structure. Journal `.work/results/moe-relu-sparsity.M1gXZCgY/`.

Le prototype CPU place deux coefficients K contigus par sortie, par panneaux de 64 sorties. Il ignore une paire si ses deux activations sont nulles, ou si les deux activations appariées ont toutes deux une paire nulle lorsqu’elles partagent les mêmes poids. Le contrôle exécute la descente GGML BF16 à deux activations, par expert. Le second contrôle parcourt tous les panneaux dans le même ordre de réduction que le noyau creux. Les deux sorties de cette disposition sont identiques bit à bit, et l’erreur L2 relative maximale face à GGML vaut 2,72 × 10⁻⁷.

| Couche, 768 routes sur six cœurs | GGML BF16 pair | Pavé, sans sauts | Pavé creux pair |
| --- | ---: | ---: | ---: |
| 0 | 2,120 ms | 2,194 ms | 1,667 ms |
| 17 | 1,844 ms | 1,888 ms | 1,236 ms |
| 35 | 1,615 ms | 1,728 ms | 0,701 ms |

Microbanc avec poids déjà réorganisés, sur une capture. Il n’inclut ni la montée, ni l’intégration GGML, ni l’énergie. La descente BF16 groupée représente 10,2 % du temps d’opérateurs dans la trace de référence. Une extrapolation des gains de ces trois couches à toute la descente donnerait 2,2 à 5,8 points de temps d’opérateurs, avant frais. Les 256 experts d’une couche occupent 144 Mio pour cette seule matrice. Une deuxième disposition résidentielle généralisée doublerait cette part de mémoire et dépasserait 5 Gio supplémentaires sur 36 couches. Le prototype privilégie un format de stockage alternatif ou une conversion ciblée dont le coût et la mémoire devront être comptés. Journaux `.work/results/moe-sparse-down.{aH7U3W05,rhxKEhYS}/`.

Le rejeu utilise `src/cpu_moe_sparse_down.cpp` et `scripts/moe-sparse-down-bench.py`. Compiler le premier en bibliothèque partagée avec AVX512 BF16 et lier le `libggml-cpu.so.0` du profil pair. Lancer le second avec `--capture`, `--model`, `--library` et `--threads 6`. Le script enregistre la taille et la durée du réarrangement, séparément des appels de descente.

**English.** Real Olala activations contain 55.3–92.1% exact ReLU² zeros across the three sampled layers. With weights repacked by pairs of K values, the six-core sparse microbenchmark speeds up the expert down projection by 21–57% versus the paired BF16 control. This benchmark excludes full-model scheduling, prepacking and energy.

### Descente creuse intégrée au serveur BFP16 natif

L’overlay `--paired-dot --q8-paired-dot --sparse-down` réserve l’expérience aux couches 32–35, aux descentes BF16 768 → 384 et au préremplissage d’au moins 96 tokens. Les quatre fichiers sont mappés en lecture seule et représentent 576 Mio. Le lanceur vérifie le GGUF correspondant et les empreintes des fichiers. Les deux conditions conservent le même overlay, les mêmes poids et les mêmes artefacts FastFlowLM. Seule l’activation du réarrangement creux varie.

| Olala complet sur Krackan, ABBA | Contrôle | Descente creuse |
| --- | ---: | ---: |
| Débit agrégé | 209,72 t/s | 207,50 t/s |
| Rendement SoC | 7,29 tokens/J | 7,24 tokens/J |
| Pause P95 | 469 ms | 466 ms |
| TTFT tardif | 4,186 s | 4,130 s |
| RSS maximal | 10 908 Mio | 11 484 Mio |

Les 32 complétions gloutonnes concordent, et chaque passage confirme 696–725 dispatchs FastFlowLM M128 après échauffement, sans dispatch NPU historique. Le contrôle distinct sur quatre blocs WikiText-2 donne 100 % d’accord top-1 et une KLD de 0,000041 avec 464 dispatchs M128 dans chaque condition. Le gain du microbanc ne justifie pas cette intégration. Journaux `.work/results/moe-sparse-integration.yglxFgnA/`.

Les exécutables AIE M128 et M512 ont été reliés par identité binaire aux images déployées, puis désassemblés. Le noyau charge les poids BFP16 empaquetés avec `vlda.pop.576`, convertit les activations avec `vconv.bfp16ebs8.fp32` et exécute les MAC `vmac.f` sur les registres de données BFP16. Les accumulations restent FP32. Les fichiers `bfp16-M128.asm` et `bfp16-M512.asm` sont conservés dans le journal de campagne.

**English.** With native BFP16 FastFlowLM projections unchanged, the first integrated four-layer sparse CPU variant preserved all 32 greedy completions but took 576 MiB more peak RSS and delivered 207.50 versus 209.72 tokens/s. The four-block comparison gave 100% top-1 agreement and mean KLD of 0.000041.

Pour reproduire, construire l’overlay isolé et exporter les quatre descentes du même GGUF. Les chemins de sortie ci-dessous doivent rester dans le dépôt.

```bash
export TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
python3 -B scripts/build-moe-locality.py --paired-dot --q8-paired-dot --sparse-down
export PYTHONPATH="$PWD/.work/bf16-boundary/llama.cpp/gguf-py"
.work/iron/bin/python -B scripts/pack-moe-sparse-down.py "$SERVER_FLM_MODEL" "$PWD/.work/results/moe-sparse-weights"
export LD_PRELOAD="$PWD/.work/bf16-boundary/moe-locality-pair-q8-sparse-down/libggml-cpu.so.0"
export SERVER_MOE_SPARSE_DIR="$PWD/.work/results/moe-sparse-weights"
bash scripts/xdna-server-bench-job.sh --profile flm-adaptive128native --repeats 2 --prefill-corpus .work/corpus/wiki.test.raw
```

Le contrôle désactive `SERVER_MOE_SPARSE_DIR` sur le même overlay. Reprendre le bundle FastFlowLM et les variables experts de la série M128 ci-dessus.

L’overlay `--sparse-down --sparse-wide` aligne les chunks GGML sur les panneaux de 64 sorties des quatre descentes. En ABBA, avec le même BFP16 natif, il donne 211,69 contre 209,30 t/s, 7,36 contre 7,32 tokens/J SoC, une pause P95 de 461 contre 469 ms et un TTFT tardif de 4,110 contre 4,155 s. Les 32 complétions concordent. Les passages creux donnent 725 et 754 dispatchs M128 après échauffement, contre 725 dans chacun des contrôles. Une différence de composition des lots accompagne donc le gain de 1,1 %. Le supplément de RSS est toujours de 576 Mio. Le contrôle KLD reste à 0,000041 et 100 % top-1 sur quatre blocs. Garder la variante expérimentale. Rapports `wide-summary.json` et `sparse-wide-quality.log` dans le même journal.

Une migration directe de la descente creuse vers AIE2P ne franchit pas le budget pour la capture mesurée. À la couche 35, les groupes complets de huit routes couvrent 344/768 routes. Sauter les panneaux K8 entièrement nuls et lire chaque panneau d’expert une fois demande encore 8,27 MB de poids BFP16 natifs. À 30 GB/s hypothétiques, les poids seuls prennent 0,276 ms, face au proxy CPU de 0,314 ms pour ces routes. Le transport des entrées/sorties, le rassemblement des panneaux et l’exécution s’ajoutent. Ce criblage ne mesure pas la bande passante DDR du NPU.

### Remplacement résident et décodage creux

Avec `SERVER_MOE_SPARSE_REPLACE=1`, le même fichier BF16 réarrangé alimente les descentes groupées et le MoE fusionné en décodage. Le runtime vérifie que les poids originaux appartiennent à une projection mémoire en lecture seule du GGUF sélectionné. Il peut ensuite retirer de la résidence les pages entièrement comprises dans ces tenseurs, via `MADV_DONTNEED`. Le checkpoint demeure lisible et le fichier de poids auxiliaire reste distinct sur disque. Le callback gère également les tranches de sortie non alignées sur 16 et 64.

| Olala complet sur Krackan, ABBA | Contrôle | Remplacement, quatre couches |
| --- | ---: | ---: |
| Débit agrégé | 209,53 t/s | 214,65 t/s |
| Tokens générés/s sur la rafale entière | 20,04 | 20,53 |
| Rendement SoC | 7,31 tokens/J | 7,46 tokens/J |
| Pause P95 | 471 ms | 456 ms |
| TTFT tardif | 4,206 s | 4,025 s |
| RSS maximal / final | 10 908 Mio | 10 908 Mio |

Les 32 complétions gloutonnes concordent. Les quatre couches passent par le noyau creux en décodage et 603 963 392 octets de pages d’origine sont libérés par passage. Chaque passage confirme 696–754 dispatchs FastFlowLM M128 BFP16 natif après échauffement, sans repli NPU historique. Le contrôle distinct sur un bloc WikiText-2 de 128 tokens évalués un par un donne 100 % d’accord top-1 et une KLD d’environ 0,00001. Les tranches non alignées donnent exactement le même résultat que le calcul en une fois, avec une ou deux activations. Journal `.work/results/moe-sparse-replace.aqaIZWIW/`.

**English.** Reusing the sparse BF16 layout during CPU decode lets the runtime drop the original GGUF pages from process RSS. On the four-layer ABBA server run, peak RSS stayed at roughly 10,908 MiB and throughput improved from 209.53 to 214.65 tokens/s with native BFP16 FastFlowLM projections. All 32 completions matched.

Pour ce remplacement, utiliser l’overlay `--sparse-down --sparse-wide`, conserver le bundle FastFlowLM M128 et ajouter `SERVER_MOE_SPARSE_REPLACE=1` avec `SERVER_MOE_SPARSE_DIR`. Le packer accepte `--first-layer 28` pour couvrir huit couches. Le banc exige les traces d’exécution en décodage et la libération des pages de chacune des couches déclarées dans le manifeste. Le RSS mesuré concerne le processus serveur. Les originaux et les auxiliaires restent des fichiers distincts et la libération des pages du processus ne mesure pas l’occupation du cache de fichiers du noyau.

En étendant le remplacement des couches 32–35 aux couches 28–35, le second ABBA garde **725 dispatchs FastFlowLM M128 après échauffement dans chaque passage**. Le débit agrégé passe de 215,90 à 219,01 t/s (+1,44 %), le rendement SoC de 7,50 à 7,45 tokens/J, la pause P95 de 456 à 448 ms et le TTFT tardif de 4,049 à 3,979 s. Toutes les 32 complétions concordent. Les huit remplacements libèrent 1 207 926 784 octets de pages d’origine, et le RSS maximal et final restent autour de 10 908 Mio.

Sur quatre blocs WikiText-2 avec préremplissage M128, huit descentes donnent 99,902 % d’accord top-1 et une KLD de 0,000239 par rapport à la descente dense, avec 464 dispatchs FastFlowLM. En décodage forcé à un token par pas, le bloc donne 100 % d’accord top-1 et une KLD arrondie à 0,00007. En génération CPU isolée de 64 tokens, trois répétitions, le contrôle, quatre descentes et huit descentes donnent respectivement 25,53, 25,42 et 25,64 t/s, et 1,703, 1,702 et 1,711 tokens/J SoC. Le gain serveur apparaît principalement en préremplissage. Dans la série quatre contre huit, les lots M128 prennent 395,0 contre 388,9 ms en moyenne par passage, à 25 lots dans chaque passage. Journaux `.work/results/moe-sparse-replace-eight/` et `.work/results/moe-sparse-replace.aqaIZWIW/tg64-*`.

**English.** Eight replaced layers raise mixed-server throughput from 215.90 to 219.01 tokens/s at the same peak RSS and matched native BFP16 dispatch counts. Energy efficiency changes from 7.50 to 7.45 tokens/J. Isolated CPU generation shows little change.
