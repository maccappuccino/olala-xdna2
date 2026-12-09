# Coordination CPU et contexte Wo du mixer intégré

L'expérience suivante a maintenu les deux graphes dans un seul PDI et ramené Wo à 0,285 ms d'attente sur Krackan. [Image commune résidente](mamba-mixer-resident-image.md)

Le mixer Olala BF16 est activé dans le binaire expérimental, sur Krackan avec les six cœurs physiques. Le moteur garde les poids, les états causaux et la correction FP32 des 80 sorties sensibles. Les témoins utilisent les mêmes exécutables isolés et le même GGUF. Les chemins NPU gardent les kernels de récurrence existants. [Budget de référence](mamba-mixer-budget.md)

## Rendez-vous local GGML

L'option `OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT=1` inscrit tous les fils disponibles comme participants au seul nœud custom M128. Le fil zéro exécute le service et publie le résultat dans le cache GGML. Les autres fils attendent sur une condition si la publication est encore en cours. Un fil arrivé tardivement peut constater la publication et poursuivre. L'état du rendez-vous, indexé par tenseur, est retiré après le dernier participant. La barrière GGML habituelle termine le nœud. Les graphes de décodage continuent avec leurs opérateurs et leur politique OpenMP habituels.

Un test C++17 a exercé 4 000 rendez-vous sur deux graphes concurrents à quatre et six fils, avec des arrivées tardives. Les essais Olala 512 + 32 sont des ABBA indépendants, deux passages par bras, après chauffe. Le premier couple ne change que le rendez-vous GGML. Le second active le rendez-vous local et met `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0` dans le **seul processus du worker privé**.

| Contrôle 512 + 32 | Préremplissage (s) | Décodage (s) | Total (s) | Tokens/J SoC |
|---|---:|---:|---:|---:|
| Défaut, contrôle du rendez-vous seul | 3,152 | 1,430 | 4,582 | 4,68 |
| Rendez-vous local seul | 3,949 | 1,428 | 5,378 | 4,17 |
| Défaut, contrôle du couple | 3,226 | 1,436 | 4,662 | 4,66 |
| Rendez-vous local avec worker privé passif | 2,647 | 1,436 | 4,083 | 5,43 |

Le premier rendez-vous réduit le temps de service moyen du worker de 15,0 à 11,9 ms par couche et fenêtre, chauffe comprise. Un profil de préremplissage pur attribue **+229 ms** au résidu du nœud GGML après le chronométrage C++ et **+932 ms** aux opérations hors mixer, malgré **−198 ms** sur le nœud Mamba pris dans son ensemble. La configuration finale gagne **579 ms au préremplissage** et maintient le décodage au niveau de son témoin. Les deux appariements donnent 755 et 403 ms, avec un gain de débit combiné moyen de **116,70 à 133,61 t/s**. Cette comparaison valide le couple. La contribution du worker passif seul reste indéterminée.

Avec ce couple, les dix rangées de logits FP32 et les six sauvegardes d'état de deux séquences de 257 tokens sont identiques octet pour octet à la référence avec amorçage Wo, y compris les frontières de reprise après GGML. Les 116 commandes M128 du test couvrent les 29 couches.

L'ABBA de la correction CPU avec IRON HIGHEST M512 confirme un préremplissage de **2,427 s contre 1,460 s**. Les durées de décodage sont de 1,4434 et 1,4431 s. Le débit combiné atteint 140,54 et 187,43 t/s et l'efficacité SoC 5,75 et 5,62 tokens/J. Les deux appariements donnent le même signe sur le temps et l'efficacité. Le résultat énergétique couvre deux passages par bras.

## Frontière de contexte Wo

Le relevé non privilégié de `DRM_IOCTL_AMDXDNA_GET_ARRAY` attache chaque groupe de commandes à un identifiant de contexte. Sur 16 fenêtres Olala observées aux couches 0 et 17, **Wi et Wo partagent le contexte 1**, et les trois commandes de récurrence incrémentent le contexte 2. Tous deux sont rapportés sur les colonnes 0 à 7. La médiane Wo distingue **18,334 µs de soumission** et **2,389 ms d'attente**. Les compteurs de migration, préemption et suspension restent à zéro. Cette interface attribue l'attente à la frontière observable entre contextes. Elle ne répartit pas les 2,169 ms historiques entre rechargement du PDI, ordonnanceur et firmware.

Le contrôle de coexistence avec deux PDI Olala distincts et compilés pour quatre colonnes rapporte de nouveau deux allocations sur les colonnes 0 à 7. Le placement 4+4 avec deux contextes est écarté sur cette configuration. Le pilote AMD décrit le chemin de réservation pleine largeur lorsque le partage temporel est actif. FastFlowLM réutilise un contexte par image et groupe ses commandes. Le premier acquis est déjà présent pour les projections Wi et Wo. [Allocation des contextes AMD XDNA](https://github.com/amd/xdna-driver/blob/main/drivers/accel/amdxdna/aie2_ctx.c) · [Guide FastFlow SDK](https://rocm.github.io/FastFlow-SDK/)

## Chargement d'images dans un contexte partagé

La sonde utilise deux opérateurs compacts Olala existants avec deux PDI distincts. Un `CREATE` suivi d'exports `REUSE` est refusé avec `INVALID_ARGUMENT` à `context_cache.c:419`, y compris quand les exports sont enregistrés dans la même chaîne. Trois exports nommés `CREATE` avec le même XCLBIN fonctionnent et donnent trois identifiants de contexte. Plusieurs poignées à export unique `MLIR_AIE`, avec le même XCLBIN et les relocalisations `LOAD_PDI`, donnent **un contexte et neuf commandes complètes**. Les transitions du test compact prennent 0,72–0,94 ms contre 0,42–0,45 ms pour des appels consécutifs du même PDI. Ce test isole l'identité de contexte et la mécanique de commande. Il utilise un opérateur à trois BO et des entrées nulles.

Le worker expérimental réutilise cette identité pour les commandes Olala existantes. Le premier essai complète Wi et le premier groupe de récurrence à sept BO, puis expire sur le groupe suivant, dont la transaction omet `LOAD_PDI`. Le runtime recrée automatiquement le contexte après l'échéance. Le chemin corrigé nomme explicitement le PDI voulu à chaque commande Wi, récurrence et Wo et garde les transactions et BO existants. Sur 116 dispatchs M128, il produit les mêmes logits et états que le chemin hybride de référence et les huit observations de contexte voient un seul identifiant. Les trois temps médians de récurrence HRX sont de 2,409, 0,780 et 0,772 ms sur les appels sans initialisation de couche. Wo attend **2,402 ms**, contre **2,389 ms** dans le contrôle à deux contextes. Ces traces proviennent de deux charges diagnostiques distinctes. [Sémantique de LOAD_PDI dans IRON](https://xilinx.github.io/mlir-aie/1.4.5/AIEXDialect/)

Une transaction qui ne contient que le chargement du PDI de projection, sans calcul Wo ni BO d'opérande, prend **2,345 ms** en médiane sur huit transitions après récurrence. Le Wo simple qui suit attend **2,366 ms**. Les deux commandes terminent dans le même contexte et les sorties finales restent exactes. Le chargement déclenche donc à lui seul une attente du même ordre que la pénalité historique. Ces commandes incluent les traitements du runtime et du firmware. L'instrumentation ne ventile pas leur coût interne.

Le dernier contrôle, sur huit fenêtres, enchaîne le chargement seul (**2,306 ms**), Wo en nommant explicitement le même PDI (**2,383 ms** d'attente), puis la réémission immédiate du Wo avec la même poignée et les mêmes BO (**0,220 ms**). L'écart médian apparié est **2,163 ms**. Les CRC BF16 des deux Wo concordent. Les logits FP32 et les six sauvegardes complètes d'état concordent avec la référence. Le contexte reste le même pendant l'expérience. Cette preuve situe la pénalité de la transition dans l'activation effective de l'image par le chemin de commande. L'identité logique du PDI partagée par des poignées distinctes ne suffit pas à conserver la vitesse à chaud. La répartition interne du délai entre firmware et programmation des tuiles reste indéterminée.

## Comparaisons des corrections dans Olala

Le mode PDI seul prend **3,057 s** de préremplissage contre **3,194 s** pour son témoin. Une paire régresse de 65 ms et l'autre gagne 340 ms. Le décodage reste à environ 1,43 s. Les deux passages ne démontrent pas un gain reproductible.

Dans l'ABBA de la combinaison, le rendez-vous GGML, le worker passif et le contexte PDI sont activés ensemble. IRON garde la géométrie M512 et les réglages de référence. Les mêmes dix rangées de logits FP32 et six sauvegardes d'état restent exactes sur le contrôle causal indépendant.

| ABBA combiné, même GGUF BF16 et charge 512 + 32 | Préremplissage (s) | Décodage (s) | Total (s) | Débit (t/s) | Tokens/J SoC |
|---|---:|---:|---:|---:|---:|
| IRON HIGHEST M512 | 1,444 | 1,442 | 2,885 | 188,55 | 5,72 |
| Mixer M128 avec les deux corrections | 2,886 | 1,441 | 4,328 | 126,06 | 5,41 |

Conserver la coordination CPU comme option expérimentale. Le contexte PDI partagé est une preuve d'exécution et de diagnostic. Sa combinaison avec la coordination CPU reste à **1,443 s** d'IRON au préremplissage. L'approche à arbitrer pour Wo est une image commune avec placements compatibles, afin de garder simultanément résidents le calcul de projection et la récurrence.

## Reproduction

Le build expérimental s'effectue avec `python3 -B scripts/build-mamba-live.py`. Le script `scripts/mamba-live-job.sh` sérialise les essais. Les modes `--local-wait`, `--local-wait-budget`, `--local-wait-worker`, `--local-wait-quality passive`, `--local-wait-iron` et `--wo-context` reproduisent les premiers contrôles. Les journaux CPU sont sous `.work/mamba-live/runs/` dans v9awMesT, NZGD32AQ, xXuVqSuN, vL6XYal9 et LVozgSZZ. Les observations Wo et les sondes d'allocation sont dans Drea0k1a. Les échecs du chemin réel sont conservés dans QymLdF5U et yWjlP6RS. Les sorties de qualité sont comparées à `g6wQTBUQ/512-a`.

Pour le mode PDI, lier dans `.work/mamba-live/wo-pdis` les `main.pdi` de `.work/cache/npu/87acbccfd2430acaac719e56` et `.work/mamba-wave-pipeline/images/packed_w2.prj` sous les noms `projection.pdi` et `recurrence.pdi`. Le worker vérifie que chaque PDI provient du XCLBIN correspondant. Exécuter `--wo-pdi-quality`, `--wo-pdi` puis `--corrections-iron` et `--wo-pdi-quality combined`. Les preuves séparent la commande de chargement via `--wo-pdi-quality load-proof` et `--wo-pdi-quality load-proof-explicit`. Les journaux correspondants sont pecZB17R, DcG06MeU, OkerNBQq, 9Fn3FFjp, 9RJ8f1N6 et oaWVF3Q0.

**English summary.** Pairing a wait limited to the experimental GGML M128 node with passive OpenMP waiting in the private worker process saves 579 ms of prefill and preserves decode latency and numerical state. A single HRX context runs the original Olala images with bitwise parity. The image-load-only command still takes 2.306 ms and the first Wo waits 2.383 ms versus 0.220 ms on immediate reissue, so the shared-context variant does not remove the image transition cost. The combined configuration remains behind IRON HIGHEST.
