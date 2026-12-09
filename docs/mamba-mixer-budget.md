# Budget temporel du mixer Mamba dans Olala

Le mixer intégré reste derrière `OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER`. Les contrôles utilisent Krackan, le même Olala v1.0-mini-7A1B BF16 et les cœurs physiques 0 à 5. La correction FP32 des 32 angles et 48 pas et l'amorçage Wo par couche sont conservés. Les mesures de ce diagnostic portent sur le temps mural hôte et sur les commandes HRX. Les objectifs de rendement 60–70 %, 30–35 TOPS INT8 et 17,7–20,6 TFLOPS BFP16 gardent leur périmètre de recherche. [Intégration et validation numérique](mamba-mixer-integration.md#raccordement-expérimental-dans-olala-complet)

## Le surcoût historique

Les marqueurs de `llama-bench` scindent le travail 512 + 32. Les durées ci-dessous sont les moyennes des durées par passage. Les témoins historiques ont été acquis avant le dernier rejeu du candidat.

| Profil historique | Préremplissage (s) | Décodage (s) | Total (s) |
|---|---:|---:|---:|
| IRON HIGHEST M512 | 1,448 | 1,438 | 2,887 |
| GGML six cœurs M512 | 1,596 | 1,470 | 3,065 |
| GGML six cœurs, quatre M128 | 1,824 | 1,442 | 3,266 |
| Mixer intégré, quatre M128 | 3,016 | 1,435 | 4,451 |

Le différentiel combiné de **1,564 s** se concentre dans le préremplissage (**+1,567 s**, puis **−3 ms** en décodage). À géométrie M128 identique, le mixer ajoute **1,192 s** au CPU. La fragmentation du prompt de 512 tokens coûte **0,228 s** au CPU. Le CPU M512 coûte **0,147 s** de plus qu'IRON M512. Les trois différences ferment le budget historique sans attribuer à la forme ce qui relève du mixer intégré.

## Mesure instrumentée du chemin critique

Un préremplissage pur de 512 tokens est profilé après chauffe. Le contrôle IRON M128 exécute les 29 projections sur chacun des quatre microbatches. Les temps de nœuds GGML incluent leur barrière de fin. Les deux passages instrumentés du mixer donnent 3 345,6 et 3 053,4 ms. Les chiffres suivants utilisent leur moyenne et les quatre bras de contrôle de la même campagne. Le différentiel instrumenté de 1 715,2 ms est propre à cette série.

| Profil instrumenté | Temps mural (ms) | Nœuds Wi, récurrence, Wo ou mixer intégré (ms) | Reste du chemin (ms) |
|---|---:|---:|---:|
| IRON HIGHEST M512 | 1 484,3 | 592,6 | 891,7 |
| IRON HIGHEST, quatre M128 | 1 656,7 | 599,4 | 1 057,3 |
| GGML six cœurs M512 | 1 550,5 | 650,9 | 899,6 |
| GGML six cœurs, quatre M128 | 1 749,5 | 673,6 | 1 075,9 |
| Mixer intégré, quatre M128 | 3 199,5 | 1 597,4 | 1 602,1 |
| Mixer, attente OpenMP passive côté GGML | 2 481,8 | 1 171,2 | 1 310,6 |

Dans cette campagne, la perte face à IRON M512 se décompose en **172,4 ms** pour la forme IRON M512 → quatre M128, **998,0 ms** dans le nœud Mamba à forme identique et **544,8 ms** ailleurs dans le graphe. Le premier terme contient 6,8 ms de différence sur la somme Wi, récurrence et Wo. Les deux GEMM d'experts routés totalisent 361,3 ms en IRON M512 et 512,5 ms en IRON M128. À M128, les nœuds `post_mixer`, `moe_inp_latent` et `moe_router_logits` totalisent 53,8 ms sous IRON et 429,7 ms en moyenne sous le mixer. Leur temps englobe les barrières et reflète aussi la charge et la disponibilité des threads.

Le tableau ci-dessous ferme le budget des **116 nœuds Mamba** du mixer et exclut le reste du graphe. Les temps sont les moyennes des totaux des deux passages par défaut et chaque ligne s'ajoute à la suivante.

| Poste exposé du mixer M128 | Sur 512 (ms) | Par appel (ms) |
|---|---:|---:|
| Staging et conversion de l'activation en BF16 | 9,2 | 0,079 |
| Import S/K/V/phase | 33,5 | 0,289 |
| Wi, publication et lecture du résultat incluses | 217,6 | 1,876 |
| Attente de la reprojection FP32 sélective | 0,7 | 0,006 |
| Attente de la préparation privée | 192,7 | 1,662 |
| Récurrence, trois commandes et leur maintenance BO | 574,6 | 4,953 |
| Invalidation finale des sorties de récurrence | 4,4 | 0,038 |
| Empaquetage du readout | 15,9 | 0,137 |
| Wo, publication, commande, synchronisation et invalidation | 283,0 | 2,440 |
| Export S/K/V/phase et élargissement de la sortie | 56,5 | 0,487 |
| Résidus dans le pipeline et le service | 63,4 | 0,546 |
| Contrôle des requêtes et CRC côté worker | 49,7 | 0,429 |
| Résidu de l'aller-retour socket et ordonnancement des processus | 69,0 | 0,594 |
| Copies de la boîte de transfert côté GGML | 17,6 | 0,151 |
| Résidu du nœud GGML, barrière et chronométrage compris | 9,5 | 0,082 |
| **Total des nœuds de mixer** | **1 597,4** | **13,770** |

Les sous-mesures de Wi et de la récurrence dans HRX sont de **168,6 et 496,7 ms** au périmètre enregistrement et synchronisation. Les 283,0 ms de Wo incluent 279,4 ms de synchronisation, environ 1,9 ms de publication, 1,0 ms d'enregistrement et 0,8 ms d'invalidation. Ces intervalles se trouvent déjà dans le tableau. La préparation privée cumule 263,5 ms de temps mural sur le producteur, hors 2,5 ms de préparation commune. Elle en recouvre 128,5 ms avec les commandes de récurrence. L'attente exposée, mesurée séparément sur le fil consommateur, est de 192,7 ms dont 187,8 ms avant le premier groupe. Le temps cumulé du producteur, le recouvrement et l'attente exposée se chevauchent. La projection sélective prend environ 20,3 ms sur son fil et seulement 0,7 ms exposées.

Chaque M128/couche répète cinq commandes synchrones et importe puis exporte l'état. Les 116 nœuds représentent **580 commandes**, **232 frontières entre l'image de projection et celle de récurrence** et **556 Mio** copiés logiquement dans la boîte hôte. Wi et Wo partagent un XCLBIN avec des transactions et exécutables distincts. La maintenance générique HRX de Wi et de la récurrence balaie aussi les plages des poids et des sorties sans distinction de direction. Les plages calculées à partir des BO totalisent environ 4,51 Gio de demandes de publication sur 116 appels. Ces volumes logiques ne mesurent pas la DDR. Les temps agrégés HRX englobent planification, exécution et synchronisation. L'activité des unités AIE2P reste hors de ce périmètre.

## Disponibilité des fenêtres, Wo et reprises GGML

Le rejeu historique en quatre cœurs disposait des trois activations à l'avance. Il groupait Wi, anticipait la préparation de la fenêtre suivante et soumettait les trois Wo en une chaîne. Le test sériel actuel rejoue quatre fenêtres réelles par couche. Il termine Wo et republie S/K/V/phase avant d'admettre l'activation suivante. Il utilise exactement le service hybride du moteur, sans la boîte IPC ni le reste du graphe. GGML utilise six cœurs et l'hybride conserve ses quatre cœurs. ABBA, sept lots mesurés par passage et par couche, après deux lots de chauffe.

| Couche | GGML six cœurs, quatre M128 (ms) | CPU/NPU sériel, quatre M128 (ms) | Surcoût (ms) |
|---|---:|---:|---:|
| 0 | 28,610 | 36,727 | 8,117 |
| 17 | 29,592 | 36,177 | 6,585 |
| 35 | 28,969 | 35,931 | 6,962 |

Le mixer hybride passe de **5,26–5,34 ms par M128** dans les anciens rejeux groupés à **8,98–9,18 ms** à cadence sérielle. La comparaison normalisée inclut aussi le passage de trois à quatre fenêtres, un cœur pour la projection sélective au lieu de quatre et la publication d'état. Elle chiffre l'écart de périmètre. Le nouveau témoin six cœurs est à **7,15–7,40 ms par M128**. Le service dans Olala est à **12,51 ms par M128** en moyenne instrumentée par défaut, contre **9,44 ms** en attente passive. Le rejeu sériel suffit déjà à inverser le classement et le moteur amplifie ensuite l'écart.

Sur sept paires couche 17, relecture Wo identique sur les mêmes BO après la récurrence puis immédiatement après Wo. Les CRC BF16 concordent. Les synchronisations médianes sont **2,392 ms** après la récurrence et **0,223 ms** après Wo, soit **2,169 ms** par paire. Si l'écart se répète 116 fois, il représente **252 ms** déjà inclus dans le poste Wo. Le groupage par trois amortirait deux de ces écarts sur trois, soit environ 168 ms sur le même nombre de fenêtres, sous l'hypothèse de disponibilité. La première commande de récurrence après Wi prend 2,54 ms en moyenne HRX, contre 0,98 et 0,76 pour les groupes suivants. Les groupes utilisent des BO et des têtes différents. Cette asymétrie ne permet pas de mesurer un coût pur de reconfiguration. La comparaison Wo caractérise la pénalité observable de l'enchaînement. Elle inclut les possibles effets du runtime et du pilote.

L'amorçage neutre coûte **12,8–13,8 ms** cumulés sur 29 couches au premier usage. Il est inclus dans **515–606 ms** de construction paresseuse des plans et BO, effectuée pendant la chauffe du banc. Le premier Wo productif après la récurrence est une autre commande et se répète à chaque M128. Au préremplissage continu, les 116 demandes sont 29 départs et 87 continuités avec CRC. Le décodage GGML suit le prompt. Un test dédié sur deux séquences intercalées de 516 tokens, à chaud, donne 58 départs et 174 reprises après GGML. L'import S/K/V/phase médian vaut **289,2 µs** au départ et **289,7 µs** à la reprise. La conversion utilise le même code. Le contrôle saute le CRC d'entrée quand une position GGML a rompu la continuité M128. Les huit tokens décodés totalisent 360,6 ms dans cette charge diagnostique spécifique.

## Défaut d'intégration confirmé par la politique d'attente

La bibliothèque GGML de référence est construite avec OpenMP. Pendant le nœud custom à un seul fil, les autres fils de l'équipe attendent sa barrière. Le service HRX et le producteur privé s'exécutent sur des cœurs également utilisés par cette équipe. Passer uniquement le processus GGML en `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0` réduit le temps du nœud de **410–442 ms** dans le profilage. Le Wi mural diminue de **102–130 ms** et l'attente du premier groupe de **134–144 ms**. La synchronisation Wo varie de moins de 0,22 ms sur le préremplissage entier. Les écarts hors du mixer varient davantage et incluent les barrières des opérations GGML.

Le contrôle ABBA sans instrumentation conserve le même worker et les mêmes entrées 512 + 32. La moyenne de préremplissage passe de **3,153 à 2,502 s**, soit **0,650 s récupérée**. Les deux comparaisons adjacentes donnent **0,378 et 0,923 s**. Le décodage ajoute en moyenne **74 ms**. Le total passe de **4,586 à 4,010 s** et le rendement SoC de **4,72 à 5,49 tokens/J**. La politique modifie toutes les barrières du processus GGML. Ce diagnostic démontre la sensibilité de la chaîne intégrée à la politique d'attente et situe la perte dominante dans sa coordination CPU. Le coût d'ordonnancement de chaque nœud reste indéterminé.

Même avec l'attente passive, la préfill dépasse le témoin historique IRON M512 d'environ **1,05 s**. Les données soutiennent deux axes à arbitrer. Le premier est la jonction GGML avec mise en sommeil ou découplage local, sans changement global du décodage. Le second est la réduction des passages synchrones entre exécutables, avec un budget qui inclut la disponibilité réelle des activations et le coût complet du graphe par M128. La fragmentation frappe surtout les experts CPU. Le maintien derrière l'option expérimentale conserve le banc causal pendant cet arbitrage.

## Reproduction et journaux

Compiler le hook isolé avec `python3 -B scripts/build-mamba-live.py` en dehors des mesures. Les modes `--budget`, `--wait-policy` et `--budget-resume` de `scripts/mamba-live-job.sh` prennent le verrou `.work/results/decode-state.lock`. Pour le rejeu, réutiliser les arguments modèle et bibliothèques du worker et lancer `scripts/mamba-live-budget-replay.py` sous le même verrou, avec `--capture-root .work/results/flm-shared-expert/routes-m512`. Les traces C++ identifient le même triplet couche, rangée source et position que les traces du worker. Pour le budget chaud, utiliser les 116 derniers appels de chaque passage de profilage, ou les 232 derniers pour les deux séquences intercalées. Le résidu du socket se calcule en retirant de l'attente C++ le service et les intervalles pré et post-service côté worker.

Journaux locaux `.work/mamba-live/runs/XDBRt8jy` pour le graphe, les chronogrammes et le rejeu `replay.jsonl`, `5GfSfDSy` pour le contrôle ABBA sans profilage et `WW91sdhL` pour les reprises GGML. Les références du travail combiné sont `mUXqcOoN` et `wf6oezGH`.

**English summary.** The previous 1.564 s end-to-end gap is a 1.567 s prefill loss offset by 3 ms of decode. Splitting the full prompt into four M128 batches also slows routed experts. The serial standalone mixer loses to six-core GGML on all three Olala layers. The full graph magnifies the loss through thread coordination. Passive OpenMP waiting in the GGML process saves 0.650 s of prefill in a fresh ABBA series. Wo synchronization remains insensitive to that control and costs about 2.17 ms extra in the paired post-recurrence comparison. The integration remains opt-in.
