# Préremplissage causal CPU/NPU sur Krackan

Ce document conserve le premier rejeu à oracle NumPy. Le [contrôle natif GGML](methodologie-bancs-natifs.md#contrôle-causal-avec-le-noyau-dolala) remplace ses chronométrages pour statuer sur le coût hôte.

## Hypothèse et protocole

Deux fragments contigus de 128 tokens d'un même prompt ont déjà à disposition leur entrée de projection pour la couche Mamba 0. La projection du second fragment peut avancer pendant la récurrence CPU du premier. Le second fragment ne peut consommer sa projection qu'après la publication par le premier de l'état FP32, de la clé, de la valeur et de la phase de rotation portées. Aux couches d'attention, un pipeline complet doit également garantir la disponibilité du KV par séquence et par couche.

Le témoin sériel et la variante causale réutilisent la même image FastFlowLM M128 et les mêmes poids BFP16, activations, BO et coefficients du GGUF Olala. Les deux exécutent deux projections et deux récurrences. Seule la position de la seconde soumission change. Les principes de HeteroMosaic fixent l'ordre des dépendances. Les panneaux empaquetés dans l'ordre de consommation restent ceux de FastFlowLM, dans la continuité de FastTPS. Le diagnostic préserve la projection EBS8. Sa réserve MemTile reste disponible pour un futur consommateur local.

Le rejeu isole une seule frontière de la couche 0. Les activations capturées rendent les deux projections disponibles dès le début. L'oracle NumPy rejoue les équations de récurrence avec les coefficients d'Olala. Ses temps CPU diffèrent de ceux du chemin GGML à six cœurs. La comparaison des états et sorties vérifie l'ordonnancement local. Un graphe complet doit rendre la prochaine activation disponible à partir de la couche précédente et préserver les barrières de publication du cache.

Le critère local d'avancement est une réduction appariée de l'intervalle de production de la seconde sortie, accompagnée d'un flux en vol au début du travail CPU, avec projections, lectures et états identiques. Le critère d'intégration impose un gain sur le chemin critique après frais de réordonnancement. La cible de rendement NPU reste distincte. Sans changement de projection ou de résidence, le gain plausible vient de l'attente masquée. Au maximum, 29 fenêtres de 578 µs par nouveau fragment représentent 16,8 ms par fragment sur le profil historique, sous l'hypothèse extrême que toutes les fenêtres et leurs entrées sont disponibles. Cela représente environ 3,9 % de débit de phase pour la trace à 446,5 ms, avant les coûts de l'ordonnanceur. [Profil et budget existants](serveur-xdna2.md#budget-du-chemin-critique-sur-olala-complet)

## Mesures et portée

Krackan, Ubuntu Balanced et NPU Default avant et après. Huit blocs ABBA après l'échauffement, soit 16 replays par mode et 64 dispatchs chronométrés. Même image M128 FastFlowLM (`59c19bda…`), même transaction (`8111a535…`), mêmes poids résidents dans le BO (`d869a54d…`). Une seule projection est en vol à la fois, avec A et C distincts entre fragments. L'entrée recouvre les positions 0 à 255 de la capture Olala WikiText-2 M512 de la couche 0.

| Mesure locale, médiane | Série | Pipeline |
| --- | ---: | ---: |
| Projection et récurrence des deux fragments | 100,819 ms | 99,944 ms |
| Attente HRX à la collecte de la seconde projection | 484,86 µs | 1,45 µs |
| Collecte de la seconde projection, invalidation comprise | 510,94 µs | 24,74 µs |
| Récurrence CPU du premier fragment | 49,655 ms | 49,753 ms |

Six des huit blocs favorisent le pipeline. La médiane des différences appariées par bloc économise 0,614 ms. Deux blocs régressent de 3,405 et 2,328 ms. Le travail hôte est assez long et variable pour masquer ou dépasser le différentiel de la soumission. Les deux sondes HRX sont propres au mode pipeline et leur temps est inclus. Le bloc ABBA de la seconde campagne confirme le résultat des sondes dans les deux passages causaux. Le temps global passe de 98,437 à 98,764 ms dans ce bloc, ce qui ne reproduit pas le gain mural de la première série.

La deuxième projection est signalée en vol juste avant R0 et complète juste après dans 16 replays sur 16. Cela confirme le recouvrement au niveau du stream et l'attente masquée à la jointure. Les sondes bornent l'achèvement entre leurs deux appels. La durée d'activité simultanée des MAC/DMA et du CPU reste indéterminée. Les chronos de R0 ne permettent pas d'attribuer un effet à la contention DDR. Les 15,63 Mo par projection sont un volume logique minimal et l'image reste identique entre modes.

Dans le témoin sériel, la seconde projection produit 2,888 milliards d'opérations utiles en 587,62 µs de la fin de la préparation de A au résultat hôte, soit **4,91 TFLOPS utiles** sur ce périmètre, environ 16,7 % du repère analytique de 29,49 TFLOPS. Le pipeline masque l'attente hôte sans démontrer une hausse du rendement intrinsèque du NPU. La collecte tardive dans le pipeline empêche de dériver un temps de service apparié. Les profils stables et les allocations EBS8 sont préservés.

Les douze tableaux comparés concordent bit à bit entre les deux ordres, y compris les états intermédiaires et terminaux. Un second contrôle compare les lectures de la chaîne BFP16/NumPy aux lectures GGML de la même couche et du même prompt. L'erreur L2 relative est de **0,344 %** sur 256 tokens et 48 têtes. Avec la projection CPU FP32 et l'oracle, le contrôle indépendant sur 16 tokens donne 0,0354 %. Ces deux écarts décrivent des périmètres et précisions différents. Ils ne mesurent ni les logits ni la qualité d'Olala complet.

## Décision

Le Validateur confirme le masquage de l'attente HRX et l'invariance de l'ordre sur la couche isolée. Conserver cette brique et différer l'intégration du réordonnancement seul. Refaire la mesure sur Olala complet nécessite d'exposer des étages inter-couches et leur mémoire causale dans le graphe. Les fragments sont aujourd'hui exécutés chacun sur toutes les couches, et leur graphe et leur application d'état sont couplés. Les traces actuelles ne démontrent pas que la projection suivante serait prête assez souvent dans le modèle complet. Dans la borne par couche sur deux prompts de six M128, 290 projections seraient éligibles, soit 167,6 ms au maximum à 578 µs chacune et +1,8 % sur la rafale historique de 9,317 s, avant contention et coûts d'intégration. Ce plafond concerne le masquage seul.

Réutiliser le témoin causal si une chaîne native projection → consommateur local élimine aussi un transfert DDR, une conversion ou une synchronisation et expose la disponibilité des entrées au niveau couche. L'évaluation du débit, des tokens/J, du TTFT, des pauses et des logits sur Olala complet, ainsi que l'attribution de la contention DDR, restent ouvertes. Ces mesures nécessitent un chemin complet apparié. Différer l'iGPU.

## Reproduction

```bash
python3 -B scripts/build-causal-prefill-native.py --historical
taskset -c 0-5 bash scripts/causal-prefill-job.sh \
  --bundle .work/results/bf16-boundary.k9sofr3A/shared \
  --capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf \
  --native-library .work/causal-prefill-native/libcausal-prefill.so \
  --cpus 0 1 2 3 4 5 --repeats 20
```

Cette commande reproduit le chemin natif actuel. Les rapports historiques NumPy restent archivés. Ajouter `--ggml-readout .work/results/flm-shared-expert/routes-m512/m_00_06_kernel_out.bin` avec `--repeats 1` pour contrôler la lecture face à la capture GGML. Rapports locaux sous `.work/results/causal-prefill.MsZ4qJnZ/` et `.work/results/causal-prefill.gVKzp2Kg/`. Le lanceur réutilise le verrou des bancs matériels et archive les profils.

**English summary.** A paired one-layer replay on Krackan advances the second M128 BFP16 projection while the CPU recurrence oracle consumes the first. Host wait drops from 485 to 1.5 µs at the join and the replay preserves bit-exact results and carried state across schedules. The wall time difference is small and sensitive to CPU variation. Full-model integration remains open pending an execution path that makes the next layer input available and reduces exposed data movement.
