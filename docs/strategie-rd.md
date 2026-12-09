# Stratégie R&D Olala XDNA 2

Synthèse des campagnes des 7 et 8 décembre 2026, soumise à arbitrage.

Les seuils proposés ici documentent le premier arbitrage. Le cap actuel et les critères de progression figurent dans les [priorités de rendement XDNA 2](rendement-xdna2.md).

## Référence et marge de progression

| Charge sur Krackan | Débit CPU → hybride | Rendement SoC CPU → hybride | Qualité et statut |
|---|---:|---:|---|
| Safe2, 512 + 32 | 185,81–187,59 → 206,44–206,92 t/s | 5,21–5,43 → 6,12–6,13 tokens/J | Profil stable, projections NPU et génération CPU |
| Rafale serveur, même GGUF mixte | 198,78 → 208,49 t/s | 6,42 → 7,27 tokens/J | FastFlowLM M128 BFP16 natif, 12/16 complétions face au CPU, top-1 98,235 %, KLD 0,002541 |

La rafale serveur gagne déjà 4,9 % en débit et 13,2 % en rendement SoC. La pause P95 passe de 511 à 469 ms et le TTFT tardif de 4,519 à 4,164 s. Les parts GGML des produits d’experts groupés (19,8 %), du MoE fusionné (10,4 %), de la récurrence (14,9 %) et de la sortie mélangeur (10,1 %) portent sur le temps cumulé des opérateurs. Les budgets ci-dessous utilisent la durée de la rafale ou des mesures appariées. [État et journaux](../STATUS.md) · [Banc serveur](serveur-xdna2.md#banc-complet-cpu-et-fastflowlm-sur-le-même-gguf)

## Acquis des 7 et 8 décembre

- **Intégrés en expérimentation.** FastFlowLM M128 utilise les projections BFP16 natives vérifiées dans les ELF et conserve la récurrence et la génération sur CPU. Le GGUF mixte combine tête et montée d’experts Q8_0 avec descente BF16. Le remplacement de quatre descentes par le noyau CPU creux gagne 2,44 % en débit et 2,05 % en tokens/J à RSS égal et avec 32/32 complétions. Huit descentes apportent encore 1,44 % en débit et perdent 0,67 % en rendement face à quatre. Le profil à quatre descentes sert de contrôle expérimental secondaire. [Serveur et contrôles](serveur-xdna2.md)
- **Réutilisables.** Le préremplissage intégralement partagé atteint 3,19× le débit généré et 3,39× les tokens générés/J SoC avec quatre prompts identiques et 32/32 complétions. La copie d’état sur préfixe partiel a montré une économie de calcul, avec un accord de 10/16 à la frontière 512. Les scripts de partage et les captures de récurrence restent disponibles pour un contrôle ciblé. [Préremplissage partagé](serveur-xdna2.md#préremplissage-partagé-entre-branches)
- **Pistes suspendues.** La récurrence AIE à partition statique consomme 13,36 ms pour un budget de 4 ms après les balayages DMA, RMS, placement et tampons. Le décodeur NPU atteint 16,76 t/s face à 33,76 sur CPU. Le déport de la sortie mélangeur gagne 0,28 % en débit dans la paire de même forme, avec divergences. L’expert partagé dégrade le débit par contention, même lorsque la jointure est prête. Les experts routés M512 ont un plafond de +5,33 % sur 512 + 32 sous hypothèses favorables et le trafic adaptatif observé ne produit aucun dispatch utile M512. Les essais n-grammes globaux et les optimisations locales du scan creux sont clos. [Budgets BFP16](bfp16-fastflowlm.md#accumulateurs-et-projection-de-sortie-mamba-m128) · [Archives](history/status-2026-12-08.md)

## Seuil d’arbitrage

Sur des rafales à prompts distincts, viser au moins **+10 % de débit et +20 % de tokens/J SoC** face au CPU au même GGUF. Aux valeurs actuelles, cela représente 218,66 t/s et 7,704 tokens/J, soit environ 0,41 s et 5,6 % d’énergie à économiser par rafale face à l’hybride. Ces seuils sont proposés pour l’arbitrage. Le projet appréciera le rendement à partir des joules SoC mesurés. Un gain de temps produit un gain proportionnel de rendement si la puissance moyenne reste constante.

Pour les trois hypothèses, comparer CPU, hybride de référence et variante sur le même GGUF, les mêmes arrivées, sorties, six cœurs et réglages Ubuntu Balanced et NPU Default. Réutiliser le protocole ABBA/BAAB sur Krackan avec créneaux sérialisés et vérifier les dispatchs après échauffement. Utiliser des prompts indépendants et une rafale concurrente. La pause P95 et le TTFT tardif doivent rester au niveau du contrôle hybride apparié, actuellement 469 ms et 4,164 s. Vérifier les complétions gloutonnes, les logits à contexte forcé et la stabilité de l’état selon la piste. L’accord face au CPU doit au minimum préserver celui du contrôle hybride. [Protocole serveur](serveur-xdna2.md#banc-complet-cpu-et-fastflowlm-sur-le-même-gguf)

## Hypothèses classées

### 1. Ordonnancer les lots selon les échéances et la contention

Utiliser les échéances SSE et le temps exposé par forme de lot pour décider quand superposer une projection BFP16 et du travail CPU prêt. La trace des passages mixtes donne un plafond de +2,21 % en masquant toute l’attente HRX estimée, soit **+0,9 à +1,5 %** de débit pour 40 à 70 % de masquage avant contention. Une autre trace donne +2,0 à +3,6 % avec la même hypothèse sur 419 ms d’attente en 8,401 s. Le plafond de +8,60 % des passages mixtes suppose de masquer intégralement le second graphe. Les gains sont conditionnels au travail utile disponible et au ralentissement du MoE CPU. [Traces locales](serveur-xdna2.md#convergence-sur-le-modèle-complet) · [Sarathi-Serve](https://arxiv.org/html/2403.02310v3)

**Réussite.** Au moins +1 % de débit et +1 % de tokens/J face à l’hybride, reproduits avec trajectoires identiques et sans dégradation des délais. Employer des contrôles à forme fixée pour attribuer le recouvrement, puis laisser l’ordonnanceur adapter les lots dans le banc de service. **Abandon.** Moins de 1 % net après ralentissement CPU et attente ajoutée, gain énergétique absent ou pénalité P95/TTFT. Les masques fixes et les retards de décodage déjà testés servent de points de comparaison.

### 2. Restaurer des checkpoints exacts sur préfixes réutilisés

Restaurer ensemble l’état de toutes les couches Mamba et les caches KV, sous une clé qui couvre tokens, positions, GGUF, chemin numérique et formes de calcul. À frontière 512, l’essai précédent économisait environ 46 % de temps et de joules sur les rafales avec réutilisation, avec seulement 10/16 complétions concordantes. Avec 20 % de rafales comparables et des coûts de référence similaires, l’enveloppe brute est d’environ **+10 % en débit et en tokens/J** avant restauration, stockage et évictions. Le potentiel est nul sur des prompts distincts. [Mesures locales](serveur-xdna2.md#préremplissage-partagé-entre-branches) · [Marconi](https://openreview.net/pdf/347b552109a3c9bf421cac54990ef29950485e8c) · [Sparse Prefix Caching](https://arxiv.org/abs/2605.05219)

**Réussite.** Croiser copie et réévaluation avec géométrie des lots fixée puis variable. Exiger l’égalité de l’état et des logits à géométrie identique, 16/16 complétions sur le cas historique et confirmation sur des prompts indépendants. À taux de réutilisation fixé, demander au moins +5 % en débit et en tokens/J face à l’hybride sans cache, sans régression sur les rafales sans hit. Comparer ensuite au CPU muni du même cache pour attribuer tout avantage à XDNA 2. **Abandon.** Divergence à forme fixée, coût de restauration ou taux de réutilisation qui efface le gain, ou avantage matériel absent dans la comparaison à cache égal. Le dernier cas limite la piste à une optimisation de service.

### 3. Prêter le tampon BF16 de sortie au graphe GGML

Réutiliser le consommateur BF16 row-major et lui prêter une vue du tampon HRX mappé. Le prototype copie encore 1,966 Mo de données par projection M128, soit 3,93 Mo logiques en lecture et écriture. À 30–62 Go/s effectifs supposés, si cette copie est entièrement exposée, cela représente 22 à 46 ms par rafale à environ 348 projections, soit **+0,25 à +0,52 % de débit** avant surcoûts. Le gain énergétique reste à mesurer. La synchronisation, l’invalidation et la durée de vie de la vue jusqu’au dernier lecteur GGML doivent être garanties lorsque les soumissions se succèdent. [Frontière row-major](serveur-xdna2.md) · [Copie actuelle](../src/native_hrx.cpp#L655) · [Contrat FastFlow](https://rocm.github.io/FastFlow-SDK/contracts/runtime-cli-json/)

**Réussite.** Le contrôle row-major avec copie doit exposer au moins 0,1 ms par projection sur la charge cible avant d’engager l’intégration. Exiger ensuite au moins +0,5 % de débit et de tokens/J face à ce contrôle, avec sorties identiques et sans hausse sensible du RSS. **Abandon.** Copie déjà masquée, surcoût d’invalidation ou de rétention qui absorbe le gain, ou réutilisation du tampon avant le dernier lecteur.

## Décision proposée

Arbitrer d’abord l’ordonnanceur sur la base des traces existantes. Réserver les checkpoints aux charges présentant des préfixes réellement réutilisés et différer le prêt de tampon jusqu’à ce que le coût exposé de la copie justifie l’intégration. L’orchestration seule offre une marge contributive en dessous de l’objectif combiné. La preuve d’un gain significatif face au CPU viendra d’une comparaison complète à qualité et charge appariées.

Le GEMM causal intra-bloc Mamba avec état FP32 inter-blocs existe déjà. Même en éliminant intégralement le coût de la récurrence, les composantes transport, préparation Q/K et hôte de la partition actuelle totalisent 7,93 ms pour un budget de 4 ms. Un scan inter-blocs seul ne rouvre donc pas cette voie. La revue a utilisé le MCP AMD Ryzen AI pour consulter les capacités IRON de groupement des DMA et les 64 Kio par tuile AIE2P. Ces capacités documentées demandent une vérification sur FastFlow SDK 0.1.0 avant toute dépendance à l’exécution asynchrone. [Prototypes Mamba](budget-aie2p-olala.md#décision-sur-la-récurrence-par-partition-statique) · [IRON RuntimeTasks](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-2/section-2d/RuntimeTasks/) · [Mémoire des tuiles](https://xilinx.github.io/mlir-aie/dev/programming_guide/core_data_memory/)
