# Radeon 840M et Olala sur Krackan

La Radeon 840M expose la cible HIP `gfx1152` et le périphérique Vulkan `RADV KRACKAN1`. Les deux backends analysés chargent les poids du même GGUF. Le placement, la disponibilité des bibliothèques et la qualité numérique sont vérifiés séparément.

## Chemins d’exécution examinés

| Projet et révision | Implémentation | Application à Olala sur la Radeon 840M |
|---|---|---|
| [olala-amd `4c5348b`](https://github.com/maccappuccino/olala-amd/tree/4c5348b71b85b2a3ada3b915d45c060bd8b769ae) | Port HIP des opérations CUDA, chemins à activations larges, indexation directe des experts et GEMV Q8_0 à échelles FP32 pour un token. HIP Graphs est évalué indépendamment du chemin INT8. | Le GEMV expérimental vérifie explicitement `gfx1201`, RDNA4 et wave32. Sur `gfx1152`, son activation n’exécute pas ce noyau. Tester le chemin HIP générique et conserver les échelles FP32 pour les activations de grande amplitude. |
| [olala-ovh-amd-vulkan `208ffdd`](https://github.com/kiki67100/olala-ovh-amd-vulkan/tree/208ffddc9db483b64475d0ac90c4059e56b9aead) | Mamba-3 MIMO et rotation géodésique en GLSL, état FP32 en registres, 256 threads par tête et séquence. Le modèle expose les experts au backend par `MUL_MAT_ID`, sans port du nœud monolithique `OLALA_MOE`. Le marqueur de précision protège la plage des activations. | Le fork OVH de référence contient déjà des shaders Mamba et géodésique, ainsi qu’une protection de précision. Son Mamba spécialise rang et dimensions, replie les quatre contractions de sortie en une et garde l’état en registres pour les séquences éligibles de plusieurs tokens. Comparer les deux moteurs complets avant toute reprise. |
| [xdna-engine `6005ff7`](https://github.com/atassis/xdna-engine/tree/6005ff799e85686b60ea8cea35578bf11c837c9a) | Arènes fixes, programmes spécialisés et données temporaires conservées dans des tuiles ou entre des opérations chaînées. | Les mêmes principes favorisent un bloc MoE résident côté iGPU et un minimum de frontières CPU/iGPU/NPU. Les kernels et les arènes XRT sont propres à XDNA. [Analyse détaillée](xdna-engine.md) |
| [FastFlowLM `f2122e3`](https://github.com/ROCm/FastFlowLM/tree/f2122e352775a3f995d644dcac3e6fc028586bcf) | Moteurs spécialisés, poids Q4NX et interface d’état hybride séparant l’état récurrent fixe du cache d’attention à longueur variable. Les stratégies de résidence opèrent aussi à l’échelle de modèles ou de requêtes. | Une interface de sauvegarde/restauration permettrait d’évaluer un passage NPU vers Radeon entre phases. Olala exige son propre format d’état FP32 et de cache. Le Q4NX n’est pas le format des experts Q8_0/Q6_K du GGUF testé. |
| [MLIR-AIE](https://xilinx.github.io/mlir-aie/latest/) | ObjectFIFO, descripteurs DMA et distribution via les Memory Tiles. Le runtime HRX embarque ou chaîne des transactions. | Utiliser la diffusion des vecteurs K/Q et le chaînage AIE pour les tranches Mamba. Le compilateur produit les programmes NPU du projet et ne compile pas les shaders Radeon. |
| [IRON `de1a549`](https://github.com/amd/IRON/tree/de1a5497c290df8cfa6acc1ecb123482ed391e1e) | Le port FastFlowLM décompresse Q4NX vers BFP16 côté tuile et partage une configuration AIE entre plusieurs formes via les descripteurs. Des opérateurs Gemma 4 combinent les sous-graphes dans un flux. | Garder les matrices d’experts compactes, regrouper les tokens par expert et consommer immédiatement les intermédiaires. Le format BFP16 communique par blocs à exposant partagé. Une adaptation à Olala exige une comparaison de logits et du routage face au GGUF de référence. |

Le port HIP distingue aussi un chemin Mamba par chunks en trois phases. Il calcule la contribution de chaque chunk, propage l’état entre chunks, puis recalcule les sorties avec le bon état entrant. Les variantes HIP de la première et de la troisième phase répartissent les lignes d’état et adaptent le bloc à la taille de wave. Le chemin VGPR activable par `OLALA_HIP_M3_PREFILL_VGPR=1` spécialise les dimensions d’Olala 128 × 64 de rang 4. Cette décomposition est réutilisable comme principe sur AIE pour plusieurs positions déjà disponibles. Elle ajoute du calcul et des frontières entre phases dont le coût doit être mesuré, notamment si l’on remplace le préremplissage NPU actuel.

Les deux forks Olala sont sous MIT. Les scripts de ce dépôt utilisent leurs binaires construits localement. FastFlowLM distingue le code MIT et les binaires de noyaux redistribuables sans modification selon sa licence binaire. Les fichiers IRON et MLIR-AIE portent leurs notices propres, notamment Apache-2.0. Les détails d’xdna-engine sont dans [l’étude existante](xdna-engine.md). Aucun shader ou binaire tiers n’a été intégré au dépôt Olala XDNA2.

## Répartition évaluée

Le chemin par couches entières du benchmark précédent répartit les couches du modèle entre CPU et Radeon et laisse au NPU les projections des couches Mamba placées sur CPU. Le placement ciblé assigne `ffn_up_exps.weight` et `ffn_down_exps.weight` au buffer Vulkan, avec le graphe MoE portable. L’ordonnanceur place les deux produits indexés et le ReLU² intermédiaire sur Radeon. L’état récurrent reste dans le graphe CPU. Le préremplissage peut ainsi encore déporter les projections des 29 couches Mamba sur le NPU. Cette configuration conserve une frontière pour l’entrée des experts et une autre pour leur sortie, répétées par couche.

La variante tête de sortie ne transfère qu’à la fin du graphe. Elle garde le routage et les états avec le CPU et les projections de préremplissage avec le NPU. Le retour des logits vers le CPU est inclus dans la charge d’inférence. Une bascule complète par phase demanderait un test de reprise du cache Mamba et du cache d’attention. L’alternative multi-requêtes maintiendrait un contexte par moteur avec une admission mesurée pour limiter la contention en mémoire partagée.

## Validation du port Vulkan communautaire

Les 10 cas `MAMBA3_MIMO` de `test-backend-ops` passent sur Vulkan0. Sur deux blocs WikiText-2 de 512 tokens, le port communautaire donne une perplexité de 10,8863 contre 10,8210 avec son contrôle CPU. La divergence KL moyenne est de 0,00246 et l’accord du token classé premier de 98,63 %. Cela valide le calcul par lots sur cet échantillon.

Le préremplissage du modèle complet donne 27,01 tokens/s lors de la première série. Le même processus n’a produit aucun résultat de génération de 32 tokens avant son arrêt après quatre minutes. La documentation du port rapporte ses gains sur RX 6600 sous Windows. Les résultats Krackan ci-dessus utilisent RADV sous Linux. Il faut distinguer la parité numérique de Mamba par lots, le débit de préremplissage et l’aptitude au décodage interactif. [Implémentation communautaire](https://github.com/kiki67100/olala-ovh-amd-vulkan/tree/208ffddc9db483b64475d0ac90c4059e56b9aead)

## Mesures Olala complet

Même GGUF Q8_0 safe2, Ubuntu 26.04, RADV 26.2.4, six threads hôte, deux répétitions par profil. Le débit combiné inclut les 512 tokens de prompt et les 32 tokens générés.

| Profil | Prompt 512 | Génération 32 | Prompt 512 + génération 32 |
|---|---:|---:|---:|
| CPU OVH | 274,48 t/s | 33,87 t/s | 188,66 t/s |
| Préremplissage XDNA 2, décodage CPU | 303,98 t/s | 33,71 t/s | 208,43 t/s |
| Vulkan OVH intégral | 204,21 t/s | 32,92 t/s | 146,62 t/s |
| CPU avec graphe MoE portable | 274,86 t/s | 32,28 t/s | 184,94 t/s |
| CPU avec projections des experts routés sur Vulkan | 172,23 t/s | 25,47 t/s | 126,64 t/s |
| Préremplissage XDNA 2 et projections des experts routés sur Vulkan | 244,54 t/s | 26,31 t/s | 164,76 t/s |

Le profil NPU stable gagne 10,7 % sur le prompt et 10,5 % sur la charge combinée. Chacun des deux profils HRX termine 174 dispatchs pour les deux types de charge qui contiennent un prompt, échauffement inclus. La trace confirme `MUL_MAT_ID` et ReLU² sur Vulkan, la récurrence Mamba sur CPU et les projections de préremplissage sur XDNA 2. Le placement des experts est fonctionnel et reste moins rapide que le profil NPU avec MoE CPU. Les chiffres sont tirés de `.work/results/radeon.p9uVSbG1/`.

Une série distincte de trois répétitions place explicitement `output.weight` sur Vulkan. Le contrôle NPU + CPU donne 33,31 t/s en génération seule et 209,35 t/s en combiné. La variante donne 30,36 et 78,17 t/s, avec 116 dispatchs NPU dans chaque profil. La trace montre que le déport opportuniste du planificateur place également d’autres opérations sur Vulkan, même lorsque la seule règle de placement des poids vise la tête de sortie. Le résultat mesure cette configuration du graphe. Il ne chiffre pas le seul coût de la tête.

## Coût des frontières CPU/Radeon

L'instrumentation locale de `ggml-base` compte les segments, les copies demandées par le planificateur et le temps passé dans ses appels de synchronisation. Une exécution de diagnostic sur 512 tokens suivis de 2 tokens donne les résultats suivants.

| Placement | Segments du prompt | Copies du prompt | Segments par token généré | Copies par token généré |
|---|---:|---:|---:|---:|
| CPU + NPU | 1 | 0 | 1 | 0 |
| Tête Vulkan, déport opportuniste désactivé | 2 | 2 | 2 | 2 |
| Experts Vulkan, déport opportuniste désactivé | 73 | 144 | 73 | 144 |
| Experts Vulkan, déport opportuniste actif | 494 | 604 | 94 | 179 |

Les volumes logiques cumulés du prompt sont de 3,00 Mio pour la tête, 72,39 Mio pour les experts et 1 216,20 Mio pour les experts avec déport opportuniste. Ces compteurs décrivent les copies demandées au planificateur. Ils excluent notamment la lecture finale des logits par le moteur et ne mesurent pas le trafic physique de la mémoire UMA. Données locales dans `.work/results/radeon-sched.wk86SOYA/`.

Une série de quatre répétitions par profil sur 512 + 32 tokens donne 206,02 t/s pour la tête seule avec préremplissage NPU, 206,18 à 208,38 t/s pour les deux contrôles NPU, et 171,98 à 172,33 t/s pour le placement des experts avec préremplissage NPU. La télémétrie `amdgpu` indique respectivement 0,172, 0,162 et 0,200 J/token sur ces fenêtres. Le capteur ne couvre pas l'énergie à la prise. Les traces et mesures figurent dans `.work/results/radeon-soc.8NHcqS2P/`.

Pour deux processus indépendants, une série sur douze prompts de 512 tokens mesure 192,00 ± 9,78 t/s pour Vulkan seul et 191,44 ± 9,67 t/s lors de l'essai avec préremplissage HRX concurrent. Le processus HRX seul atteint 238,84 t/s à quatre threads. Les artefacts de cette série permettent de comparer le débit Vulkan, avec deux threads hôte dans les deux cas. Ils ne donnent pas le débit HRX concurrent ni la durée exacte du recouvrement, nécessaires pour calculer le débit agrégé. Données locales dans `.work/results/radeon-overlap.IpFxgje3/`.
