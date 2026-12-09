# Projections BFP16 FastFlowLM sur Olala

Sur Krackan, le prototype FastFlowLM préremplit Olala BF16 à **383,54 t/s** avec 29 projections fusionnées sur XDNA 2. La référence IRON HIGHEST donne 354,59–359,16 t/s dans la série de précision, et IRON MEDIUM 375,37–376,64 t/s. Le profil FastFlowLM reste expérimental.

## D’où vient le débit de la projection

- **Arithmétique.** À 512 × 1 536 × 7 680, IRON HIGHEST atteint 2,15 TFLOPS et IRON MEDIUM avec accumulateur FP32 atteint 4,33 TFLOPS. Le désassemblage confirme les conversions BFP16 suivies des MAC dans MEDIUM. Cette comparaison mesure le changement de chemin IRON dans son ensemble. [Audit du désassemblage](audit-materiel-xdna2.md)
- **Poids.** FastFlowLM encode huit valeurs de même sortie et consécutives sur K dans un bloc BFP16 de neuf octets. L’encodage arrondit au pair et réordonne les blocs dans l’ordre exact des lectures AIE. Il économise 43,75 % des octets de poids par rapport au BF16 et évite de répéter la conversion de B sur chaque tuile. Les activations entrent toujours en BF16 et sont converties par le noyau. La sortie BF16 est lue et redistribuée en FP32 au graphe Olala. [Opérateurs AMD FastFlow](https://rocm.github.io/FastFlow-SDK/reference/operators/)
- **DMA et réutilisation.** La géométrie résolue est de 8 colonnes × 4 rangées de calcul, avec blocs de sortie 64 × 64, panneaux K de 512, tranches locales K de 128 et alimentation A par demi-hauteur de 32. Le port regroupe les transferts par bloc de colonnes, avec DMA linéaire pour B empaqueté. Un pool de tuiles mémoire diffuse B aux quatre cœurs d’une colonne et rejoue les panneaux résidents sur les blocs de lignes quand ils tiennent. Les accumulateurs locaux et les anneaux DMA évitent de repasser par l’hôte entre panneaux. Les contributions individuelles de la conversion de B, des descripteurs et de la résidence restent liées dans les mesures. [Port FastFlowLM](https://rocm.github.io/FastFlow-SDK/reference/operators/)

La comparaison avec les mêmes entrées synthétiques et la même arithmétique MEDIUM donne **1,294 ms et 9,337 TFLOPS** dans le port FastFlowLM avec poids BF16 stockés en ordre de checkpoint, puis **1,071 ms et 11,274 TFLOPS** avec les poids BFP16 empaquetés. Le passage au format empaqueté réduit la latence de 17,2 % et monte le débit de 20,7 % au sein du port. Le résultat à 9,337 TFLOPS indique qu’une grande partie du gain par rapport à IRON MEDIUM (4,333 TFLOPS dans l’audit précédent) est déjà obtenue avec l’ordonnancement du port et le tuilage. Les gains des sous-mécanismes DMA restent indissociables avec ce banc. Les erreurs L2 échantillonnées sont respectivement de 0,954 % et 0,946 %. Le compilateur signale des transferts DMA sans attente ou libération explicite. Le test et les appels Olala ont terminé. Les conditions de réutilisation des descripteurs doivent encore être vérifiées sur des charges longues. Journaux sous `.work/results/xdna-hardware.JS0Wg3Ut/`.

## Modèle complet et qualité

Même GGUF officiel `Olala-v1.0-mini-7A1B-bf16.gguf`, mêmes six threads épinglés sur 0–5, même graphe GGML. Préremplissage seul à 512 tokens, et mesure énergétique distincte à 512 + 32 avec décodage CPU. Une chauffe et trois répétitions par point. La qualité porte sur quatre blocs WikiText-2 de 512 tokens, avec les logits du CPU BF16 comme référence. Le banc a vérifié 116 dispatchs IRON ou FastFlowLM par mesure NPU, dont les 29 de la chauffe pour les tests de débit. Les contrôles de qualité exécutent eux aussi 116 dispatchs.

| Projection | Préremplissage t/s | 512 + 32 t/s | SoC J/token | KLD moyen | Top-1 identique | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU GGML | 330,27 | 173,86 | 0,147 | référence | référence | 10,9570 |
| IRON HIGHEST | 354,59–359,16 | 177,58–183,12 | 0,147–0,188 | 0,001426 | 99,118 % | 10,9916 |
| IRON MEDIUM FP32 | 375,37–376,64 | 184,97–185,71 | 0,129–0,129 | 0,001944 | 98,627 % | 11,0052 |
| FastFlowLM MEDIUM empaqueté | 383,54 | 193,46 | 0,178 | 0,002489 | 98,333 % | 10,9667 |

Les lignes IRON alternent HIGHEST, MEDIUM, MEDIUM, HIGHEST. MEDIUM gagne environ 5,4 % en préremplissage et présente la meilleure énergie SoC observée dans cette série, avec 0,49 point d’accord top-1 en moins. La mesure FastFlowLM provient d’une session séparée. Les modes énergétiques n’étaient pas journalisés pendant ces deux séries. La variabilité du contrôle HIGHEST empêche de conclure sur l’énergie de FastFlowLM et le gain relatif entre sessions reste indicatif. Une relecture ultérieure a constaté Ubuntu Performance et NPU Default. Les futurs jobs journalisent les modes avant et après le test. La PPL sur quatre blocs ne suffit pas à valider la qualité de génération. Journaux locaux sous `.work/results/bf16-xdna.eyT7pDYm/` et `.work/results/bf16-xdna.GaFCPU4I/`.

Le prototype exporte 29 paires de poids directement du BF16, avec zéros de 7 344 à 7 680 sorties. Il alloue 13 271 040 octets de poids par couche, soit 367,03 Mio au total, face à 652,50 Mio pour les projections fusionnées BF16. Le GGUF d’origine reste disponible pour le CPU. Ces chiffres mesurent les tampons de poids HRX, et le fichier de poids auxiliaire ajoute de l’espace disque. Le prototype intervient uniquement pour un lot exact de 512 tokens. Les autres tailles, la récurrence, le décodeur et le MoE suivent le chemin existant. Les artefacts sont générés avec le modèle officiel pour chaque essai et sont à garder avec l’image correspondante.

## Experts MoE

Les poids réels par expert réutilisable sont de forme `K=384, N=768` en montée et `K=768, N=384` en descente, avec 256 experts et six choix par token. Leur volume brut cumulé est de 1 179 648 octets BF16 ou 663 552 octets BFP16 par expert, hors alignement. La projection FastFlowLM validée fait travailler quatre rangées sur des bandes de 64 lignes. Un appel de décodage par expert remplirait donc très peu de lignes. Le seuil pertinent est le nombre de tokens attribués à chaque expert après routage, jamais le nombre total de tokens du batch.

Le premier cas à instrumenter est le préremplissage groupé par expert. Pour le décodage, le point de comparaison reste le bloc fusionné à une colonne par expert avec ReLU² et intermédiaire local. Un micro-noyau BFP16 dédié peut reprendre l’encodage et les transferts contigus, puis fusionner la descente. Le test doit reprendre exactement le routeur et le placement de l’expérience précédente, avec la référence GGML SIMD à 94 µs. Les mesures de ce document valident la projection Mamba sur Krackan. Le BFP16 MoE et les autres variantes XDNA 2 restent à valider. [Expérience MoE et contrôle SIMD](asynchronisme-xdna2.md)

## Reproduction

```bash
bash scripts/bf16-xdna-job.sh --compare-precision
bash scripts/bf16-xdna-job.sh --experimental-flm
bash scripts/xdna-hardware-audit-job.sh --compare-flm-layouts
```

[Commandes SSH pour les modes et leur restauration](audit-materiel-xdna2.md#changements-manuels-de-profil-en-ssh)

## Tuilage isolé après le replay Performance

Un contrôle FastFlowLM empaqueté à 512 × 1 536 × 7 680 encadre les variantes à **1 069–1 072 µs**. Retirer les épilogues inutilisés donne **1 082 µs**. Regrouper deux blocs de lignes sans épilogues donne **1 079 µs** et force la hauteur du tampon A local de 32 à 16. L’erreur L2 échantillonnée est identique (0,946 %). Le regroupement limite les allers-retours sur B surtout lorsque le poids ne tient pas en tuile mémoire. À cette taille le port pouvait déjà le rejouer localement et aucune variante ne justifie une intégration. Le contrôle et les artefacts stables sont conservés.

```bash
bash scripts/xdna-hardware-audit-job.sh --tune-flm-projection
```

[Replay des profils en Performance](performance-krackan.md)

## English summary

The isolated FastFlowLM BFP16 path offloads all 29 fused Mamba projections at a 512-token batch and reached 383.54 prefill tokens/s on Krackan. IRON MEDIUM reached 375.37–376.64 tokens/s versus 354.59–359.16 for HIGHEST in an alternating series. MEDIUM reduced top-1 agreement from 99.118% to 98.627%, and the separate FastFlowLM run measured 98.333%. Packed weights reduce the HRX projection weight payload by 43.75%. The separate FastFlowLM run leaves its relative energy efficiency unresolved. Stable artifacts remain available. Batched routed MoE and low-row expert kernels remain separate validation targets. [Manual SSH profile changes and recovery](audit-materiel-xdna2.md#changements-manuels-de-profil-en-ssh)

## Réutilisation et frontière Mamba

Le microbanc W8 à deux tuiles confirme qu’un producteur dédié et un FIFO à double tampon masquent la déquantification sur deux utilisations par panneau. Sur 32 panneaux, le temps médian passe de 385,993 à 369,183 µs avec les mêmes sorties, contre 381,243 µs avec les panneaux BFP16 pré-empaquetés. Ce montage monopolise une tuile productrice. Le gain DDR estimé à 28 µs par projection ne justifie pas une généralisation sans producteur partagé.

Sur N7680, le passage de K128 à K256 dans la tuile de calcul réduit la profondeur de tampon de B à un. Le variant débite 10,992 TFLOPS entre deux contrôles à 10,995 et 11,130 TFLOPS. Les trois mesures ont la même erreur échantillonnée (0,94636 %).

Le prototype de frontière BF16 conserve le résultat natif de la projection jusqu’au consommateur CPU. Il élargit la ligne dynamique et le bloc de tête dans des tampons locaux. La récurrence conserve ses calculs FP32. Sur 512 tokens, le tenseur hôte passe de 15 040 512 à 7 520 256 octets par couche. Le DMA transporte la même sortie BF16 dans les deux cas.

### English summary

The two-tile W8 test verified dequantization overlap with bit-identical output. Its dedicated producer and modest projected DDR savings limit the case for scaling it. Increasing the FastFlowLM K slice from 128 to 256 reduced B buffering depth and produced no throughput improvement. The opt-in BF16 boundary halves host projection storage and widens values in CPU recurrence scratch. Build and compare both boundary precisions with `scripts/bf16-boundary-job.sh`.

Sur Olala BF16, le chemin compact donne 187,19–187,49 tokens/s face à 186,47–186,70 pour le tampon FP32, sur un lot 512+32, avec deux séries de trois répétitions par variant. Les quatre séries terminent chacune 116 dispatchs sur 29 couches. L’énergie SoC est proche de 0,127 J/token, soit 7,9 tokens/J dans les deux cas. WikiText-2 donne un KLD de 0,002489 et un accord top-1 de 98,333 % dans les deux cas, avec pour référence le CPU BF16. L’économie de copies hôte est mesurable. Le gain global reste de l’ordre de 0,4 % et le chemin reste expérimental.

The full BF16 model showed roughly 0.4% higher 512+32 throughput and comparable SoC energy per token. Both boundary modes produced the same reported WikiText-2 divergence and top-1 agreement against the BF16 CPU baseline.

## Plancher du chemin de données N7680

Le banc conserve les transactions d’origine et retire les MAC dans une image compilée séparément. La vérification analyse le SHA-256 de chaque image et exige une sortie nulle pour la variante. Elle mesure 1,0938 ms, comparé à 1,0923 et 1,0831 ms pour le contrôle complet. L’initialisation, l’épilogue, les FIFO, le DMA et la vidange restent actifs. La cible 17,7–20,6 TFLOPS impose 0,682–0,586 ms pour la même forme. Le chemin de données actuel doit donc gagner 38–46 % avant qu’un MMUL plus rapide puisse suffire.

Le test de conversion préalable de A en L1 mesure 5,091 ms contre environ 1,075 ms au contrôle, avec la même erreur échantillonnée. Les instructions matricielles attendent alors des lectures supplémentaires dans la boucle interne. Cette matérialisation est écartée. Les premiers chiffres produits avec une clé d’image partagée ont été invalidés.

The separately compiled no-MAC image took 1.094 ms and returned zero. The complete reference took 1.083–1.092 ms. This places the current data path above the 0.586–0.682 ms target. Materializing packed A in L1 slowed the projection to 5.091 ms. Reproduce with `--flm-dma-floor` and `--flm-packed-a` on the hardware audit job.

Le flux sans MAC donne 0,730 ms à M256 et 2,339 ms à M1024. À M512, passer à deux blocs M par unité réduit le plancher de 1,094 à 1,082 ms. Les tuiles N128 abaissent le débit à 11,004 TFLOPS avec K64 en L1. La vidange de C en panneaux contigus donne 11,289 TFLOPS face à 11,203 et 11,265 TFLOPS. L’erreur calculée après remise en ordre des sorties est la même. La remise en ordre hôte est exclue du chronométrage.

À M512, la séquence SDK émet 15 groupes N. Chaque groupe relit les 1 572 864 octets de A. Les descripteurs totalisent donc 23 592 960 octets de lectures logiques de A pour cette projection. Ce budget ne mesure pas le trafic DDR physique. Une copie résidente BF16 sur quatre rangées de calcul demande 384 Kio par rangée, ce qui doit être budgété avec les pools B/C et la diffusion.

Réordonner A sur l’hôte pour lineariser les transactions shim donne 10,923 TFLOPS face à 10,977 et 11,328 TFLOPS. Le nombre de relectures reste à quinze. Dans l’hypothèse où B est lu une seule fois, le budget externe du flux est de 44,73 Mo par projection. Le ramener à 22,71 Mo en ne lisant A qu’une fois abaisserait le débit agrégé requis à environ 33,3 Go/s pour 17,7 TFLOPS. Cette estimation n’inclut pas les coûts de synchronisation ni la contention des voies de diffusion. Le test `--flm-resident-input` évalue le mécanisme de rejeu en MemTile à M256 avant de consacrer davantage de SRAM au M512.

Le rejeu MemTile à M256 est validé à 624,197 µs face à 731,617 µs, soit 9,676 contre 8,255 TFLOPS. À M512, la copie A occupe 384 Kio par rangée et N64 ne laisse qu’un slot B. La latence remonte alors à 1,177 ms contre 1,084 ms. N32 laisse suffisamment de slots pour la résidence B, mais double les groupes N et donne 1,231 ms. Dans chaque comparaison, l’erreur échantillonnée est inchangée.

MemTile replay removes repeated host reads of A and raises M256 projection throughput by 17.2%. Scaling the same layout to M512 reduced throughput. N64 lost B residency, while N32 increased the number of column groups. The M256 result is a kernel measurement.

À M512/N48, un seul tampon C en MemTile laisse trois slots B. Cette géométrie conserve A et B et atteint 12,024 TFLOPS contre 11,105 TFLOPS pour le contrôle N64, avec la même erreur échantillonnée de 0,94636 %. Le débit du noyau augmente de 8,3 %. Les mesures du modèle incluent la conversion et la préparation de A sur le CPU, tandis que le microbanc fournit A déjà préparé.

En 512+32 sur Olala complet, avec la conversion AVX-512 BF16 dans les deux profils, N48 résident gagne environ 0,3 % de débit combiné. L’attente NPU baisse de 986–1011 à 933–943 µs par projection. La disposition d’entrée ajoute environ 24 µs à la conversion et à la synchronisation du tampon. L’énergie SoC reste proche de 7,9 tokens/J. La variante reste expérimentale et ne change aucun profil stable.

Both matched SIMD profiles reported WikiText-2 KLD 0.002489 and top-1 agreement 98.333% against CPU BF16. The measured device speedup yielded a 0.3% end-to-end gain and no clear SoC energy gain. The packed replay bundle stays opt-in and its hardware validation covers Krackan.

Le contrôle sans MAC de N48 résident donne 1,0041 ms et une sortie nulle conforme, contre 1,0046 ms pour le noyau complet. Le chemin de données reste dominant. Atteindre la cible exige une réduction supplémentaire de 32 à 42 % de ce plancher.

## Sortie segmentée à N64

Deux vidanges de 32 lignes ramènent l’allocation C à 16 Kio en MemTile. Le budget 384 Kio pour A, 108 Kio pour B et 16 Kio pour C permet de retrouver trois panneaux B à N64 avec une seule voie A. Le contrôle sans MAC descend à 0,932 ms. La projection complète donne 1,099 ms avec une sortie stridée, puis 1,002 ms avec une sortie contiguë et la remise en ordre exclue du chronométrage. La sortie contiguë donne une erreur L2 de 0,9561 % sur 512 lignes et 128 colonnes échantillonnées. Le profil expérimental N48 reste la référence pour comparer le coût complet, reconstruction hôte comprise.

Segmenting C restored three resident weight panels with 64 output columns per tile. The no-MAC floor fell to 0.932 ms, while full compute took 1.099 ms with strided output or 1.002 ms with contiguous output before host reordering.

Avec quatre segments de 16 lignes et un double tampon, l’allocation C reste de 16 Kio. Le débit atteint 12,567 TFLOPS avec sortie contiguë avant remise en ordre, et 12,140 TFLOPS avec la disposition attendue par Olala. L’écart par rapport au N48 déjà validé sur Olala complet est de 9,6 µs dans ce dernier cas, du même ordre que la dispersion entre contrôles.

Les diagnostics N64 donnent 814,569 µs sans transfert B et 917,909 µs avec seulement deux passages de A avant la boucle de projection. En cumulant ces deux suppressions, le résultat nul sort en 797,845 µs. Les mesures indiquent un coût important dans la partie commune, qui inclut la vidange C et le pilotage. Elles ne décomposent pas les transferts en coûts additifs. Regrouper les vidanges C à une demande par voie donne 816,874 µs sans MAC et 967,107 µs avec calcul, de même ordre que le double tampon contigu.

At M256, N128 reduces the number of column groups to eight but takes 0.728 ms with compute versus 0.573 ms without MAC. Increasing the L1 K slice to 128 removes B double buffering and increases latency to 0.774 ms. At M512, coalescing C drain requests gives 0.817 ms without MAC and 0.967 ms with compute, comparable to the prior contiguous double-buffer result.

À volume égal (7 864 320 octets), le banc synthétique `--mamba-output-probe` valide la production de 32 cœurs agrégés sur 16 voies de sortie en 366,763 µs. L’émission directe par 16 cœurs et le transit sans agrégation suivent une latence similaire après chauffe. Le chemin partagé du graphe complet reste sensiblement plus long. L’épilogue spécialisé sans clamp et sans réorganisation hôte atteint 12,315 TFLOPS avec la même erreur échantillonnée que l’épilogue général. Le gain de 14,1 µs entre les deux séries reste du même ordre que la dispersion des contrôles.

Remplacer la conversion de sortie par une émission constante dans le graphe N64 ne réduit le contrôle que de 797,845 à 789,725 µs. Supprimer le réordonnancement des blocs 8×8 en MemTile réduit le plancher des vidanges groupées de 816,874 à 810,764 µs. Ces effets sont faibles devant l’écart à la cible et ne justifient pas de modifier l’interface d’Olala.

At the same 7.86 MB volume, the 32-producer MemTile join benchmark drained in 0.367 ms. Replacing the projection's epilogue with a constant fill or removing the MemTile reorder changed the projection diagnostic by less than 10 µs. The difference calls for profiling synchronization and scheduling in the projection graph.

La capture de traces sature les voies de sortie si les huit colonnes produisent des données. Dédier une colonne à la trace permet la compilation. HRX refuse ensuite la capture à l’exécution. Le chemin de profilage doit utiliser un mécanisme compatible HRX ou un environnement XRT dont la mémoire verrouillable est suffisante.

### Capture de trace via HRX

L’appel IRON automatique refuse un `trace_config` sous HRX. Le banc de diagnostic compile l’image et transmet explicitement le tampon de trace parmi les sorties de la transaction. Sur sept colonnes, l’agrégation des sorties est vérifiée et la trace est décodée. Le compteur `get_cycles()` reste indisponible dans le compilateur Peano local. [Documentation des traces MLIR-AIE](https://xilinx.github.io/mlir-aie/latest/programming_guide/section-4/section-4b/)

Sur une géométrie de trace à deux rangées et sept colonnes, l’intervalle observé est de 1 331 871 cycles avec MAC et 1 222 896 sans MAC. Retirer les MAC fait passer les cycles de verrou bloqué de 161 572 à 1 169 790 sur le cœur observé. L’effacement prend 262 cycles par appel et la conversion BF16 67 cycles par fragment dans les deux images. La réduction des cycles de calcul doit s’accompagner d’un meilleur approvisionnement des tuiles. Ces traces ne représentent pas la latence du graphe à 32 cœurs.

## Olala complet à 256 tokens de préremplissage

Sur deux séries de trois répétitions 256+32, le CPU obtient 118,66–118,70 tokens/s et 0,166–0,168 J SoC/token. FastFlowLM standard obtient 123,69–124,19 tokens/s et 0,151–0,152 J/token. Le rejeu A réduit l’attente du NPU, mais les médianes de débit global se chevauchent avec le standard. Les deux modes FastFlowLM affichent un KLD de 0,002205 et 98,922 % d’accord top-1 contre CPU BF16 sur quatre blocs WikiText-2. Le standard M256 est retenu comme option expérimentale. Le rejeu reste un microbanc de recherche.

For 256 prompt tokens followed by 32 decode tokens, the standard FastFlowLM projection improved full-model throughput by roughly 4–5% over CPU while improving SoC tokens per joule by roughly 10%. Resident activation replay improved the device phase but did not show a reliable additional full-model gain.

## Formes de préremplissage dans le même processus

Les 29 fichiers de poids des exports standard 256 et 512 ont été vérifiés octet par octet. Les deux images FastFlowLM peuvent partager le même répertoire de poids en pointant `OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16` et `OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256` vers ce répertoire. Le contrôle `--smoke-mixed` confirme 58 dispatchs pour chaque taille et 29 couches résidentes au total. La variante compacte et la variante à rejeu A gardent une allocation distincte quand leur disposition diffère.

Une même requête de 768 tokens suivie de 32 tokens générés exécute les deux formes dans un seul contexte. Les médianes de débit combiné sont de 218,64–219,03 tokens/s en FastFlowLM contre 198,76–199,16 côté CPU, avec 0,125–0,126 J SoC/token contre 0,144–0,145. Sur quatre blocs WikiText-2 de contexte 768, l’accord top-1 vaut 98,303 % et le KLD 0,002119 contre CPU BF16. Le backend serveur expérimental `flm` réutilise le bundle vérifié.

## Accumulateurs et projection de sortie Mamba M128

Sur les panneaux Q/K résidents du 8 décembre, les pentes mesurées donnent 56,3 GFLOPS par tuile en BF16, 217,8 en BFP16 natif à un accumulateur et 303,0 en partageant Q entre deux accumulateurs FP32. Cette contraction locale répétée conserve son erreur BFP16. [Archive du 8 décembre](history/status-2026-12-08.md)

Les images du bundle moteur correspondent octet pour octet aux compilations mises en cache. Les SHA-256 sont `59c19bda18ea070706f48478de832d10bfce6cc3c451fed2b9ed3c9357c0e1c6` en M128 et `e52678b29c33bc136ef9aba815bc114a4c51bdf9264eed04d73a0dbf9be26274` en M512. Le désassemblage de chacun des 32 ELF de calcul par image confirme la conversion de A par `vconv.bfp16ebs8.fp32`, les chargements de panneaux empaquetés de 576 bits et les `vmac.f` sur quatre accumulateurs indépendants `dm1`–`dm4`. Dans `k_step`, voir `0x782–0x7e0` en M128 et `0x932–0x990` en M512. Le noyau SDK `mm_fused_mmul.h` réalise deux panneaux A et deux panneaux B en une grille 2×2 de produits 8×8. Chaque panneau sert deux fois et les poids B arrivent pré-empaquetés. Les sommes FP32 restent dans les accumulateurs durant la boucle interne K, avec lecture et écriture de sommes partielles en SRAM entre panneaux. Journaux `.work/results/moe-sparse-integration.yglxFgnA/bfp16-M{128,512}.asm`.

Sur le contrôle serveur à 725 projections M128 en 8,401 s, les 578,19 µs d’attente HRX historiques représentent environ 419 ms cumulés si on transpose la moyenne. Supprimer toute cette attente donnerait au plus +5,25 % de débit dans ce scénario. Appliquer fictivement le rapport 303/217,8 à toute cette attente donnerait +1,42 %. Le profil M512 N48 fournit une mesure directe du goulot avec 1,0046 ms pour la projection et 1,0041 ms sans MAC. Ces chiffres écartent un nouveau déroulage de la projection d’entrée comme axe principal de R&D.

La projection de sortie après récurrence CPU a la forme M128 × K3072 × N1536. Le budget statique est de 1,208 GFLOP, 5,31 Mo de poids BFP16, 0,79 Mo d’entrée BF16 et 0,39 Mo de sortie BF16 à étendre pour le résidu GGML en FP32. En comptant trois lectures logiques de A pour les trois groupes N64 sur huit colonnes, l’enveloppe est de 8,06 Mo si B ne transite qu’une fois, soit 0,269 ms à 30 Go/s supposés. La configuration SDK résout quatre rangées de calcul, huit colonnes, K512 en MemTile et K128 dans la boucle interne. La sortie parcourt six panneaux K512 avec trois slots B. Les 29 poids empaquetés représenteraient 154 Mo en mémoire hôte accessible au NPU. La mémoire par tuile de calcul est de 64 Kio, partagée entre les FIFO, la pile et les données du noyau. [Guide IRON de la mémoire des tuiles](https://xilinx.github.io/mlir-aie/dev/programming_guide/core_data_memory/)

La compilation de la seconde transaction produit exactement le SHA-256 M128 déjà déployé. Les transactions sont distinctes et permettent à la même image de garder ses 32 noyaux. Sur Krackan, le rejeu hors sandbox combine les poids officiels BF16 de la couche 0 et les entrées FP32 capturées sur 128 tokens. Sur 72 alternances entrée/sortie, la sortie prend **652 µs en médiane et 732 µs au P95**, dont 187 µs de conversion et flush, 425 µs d’appel synchrone et 26 µs de lecture et expansion FP32, en médianes par étape. Seule, elle prend 785 µs en médiane et 822 µs au P95. L’erreur L2 relative de la sortie complète face au produit FP32 est de **0,179 %**. La compilation signale des transferts DMA potentiellement non libérés. Le rejeu court termine et retrouve la même sortie, mais justifie un contrôle de durée et de concurrence avant promotion. Journaux, commandes de rejeu et transactions dans `.work/results/flm-mixer-output/`.

Le profil GGML M128 existant donne 139,1 ms pour 108 sorties mélangeur, soit 1,288 ms en moyenne sur les 36 couches, attention comprise. Sur le contrôle serveur à 725 projections Mamba, viser +5 % à travail égal requiert de retirer 0,552 ms par projection. Le proxy fixe donc un coût exposé maximal de 0,736 ms par sortie déportée. Le rejeu alterné est en dessous en médiane, le rejeu isolé au-dessus. La décision dépend du temps mesuré sur les 29 sorties Mamba et du coût en concurrence. Deux poignées HRX séparées et l’image identique donnent **512 µs en médiane et 521 µs au P95** en alternance, avec contrôle d’égalité à chaque sortie. Dans un exécutable unique, le second export en mode `REUSE` échoue au premier dispatch de sortie avec le status HRX 3, `INVALID_ARGUMENT; control-packet context cache requires context PDI or xclbin data`. Deux exports en mode `CREATE` fonctionnent mais prennent **2,832 ms** en alternance. Le prototype C++ réutilise donc le chemin existant à deux poignées.

### Olala complet sur Krackan

Même modèle avec tête et montée d’experts Q8_0, six cœurs, Ubuntu Balanced, NPU Default et prompts WikiText-2 indépendants. Avant la campagne, comparer les images avec `cmp`. Lancer `bash scripts/xdna-server.sh --build-flm`, exporter les poids via `scripts/export-flm-mamba.py MODÈLE BUNDLE --tokens 128 --mixer-output`, puis répéter le profil `flm-adaptive128native` avec et sans `SERVER_FLM_MIXER_BUNDLE=BUNDLE` en utilisant la même bibliothèque, par exemple avec `SERVER_FLM_ROW_MAJOR=1` dans les deux conditions. Le graphe conserve la sortie CPU pour les autres formes et pour l’attention. Journaux `.work/results/flm-mixer-output/server-passes`, `quality.sh` et `cpu-server.log`.

| Contrôle | Débit (tokens/s) | Rendement SoC (tokens/J) | Pause P95 (ms) | TTFT tardif (ms) |
|---|---:|---:|---:|---:|
| A, sortie CPU, moyenne ABBA | 199,27 | 6,52 | 483 | 4 337 |
| B, sortie NPU, moyenne ABBA | 206,55 | 6,97 | 477 | 4 206 |
| A, première paire à 348 dispatchs M128 | 204,72 | 6,71 | 484 | 4 309 |
| B, première paire à 348 dispatchs M128 | 205,30 | 6,95 | 485 | 4 304 |
| CPU seul, deux rafales de contrôle | 193,87 | 6,33 | 531 | 4 733 |

La moyenne brute donne +3,66 % de débit et +6,80 % de rendement face à A. Le second B a exécuté 377 dispatchs M128, contre 348 pour A. La première paire à 348 dispatchs donne +0,28 % de débit, +3,45 % de rendement et 418,2 contre 423,2 ms par lot de préremplissage M128. Face au contrôle CPU seul, B obtient +6,54 % de débit et +10,01 % de rendement dans cette série, avec des campagnes de tailles différentes. Les deux blocs B concordent sur 6/8 complétions face au premier A, les deux A sur 8/8. Sur quatre blocs de 512 tokens, le KLD est de **0,002570** et l’accord top-1 de **98,333 %** face à A. Les deux profils exécutent 464 projections d’entrée. B exécute aussi 464 sorties après récurrence CPU avec 43,60 µs de conversion et flush, 283,44 µs de soumission et attente, 4,25 µs d’invalidation et 20,46 µs d’expansion FP32. Le gain apparié et la divergence numérique justifient de garder le prototype opt-in.

Sur 96 paires en rejeu, la montée dense de l’expert partagé sur CPU et la sortie Mamba BFP16 sur NPU prennent **1,603 ms** en médiane lorsqu’elles se chevauchent, contre **1,776 ms** en série, hors préparation NPU préalable commune. Le P95 passe de 1,887 à 2,497 ms. Le NPU est encore en vol après les 96 soumissions asynchrones et les deux sorties restent exactes face à leurs contrôles de rejeu. Ce résultat expose un compromis entre médiane et latence de queue. Dans le graphe réel, la récurrence précède la sortie Mamba et le résidu en dépend. Ce travail CPU peut donc se recouvrir avec le NPU seulement s’il provient d’un autre lot prêt. Le candidat plus direct est la branche d’expert partagé, indépendante des experts routés jusqu’à l’addition.

### Branche d’expert partagé

Les deux poids d’expert partagé sont BF16, K1536 × N1536, et ReLU² sépare les projections. À M128, le coût est de 1,208 GFLOP et 5,31 Mo de poids BFP16 au total. Conserver l’intermédiaire nécessite 384 Kio BF16 répartis entre quatre rangées de calcul, soit 96 Kio par rangée de diffusion. Cela évite de relire et réécrire 0,79 Mo par couche si l’intermédiaire reste en MemTile. Le SDK propose GELU, SiLU et sigmoid dans l’épilogue. L’intégration demande ReLU² entre les produits, une transaction complète soumise une seule fois et un appel CPU à la jointure avec la branche routée. Le profil de préremplissage existant donne 57,7 ms sur 108 descentes d’experts partagés, soit 0,534 ms par couche en moyenne, et 400,3 ms sur les produits d’experts routés des mêmes graphes. Ce dernier poste donne une fenêtre de travail CPU indépendante, sous réserve de contention DDR et de la capacité à soumettre avant le calcul des experts routés. La validation doit partir d’un contrôle concurrent, avec la qualité et les tokens/J comme critères de décision.


Sur trois entrées réelles WikiText-2 extraites après le résidu du mélangeur, ReLU² est appliquée dans l’épilogue de la montée sur AIE2P. Le noyau convertit l’accumulateur FP32 en BF16, écrête les valeurs négatives puis élève au carré en BF16. Les deux GEMM utilisent les poids BFP16 natifs et les 32 tuiles. Les couches 0, 17 et 35 donnent respectivement 0,640 %, 0,839 % et 0,947 % d’erreur L2 face à la branche FP32. Deux transactions consécutives dans une soumission HRX donnent exactement la même sortie que deux soumissions. L’intermédiaire est écrit en DDR puis relu par la descente. La projection d’entrée Mamba sur la nouvelle image est bit à bit identique à l’image officielle du projet sur la capture M128. SHA-256 de l’image commune `45c07a1a451e789c7c33209e687932c431c08b0213b8f7917ea194e36aa24d75`.

Le rejeu alterné avec Mamba et les produits CPU réels de routage et de réduction latente mesure 727–753 µs en concurrence contre 954–980 µs en série en médiane. Le NPU reste en vol après les 96 soumissions. Ce rejeu mesure ces deux calculs CPU et la chaîne NPU, sans le reste du graphe.

Sur Olala complet, la soumission avant les deux produits CPU dégrade le débit de 206,58 à 185,54 t/s et le rendement de 6,716 à 6,656 tokens/J. Les deux conditions cumulent 725 projections Mamba M128 et le candidat 900 chaînes d’expert partagé. La phase de préremplissage M128 moyenne passe de 419 à 498 ms. Le candidat obtient 7/8 complétions identiques au premier contrôle (7/8 dans les contrôles eux-mêmes). Sur quatre blocs WikiText-2, l’accord top-1 est de 98,431 % et la KLD de 0,002609, à 576 chaînes et 464 projections Mamba. Sur deux blocs profilés, le temps moyen de jointure est de 0,34 µs et les 288 chaînes ont déjà terminé. Pourtant, la projection latente CPU passe de 40,5 à 180,5 ms et le routeur de 51,8 à 94,8 ms. Le coût exposé est dans la phase CPU qui chevauche le NPU. La part due au trafic mémoire et celle due à l’ordre du graphe restent à départager. Les produits routés cumulent pratiquement le même temps, 1 174,3 contre 1 172,4 ms.

La soumission après le routeur et la sélection restaure les temps du routeur (50,6 contre 51,3 ms) et de la projection latente (39,0 contre 40,5 ms). La contention atteint alors les produits routés, de 1 171,9 à 1 276,6 ms. Les 288 chaînes profilées restent prêtes au point de jointure. Dans le nouvel ABBA apparié, les quatre passages exécutent chacun 348 projections Mamba M128 et les deux candidats 432 chaînes supplémentaires par passage.

| Placement de l’expert partagé | Débit (tokens/s) | Rendement SoC (tokens/J) | Pause P95 (ms) | TTFT tardif (ms) |
|---|---:|---:|---:|---:|
| CPU | 205,25 | 6,656 | 482 | 4 288 |
| NPU soumis après le routeur | 195,61 | 6,852 | 473 | 4 774 |

Le placement tardif donne **−4,7 % de débit**, **+2,9 % de tokens/J** et un TTFT tardif **+11,3 %**. Le contrôle de deux blocs donne 98,824 % top-1 et une KLD de 0,002030. Suspendre cette intégration. Journaux `server-late-passes` et `shared-*-late-profile.log`.

À trois groupes N, supprimer l’écriture et trois lectures logiques de l’intermédiaire économise au plus 1,57 Mo par couche dans cet ordonnancement, soit environ 52 µs de service à 30 Go/s supposés. Cette estimation n’explique qu’une faible part des 2,20 ms par couche ajoutées au préremplissage M128 de la première intégration. La décision sur MemTile doit tenir compte de la contention mesurée, de la distribution des panneaux entre les huit colonnes et du coût réellement exposé à la jointure.

Le script `scripts/flm-shared-expert-replay.py` accepte le GGUF BF16 officiel et le dossier de captures `OLALA_DUMP_SHARED_EXPERT=1` et `OLALA_DUMP_DIR` sur `llama-perplexity -c 128 -b 128 -ub 128 --chunks 1`. Il compile le noyau et, avec `--export-bundle`, exporte les poids des 36 couches et les trois transactions. Le profil serveur expérimental `flm-adaptive128native` prend le bundle avec `SERVER_FLM_SHARED_BUNDLE`. `SERVER_FLM_SHARED_CONTROL=1` conserve la même image pour Mamba et exécute l’expert partagé sur CPU. Journaux `.work/results/flm-shared-expert/`.

La descente MoE routée conserve la décision précédente. Sur la couche 35, les groupes complets de huit routes couvrent 344/768 routes. Les poids seuls coûtent 0,276 ms à 30 Go/s supposés face au proxy CPU de 0,314 ms. Les noyaux 2×2 ont besoin de lots plus fournis par expert pour exploiter les deux panneaux de lignes. La prochaine transposition aux experts requiert un regroupement inter-requêtes qui réutilise effectivement les poids et amortit le rassemblement. Le chemin M1 reste hors de ce candidat M128.

### Budget des experts routés à M512

Un criblage supplémentaire a lu les ID des 36 couches dans deux captures WikiText-2. Les groupes complets de 16 routes par expert couvrent 13,54 % à M128 et 52,86 % à M512. Paver tous les experts à 16 lignes donne 26,20 % et 60,22 % de lignes utiles. À M128, une résidence statique idéale de 4 Mio contient au plus six paires de poids sur les 36 couches et couvre 1,75 % des routes de la capture. Elle ne motive pas un nouveau noyau M128.

À M512, les experts qui ont au moins 16 routes sont en moyenne 61,36 par couche et couvrent 63,88 % des routes avant traitement des reliquats. Avec 663 552 octets par paire de poids BFP16 et une lecture unique par expert, il faut au moins 40,72 Mo par couche pour ces experts, soit 1,36 ms à 30 Go/s supposés. Le profil CPU BF16 du même bloc cumule 361,7 ms de montées/descentes routées sur 36 couches, soit 10,05 ms par couche. Les groupes complets de 16 représentent environ 5,31 ms sous une hypothèse de coût CPU proportionnel. Journaux `.work/results/flm-shared-expert/routes-m512/`.

Le prototype du 7 décembre réunit déjà montée, ReLU² et descente avec intermédiaire local, et son rejeu groupé partage les poids entre huit activations par expert. Le contrôle historique valide les sorties bit à bit entre exécutions groupées et individuelles. Sur trois experts, huit routes par expert coûtent 1 071 µs en BF16 NPU et 400 µs dans le contrôle GGML de ce banc. Le résultat NPU correspond à 44,6 µs par route sur trois colonnes. Même une extrapolation idéale aux huit colonnes du prototype donne 16,7 µs par route, face au proxy CPU de 3,27 µs par route dérivé du profil M512 par couche. Les contrôles GGML historique et M512 diffèrent et cette extrapolation sert au tri. Elle écarte la simple mise à l’échelle du prototype. [Prototype fusionné et contrôles](asynchronisme-xdna2.md)

Le changement propre à M512 est le nombre de routes du même expert dans un lot. Sur les captures, une affectation calculée des experts entiers à huit files remplit 93,6 % des créneaux M16 à M512 contre 49,6 % à M128. En rejouant les poids pour chaque groupe complet de 16, il faudrait 67,35 Mo par couche. En ne chargeant chaque paire qu’une fois, le budget tombe à 40,72 Mo. Cette différence est calculée sur les ID réels et suppose que tous les groupes d’un expert sont affectés à la même file. Elle ne mesure pas un gain NPU. Journal `routes-m512/packing-budget.log`.

| Hypothèse sur les poids à M512 | Mo par couche | Plancher poids à 30 Go/s | Plafond de gain 512+32 |
|---|---:|---:|---:|
| Un chargement par groupe de 16 | 67,35 | 2,245 ms | +4,09 % |
| Un chargement par expert | 40,72 | 1,357 ms | +5,33 % |

Ces plafonds combinent le proxy CPU de 5,31 ms par couche avec le contrôle FastFlowLM 512+32 à 193,46 t/s. Ils n’incluent que les poids côté NPU, sans rassemblement, contention ni coût exposé du calcul. Dans le meilleur cas, la cible de +5 % ne laisse que 234 µs par couche pour tous ces coûts exposés. En serveur adaptatif, les quatre passages de la dernière série ont chacun 348 dispatchs M128 après échauffement et leurs 29 dispatchs M512 appartiennent tous à la chauffe. Le gain de cette variante spécialisée y est nul. Le regroupement des experts M512 est suspendu. Un changement de cette décision demande un profil de production avec une part M512 mesurée et une architecture qui amortit déjà les chargements à cette échelle. Le brouillon de banc indépendant a été retiré après l’échec de liaison avant exécution sur NPU.

**English.** Both deployed images use native BFP16 weights, activation-panel reuse and four FP32 accumulation chains on all 32 compute tiles. The M128 mixer output compiles to a separate transaction for the existing image. A captured layer replay measured 652 µs median in alternation with the input projection, and 0.179% relative L2 error against FP32. Two separate HRX handles reduced the replay median to 512 µs. A matched full-server pair improved throughput by 0.28% and energy efficiency by 3.45%. The new path matched 98.33% of top-1 tokens on four WikiText-2 chunks and stays opt-in. A separate replay overlapped real CPU and NPU operations, lowering median latency and increasing P95.

**English.** The shared expert uses two native BFP16 GEMMs and a ReLU² epilogue on the same image as the M128 Mamba input. It reduced throughput by 4.7% in four matched full-server passes when submitted after routing, while improving SoC tokens/J by 2.9%. All profiled chains had finished by the join. Keep the CPU shared expert as the default. In the 36-layer M512 routing capture, complete 16-route groups covered 52.86% of routes, compared with 13.54% at M128. The fixed 512+32 scenario has an optimistic 5.33% throughput ceiling, while measured adaptive bursts use M512 only during warm-up. Suspend this path for the current workload.
