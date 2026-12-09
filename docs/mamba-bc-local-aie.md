# Consommation locale des fenêtres B/C Mamba sur AIE2P

Le prototype [compact B/C](../scripts/mamba-prepare-qk.py) utilise les poids réels de la projection dynamique de la couche 0 d'Olala. Il reconditionne une fois les colonnes utiles dans l'ordre B0, C0, …, B3, C3. La projection FastFlowLM calcule des fenêtres BF16 de huit tokens et 128 canaux. Chaque fenêtre traverse un double tampon en MemTile et atteint le [normaliseur AIE](../src/mamba_compact_bc.cc) sous crédit de FIFO. La normalisation RMS est faite par vecteur partagé, sans Q/K étendus par tête. Un seul dispatch HRX exécute la projection, les consommateurs et la vidange du résultat. Le consommateur actuel applique le RMS simple. Il garde l'écriture du résultat normalisé BF16.

Le premier jalon B0/C0, M128 K1536 N256, a confirmé le chemin local. La projection seule prenait 166,522 µs HRX et la projection avec RMS local 180,092 µs. Ces deux chiffres n'isolent pas le coût du DDR. Le contrôle suivant couvre les quatre rangs à M128 K1536 N1024, avec le même objet AIE de normalisation dans les deux bras.

## Contrôle apparié sur Krackan

Le témoin écrit C brut dans un BO, attend la fin de la projection puis relit ce même BO pour le normaliseur. Le BO est lié deux fois dans la même transaction HRX. Le candidat transmet directement C du producteur au consommateur par la FIFO. La projection et le RMS utilisent respectivement quatre tuiles chacun dans les deux bras. Le témoin utilise des shims supplémentaires pour les canaux DDR. Les images diffèrent. On compare donc le chemin de transport et ses barrières à arithmétique et nombre de dispatchs identiques. Une série ABBA contient deux blocs par bras et neuf observations chaudes par bloc.

| M128/N1024 | Transit DDR | FIFO locale |
| --- | ---: | ---: |
| Médiane HRX, soumission et attente | 380,268 µs | **339,790 µs** |
| Médiane appel hôte, hors oracle | 460,434 µs | **412,141 µs** |
| Médianes HRX des deux blocs | 379,973 / 380,962 µs | 340,455 / 338,804 µs |
| GEMM utile rapporté au service HRX | 1,059 TFLOPS | **1,185 TFLOPS** |

Le gain HRX est de **40,48 µs, soit 10,64 %**. Le gain hôte de 48,29 µs inclut aussi le traitement des paramètres et synchronisations de BO par le SDK. Le témoin projection seule prend 299,666 µs HRX sans le RMS. La projection effectue **402 653 184 opérations utiles**, deux par MAC pour les seuls canaux B/C. Le normaliseur traite 1 024 vecteurs de 128 valeurs. Le débit du tableau ne crédite que le GEMM utile et rapporte un service complet projection + RMS. Il ne donne ni les cycles MAC, ni l'occupation temporelle des tuiles, ni le recouvrement DMA/calcul. La cible de rendement sur l'array complet reste ouverte.

La sortie normalisée est identique bit à bit entre les deux bras. Le BO de transit brut est exact face à la projection seule. L'écart L2 relatif est de **0,2273 %** pour la projection face à l'oracle FP32 et **0,3345 %** pour le résultat RMS face à l'oracle appliqué à la projection BF16. Les vérifications NumPy sont hors mesure. Le contrôle fonctionnel suivant réutilise la conversion GGML native et écrit directement les 196 608 valeurs BF16 dans le BO A mappé. Elles concordent bit à bit avec l’oracle. Un passage par image confirme les mêmes vérifications numériques et le résultat local/DDR exact. Aucun temps supplémentaire n’est publié.

## Résidence et trafic

Le MLIR abaissé local lie uniquement A, B et la sortie normalisée. Il montre quatre FIFO de C à double tampon, soit **8 Kio de C brut par MemTile participante**. Une fenêtre de 8 × 128 BF16 occupe 2 Kio. Les mêmes objets de 2 Kio sont placés en entrée et en sortie des cœurs de normalisation. Le témoin attend ses drains bruts, puis relaie C via les shims 2 et 3. La variante retire **512 Kio DDR logiques par appel**, une écriture et une relecture des 256 Kio de C brut. Les 256 Kio normalisés sortent dans les deux bras. Ces volumes sont déduits des descripteurs, sans mesure de bus. L'outil signale des fins de tâches DMA dépendant des drains finaux. Vérifier ces garanties avant une intégration multicouche.

Les poids B restent empaquetés EBS8. La réserve de 168 Kio du **A EBS8** a été mesurée à M512. Le jalon à M128 utilise A BF16 et tient sans cette réserve. La récurrence CPU avec prêt direct du BO reste un témoin natif distinct. Intercaler ce lecteur CPU dans le nouveau chemin AIE réintroduirait la frontière que le prototype supprime.

Le plan local est validé pour B/C des quatre rangs. La pondération apprise, les angles, les rotations, la récurrence et le couplage avec la projection intégrale N7680 restent à couvrir. La projection intégrale N64 répartit B/C sur huit colonnes et traverse deux objets mixtes, ce qui requiert un routage différent du banc N1024. Évaluer le consommateur suivant avant de créditer une disparition de la sortie normalisée ou les budgets 2 ms et 3,5 ms de la couche. Aucun gain Olala complet n'est attribué à ce banc.

## Reproduction

```bash
bash scripts/quantized-tile-job.sh --mamba-prepare-qk \
  --compact-bc --compact-paired --compact-ranks 4 \
  --capture .work/results/flm-shared-expert/routes-m512/m_00_00_in.bin \
  --model .work/models/Olala-v1.0-mini-7A1B-bf16.gguf
```

Journaux `.work/results/quantized-tile.DjY76SAi/` et `.work/results/quantized-tile.3ISLRMSL/`. Ce dernier contient les empreintes des trois images, les chemins des MLIR abaissés et les échantillons par bloc. Pour le contrôle fonctionnel du producteur A, ajouter `--compact-native-a .work/causal-prefill-native/libcausal-prefill-strided.so --compact-check-only`. Journal `.work/results/quantized-tile.WIjs361t/`. Le Validateur a vérifié la présence des drains et relectures bruts dans le témoin et leur absence dans le graphe local.

**English summary.** One HRX dispatch passes all four compact B/C ranks from the FastFlowLM projection to an AIE RMS consumer through local double-buffered FIFOs. Compared with DDR staging at identical numerical output, the M128/N1024 replay saves 512 KiB of logical traffic and reduces median HRX time by 10.64%. Full N7680 routing, the following recurrence consumer and full-model utilization remain unmeasured.

## Rotation portée dans le graphe de récurrence

Le graphe IRON de récurrence routée accepte des incréments de rotation issus de la capture Olala. Le producteur Q/K multiplie la phase complexe FP32 portée par l’incrément du token. Il garde 256 octets par tête pour la rotation courante et prépare les valeurs de la fenêtre pour les deux chemins Q et K. Au premier bloc, la phase est remise à l’identité. Le contrôle utilise la table de phases absolues sur les mêmes activations et le même chemin de récurrence.

Sur Krackan, le contrôle ABBA couvre **deux têtes et 16 blocs de huit tokens**. Face aux phases absolues, les écarts L2 relatifs maximaux sont de **4,13 × 10⁻⁶** pour les lectures et **2,82 × 10⁻⁷** pour l’état terminal. Face à l’oracle FP32, les deux images donnent environ 0,373 % et 0,266 % respectivement. Les sorties sont reproductibles bit à bit dans chaque bras aux fins des blocs de mesure. Chaque bras fournit 18 échantillons chronométrés après échauffement. Les médianes HRX donnent 1 095,571 µs pour l’absolu et 1 095,271 µs pour le portage. La différence est dans la dispersion des blocs.

Les incréments trigonométriques sont préparés sur l’hôte hors chronométrage. Ils occupent la même place que les phases absolues, soit 64 Kio dans les 225 Kio de paramètres des deux têtes. La récurrence porte l’état et la rotation à l’intérieur du dispatch. Ce contrôle conserve la publication DDR et la relecture B/C de la projection routée.

Lancer `mamba-prepare-qk.py` via l’environnement et le verrou de `quantized-tile-job.sh` avec `--route-recurrence --route-heads 2 --route-tokens 128 --route-carry-rotation`. Utiliser la capture `.work/results/mamba-m128-inputs.GYZJTavs`, le GGUF BF16 officiel et le bundle `.work/results/bf16-boundary.k9sofr3A/shared`. Précompiler les deux images avec la même commande et `--compile-only`. Les échantillons et diagnostics de compilation sont dans `.work/mamba-rotation/{compile,replay}.log`.

**English summary.** Two real Olala heads carry their FP32 complex rotary phase across sixteen causal blocks inside one AIE dispatch. The maximum relative difference against host absolute phases is 4.13e-6 for readouts and 2.82e-7 for terminal state. The paired run preserves the DDR B/C boundary and shows no measurable latency gain.

## Récurrence alimentée par les panneaux B/C réordonnés

Le graphe à quatre colonnes de projection assemble les deux moitiés des huit vecteurs B/C dans un BO HRX. Le DMA suivant extrait une fenêtre dans l’ordre côté, token, rang, canal exigé par Q/K. Le poids EBS8 réordonné change la correspondance des colonnes physiques. Le témoin garde le poids de référence et le drain en lignes. Les deux bras exécutent le même consommateur Q/K, les mêmes incréments de phase et la même récurrence. Les opérations privées du rejeu restent fournies par l’hôte.

Sur Krackan, le contrôle ABBA à deux têtes et 16 blocs de huit tokens valide **983 040 mots BF16** de projection après correspondance des colonnes. Les lectures et l’état terminal concordent **bit à bit**. Les deux bras donnent 0,373 % et 0,266 % d’écart L2 relatif maximal face à l’oracle FP32. Sur 18 échantillons par bras, les médianes HRX donnent **1 161,478 µs** en lignes et **1 138,959 µs** en panneaux. Le candidat coûte 9,640 µs de plus dans la première paire de blocs et 27,549 µs de moins dans la seconde. Cette dispersion limite l’attribution d’un gain.

Ce contrôle valide l’ordre des données jusqu’au consommateur causal. La projection publie encore C et le consommateur relit B/C depuis le BO DDR. La suppression de ces deux transferts pour les 1024 canaux représenterait 512 Kio logiques par M128 si le placement local préserve les autres sorties et l’ordre des fenêtres.

Ajouter `--route-panel-drain` à la commande de rotation portée. Pour isoler la compilation, définir `NPU_CACHE_HOME` sur `.work/mamba-panel-recurrence/cache` avant la précompilation et le rejeu sous verrou. Le premier essai a utilisé le drain historique, car la modification de la séquence sortait de portée avant l’abaissement. La correction conserve la séquence pendant la résolution du graphe. Les journaux du contrôle corrigé sont `.work/mamba-panel-recurrence/{compile-fixed,replay-fixed}.log`.

**English summary.** A paired hardware replay routes B/C from the reordered EBS8 projection into the phase-carrying Mamba recurrence through a panel-shaped DDR buffer. Projection, readout and terminal state are bitwise identical after applying the column map. It establishes a causal DDR reference for a future local route.

## Liaison locale des panneaux B/C vers la récurrence

Le graphe répartit la projection sur quatre colonnes et deux rangées. Huit tuiles d’extraction retiennent trois fragments BF16 de 64 × 64 et les associent au quatrième. Elles envoient les fenêtres par paires à deux MemTiles. Chaque MemTile joint quatre segments et peut garder quatre paires de 32 Kio. Trois tuiles restituent les fenêtres dans l’ordre causal et les diffusent au producteur Q/K de chaque tête. Les premières quatre vagues de projection n’ont plus de drain C vers le shim et le producteur Q/K n’a plus de lecture B/C depuis le BO DDR.

Les contrôles partagent la projection à deux rangées, les poids EBS8 réordonnés, les paramètres privés et la phase portée. Le candidat laisse intacts 131 072 mots canaris au début du BO C et les 851 968 autres mots concordent bit à bit avec le témoin. La lecture et l’état terminal concordent bit à bit sur 16 blocs de huit tokens. Les écarts maximaux face au contrôle FP32 sont de 0,373 % et 0,266 %. Le trafic B/C logique évité est de **256 Kio en écriture et 256 Kio en lecture** par dispatch. L’assemblage ajoute du trafic interne. Aucun compteur physique DDR n’a été relevé.

| Têtes | HRX, panneaux DDR | HRX, panneaux locaux | Variation |
|---|---:|---:|---:|
| 2 | 1 238,984 µs | 1 282,813 µs | +3,54 % |
| 4 | 1 239,725 µs | 1 281,313 µs | +3,35 % |

Chaque condition fournit 18 échantillons chauds en ABBA. NumPy reste hors chronométrage. La projection effectue 2,888 GOP utiles par appel et fournit environ 2,25 TFLOPS utiles sur le temps HRX de la chaîne locale. Cela inclut la récurrence des têtes sélectionnées. Les contrôles évaluent la parité et le coût de la liaison, sans mesure du rendement énergétique ou du débit d’Olala complet.

Le premier placement à quatre rangées a dépassé la capacité de routage entre les rangées 2 et 1, avec 36 flux pour 32 canaux. Le premier assemblage à huit fenêtres a aussi épuisé les 24 descripteurs du canal MemTile. Le regroupement par paires réduit le nombre de descripteurs. À quatre têtes, le placement déplace les deux ouvriers de dépaquetage vers la colonne 7 et répartit les DMA de paramètres sur des shims distincts pour dégager le budget BD des jointures. Les 31 tuiles sont réparties en huit pour la projection, huit d’extraction, trois de dépaquetage et relais, quatre pour Q/K et huit pour la récurrence. Les 48 têtes demandent donc une réutilisation temporelle du placement, avec douze lectures des fenêtres depuis une résidence commune en MemTile. Le graphe à une vague consomme ses fenêtres une seule fois.

Reprendre la commande du contrôle DDR avec `--route-local-bc` et `NPU_CACHE_HOME=.work/mamba-local-recurrence/cache`. À quatre têtes, utiliser `--route-heads 4 --route-lanes 4`. Précompiler avec `--compile-only`, puis exécuter sous le verrou du dépôt. Journaux `.work/mamba-local-recurrence/{compile-two-rows,replay,compile-four-heads-shims,replay-four-heads}.log`.

**English summary.** The four-head Olala M128 prototype keeps the B/C path on chip and preserves readouts and terminal states bitwise over sixteen causal blocks. It eliminates 512 KiB of logical B/C transfers per dispatch with a 3.35% HRX latency regression. The current placement supports one head wave. Scaling to 48 heads requires a replayable MemTile buffer and temporal reuse.

## Rejeu des MemTiles et RMS mutualisé

Le prototype à huit têtes stocke quatre paires de fenêtres de 32 Kio dans chacune des deux MemTiles. Chaque canal entrant publie un segment avec deux crédits de lecture. La chaîne MM2S lit toutes les paires dans l’ordre causal et boucle pour la seconde vague. La projection s’exécute une fois. Le premier abaissement a refusé un descripteur sans champ de libération. Une libération de valeur zéro sur un verrou dédié fournit ce champ sans ajouter de crédit. Le contrôle ABBA conserve le même poids réordonné et le même consommateur MIMO.

À deux vagues, les lectures et états terminaux concordent bit à bit. Le candidat évite une écriture et deux relectures B/C de 256 Kio en DDR logique. HRX mesure 1 775,331 µs contre 1 726,048 µs pour le témoin. Il faut relire les panneaux internes à chaque vague. Douze vagues demanderaient 3 Mio par frontière interne parcourue par le panneau complet, avant diffusion vers les quatre têtes. L’écart d’environ 494 µs entre les graphes locaux à quatre et huit têtes inclut le changement de routage. Une extrapolation linéaire donnerait environ 6,7 ms à 48 têtes. C’est un crible architectural, et la cible de 3,5 ms ne laisse qu’environ 202 µs par vague supplémentaire à partir du cas à quatre têtes.

Pour réutiliser le calcul comme les poids le sont dans FastFlowLM, le pack AIE calcule maintenant une fois le facteur RMS FP32 de chaque vecteur B/C et l’ajoute au panneau. Le consommateur Q/K conserve pondération apprise, biais et rotation par tête. M128 à quatre têtes passe de 4 096 à 1 024 réductions RMS. Les facteurs ajoutent 4 Kio de données uniques, soit 1,56 % du volume des panneaux internes avant diffusion. Le placement conserve le tuilage hiérarchique L1/MemTile et l’ordre de consommation étudiés dans [Striking the Balance](gemm-mlir-air-skills.md) et [la transposition FastTPS](transposition-fasttps-xdna2.md).

Sur Krackan, le contrôle ABBA avec RMS par tête donne **1 259,533 µs**, contre **1 191,887 µs** avec RMS mutualisé. Les deux paires de blocs gagnent respectivement 106,395 et 47,498 µs au niveau de leurs médianes. Les sorties de récurrence ont un écart L2 nul entre bras et conservent 0,373 % et 0,266 % d’écart face à l’oracle FP32. Le rendement utile de projection au périmètre de la chaîne passe de 2,29 à 2,42 TFLOPS. Les canaris et les sorties C publiées concordent. Un premier essai avec pas erroné a produit des valeurs non finies et est exclu. Le contrôle refuse désormais explicitement les erreurs non finies.

Pour reproduire, utiliser le graphe local précédent avec `--route-heads 8 --route-lanes 4` pour le rejeu, ou `--route-heads 4 --route-lanes 4 --route-local-bc-shared-rms` pour l’ABBA RMS. Journaux `.work/mamba-local-recurrence/{compile-eight-heads-locks,replay-eight-heads,compile-local-shared-rms-fixed,replay-local-shared-rms-fixed}.log`. Les compilations gardent les avertissements DMA déjà observés. NumPy reste hors chronométrage.

**English summary.** MemTile replay supports two four-head waves with exact recurrence outputs, at a 2.86% latency cost versus the paired DDR path. Sharing FP32 RMS factors in the local packing stage then lowers four-head HRX latency by 5.37% versus local per-head RMS. These are separate experiments. A twelve-wave deployment remains unqualified.

## RMS mutualisé sur deux vagues et trace des relais

Sur huit têtes, le pack fournit une seule fois les 1 024 facteurs FP32 B/C. Le rejeu résident les fournit aux deux vagues avec les panneaux. Le témoin calcule 8 192 facteurs dans les voies Q/K. La variante retire donc 7 168 réductions de 128 termes et autant de réciproques de racine. Elle ajoute 4 Kio de facteurs à la résidence et 8 Kio à la relecture. Le MM2S des deux MemTiles délivre **520 Kio** sur deux vagues, dont **512 Kio** de B/C. Le même volume traverse le lien logique dépaquetage → relais. Le relais transmet un flux de 520 Kio à quatre consommateurs par diffusion. Les quatre destinations représentent 2 080 Kio cumulés de charge utile, sans déduire le volume réellement parcouru sur chaque lien physique.

L’ABBA à 18 échantillons chauds par bras donne **1 764,291 → 1 709,294 µs HRX**, soit **−3,12 %**. Les deux variantes suppriment la même frontière DDR et conservent le même arrangement des états. Les lectures et l’état terminal donnent un écart L2 nul entre les bras, et les erreurs maximales face à l’oracle FP32 restent à 0,373 % et 0,266 %. Les contrôles canaris et la vérification de C concordent. Les 2,888 GOP utiles de projection correspondent à 1,69 TFLOPS au périmètre de la chaîne avec RMS mutualisé.

### Cycles observés aux relais

L’image de diagnostic retire un des huit drains de projection externe pour libérer une route à la trace. Le GEMM, le pack B/C et la récurrence restent actifs. Les lectures et l’état terminal concordent avec le témoin. La latence de référence provient de l’ABBA sans trace et avec les huit drains. Les durées ci-dessous sont lues entre le premier et le dernier marqueur de copie de chaque vague sur chaque cœur. Les temps de démarrage et le verrou final ouvert sont exclus.

| Tuile | Copies par vague | Cycles de copie par vague | Cycles bloqués sur verrou, vague 1 | Vague 2 |
|---|---:|---:|---:|---:|
| Dépaquetage (7,4) | 8 | 19 160 | 1 015 643 | 770 001 |
| Dépaquetage (7,5) | 8 | 19 160 | 1 431 812 | 770 001 |
| Relais commun (7,2) | 16 | 37 504 | 1 508 626 | 751 406 |

Une copie prend 2 395 cycles sur un dépaqueteur et 2 344 sur le relais. Entre les vagues, le relais observe 49 681 cycles de blocage sur 49 705 cycles. Les événements signalent l’attente sur verrou côté cœur. Ils ne distinguent pas un manque d’entrée, un manque de crédit en sortie et le service propre du DMA MemTile. Les durées de tuiles s’exécutent en parallèle. Le coût exposé oriente vers l’ordonnancement des fenêtres et la disponibilité de Q/K. Une optimisation de la seule boucle de copie aurait une cible nettement plus petite.

### Calculs et paramètres réutilisables

La multiplication de B/C normalisé par le gain appris est commune aux têtes, avec 917 504 valeurs scalaires dont le calcul pourrait être partagé sur M128 et huit têtes. Le chemin actuel conserve deux multiplications FP32 après le chargement BF16. Diffuser le résultat commun FP32 conserve leur ordre d’arrondi mais double presque le panneau. Le stocker en BF16 introduirait un nouvel arrondi avant l’ajout du biais. Les angles partagés et leur `tanh` se calculent une fois par token et sont déjà réutilisés côté hôte. Le produit par `dt`, la phase portée, le biais, les valeurs privées, les coefficients de décroissance et l’état restent propres à la tête.

Les gains appris sont statiques et communs. Le graphe transmet à nouveau 1 024 octets de gains par tête et par bloc, soit **128 Kio** sur les deux vagues. Les biais occupent 4 096 octets constants par tête et par bloc, soit **512 Kio** sur les deux vagues. La résidence des gains sur la durée du dispatch et des biais sur la durée de leur vague permettrait de réduire cette répétition avec la même arithmétique. Le gain de temps dépend du nouveau plan de paramètres et reste à mesurer.

Le benchmark utilise `--route-heads 8 --route-lanes 4 --route-local-bc --route-local-bc-shared-rms` avec les options du rejeu causal. Ajouter `--route-local-bc-counters` pour la trace et passer son JSON à `scripts/mamba-bc-counters.py`. Journaux `.work/mamba-local-recurrence/{replay-eight-shared-rms,replay-eight-trace}.log`. La trace brute est dans `.work/tmp/mamba-local-bc-trace-wrwzg2mq/trace.json`. Les tentatives qui conservaient tous les drains ont dépassé la coupure de routage de 32 canaux.

**English summary.** Shared RMS and resident replay run together for two four-head waves. Uninstrumented ABBA reduces median HRX time by 3.12% versus per-head RMS. The relay trace uses a diagnostic image with one projection output lane removed. It shows substantially more core lock-stall cycles than active copy cycles. It does not isolate raw MemTile DMA service time.

## Paramètres résidents et amorçage du premier bloc

L’export de la couche 0 produit une archive FP32 de 240 Kio pour les 48 têtes. Chaque enregistrement de 1 280 mots contient les gains B puis C, suivis des biais B puis C en ordre rang et canal. Le manifeste scelle le contenu par SHA-256. Le rejeu vérifie l’égalité des constantes archivées avec les tenseurs lus dans le GGUF Olala. Les deux premiers paquets de 640 mots fixent les gains et biais en L1 sur la tuile Q/K de chaque tête pour toute la vague. Chaque bloc fournit ensuite un paquet de 640 mots, dont 512 pour les incréments cos/sin, huit pour les métadonnées et 120 réservés. La tuile conserve 7,5 Kio de paramètres, phase du bloc comprise.

À deux vagues de quatre têtes, la charge de paramètres passe de **921 600 à 368 640 octets**, soit **540 Kio évités par dispatch**. En ABBA avec 18 observations chaudes par bras, HRX donne **1 718,318 → 1 725,623 µs**. Les lectures, l’état terminal et les sorties C publiées concordent bit à bit. NumPy reste hors chronométrage. La réduction des transferts ne retire aucun temps mesuré sur ce chemin. Le premier essai numérique avait réutilisé une table de phases absolues pour le paquet d’incréments. La correction conserve les incréments lors de l’assemblage.

### Dépendances et crédits

L’image de diagnostic retire deux voies de drain C pour créer la route de trace. Les marqueurs entourent chaque acquisition de FIFO, sans inclure les calculs. Le tableau indique les cycles bloqués sur verrou pour chaque vague. La trace s’arme après le début du premier acquittement de chaque acteur. Le premier intervalle incomplet est exclu. La projection et la récurrence exécutent le même calcul dans le diagnostic et les sorties conservées concordent.

| Acteur et dépendance | Vague 1 | Vague 2 |
|---|---:|---:|
| Dépaqueteur (7,4), disponibilité du DMA MemTile | 19 152 | 16 540 |
| Dépaqueteur (7,4), crédit du relais | 1 000 038 | 802 820 |
| Relais (7,2), disponibilité du dépaqueteur | 34 428 | 28 912 |
| Relais (7,2), crédit des consommateurs Q/K | 1 477 300 | 771 497 |
| Q/K (4,2), réception des paramètres du bloc | 316 | 316 |
| Q/K (4,2), réception B/C | 35 624 | 34 337 |
| Q/K (4,2), crédit de sortie vers les deux fragments de récurrence | 246 010 | 290 135 |

Une fenêtre reste en possession du relais jusqu’à sa diffusion vers les Q/K. Une tuile Q/K garde ensuite cette entrée jusqu’à obtention du crédit de sortie et préparation des panneaux. La récurrence possède l’état mis à jour par la fenêtre précédente. Elle libère le panneau Q/K après consommation de ses deux fragments. Les cycles ne s’additionnent pas entre tuiles. La trace identifie le crédit aval comme le premier goulet exposé sur les tuiles observées.

L’amorçage met en file les entrées privées et les paramètres du premier bloc et arme le drain de la première vague avant la projection. Une seule fenêtre est anticipée pour contenir l’occupation des files et préserver l’ordre causal. Ce recouvrement reprend le principe de progression par crédits de [FastTPS](transposition-fasttps-xdna2.md), les descripteurs bornés de [FastFlowLM](bfp16-fastflowlm.md) et la séparation des granularités de [Striking the Balance](gemm-mlir-air-skills.md).

À résidence identique et sur le graphe complet sans trace, l’ABBA mesure **1 709,404 → 1 682,519 µs** (−1,57 %), avec parité bit à bit. Dans le diagnostic, l’attente sur le crédit du relais diminue de 1 477 300 à 1 420 186 cycles sur la première vague. Une partie de l’attente se déplace vers les paramètres et l’entrée B/C de Q/K. Le bénéfice de seconde vague reste négligeable. Le rendement utile de projection rapporté au temps de la chaîne amorcée est de 1,72 TFLOPS. Le nombre de têtes et le périmètre restent ceux du rejeu.

Utiliser [l’exporteur](../scripts/export-mamba-resident-parameters.py) avec le GGUF officiel et `.work/mamba-resident/archive-v2` comme destination. Reprendre le rejeu RMS partagé à huit têtes avec `--route-parameter-archive .work/mamba-resident/archive-v2`. Ajouter `--route-prefill-first` pour comparer l’amorçage, ou `--route-local-bc-counters --route-fifo-trace` pour tracer les acquisitions. Le résumé `scripts/mamba-bc-counters.py --waits TRACE.json` valide le nombre et l’ordre des marqueurs. Journaux `.work/mamba-resident/{replay-v2,replay-trace,replay-prefill,replay-prefill-trace}.log` et résumés `waits{,-prefill}.json`.

**English summary.** Per-wave residency removes 540 KiB of repeated parameter traffic from the eight-head replay with identical recurrent results. Directional FIFO tracing identifies downstream credits as the main wait. Priming the first causal block ahead of projection reduces paired HRX latency by 1.57%, with no measurable change in the second-wave backpressure.

## Cadence du consommateur et microtuile 2×2

La mise à jour de l’état par fragment V32 parcourt quatre lignes de tuiles V, 16 colonnes d’état et cinq panneaux K. La microtuile 2×2 maintient quatre accumulateurs FP32. Deux sorties réutilisent chaque V mis à l’échelle et deux réutilisent chaque K transposé puis converti en BFP16EBS8. Le parcours des cinq panneaux et l’ordre des MAC de chaque sortie sont identiques. Les conversions de V et de K baissent chacune de 320 à 160 par fragment et fenêtre, soit 81 920 conversions évitées sur 16 fenêtres, huit têtes et deux fragments par tête. Le noyau ne crée aucun tampon scratch supplémentaire.

Sur Krackan, le contrôle ABBA à 18 échantillons par bras garde le même graphe local, la résidence des paramètres et le même amorçage. La médiane HRX passe de **1 621,897 à 1 338,629 µs** (−17,47 %). La projection publiée, les lectures et l’état terminal concordent bit à bit. Les erreurs maximales face à l’oracle FP32 restent de 0,373 % et 0,266 %. Le débit utile de projection rapporté au temps de la chaîne passe de 1,78 à 2,16 TFLOPS. Les transferts logiques de la chaîne restent identiques. NumPy reste hors chronométrage.

### Débit du consommateur face aux crédits

Deux captures de diagnostic observent la tuile Q/K (4,2) et un fragment de récurrence (5,2). Pour assurer le routage de la trace, l’image diagnostique retire trois voies externes de drain C. Les sorties de récurrence concordent avec celles du contrôle complet et leurs marqueurs délimitent les attentes et le calcul. Le tableau donne les cycles par tuile. Le premier intervalle incomplet de la première vague est exclu.

| Événement | Vague 1, témoin → microtuile | Vague 2, témoin → microtuile |
|---|---:|---:|
| Réception Q/K par la récurrence, verrou | 826 467 → 862 314 | 34 081 → 49 183 |
| Calcul de récurrence, actif | 796 340 → 491 064 | 796 340 → 491 064 |
| Crédit de sortie de récurrence, verrou | 16 → 16 | 301 → 301 |
| Crédit de sortie Q/K, verrou | 236 518 → 1 194 | 296 613 → 5 544 |

Le manque de Q/K dans le premier bloc inclut un intervalle de transition supérieur à 790 000 cycles. En seconde vague, l’exposition du manque de Q/K est faible face aux 796 340 cycles de calcul du témoin. Le Q/K amont reste pourtant bloqué près de 297 000 cycles sur ses crédits de sortie. L’accélération de la récurrence retire presque toute cette attente dans les deux vagues. Cela établit un déséquilibre de cadence en régime sur les fragments observés, distinct du transitoire du premier bloc. La récurrence reste majoritairement active avec la microtuile. Une trace instrumentée ne fournit pas la latence HRX du tableau ABBA.

### Budget L1 et périmètre de fusion

Le placement validé de Q/K (4,2) compte 16 640 octets B/C, 18 432 octets de Q/K, 2 560 octets pour le paquet entrant, 7 680 octets de paramètres résidents, 1 024 pour K porté et 256 pour la rotation. Avec les 4 416 octets de pile mesurée, le total est de **51 008 octets**. Un deuxième tampon producteur porte la somme à **69 440 octets**, pour 65 536 disponibles. Le placement échoue sur le tampon de paramètres de 7 680 octets. L’accélération du consommateur conserve la profondeur 1 et les mêmes flux. Ajouter un tampon ne change pas le débit stationnaire d’un consommateur moins rapide.

La fusion complète du producteur Q/K avec un fragment de récurrence cumulerait les entrées B/C, les paramètres Q/K, l’état FP32 V32, le panneau privé et le Q/K intermédiaire. Ces données dépassent déjà les 64 Kio avant les piles. Le second fragment de récurrence doit par ailleurs recevoir le même Q/K. Une fusion partielle exige un contrat de panneaux plus petits et une nouvelle preuve de cadence. Le chemin retenu partage des opérandes à l’intérieur de la mise à jour d’état, là où le gain est mesuré sans modifier la frontière.

Reprendre le rejeu par paramètres résidents avec `--route-prefill-first --route-tiled-state-update` pour l’ABBA. Les options `--route-local-bc-counters --route-fifo-trace --route-consumer-trace` tracent les acquisitions Q/K et le calcul de récurrence. Pour reproduire le rejet du double tampon producteur, spécialiser `--route-qk-depth 2 --route-compare-qk-depth --compile-only` à la place de l’option microtuile. Journaux `.work/mamba-qk-decoupling/replay-tiled.log`, `replay-{baseline,tiled}-trace.log`, `waits-{baseline,tiled}.json` et `compile-depth.log`. Les avertissements DMA du compilateur persistent.

**English summary.** A scratch-free 2×2 state-update microtile halves repeated operand conversions and improves paired eight-head HRX latency by 17.47% with bitwise parity. The recurrence trace confirms that steady-state producer backpressure nearly disappears as consumer compute drops. A second producer buffer exceeds the measured L1 budget.

## Passage à l’échelle et code machine Peano

L’image garde quatre voies de récurrence par vague, les seize fenêtres B/C en MemTile et des paramètres résidents par vague. Chaque cas est comparé en ABBA au noyau d’état historique à même largeur, avec 18 observations chaudes par bras et le même ordre de MAC par sortie. Les données C publiées, les lectures et l’état terminal concordent bit à bit entre les deux bras pour chaque largeur. Face à l’oracle FP32, l’erreur L2 relative maximale est respectivement de 0,373 % et 0,266 % à douze têtes, 0,373 % et 0,385 % à 24 têtes, et 0,392 % et 0,385 % à 32 têtes.

| Têtes | Vagues | HRX historique | HRX microtuile | Variation |
|---|---:|---:|---:|---:|
| 8 | 2 | 1 621,897 µs | 1 338,629 µs | −17,47 % |
| 12 | 3 | 2 100,180 µs | 1 752,901 µs | −16,54 % |
| 16 | 4 | 2 616,967 µs | 1 969,097 µs | −24,76 % |
| 24 | 6 | 3 890,805 µs | 2 789,044 µs | −28,32 % |
| 32 | 8 | 4 681,189 µs | 3 150,123 µs | −32,71 % |

Le point à 16 têtes a été mesuré après vérification des archives. Le banc historique n'acceptait pas cette forme. La mesure conserve la capture Olala, la résidence locale B/C, le RMS partagé, les quatre voies, la profondeur FIFO de 1 et l'objet Peano 2×2 des autres points. Les deux blocs candidats donnent 1 985,090 et 1 946,352 µs. Les deux images à 16 têtes partagent la transaction HRX. Le témoin et le candidat concordent bit à bit, avec 0,373 % et 0,385 % d'écart L2 en lecture et état terminal face à l'oracle FP32. Les journaux sont `.work/mamba-microtile-scaling/{compile,replay}-16.log`.

Les mesures à largeur différente proviennent de campagnes distinctes. Elles donnent environ 216 µs pour la vague ajoutée de 12 à 16 têtes, 410 µs par vague de 16 à 24 et 181 µs par vague de 24 à 32. Le témoin à 48 têtes ci-dessous emploie une comparaison de microtuiles différente. Cette série reste distincte des mesures du PDI résident 8/24 et des autres placements.

Les têtes-tokens traitées par ms passent de 765 à huit têtes à 1 300 à 32 têtes, parce qu’une projection unique est amortie sur davantage de têtes. Le débit utile du **GEMM seul rapporté à la durée HRX de toute la chaîne** passe en parallèle de 2,16 à 0,92 TFLOPS. Le travail de récurrence ajouté n’entre pas au numérateur de ce quotient. Ces deux chiffres décrivent le rejeu, et aucun ne constitue une mesure du pourcentage du potentiel matériel accessible.

### Empreintes et désassemblage

Le relevé `.work/mamba-microtile-scaling/identify-24.log` lie les deux images XCLBIN au jeu d’instructions HRX. La transaction est identique entre les bras. Les fichiers MLIR adressés des deux images lient `mamba_split_qk.o` à la tuile (5,2). Les objets Peano analysés ont pour SHA-256 `d3d6a60f324ec7f9d7d0454571a664987a985f786d8fceb24eaa88751edd3bb8` pour le témoin et `597d8956cef0bb753c2860a4542afc8d7ef0335e8f68fcac4735976e49343498` pour le candidat.

Le désassemblage de `mamba_block_correlation` montre les chargements vectoriels L1 `vlda`, les permutations `vshuffle` du K, les conversions vectorielles `vconv.bfp16ebs8.fp32` et les MAC matriciels `vmac.f` avec opérandes EBS8 en registres `ex`. Dans le groupe candidat à partir de `0x21cc`, `ex10` et `ex5` sont chacun utilisés par deux destinations et `ex1` et `ex8` sont chacun utilisés par deux valeurs V. Les quatre accumulateurs sont indépendants. Peano émet aussi des `vlda` et `vst` des registres de morceaux d’accumulateurs sur la pile. Le cadre principal passe de 3 520 à 4 288 octets et le code du symbole de 7 424 à 8 848 octets. La microtuile partage davantage d’opérandes même si la pression sur les registres augmente. Le comptage statique d’opcodes ne donne ni les comptes dynamiques d’accès L1 ni les conflits de banques.

Le décompte des boucles d’un fragment V32 donne 856 produits matriciels 8×8×8 par fenêtre, incluant la corrélation causale, la lecture, l’état entrant et sa mise à jour. Le nombre théorique d’opérations émises comprend des contributions masquées ou paddées. Rapportées aux intervalles de calcul actif du banc distinct à huit têtes, ces boucles donnent environ **8,81 → 14,28 MAC matriciels nominaux par cycle** pour la chaîne du fragment. La mesure temporelle vient de la trace, et l’inspection des objets à 24 têtes établit les instructions et le placement de l’opérateur. Elle ne répartit pas les cycles entre unités ni entre calculs utiles et padding.

Pour ces largeurs, reprendre le contrôle précédent avec `--route-tiled-state-update` et `--route-heads 12`, `16`, `24` ou `32`. Les journaux sont dans `.work/mamba-microtile-scaling/` et les listings `peano/{original,tiled}.asm` sont produits avec le `llvm-objdump` du SDK. Les mesures conservent les avertissements DMA déjà observés. NumPy reste hors chronométrage.

**English summary.** The same four-lane experimental placement runs up to 32 real Olala heads with bitwise agreement against the original state-update kernel. At 32 heads the 2×2 microtile reduces median HRX time to 3.150 ms. Peano object code confirms register reuse of two EBS8 operand pairs across four matrix MACs, with additional stack traffic. The measured marginal wave cost leaves insufficient budget for an unchanged twelve-wave extension.

## Premier témoin à 48 têtes

Une projection Olala M128 alimente douze vagues de quatre têtes. Les MemTiles conservent les 16 fenêtres B/C, Q/K propage la rotation FP32 dans chaque vague et les consommateurs portent leur état entre les fenêtres. L’ABBA compare la microtuile 2×2 éprouvée à une microtuile 1×2 à deux accumulateurs, avec les mêmes poids, gains, biais, paramètres de phase et plans de DMA. Les images diffèrent et leurs transactions HRX ont la même empreinte. Les lectures, l’état terminal et les sorties C publiées concordent bit à bit entre variantes. Les 48 têtes atteignent au maximum 0,392 % et 0,385 % d’erreur L2 relative face à l’oracle FP32. La continuité est validée sur les 128 tokens du dispatch.

| Variante | Médiane HRX | Médianes des deux blocs ABBA |
|---|---:|---:|
| 2×2 | 4 617,062 µs | 4 601,043 / 4 628,752 µs |
| 1×2 | 5 156,938 µs | 5 019,714 / 5 262,113 µs |

Le 1×2 coûte 539,876 µs de plus, soit 11,69 %. Le 2×2 valide le témoin fonctionnel à 48 et dépasse le repère de 3,5 ms de 1,117 ms. Face au point historique à 32 têtes, les quatre vagues supplémentaires coûtent environ 367 µs chacune en moyenne, comparaison entre deux campagnes. Les 48 têtes rejouent 3 120 Kio de panneaux et de facteurs à la sortie des MemTiles. Ce chiffre correspond à la charge utile logique du flux interne, sans compteur DDR physique. Le temps par dispatch n’est pas une mesure de débit sur Olala complet.

### Registres et cycles

Le listing Peano de l’objet lié à (5,2) confirme deux accumulateurs `dm0` et `dm1` dans le corps de mise à jour 1×2, autour de `0x1dd8`. Les deux instructions `vmac.f` réemploient le même V EBS8 dans `ex3`. En 2×2, quatre `vmac.f` réemploient les deux V et les deux K. Le cadre principal passe de 4 288 à 3 520 octets en 1×2. Le placement lié mesure 4 480 contre 3 712 octets de pile. Le coût payé est la conversion et la transposition d’un K pour chaque ligne V, là où le 2×2 partage K entre deux lignes V. Cela représente 160 conversions K supplémentaires par fragment et fenêtre, soit 245 760 sur les 48 têtes, deux fragments et 16 fenêtres. Les deux variantes gardent le même nombre nominal de MAC.

Les traces retirent trois drains C pour libérer leur route et conservent les sorties de récurrence. Sur le fragment (5,2), le calcul actif passe de **491 064 à 548 984 cycles par vague**. Les 438 272 MAC matriciels nominaux par fenêtre donnent respectivement 14,28 et 12,77 MAC par cycle de calcul actif en moyenne. Le compte inclut les contributions masquées ou paddées. Sur les onze vagues après démarrage, la médiane de blocage en sortie Q/K (4,2) passe de **5 505 à 49 239 cycles par vague**. Le blocage d’entrée du fragment descend de 49 184 à 34 081 cycles, cohérent avec un consommateur plus lent. Le premier bloc attend environ 0,86 million de cycles à l’entrée du fragment 2×2 dans cette image. Les durées de diagnostic ne sont pas ajoutées aux médianes de l’ABBA.

Conserver le 2×2. Le gain de pile du 1×2 ne couvre pas la perte de réutilisation native de K. Une microtuile plus large demanderait davantage d’accumulateurs que le 2×2, alors que Peano place déjà des valeurs intermédiaires sur la pile. La suite doit préserver le réemploi de K et V et réduire les valeurs simultanément vivantes dans la boucle, avant de chercher à augmenter le nombre d’accumulateurs.

Reprendre le contrôle par paramètres résidents avec `--route-heads 48 --route-tiled-state-update --route-two-acc-state-update` pour l’ABBA. Les options de trace existantes instrumentent le candidat. Omettre `--route-two-acc-state-update` pour tracer le 2×2. Résumer les marqueurs avec `mamba-bc-counters.py --waits --waves 12 TRACE.json`. Journaux, empreintes et listings dans `.work/mamba-48/`. NumPy reste hors chronométrage. Les avertissements DMA de compilation persistent.

**English summary.** The first full 48-head M128 causal replay is validated on Krackan. The 2×2 state microtile runs in 4.617 ms. A two-accumulator 1×2 variant uses 768 fewer stack bytes but repeats native K conversion, taking 5.157 ms with bitwise-identical results.

## Réutilisation et groupement à 48 têtes

Chaque contrôle ABBA conserve une projection M128, douze vagues, le RMS mutualisé, les paramètres résidents et l’amorçage du premier bloc. Les trois contrôles reproduisent les mots BF16 de projection publiés, les lectures et l’état terminal bit à bit. Les écarts maximaux face à l’oracle FP32 restent de 0,392 % et 0,385 %. Chaque bras fournit 18 échantillons chauds. NumPy reste hors chronométrage.

| Candidat face au 2×2 correspondant | Témoin HRX | Candidat HRX | Décision |
|---|---:|---:|---|
| V pondéré préencodé en EBS8 pour deux lignes, partagé entre huit paires n | 4 651,366 µs | 5 575,339 µs | Écarter |
| DMA de paramètres et opérandes privés groupés par vague | 4 648,666 µs | 4 655,741 µs | Garder comme option de compacité |
| S entrant converti en EBS8 une fois pour deux groupes de requêtes | 4 605,913 µs | 4 494,733 µs | Garder opt-in, confirmer le gain |

Le cache V retire 140 conversions par fragment et fenêtre dans la mise à jour d’état, à arithmétique fixe. Il ajoute des écritures et relectures d’éléments EBS8 en L1. La pile mesurée passe de 4 480 à 5 056 octets. La trace (5,2) donne 644 852 cycles actifs par vague, contre 491 064 dans la trace 2×2 antérieure. Son surcoût explique la régression de 19,9 %.

Les DMA groupés gardent le paquet d’amorçage et réunissent les phases résidentes et opérandes privés de chaque vague suivant leur ordre de consommation. Le volume de données reste identique. La transaction HRX passe de 239 988 à **81 036 octets**, une baisse de 66,2 %. La médiane change de 7,075 µs et reste dans la dispersion de la série. Ce criblage distingue la taille de la transaction du temps de service exposé à la récurrence.

Le partage de S tient deux readouts Q avant leur réduction et divise par deux les conversions EBS8 de l’état entrant dans cette phase. Le tableau local supplémentaire fait 1 Kio et la pile mesurée augmente de **2 176 octets**, jusqu’à 6 656. La médiane HRX gagne 111,180 µs dans l’ABBA, avec un gain de 212,580 puis de 76,376 µs dans les deux paires de blocs. La trace sur le fragment (5,2) donne 490 117 cycles actifs par vague contre 491 064 dans la trace de référence. La baisse de 947 cycles explique peu de l’écart global. Le crédit Q/K médian reste voisin de 5,4 kcycles en régime. Les comparaisons de trace utilisent l’image diagnostique qui retire trois voies externes de drain C. Elles ne constituent pas une mesure de la latence du graphe complet.

Utiliser le témoin à 48 avec une seule des options `--route-cache-v-state-update`, `--route-group-resident` ou `--route-pair-incoming-state`. Les preuves se trouvent dans `.work/mamba-cache-v/`, `.work/mamba-group-resident/` et `.work/mamba-pair-incoming/`. La cible de 3,5 ms et le débit d’Olala complet restent ouverts.

**English summary.** Three paired 48-head tests preserve numerical parity. Caching scaled V increases latency, and grouped DMA shortens the transaction without reducing median device time. Sharing incoming state conversion across two query groups gives a modest ABBA gain with almost unchanged active compute in the diagnostic trace and a larger stack frame.

## Réaffectation des tuiles et coût des opérandes privés

Le témoin à deux dispatchs reprend la projection FastFlowLM M128 et ses poids EBS8 Olala couche 0. Le deuxième dispatch réaffecte les tuiles de projection à la récurrence. À huit voies, les lignes 2, 3 et 4 portent huit Q/K et seize fragments V32. Une tuile en (1,5) calcule le RMS commun. Quatre MemTiles fractionnent les paquets privés et regroupent les résultats par groupe de quatre têtes. Les seize blocs causaux, les états FP32, la phase portée et la microtuile EBS8 2×2 sont identiques dans les deux bras. L'ajout de quatre voies fait passer le traitement de douze à six vagues.

Le DMA shim prélève B/C sur la projection en lignes et construit un panneau par bloc sans copie CPU. *Striking the Balance* motive ce prélèvement multidimensionnel et le tuilage distinct pour le stockage et le calcul. *FastTPS* motive la diffusion d'un intermédiaire commun et l'émission dans l'ordre de consommation. Le chemin conserve les images et les opérandes EBS8 de *FastFlowLM*, ainsi que ses dispatchs HRX. [Striking the Balance](https://arxiv.org/html/2512.13282v1#S4) · [FastTPS](https://arxiv.org/html/2607.11211v1#S3) · [FastFlowLM Dev Kit](https://github.com/ROCm/FastFlowLM/tree/main/flm-dev-kit)

L'hôte produit les phases incrémentales, les coefficients de décroissance, V et les portes SiLU–MIMO en C++/OpenMP à partir de la sortie BF16 réelle. Les coefficients appris sont chargés une fois. Le producteur écrit directement **10 715 136 octets** de paquets privés dans des BO HRX préalloués. Le BO de paramètres occupe **2 211 840 octets**, dont 245 760 octets de gains et biais statiques. La chaîne murale comprend la projection, l'invalidation de la projection, la production native, la synchronisation HRX, la récurrence et l'invalidation de la sortie. NumPy ne participe qu'à la préparation des contrôles et aux comparaisons hors chronométrage. La capture d'activation, le chargement du modèle, la compilation et les autres couches sont hors mesure.

| Contrôle ABBA M128, 48 têtes | Récurrence HRX | Chaîne murale | Lectures B/C logiques depuis DDR pendant la récurrence |
|---|---:|---:|---:|
| 4 voies, 12 vagues → 8 voies, 6 vagues | 4 577,898 → 3 513,677 µs | 12 753,030 → 11 418,921 µs | 3 072 → 1 536 Kio |
| 8 voies, DDR → MemTile avec panneaux bruts | 3 489,453 → 3 551,355 µs | 10 937,992 → 11 024,058 µs | 1 536 → 256 Kio |
| 8 voies, DDR → MemTile avec RMS résident | 3 481,424 → 3 548,436 µs | 10 879,539 → 11 218,714 µs | 1 536 → 256 Kio |

Chaque bras contient deux blocs de neuf échantillons chauds. Les trois séries ont leur propre contrôle. Le signe du gain à huit voies est le même dans les deux paires, avec 1 074 et 1 063 µs gagnées en récurrence. Les lectures et l'état terminal concordent bit à bit entre les bras sur les 48 têtes et 16 blocs causaux. L'erreur L2 maximale face à l'oracle FP32 est de 0,392 % en lecture et 0,383 % pour l'état terminal. Le débit Q/K et récurrence passe de 1 342 à 1 749 têtes-tokens/ms dans la première série. La projection HRX de cette chaîne alternée est proche de 2,64 ms dans les deux bras. Les 3,51 ms mesurent Q/K et récurrence après projection, et le débit rapporté couvre le traitement des têtes sur cette couche. La continuité est vérifiée à l'intérieur de M128. Le passage de l'état entre dispatchs M128, les tokens/J et le débit d'Olala complet restent à mesurer.

Dans la mesure séparée du producteur, préparation et publication des deux BO prennent 8 197,855 µs avec un thread et 4 297,515 µs avec quatre threads. La synchronisation de cache à quatre threads prend une médiane de 198,261 µs. Les 1 966 080 mots V sont exacts face à la préparation de référence. Quinze mots changent sur 1 572 864 mots de portes, avec une erreur L2 de 2,72 × 10⁻⁵. L'écart absolu maximal est de 3,58 × 10⁻⁷ pour les phases et de 4,17 × 10⁻⁷ pour les poids de récurrence. Les deux placements de récurrence reçoivent le même contenu réordonné et le même producteur natif.

Le rejeu brut garde 16 panneaux de 16 Kio en MemTile et exécute le RMS à chaque vague. Avec le RMS résident, la tuile normalise en entrée et publie 16 panneaux enrichis de 16 640 octets vers la MemTile (1,1). Les deux canaux DMA enchaînent chacun 16 descripteurs. Une diffusion circuit vers les huit Q/K réutilise chaque panneau six fois avec des crédits locaux. Ce placement rassemble les panneaux dans un ensemble partagé de **260 Kio** et ramène le nombre d'invocations du RMS de **96 à 16** par M128 face au contrôle DDR à huit voies. Dans les deux paires, il coûte quand même 75,5 puis 69,7 µs HRX supplémentaires. Le trafic DDR acheminé par le graphe baisse de 1,25 Mio, d'après les descripteurs. Aucun compteur physique DDR n'a été relevé. Ces essais n'isolent pas le coût de chaque transfert ni l'attente de chaque verrou. Garder la diffusion expérimentale et conserver le bras DDR comme référence de latence à huit voies.

Dans le graphe local historique à quatre voies, doubler la profondeur des deux sorties de dépaquetage échoue sur (7,5). Le récepteur de paire occupe 33 280 octets, le premier panneau 16 640 octets et la pile 1 024 octets. Le second panneau de 16 640 octets dépasse le budget L1 de 2 048 octets. Cette variante a été retirée. Le journal de compilation reste sous `.work/mamba-local-bc-overlap/compile.log`.

### Reproduction

Utiliser la capture `.work/results/mamba-m128-inputs.GYZJTavs`, le bundle `.work/results/bf16-boundary.k9sofr3A/shared` et l'archive `.work/mamba-resident/archive-v2`. Configurer les chemins temporaires et les caches dans le dépôt. Compiler hors du créneau matériel.

```bash
work="$PWD/.work"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" NPU_CACHE_HOME="$work/mamba-wave-overlap/cache"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"
export OMP_PROC_BIND=close OMP_PLACES=cores
mkdir -p "$work/mamba-wave-overlap"
g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fPIC -shared \
    src/mamba_private_host.cc -o "$work/mamba-wave-overlap/libmamba-private.so"
"$work/iron/bin/python" -B scripts/mamba-wave-bank.py --compile-only --compare-replay rms
flock -w 60 "$work/results/decode-state.lock" timeout -k 5 55 \
  "$work/iron/bin/python" -B scripts/mamba-wave-bank.py --compare-replay rms \
  --capture "$work/results/mamba-m128-inputs.GYZJTavs" \
  --model "$work/models/Olala-v1.0-mini-7A1B-bf16.gguf" \
  --projection-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
  --parameter-archive "$work/mamba-resident/archive-v2" \
  --private-library "$work/mamba-wave-overlap/libmamba-private.so"
```

Omettre `--compare-replay` dans les deux appels pour les quatre contre huit voies. Choisir `--compare-replay raw` pour le rejeu avant RMS. Les journaux `replay-bank.log`, `replay-memtile.log`, `replay-memtile-rms.log` et `measure-private.log` sont dans `.work/mamba-wave-overlap/`. Les empreintes des images et transactions de la série RMS figurent dans `compile-rms-artifacts.log`. Le rejeu par images explicites ne compile pas pendant le créneau.

**English summary.** Reassigning tiles between two dispatches gives the 48-head M128 recurrence eight parallel lanes and cuts it from twelve to six waves. With the same EBS8 2×2 kernel and native host preparation included, paired recurrence HRX goes from 4.578 to 3.514 ms and layer replay wall time from 12.753 to 11.419 ms. Readout and terminal state agree bit for bit between arms. Replaying B/C from a MemTile saves 1.25 MiB of logical DDR reads. Storing the RMS factors as well cuts RMS invocations from 96 to 16, yet adds 67 µs of recurrence HRX time against the paired DDR control. Both replay variants remain experimental. The existing single-image path remains the causal reference.

## Préparation privée groupée et continuité entre fenêtres M128

Le producteur déplace à l'initialisation des BO les index de bloc, le coefficient de saut, l'epsilon et les zéros de bourrage. Ces zones occupent 1 056 Kio dans les paquets privés et les phases. Elles restent présentes sur le fil DMA. L'archive fournit 240 Kio de gains et biais Q/K par couche. Les matrices apprises MIMO X/Z/O occupent 144 Kio de FP32 et se chargent une fois côté hôte, avec 384 octets pour le biais de pas et le coefficient de saut. Leur disposition est contiguë selon tête, rang et fragment. Les valeurs V arrondies en BF16 sont réutilisées aux quinze jointures d'un M128. Cela évite 184 320 multiplications et conversions par fenêtre et couche pour 48 têtes. À la première jointure d'un M128 continu, le producteur utilise la dernière ligne BF16 de la projection précédente.

Les incréments trigonométriques, les coefficients de décroissance, la multiplication X–MIMO et les portes SiLU–MIMO dépendent de la projection courante. Le tanh des 32 angles est réutilisé par toutes les têtes d'une même fenêtre. Chaque groupe dispose de ses propres BO de sortie et écrit directement dans l'ordre lu par le DMA. La publication HRX est une synchronisation de cache sur les BO préalloués. Elle se mesure séparément de la soumission et de l'attente NPU.

| Olala M128, quatre threads, médianes de 18 observations | Préparation native | Publication des BO | Total mural |
|---|---:|---:|---:|
| Producteur initial, contrôle du profil à deux vagues par groupe | 4 225,296 µs | 190,112 µs | 4 415,326 µs |
| Producteur groupé avec padding préinitialisé | 3 434,085 µs | 194,942 µs | 3 629,727 µs |

Les paquets privés et paramètres concordent bit à bit entre les deux bras. Le total gagne 17,8 %. Le profil instrumenté attribue 6 635 µs CPU cumulées à SiLU–MIMO (65,2 %), 2 302 à V (22,6 %), 587 aux portes scalaires et coefficients de décroissance élémentaires (5,8 %), 525 aux phases (5,2 %) et 122 aux coefficients assemblés (1,2 %). Le tanh partagé coûte 15,7 µs murales. Les temps cumulés additionnent les durées des threads. Ces mesures n'incluent ni projection ni récurrence. [Producteur C++](../src/mamba_private_host.cc) · [Banc de publication](../scripts/mamba-wave-pipeline.py)

### Admission par groupes et état causal

Le graphe conserve huit voies et six vagues au total. Il peut exécuter une, deux ou six vagues par dispatch. Le producteur traite un seul groupe à la fois sur un exécuteur hôte dédié. Dès qu'un groupe est prêt, l'hôte le soumet à HRX et laisse l'exécuteur préparer le groupe suivant dans des BO disjoints. Une fenêtre suivante ne réutilise le dernier V de projection, la dernière clé, la rotation et l'état qu'après achèvement de la fenêtre précédente. L'état FP32 est réinjecté depuis le BO de sortie précédent, sans transposition hôte. Les paramètres et les opérandes privés réutilisent leurs canaux existants pour charger les données causales. Les dispositions de panneaux EBS8 et le noyau 2×2 sont conservés. [HeteroMosaic, admission par dépendances et coût du changement de contexte](https://arxiv.org/html/2607.12839v4#S5) · [FastFlowLM Dev Kit](https://github.com/ROCm/FastFlowLM/blob/main/flm-dev-kit/README.md)

Le BO de sortie range les 16 blocs de lecture et les 16 blocs d'état de chaque fragment de tête dans des suites contiguës. Le DMA lit les 4 096 valeurs d'état FP32 de chaque fragment en trois paquets de 1 744. Le troisième paquet chevauche le deuxième et le noyau ne copie que ses 608 dernières valeurs. Cela transporte 1 962 Kio d'état en entrée par M128, dont 1 536 Kio utiles. Les clés et la phase partagent un paquet de 640 mots par tête sur le FIFO des paramètres, soit 120 Kio logiques dans chaque sens, dont 60 Kio utiles. Le temps HRX comprend ces transferts et les sorties. Aucun compteur physique DDR n'a été relevé.

| ABBA Krackan, trois fenêtres M128 consécutives, 48 têtes | Chaîne murale | Récurrence HRX | Recouvrement mural CPU et appels de récurrence |
|---|---:|---:|---:|
| Six groupes de huit têtes, série → pipeline, mêmes dispatchs | 35 473,549 → 26 492,478 µs | 12 911,626 → 12 925,603 µs | 0 → 8 840,748 µs |
| Un groupe de 48 têtes en série → trois groupes de 16 en pipeline | 31 256,268 → 26 400,793 µs | 10 831,677 → 11 630,777 µs | 0 → 6 369,919 µs |

Cinq échantillons chauds par passage, deux passages par bras, quatre threads de préparation. Le gain mural atteint 25,3 % à nombre de dispatchs identique. Le groupe de seize têtes gagne 15,5 % face au témoin à un dispatch de récurrence par M128, malgré 799 µs supplémentaires de récurrence HRX sur trois fenêtres. Les deux paires gagnent 5 009 et 4 627 µs. Les intervalles communs mesurent le chevauchement avec les appels HRX hôte et englobent la publication et la soumission. Le gain est mesuré sur cette couche Olala et ne donne ni rendement matériel absolu, ni tokens/J, ni débit Olala complet.

Dans les deux ABBA, lectures, état, phase et clé concordent bit à bit entre bras pour les trois fenêtres. La première fenêtre reproduit exactement les lectures et l'état du témoin historique huit voies à état nul. Les 384 activations successives viennent de la même capture Olala M512, et l'oracle FP32 continu donne une erreur L2 maximale de **0,294 %** en lecture et **0,349 %** pour l'état. L'écart absolu maximal de phase complexe est de **2,98 × 10⁻⁴**. Remettre à zéro le carry à la dernière fenêtre change la lecture de 22,9 % et l'état de 49,5 % en erreur L2. NumPy reste hors chronométrage.

Retenir trois groupes de seize têtes comme première référence de recouvrement. Le graphe historique à huit voies garde son rôle de témoin à zéro. Les deux variantes groupées ont des temps muraux proches dans des séries distinctes. Le choix de seize têtes réduit de six à trois les dispatchs de récurrence par M128. Le rejeu MemTile expérimental n'entre pas dans cette étape.

### Reproduction du recouvrement

Préparer les environnements du rejeu précédent. Compiler le producteur et les images hors créneau. Employer l'image huit voies DDR existante pour le contrôle bit à bit de la première fenêtre.

```bash
work="$PWD/.work"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" NPU_CACHE_HOME="$work/mamba-wave-pipeline/cache"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"
export OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1
mkdir -p "$work/mamba-wave-pipeline/images"
g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fPIC -shared \
    src/mamba_private_host.cc -o "$work/mamba-wave-pipeline/libmamba-private.so"
for waves in 2 6; do
  "$work/iron/bin/python" -B scripts/mamba-wave-packed.py --waves "$waves" \
      --artifacts "$work/mamba-wave-pipeline/images" || exit
done
flock -w 60 "$work/results/decode-state.lock" timeout -k 5 55 \
  "$work/iron/bin/python" -B scripts/mamba-wave-pipeline.py --windows 3 --group-waves 2 --compare-group-waves 6 \
  --capture "$work/results/flm-shared-expert/routes-m512/m_00_00_in.bin" \
  --model "$work/models/Olala-v1.0-mini-7A1B-bf16.gguf" \
  --projection-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
  --parameter-archive "$work/mamba-resident/archive-v2" \
  --private-library "$work/mamba-wave-pipeline/libmamba-private.so" \
  --artifacts "$work/mamba-wave-pipeline/images" \
  --zero-reference "$work/mamba-wave-overlap/images/eight_ddr"
```

Compiler `--waves 1` et utiliser `--group-waves 1` sans `--compare-group-waves` pour le contrôle à dispatchs identiques. Utiliser `--profile-private --windows 1 --group-waves 2 --samples 9 --warmup 3` et la capture `.work/results/mamba-m128-inputs.GYZJTavs/m_00_00_in.bin` pour décomposer la préparation et la publication. Journaux `profile-private-preinit-w2.log`, `replay-packed-w1.log`, `replay-packed-w2-vs-w6.log` et empreintes des images dans `.work/mamba-wave-pipeline/`.

**English summary.** Static packet fields and padding are prepared once, and the BF16 V tail is reused at internal block boundaries. Total CPU preparation and HRX publication drops from 4.415 to 3.630 ms. With eight lanes and six waves, admitting two waves at a time overlaps host preparation with recurrence and reduces the three-window replay from 31.256 to 26.401 ms against a causal six-wave serial dispatch. Readout, FP32 state, BF16 key and phase are bit-identical between schedules. The independently checked oracle covers all 384 tokens of one Olala layer.

## SiLU–MIMO en AVX-512 sur Zen 5

Le criblage part du pipeline à huit voies, six vagues et trois groupes de seize têtes. SiLU–MIMO représentait 65 % du temps CPU cumulé de préparation privée. Les gains plausibles concernent l'attente de disponibilité du premier groupe et les bulles entre groupes. Ils dépendent du recouvrement réel et de l'état causal disponible. Les trois options conservent le même modèle et la même précision de panneaux en sortie.

| Option | Publication dans le format de la récurrence | Coût exposé et décision |
|---|---|---|
| Zen 5, AVX-512 | Écriture BF16 directement dans les tuiles 8×8 des BO HRX préalloués. Poids MIMO FP32 réutilisés, aucun tampon FP32 de portes matérialisé. | Priorité. L'image NPU, les formats DMA, l'état causal et le nombre de soumissions restent identiques. Une seule dépendance CPU → HRX par groupe comme pour le témoin. |
| AIE2P, production locale | Une variante distincte lirait Z depuis la projection et produirait les portes sur des tuiles dédiées, avec les panneaux consommés par FIFO. Elle pourrait retirer jusqu'à 3 Mio de publication de portes par M128. | Le graphe à huit voies occupe 25 tuiles. Cette variante devrait prouver le placement, la disponibilité des ports et une cadence qui alimente 16 fragments V32 sans rallonger la récurrence. L'ancienne fusion dans le cœur consommateur reste écartée. Elle avait ajouté 96 µs HRX sur le contrôle à une tête et 5,61 ms sur l'ancien graphe M128 à 48 têtes qui préparait aussi V. [Acquis AIE](budget-aie2p-olala.md#panneaux-v-et-silumimo) · [Mesures historiques](history/status-2026-12-08.md) |
| Radeon 840M, quatre CU asynchrones | Le GPU pourrait lire jusqu'à 768 Kio de Z BF16 strié et générer 3 Mio de portes BF16 par M128 dans l'ordre des BO. Un shader aurait besoin d'un partage des BO et d'une publication GPU → NPU vérifiés. | Admission conditionnée par le temps GPU, la jointure et la contention mémoire. La cohérence et le partage avec HRX restent à qualifier. Le retour par un tampon intermédiaire ajouterait 3 Mio de copie de sortie par M128. Les précédents déports Vulkan d'autres opérateurs n'établissent pas un coût pour SiLU–MIMO. [Audit de partage](heteromosaic-olala.md#architecture-et-ordre-dexamen) · [Historique Radeon](radeon.md) |

L'ordonnanceur reprend de *HeteroMosaic* la comparaison sur le chemin critique et les admissions par dépendances. Les lectures vectorielles et l'écriture dans la disposition finale suivent la continuité d'opérateurs de *FastTPS* et les panneaux spécialisés de *FastFlowLM*. [HeteroMosaic](https://arxiv.org/html/2607.12839v4) · [FastTPS](https://arxiv.org/html/2607.11211v1) · [FastFlowLM](https://github.com/ROCm/FastFlowLM/blob/main/flm-dev-kit/README.md)

Le producteur AVX-512 traite 16 canaux à la fois, élargit Z BF16, applique le MIMO, évalue l'exponentielle FP32 via `libmvec`, arrondit en BF16, puis écrit deux bandes de huit canaux directement dans les tuiles de destination. Les voies proches d'une frontière d'arrondi BF16 et les résultats non finis sont réévalués avec le chemin scalaire. Le test d'ISA vérifie AVX512F/BW/VL avant de sélectionner la fonction. L'option reste expérimentale et la bibliothèque scalaire se compile sans `libmvec`. Compilation et mesures effectuées avec GCC 15.2 et glibc 2.43.

| Contrôle apparié, quatre threads | Scalaire | AVX-512 |
|---|---:|---:|
| Préparation privée murale M128 | 3 542,741 µs | 1 649,301 µs |
| Publication HRX isolée M128 | 192,981 µs | 195,997 µs |
| Préparation et publication M128 | 3 736,452 µs | 1 843,752 µs |
| Attente du premier groupe, cumul sur trois M128 | 3 645,902 µs | 1 748,897 µs |
| Attente des groupes suivants, cumul sur trois M128 | 871,566 µs | 5,310 µs |
| Q/K et récurrence HRX, cumul sur trois M128 | 11 701,448 µs | 11 664,797 µs |
| Chaîne murale sur trois fenêtres M128 | 26 618,558 µs | 23 798,849 µs |

Le profil de préparation compare 18 observations chaudes par bras, le rejeu causal 14 par bras, dans l'ordre ABBA. La préparation avec publication gagne 50,7 % et la chaîne murale 10,6 %, avec 2 791 et 2 866 µs gagnées dans les deux paires. Le profil du candidat attribue 1 349 µs CPU cumulées à SiLU–MIMO, contre 6 635 µs dans le profil scalaire antérieur. V devient le premier poste, à 2 346 µs CPU cumulées. Le changement de cadence réduit le délai de mise à disposition pour le NPU. Son débit utile au périmètre Q/K et récurrence HRX reste proche de **1 575 → 1 580 têtes-tokens/ms**. Au périmètre de la chaîne murale, il passe de **692 à 774 têtes-tokens/ms**. Aucun de ces compteurs ne donne l'occupation des unités matricielles ou le pourcentage du potentiel matériel.

À deux threads AVX-512 face à quatre, la chaîne remonte de 23 917,124 à 26 434,816 µs (+10,5 %) et l'attente des groupes suivants de 5,325 à 683,034 µs. Garder quatre threads pour cette charge. Les trois fenêtres donnent des paquets privés et des paramètres exacts entre scalaire et AVX-512. Lectures, phase, K et état FP32 sont exacts entre les deux bras AVX/scalaires et la première fenêtre est exacte face au témoin à état nul. Les erreurs maximales face à l'oracle continu restent de 0,294 % pour les lectures et de 0,349 % pour l'état. NumPy reste hors chronométrage. La preuve couvre une couche et trois fenêtres de la capture. L'admission du premier groupe reste exposée environ 0,58 ms par M128. Les deux autres options n'ont pas été rejouées et devraient améliorer ce chemin critique, synchronisation et contention comprises, pour être retenues.

### Reproduction AVX-512

Réutiliser les images `packed_w2` et `eight_ddr` et les chemins du protocole causal précédent. Compiler hors du verrou matériel. Employer les mêmes variables `OMP_PROC_BIND`, `OMP_PLACES` et `OPENBLAS_NUM_THREADS`.

```bash
work="$PWD/.work"
mkdir -p "$work/mamba-silu-simd"
TMPDIR="$work/tmp" g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fPIC -shared \
    -DOLALA_PRIVATE_AVX512 src/mamba_private_host.cc -lmvec -o "$work/mamba-silu-simd/libmamba-private.so"
flock -w 60 "$work/results/decode-state.lock" timeout -k 5 55 \
  "$work/iron/bin/python" -B scripts/mamba-wave-pipeline.py --compare-simd \
  --windows 3 --group-waves 2 --threads 4 --samples 7 --warmup 3 \
  --capture "$work/results/flm-shared-expert/routes-m512/m_00_00_in.bin" \
  --model "$work/models/Olala-v1.0-mini-7A1B-bf16.gguf" \
  --projection-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
  --parameter-archive "$work/mamba-resident/archive-v2" \
  --private-library "$work/mamba-silu-simd/libmamba-private.so" \
  --artifacts "$work/mamba-wave-pipeline/images" \
  --zero-reference "$work/mamba-wave-overlap/images/eight_ddr"
```

Remplacer `--compare-simd` par `--compare-simd-threads 2` pour la sensibilité à l'occupation CPU. Pour le profil privé, utiliser `--compare-simd --profile-private --windows 1 --group-waves 2 --samples 9 --warmup 3` avec la capture `.work/results/mamba-m128-inputs.GYZJTavs/m_00_00_in.bin`. Journaux `profile-avx512.log`, `replay-avx512.log` et `replay-threads.log` dans `.work/mamba-silu-simd/`.

**English summary.** AVX-512 SiLU–MIMO emits the final BF16 gate tiles into the existing HRX buffers. It reduces private preparation and publication from 3.736 to 1.844 ms and the three-window causal replay from 26.619 to 23.799 ms with the same NPU image. Inputs and recurrent outputs match bit for bit over the observed 384 tokens. Two AVX-512 threads were slower than four. AIE2P and Radeon 840M were screened against the measured scheduling and handoff costs.

## Amorçage anticipé, V SIMD et mixer complet face à GGML

V fusionne le produit de X BF16 et des poids MIMO FP32, l'arrondi BF16 et deux transposées 8×8. Les écritures ciblent directement les tuiles des BO privés HRX. Le dernier V reste en BF16 pour la jointure suivante. Le contrôle utilise SiLU–MIMO AVX-512 et quatre threads dans les deux bras.

Une fois la projection de la fenêtre suivante disponible, le producteur peut préparer ses seize premières têtes pendant le dernier appel NPU de la fenêtre courante. Deux emplacements alternent pour les BO de ce premier groupe. Les autres groupes réutilisent leurs BO et la récurrence suivante prend l'état FP32 et le carry en sortie de la fenêtre précédente. Le contrôle du recouvrement groupe également les trois projections d'entrée. Chaque essai mesure donc une différence propre.

| ABBA trois M128, huit voies | Chaîne murale | Admission du premier groupe, cumul | Q/K et récurrence HRX |
|---|---:|---:|---:|
| V scalaire → V AVX-512, même ordre alterné de projections | 23 965,126 → 23 261,527 µs | 1 927,294 → 1 189,306 µs | 11 644,722 → 11 648,061 µs |
| Projections groupées, sans → avec anticipation du premier groupe | 15 778,939 → 14 992,745 µs | 1 175,896 → 398,637 µs | 8 423,831 → 8 448,390 µs |

Chaque comparaison utilise 14 observations par bras et les 384 premiers tokens de la capture M512 Olala couche 0. Les deux paires favorisent chaque candidat. Les paquets privés, lectures, états, phases et clés concordent bit à bit. Les deux séries utilisent des ordres de projection différents. L'écart entre leurs temps absolus ne constitue pas un contrôle apparié du changement de contexte.

### Mixer complet apparié

Les deux bras partent de la même capture FP32 `m_00_00_in.bin`, des mêmes poids GGUF Olala v1.0-mini-7A1B, d'un état initial nul et de trois fenêtres M128 successives. Les deux s'arrêtent à la sortie FP32 de la projection `blk.0.attn_output.weight`, avant le résidu géodésique et le MoE. Ce mixer n'a pas de normalisation ni de biais après la lecture récurrente. Les poids pré-empaquetés, BO et graphes sont alloués à l'avance comme pour un modèle chargé. Les deux jeux de poids FastFlowLM ont été réempaquetés hors chronométrage depuis ce GGUF. Les poids préexistants concordent octet par octet. L'affinité commune est constituée des cœurs physiques 0, 2, 4 et 1 de Krackan. Le banc restaure ce masque hors chronométrage lorsque le pool GGML a épinglé son thread appelant.

Le témoin construit le graphe natif avec les projections statique et dynamique GGML, la récurrence native `ggml_mamba3_mimo_inplace` et la projection de sortie GGML. Il réinitialise son cache et l'actualise en place. Le candidat chronomètre la préparation FP32→BF16 de l'entrée, les deux projections FastFlowLM, la préparation privée, le graphe causal, l'assemblage BF16 du readout dans le dernier BO, les synchronisations HRX et la publication finale FP32. Les trois activations d'entrée sont déjà disponibles au début, ce qui autorise le groupement des images de projection. Le temps comparé est la durée du lot de trois fenêtres et ne donne pas la latence de la première sortie.

| ABBA Krackan, médianes de 14 observations par bras | GGML natif | Chaîne CPU/NPU |
|---|---:|---:|
| Mixer complet, 384 tokens | **29 598,942 µs** | **16 377,268 µs** |
| Débit utile de la couche, tokens/s | 12 973 | 23 447 |
| Projection d'entrée, mural | — | 1 885,394 µs |
| Q/K et récurrence, mural avec appels et jointures HRX | — | 10 006,429 µs |
| Assemblage readout et arrondi BF16 | — | 356,619 µs |
| Projection de sortie et invalidation, mural | — | 3 239,519 µs |
| Conversion de sortie FP32 | — | 60,168 µs |

L'hybride réduit la durée totale de 44,7 %. Les deux paires gagnent 13,245 et 13,064 ms. Les sous-mesures sont des médianes séparées. La préparation privée anticipée se recouvre avec les appels NPU, et l'attente cumulée des premiers groupes est de 425,101 µs.

La sortie finale varie de 0,238 à 0,265 % en L2 face à GGML. Face au mixer GGML natif, l'écart de phase complexe atteint 0,396 et l'erreur L2 de l'état 6,26 % sur la tête la plus affectée. Quand GGML reçoit en diagnostic les **mêmes projections BF16** que le graphe AIE, sur les mêmes fenêtres, les maxima sont de 0,196 % pour le readout, 0,349 % pour l'état et 1,53 × 10⁻⁵ en valeur absolue pour la phase. Les écarts de phase et d'état face au mixer complet sont donc dominés par ce qui diffère en amont de la récurrence. Cette divergence interne reste à traiter avant de conclure sur un contexte plus long. Chaque bras est reproductible bit à bit. NumPy reste hors chronométrage.

### Débit utile et temps d'appel

Les projections isolées réutilisent leur image et les opérandes Olala réels à chaud. Entrée **406,191 µs** et **7,11 TFLOPS utiles**, pour `2 × 128 × 1536 × 7344` opérations. Sortie **223,420 µs** et **5,41 TFLOPS utiles**, pour `2 × 128 × 3072 × 1536` opérations. Le numérateur de l'entrée exclut le padding physique jusqu'à N7680. Ces valeurs mesurent le service HRX de ces deux formes, avec DMA et attente, sans les changements d'image du mixer. Les repères stratégiques restent 30–35 TOPS INT8 utiles et 17,7–20,6 TFLOPS BFP16. Cette série ne comporte pas d'essai INT8.

Le premier appel de projection de sortie après la récurrence prend **2 403,892 µs** HRX. Les deux appels suivants prennent **222,860 et 222,340 µs**, proches des 223,420 µs de la projection isolée à chaud. Le relevé par appel localise le surcoût à la première soumission de sortie.

Dans le mixer hétérogène, le rapport entre les durées médianes HRX cumulées et le temps mural médian vaut **76,0 %**. Elles comprennent les transitions d'images et les DMA. Elles ne mesurent pas la fraction de cycles pendant laquelle les MAC sont actifs. La récurrence et Q/K donnent **2 197 têtes-tokens/ms HRX** avec ces neuf dispatchs. Le débit mural du mixer mesure une autre grandeur, car il comprend également les opérations hôte et les deux projections.

### Reproduction du mixer

Le build GGML local reste celui de `.work/bf16-boundary/build`. Compiler le bridge CPU et le producteur privé en dehors du créneau. Reprendre les variables de cache et l'image `packed_w2` du protocole causal précédent.

```bash
work="$PWD/.work"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" NPU_CACHE_HOME="$work/mamba-wave-pipeline/cache"
export PYTHONPATH="$work/bf16-boundary/llama.cpp/gguf-py"
export OMP_PROC_BIND=close OMP_PLACES='{0},{2},{4},{1}' OPENBLAS_NUM_THREADS=1
mkdir -p "$work/mamba-v-simd"
"$work/iron/bin/python" -B scripts/build-mamba-layer-native.py
g++ -std=c++20 -O3 -fopenmp -ffp-contract=off -fPIC -shared \
    -DOLALA_PRIVATE_AVX512 src/mamba_private_host.cc -lmvec -o "$work/mamba-v-simd/libmamba-private.so"
flock -w 60 "$work/results/decode-state.lock" timeout -k 5 75 taskset -c 0,1,2,4 \
  "$work/iron/bin/python" -B scripts/mamba-layer-compare.py --cpus 0 2 4 1 \
  --capture "$work/results/flm-shared-expert/routes-m512/m_00_00_in.bin" \
  --model "$work/models/Olala-v1.0-mini-7A1B-bf16.gguf" \
  --projection-bundle "$work/results/bf16-boundary.k9sofr3A/shared" \
  --output-bundle "$work/results/flm-mixer-output/bundle" \
  --parameter-archive "$work/mamba-resident/archive-v2" \
  --private-library "$work/mamba-v-simd/libmamba-private.so" \
  --ggml-library "$work/mamba-layer-native/libmamba-layer-native.so" \
  --ggml-recurrence-library "$work/causal-prefill-native/libcausal-prefill-strided.so" \
  --artifacts "$work/mamba-wave-pipeline/images"
```

Journaux `replay-values.log`, `replay-lookahead.log`, `replay-full-layer-final.log`, `full-layer-weight-proof.log` et `output-dispatch-diagnostic.log` dans `.work/mamba-v-simd/`. Ajouter `--dispatch-diagnostic --samples 9` pour relever les trois projections de sortie de la chaîne sans relancer le témoin GGML.

**English summary.** Direct SIMD V packing and preparing the next first head group while the previous window finishes both preserve bitwise causal results. With three captured M128 inputs already available, the complete mixer takes 16.38 ms on the CPU/NPU path versus 29.60 ms on native GGML with the same four physical cores and FP32 input/output boundaries. The maximum final-output L2 difference is 0.265%. Comparing both recurrences at identical BF16 projections isolates most of the phase and state difference upstream. Warm isolated useful rates are 7.11 TFLOPS for input projection and 5.41 TFLOPS for output projection. HRX intervals cover 76.0% of mixer wall time and include context and DMA overhead.
