# Réemploi des opérandes de Wi INT8 à 32 tuiles

## Déroulage K borné et pression sur les registres

Le contrôle conserve M512 × K1536 × N7680, les 32 tuiles M64/N64, les panneaux K128, quatre accumulateurs matriciels de 8×8 et l’épilogue INT16 SRS. Il utilise la capture Olala de couche 0 et les mêmes BO A, B et C. Le candidat déroule quatre itérations K à la fois pour limiter les opérandes vivants. Les variantes à huit accumulateurs 2×4 et 4×2 débordent fortement vers la pile au désassemblage et ont été écartées à ce stade. Les deux images mesurées utilisent la même transaction, SHA-256 `8be9e51ba5cb432b8668c6840a11fdae02fd926953a7b9ee7670c53d03c76718`.

| ABBA Wi INT16, 80 appels par bras | Déroulage complet | Déroulage par quatre |
|---|---:|---:|
| Latence HRX | 560,275 µs | **481,893 µs** |
| Jusqu’à C lisible en mémoire hôte | 638,331 µs | **557,550 µs** |
| Jusqu’au panneau BF16 remis en ordre par le même consommateur | 1 096,436 µs | **970,466 µs** |
| TOPS utiles HRX | 20,617 | **23,970** |

Les deux paires gagnent 71,7 et 81,4 µs HRX. Les **3 932 160 codes INT16 sont exacts**, entre les bras et par rapport à l’oracle d’arrondi de l’accumulation entière. Aucune saturation utile sur cette capture. La préparation initiale de A et la correction sélective FP32 sont hors de ce banc. Le temps jusqu’au BF16 comprend la même remise à l’échelle CPU dans les deux bras. Sa variabilité contribue au delta mural.

Dans les objets Peano effectivement chargés, UPDATE garde les **1 024 instructions `vmac`** par appel et passe de **1 792 à 1 579 paquets**. INIT passe de **1 689 à 1 531 paquets**. Le cadre de pile UPDATE se réduit de **1 472 à 64 octets** et les 46 opérations vectorielles de pile statiques disparaissent. Sur les 30 tuiles de sortie par cœur, INIT et les onze UPDATE par tuile passent de **642 030 à 567 000 paquets**. Cela donne **356,7 → 315,0 µs** d’émission théorique à 1,8 GHz, et environ **323 µs** dans le candidat en ajoutant SRS et copie des échelles. Le comptage exclut les attentes. Les lectures de A dans la FIFO locale passent de 94,372 à 377,487 Mo et les 330,547 Mo de pile vectorielle disparaissent. Le trafic combiné de ces deux postes baisse donc de 47,432 Mo en L1. Les réceptions DMA A/B restent identiques. La réserve de pile IRON passe de 1 600 à 192 octets et le placement de certains tampons L1 décale leur adresse de 576 octets.

Le criblage statique de la même microtuile avec déroulage K de 1, 2 et 8 donne respectivement 359,25, 347,27 et 359,78 µs pour INIT et UPDATE. Les formes 4×1 et 1×4 à déroulage 2 et 4 dépassent aussi 315 µs. Les désassemblages et le comptage reproductible sont archivés sous `.work/results/quantized-tile.CqYg0alK/`.

Fusionner seulement le dernier UPDATE et SRS pourrait supprimer **31,457 Mo logiques L1** de stockage et relecture des sommes. Le plafond optimiste calculé est d’environ 12 µs d’émission, dont une partie reste requise par SRS. L’écart HRX du candidat aux cibles 30 et 35 TOPS reste respectivement **96,9 et 151,9 µs**. La suite doit donc réduire aussi le trafic A/B ou prolonger la résidence des accumulateurs sur plusieurs panneaux.

Le journal est `.work/results/quantized-tile.CqYg0alK/tile.json`. Le banc s’exécute avec les options du [contrôle SRS INT16](mamba-int8-precision-sortie.md#reproduction) et `--compare-int16-schedule bounded4`. Les plages DDR, réceptions S2MM et lecture aval restent celles du témoin.

## Budget de diffusion à placement constant

La transaction Wi M512 × K1536 × N7680 charge une fois **0,811 Mo de A** et **12,165 Mo de B**, puis publie **7,864 Mo de C INT16**. Ce sont les volumes programmés au Shim. Dans l’array, la MemTile répète A quinze fois et chaque passage dessert huit colonnes. B est rejoué pour deux blocs M et diffusé à quatre rangées. Cela donne **97,321 Mo par opérande aux réceptions DMA des cœurs**. Aux sources MemTile, les deux flux font respectivement **12,165 et 24,330 Mo** avant réplication. [Budget de référence](budget-temporel-int8-krackan.md#wi-m512-passage-de-2081-à-3035-tops-utiles)

Une paire horizontale peut recevoir A une seule fois dans la L1 de gauche, et la paire verticale peut recevoir B une seule fois dans la L1 du cœur propriétaire. L’affinité a été vérifiée statiquement avec `get_target_model(NPU2().resolve()).is_legal_mem_affinity` dans FastFlow SDK 0.1.0. Sur les quatre rangées de calcul, un cœur peut lire la mémoire de son voisin de gauche et les mémoires verticales adjacentes, dans les limites de l’array. Le rôle du propriétaire A est donc toujours à gauche. Avec le propriétaire B en haut dans une colonne et en bas dans la suivante, chaque bloc de quatre tuiles comporte une tuile avec deux opérandes locaux, deux avec un opérande local et une avec deux opérandes voisins.

| Périmètre logique par projection | Diffusion actuelle | Lecture de L1 voisine |
|---|---:|---:|
| Shim A + B + C | 20,840 Mo | 20,840 Mo |
| Émissions MemTile A / B | 12,165 / 24,330 Mo | 12,165 / 24,330 Mo |
| Réceptions DMA aux cœurs A / B | 97,321 / 97,321 Mo | 48,660 / 48,660 Mo |
| Données distinctes à lire par des cœurs voisins A / B | 0 / 0 | 48,660 / 48,660 Mo |

La dernière ligne compte chaque panneau partagé une seule fois. Le microkernel peut relire le même panneau pour plusieurs microtuiles, ce qui augmente le trafic entre banques voisines. Le gain de 50 % concerne les **réceptions DMA AIE**. Le débit réel, l’arbitrage des banques et le nombre de lectures de L1 voisine restent à vérifier. La L1 du cœur qui conserve les quatre tampons A/B totalise **58 880 octets de données**, dont 16 384 d’accumulateurs et 8 192 de C. Les piles, l’alignement et les verrous restent à placer dans les 64 Kio. Les lecteurs doivent rendre chacun leur crédit avant qu’un tampon soit réécrit. [Grappes de tuiles et mémoire](https://xilinx.github.io/mlir-aie/dev/programming_guide/core_data_memory/) · [Partage L1 déjà éprouvé sur Olala](mamba-bc-local-aie.md#liaison-locale-des-panneaux-bc-vers-la-récurrence)

Le format INT16 brut permet aussi de garder les échelles FP32 côté consommateur. Les panneaux actuels les répètent dans chaque K128. En retirant ces champs des flux A et B, on épargne au maximum **393 216 octets au Shim** et **2,949 Mo de réceptions DMA par opérande**. Le gain représente environ 3 % du flux par entrée de cœur. Il libère 1 024 octets dans le placement qui porte les quatre tampons A/B. Ce levier peut faciliter un autre tuilage et laisse l’essentiel du coût de diffusion à traiter.

Les contrôles d’un microkernel à transaction identique mesurent l’ordonnancement du calcul à volumes fixes. Une expérience de partage L1 devra conserver le noyau retenu, des compteurs de mots de sortie complets, les mêmes 32 tuiles et les mêmes plages DDR. Son premier critère est la baisse des réceptions DMA sans baisse de débit due aux accès voisins.

Le seuil de 30 TOPS vaut **385,037 µs HRX** pour 11 551 113 216 opérations apprises. Les 323 µs du budget d’émission K×4 avec épilogue laisseraient environ 62 µs à toutes les attentes et aux frontières du dispatch. Sur la référence à 481,893 µs, cette différence est d’environ 159 µs. Une réduction des réceptions DMA doit donc retirer environ 61 % de cet écart si l’émission reste identique. Ce calcul compare une latence mesurée et un comptage statique. Il ne répartit pas leurs différences entre DMA, verrous, banques et soumission.

Les quatre groupes d’allocation IRON de 16 Kio correspondent chacun à deux banques matérielles entrelacées à port unique. Plusieurs accès du même cœur peuvent être coémis lorsqu’ils ciblent des banques distinctes. Les accès d’un lecteur voisin et du cœur propriétaire au même vecteur peuvent demander le même port. Deux plages alignées différentes et deux crédits distincts protègent le ping-pong contre l’écrasement. Cette protection ne garantit pas des lectures simultanées sans conflit. [Ports AIE-ML v2](https://docs.amd.com/r/en-US/ug1603-ai-engine-ml-kernel-graph/AI-Engine-Data-Memory) · [Groupes d’allocation IRON](https://xilinx.github.io/mlir-aie/dev/programming_guide/core_data_memory/)

## Partage A et B à propriétaires fixes

Le graphe conserve les 32 cœurs, les objets Peano K×4 et la transaction Shim du témoin. A est reçu par le cœur de gauche, B par l’un des deux cœurs de chaque paire verticale. Le DMA consomme deux crédits avant de remplir un slot et publie deux jetons. Chaque cœur prend un jeton et rend un crédit après sa dernière lecture du slot. Les 3 932 160 codes INT16 concordent avec le témoin et l’oracle sur le contrôle de démarrage et le banc complet.

| ABBA Wi INT16, 80 appels par bras | K×4 de contrôle | Partage A+B |
|---|---:|---:|
| Latence HRX | 503,773 µs | **538,351 µs** |
| Jusqu’à C lisible en mémoire hôte | 589,689 µs | 625,252 µs |
| TOPS utiles HRX | 22,929 | 21,456 |

Le candidat ajoute **28,553 et 41,994 µs** aux deux paires, soit **+6,86 %** sur la médiane agrégée. La médiane de 481,893 µs provient de la campagne précédente. Ce contrôle compare les deux images dans la même campagne. Les réceptions DMA programmées sont divisées par deux à volume Shim constant. Chaque canal propriétaire reçoit toujours 3,041 Mo par projection et les lecteurs voisins partagent chaque panneau. Pour les huit propriétaires A+B, les données occupent 58 880 octets et la dernière allocation atteint la fin exclusive de la L1, à 65 536 octets. Les deux slots de A couvrent les groupes IRON 0 et 1, ceux de B les groupes 1 et 2, avec chevauchement de groupes mais des plages d’adresses disjointes. L’ABBA mesure le coût combiné de ce placement, des lectures voisines et de la synchronisation. Les conflits de banques n’ont pas été comptés en matériel.

Le journal est `.work/int8-wi-l1/abba-ab.json`. Deux lancements ont utilisé le même chemin de journal. Le verrou a sérialisé les exécutions, mais un seul ABBA de 80 appels par bras est conservé. Le temps jusqu’au consommateur CPU baisse de 1 226,935 à 1 196,161 µs. Cet écart suit le temps CPU de conversion et ne reflète pas un gain NPU. Le banc s’exécute avec les options du contrôle SRS INT16 et `--compare-int16-sharing ab --abba-calls 40`.

## Rotation du propriétaire de B entre panneaux K

Chaque paire verticale conserve localement les panneaux B d’une parité et lit ceux de l’autre parité dans la L1 voisine. L’archive réordonne hors chrono les six panneaux K pairs puis les six impairs. La MemTile remplace un MM2S de B par deux canaux qui lisent les deux moitiés de chaque fenêtre de 101 376 octets et les rejouent pour les deux blocs M. La mémoire de la fenêtre a quatre crédits, un par lecture de chaque moitié et bloc M. Les slots cœur gardent deux crédits, un par lecteur. La transaction Shim, les octets DDR et les kernels restent ceux du témoin.

| ABBA Wi INT16, 80 appels par bras | K×4 de contrôle | B alterné |
|---|---:|---:|
| Latence HRX | 502,027 µs | **523,741 µs** |
| Jusqu’à C lisible en mémoire hôte | 589,009 µs | 610,473 µs |
| TOPS utiles HRX | 23,009 | 22,055 |

Les deux paires ajoutent 31,119 et 22,004 µs, soit **+4,33 %** sur la médiane agrégée. Toutes les sorties INT16 concordent avec le témoin et l’oracle. A garde 97,321 Mo de réceptions programmées, B passe à 48,660 Mo et chaque canal S2MM B passe de 3,041 à 1,521 Mo. Les 32 tuiles ont chacune 58 880 octets de données et une fin d’allocation à 65 536 octets. L’alternance change le propriétaire et répartit les réceptions, tout en conservant deux lecteurs sur une même copie et le même volume pour A. Aucune mesure ne permet d’attribuer séparément les coûts des banques, des lectures voisines et des verrous. Le chemin AIE-ML v2 S2MM documenté est de 64 bits. Sa cadence effective sur Krackan n’a pas été calibrée avec ce contrôle. [Module mémoire AM027](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Memory-Module)

Le journal est `.work/int8-wi-l1/abba-b-alternating.json`. Reproduction avec `--compare-int16-sharing b-alternating --abba-calls 40` sur les mêmes options SRS INT16.

Ces deux placements sont archivés avec leurs IR et leurs images dans `.work/int8-wi-l1/artifacts/`. Les conclusions portent sur ces placements, leurs banques et leurs protocoles de crédits.

## Accumulateurs en registres entre deux panneaux et SRS fusionné

Sur K128 K×4, les objets Peano chargés émettent par cœur **581 970 paquets**, dont **368 640 matriciels et 213 330 sans MAC**. Les 213 330 paquets représentent **118,52 µs théoriques à 1,8 GHz**. Le total, épilogue et copie des échelles compris, vaut **323,32 µs**, hors contrôle du Worker et attentes. Parmi les 555 paquets sans MAC par UPDATE, 224 chargent les sommes et 176 les écrivent. Sur les 224 chargements, 176 sont coémis avec un chargement d’opérande. Regrouper les douze panneaux en six paires pourrait retirer **42 720 paquets autonomes** de chargement ou stockage des sommes, soit **23,73 µs**, avant la réorganisation des prologues et queues. Supprimer la seule copie des échelles coûte au plus 0,65 µs sur ce chemin SRS fixe.

Le criblage Peano a donné **271,77 µs** pour K128 en six paires et SRS fusionné. Il manque 10 240 octets de L1 avant pile pour garder trois panneaux K128 de chaque opérande, accumulateurs, sortie et échelles simultanément. Le K128 groupé sans ce préchargement avait déjà régressé. La fusion terminale seule donne **314,23 µs**, soit 9,08 µs de gain statique. Ces deux configurations restent au désassemblage.

Le candidat matériel garde quatre accumulateurs matriciels entre deux panneaux K96 et applique le SRS INT16 depuis les registres à la fin de la dernière paire. Il émet **527 400 paquets** par cœur contre **648 570** pour K96 panneau par panneau, soit **293,00 contre 360,32 µs** d’émission théorique. Le cadre des noyaux reste à **64 octets**, sans déversement vectoriel. Huit frontières internes et le passage final par les sommes INT32 disparaissent, soit **283,12 Mo de trafic logique de sommes L1** par projection. SRS conserve ses 128 écritures par tuile C64. Les deux bras transfèrent chacun **98,304 Mo programmés par entrée A/B** aux cœurs et **20,972 Mo au Shim**. Ces volumes diffèrent légèrement du K128 historique.

Le premier ABBA passe de **560,120 à 579,614 µs HRX** (+3,48 %, +19,700 et +19,165 µs dans les paires). La transaction Shim et tous les codes INT16 concordent. IRON a abaissé les FIFO du témoin à deux tampons par entrée malgré trois demandés. Le candidat garde trois tampons par entrée et un seul tampon C, soit **62 976 octets de données plus 768 octets de pile** et une fin d’allocation à 65 536 octets. Ce contrôle compare donc aussi la profondeur et le placement de mémoires.

Le second ABBA fait acquérir et restituer deux panneaux aux deux bras. Le témoin exécute deux mises à jour distinctes et un épilogue séparé, sans copie des échelles. Les **428 descripteurs DMA**, la transaction Shim et tous les placements L1 sont identiques. Le gain statique devient **120 000 paquets par cœur**, soit **66,67 µs** à 1,8 GHz.

| ABBA apparié, 80 appels par bras | Accumulateurs L1 entre panneaux | Accumulateurs en registres, SRS fusionné |
|---|---:|---:|
| Latence HRX | 627,876 µs | **555,740 µs** |
| Jusqu’à C INT16 lisible | 715,208 µs | **641,831 µs** |
| TOPS utiles HRX | 18,397 | **20,785** |

Le gain HRX de **72,137 µs** (−11,49 %) apparaît dans les deux paires, respectivement 87,697 et 59,852 µs. Les 3 932 160 codes correspondent à l’oracle et au K128 historique. NumPy reste hors chronométrage. La latence K96 groupée reste supérieure aux 481,893 µs historiques du K128. La fusion est validée à calendrier DMA égal. Le contrôle ne mesure pas les temps de crédit et de banque séparément.

Dans l’anneau K96, les deux panneaux consommés restent occupés pendant tout le noyau. Le troisième slot permet de précharger un panneau et il faut attendre un second panneau avant de lancer le prochain noyau. Un découpage différent de K256 par bandes M16/N16 permettrait de restituer A0 après quatre microtuiles et B0 après sept, puis d’entamer la paire suivante sur ces slots pendant le reste du calcul. Les huit bandes de 4 096 octets, les sommes INT32 et le drain INT16 nécessiteraient **57 344 octets** sans échelles répétées, ou **61 440 octets** avec un demi-tampon de préchargement A et B. Le plan implique de repaqueter les flux des MemTiles et de vérifier les crédits par bande et les banques. Ces chiffres sont des tailles logiques, avant pile et alignements. Même avec l’émission théorique K128 groupée à 271,77 µs, il faudrait encore retirer **45,3 µs** du résidu du K128 historique pour passer sous 385 µs. Le gain de recouvrement reste à établir.

Les désassemblages, le comptage et les images sont archivés sous `.work/int8-wi-boundaries/`. Reproduction sur les mêmes options SRS INT16 en remplaçant K128 par `--panel-k 96 --compare-int16-residency held --abba-calls 40`. Le premier contrôle reste reproductible avec `--compare-int16-residency panel`.

## K128 en paires K256 et restitution anticipée des bandes

Chaque bande A ou B contient deux panneaux K128 de M16 ou N16, soit **4 096 octets**, avec les échelles conservées côté hôte. Le worker calcule la première rangée de quatre microtuiles, rend A0, puis termine la première colonne et rend B0 après sept microtuiles. Il rend ensuite chaque bande après sa dernière lecture dans le bloc restant. Les deux bras ont quatre tampons A, cinq B, un tampon C et un accumulateur C32 par tuile. Les **61 440 octets de données** et **768 octets de pile** tiennent en L1 avec une fin d’allocation à 65 536 octets. L’IR place A dans les groupes 0 et 1, B dans 1 et 2, C32 dans 3. Le groupe partagé par A et B concerne 12 % des paires de bandes sur la rotation complète, ce qui mesure un recouvrement d’adresses de groupe. Les conflits réels restent inconnus.

Les deux bras conservent **94 371 840 octets programmés aux cœurs par opérande** et **20 447 232 octets au Shim**. Par rapport au K128 historique, le nombre de descripteurs S2MM exécutés par entrée double, de 360 à 720, avec moins d’octets par bande. Cette campagne transpose le K×4 en noyau sur M16×N16 pour le bras témoin, avec deux mises à jour K128 et SRS séparé. Le K128 historique reste un repère de performance issu d’un autre contrat DMA.

| ABBA à DMA et crédits identiques, 80 appels par bras | K128 séparés | K256 fusionné |
|---|---:|---:|
| Latence HRX | 569,339 µs | **477,923 µs** |
| Jusqu’à C INT16 lisible | 656,700 µs | **564,699 µs** |
| TOPS utiles HRX | 20,289 | **24,169** |
| Paquets statiques par cœur | 643 200 | **504 960** |

Les deux paires gagnent 77,097 et 99,291 µs HRX. Le gain médian est **91,416 µs** (−16,06 %) pour **76,80 µs** d’émission statique à 1,8 GHz. Les deux bras préservent les 3 932 160 codes INT16 bit à bit face à l’oracle et au K128 historique, avec 368 640 MAC par cœur. Peano émet sans cadre de pile ni déversements vectoriels dans les six noyaux. Cet ABBA mesure la durée totale, avec le même protocole de crédits dans ses deux bras.

### Un curseur pour les deux vecteurs de poids

Avec un curseur B commun, Peano coémet 16 MAC sur 16 paquets dans la boucle interne, contre 17 paquets avec deux curseurs. Le budget statique passe de **504 960 à 478 080 paquets par cœur**, soit **280,53 → 265,60 µs** à 1,8 GHz. Les trois noyaux fusionnés gardent les quatre accumulateurs sans déversement vectoriel ni cadre de pile.

| ABBA à DMA, crédits et fusion identiques, 80 appels par bras | Deux curseurs | Curseur B commun |
|---|---:|---:|
| Latence HRX | 472,499 µs | **454,174 µs** |
| Jusqu’à C INT16 lisible | 559,345 µs | **539,700 µs** |
| TOPS utiles HRX | 24,447 | **25,433** |

Le gain HRX est de **18,325 µs** (−3,88 %), avec 9,790 et 24,269 µs par paire. La transaction Shim et les 3 932 160 codes restent identiques. La latence HRX dépasse encore **385 µs de 69,174 µs**. La différence entre HRX et émission théorique vaut **188,574 µs**. Elle mêle le Worker, les transferts non masqués, les banques et les synchronisations, et ne constitue pas un compteur de fenêtres DMA. Regrouper deux bandes B dans un descripteur de 8 Kio ramènerait les exécutions S2MM B de 720 à 360 par canal et par projection sans augmenter le trafic. Le calendrier devra restituer la première moitié de B après ses huit microtuiles et vérifier l’effet sur le recouvrement de A.

Reproduction sur les options SRS INT16 K128 avec `--compare-int16-residency bands` pour la fusion, puis `--compare-int16-residency bands-cursor` pour le curseur. Les journaux, objets, comptes statiques et IR adressés sont archivés sous `.work/int8-wi-bands/`. Les comparaisons portent sur une capture M512 de la couche 0, avec préparation des opérandes et oracle hors chronométrage.

## Contribution du retour anticipé de B

L’ablation garde le PDI de référence à 25,43 TOPS dans le bras anticipé. Le témoin exécute les mêmes 16 microtuiles dans le même ordre, acquiert les mêmes panneaux et libère A aux mêmes endroits. Il restitue les quatre crédits B à la fin de chaque groupe K256. Le candidat rend B0 après sept microtuiles et les autres bandes au dernier lecteur. Les 32 placements L1 (4A/5B), les trois objets Peano, les 524 descripteurs DMA et la transaction Shim correspondent. Dans l’IR, 96 restitutions groupées de quatre crédits B deviennent 384 restitutions unitaires. Les acquisitions et les restitutions A/C restent identiques. Une tentative de rétention simultanée de A et B a été criblée à la compilation. IRON ajoute un cinquième tampon A, ce qui ferait 65 536 octets de données avant les 768 octets de pile. Le placement échoue et aucun essai matériel n’a utilisé cette variante.

| ABBA à noyau et DMA identiques, 80 appels par bras | Témoin HRX | Variante HRX | Temps jusqu’à C lisible |
|---|---:|---:|---:|
| B rendu en fin de groupe → B rendu après dernière lecture | 540,650 µs | **459,209 µs** | 626,492 → **544,406 µs** |
| Acquisition A groupée → acquisitions A progressives | 445,810 µs | 457,014 µs | 530,966 → 541,026 µs |

Les deux paires du premier ABBA gagnent 77,077 et 86,986 µs HRX. Le gain médian de **81,441 µs** représente environ **452 ns par groupe** si on le répartit uniformément sur 180 groupes par cœur. Le cinquième tampon B autorise le préchargement d’une bande suivante sans crédit supplémentaire. Rendre B0 tôt ouvre une seconde place pendant le calcul. L’ablation mesure l’effet net de l’ordonnancement B, avec d’éventuels effets indirects sur les autres canaux. Les attentes individuelles et les cycles de DMA recouverts restent invisibles.

Le deuxième ABBA remplace une acquisition des trois dernières bandes A par trois acquisitions unitaires dans la première colonne, aux mêmes points de calcul et avec les mêmes restitutions. Les deux paires régressent de 4,401 et 22,545 µs. Le surcoût médian est de **11,204 µs** (+2,51 %). Les 445,810 µs du témoin proviennent d’une mesure du PDI inchangé dans cette campagne. Les deux ABBA gardent les **3 932 160 codes INT16** exacts et les mêmes noyaux à 265,60 µs d’émission théorique. Journaux `.work/int8-wi-overlap/abba-credits.json` et `.work/int8-wi-overlap/abba-acquire.json`, options `--compare-int16-residency bands-credits` et `--compare-int16-residency bands-acquire`.

Le Worker de la référence sur le cœur (0,2) émet **20 040 paquets** par projection, en plus des 478 080 paquets des noyaux. Le compte développé inclut 2 880 appels, 1 110 paquets avec acquisition et 1 470 avec restitution (C compris). Cela représente **11,13 µs d’émission théorique à 1,8 GHz** et donne un total d’environ **276,73 µs** hors attentes et soumission. Le résidu arithmétique face aux 454,174 µs historiques vaut **177,44 µs**. Retirer 69,174 µs impose de réduire le coût exposé du renouvellement et des transferts au-delà de la seule émission du Worker. Au rythme de 180 groupes, cela représente **384 ns par groupe** en moyenne.

Le regroupement de B en deux blocs de 8 Kio réduit de 360 les exécutions S2MM par canal. Deux slots de 8 Kio tiennent en L1 et suppriment la place du premier panneau préchargé. Trois demandent 65 536 octets de données avant pile. Un format mixte 4/8/4 Kio peut préserver la place du prochain B0, au prix d’un second lancement plus gros et d’un ordre de lecture modifié. Il faudrait lui retirer en moyenne **384 ns exposées par descripteur B supprimé** pour fermer seul les 69,174 µs. Le retour précoce doit être préservé dans un contrôle de coalescence. Les MemTiles conservent leurs fenêtres K et leurs descripteurs Shim résidents. [Double tampon et enchaînement des BD](https://arxiv.org/html/2512.13282v1#S4.SS2) · [Analyse FastTPS et FastFlowLM](transposition-fasttps-xdna2.md)

## Renouvellement B avec un transfert central de 8 Kio

Le format 4/8/4 Kio fusionne B1 et B2 dans un transfert et garde B0 et B3 en 4 Kio. B0 dispose de deux slots qui alternent d’un groupe au suivant. Le canal B reçoit ainsi le prochain B0 dans son slot indépendant avant de demander le crédit du tampon de 8 Kio. Le Worker rend le tampon B1/B2 après 10 microtuiles, B0 après 15 et B3 après 16. Le tampon B0 du groupe suivant dispose de son propre crédit pendant ce calcul. Cette analyse établit son admissibilité en DMA. Le moment auquel il arrive en L1 reste inconnu. B garde **20 Kio**, dont 8 Kio pour les deux B0, 8 Kio pour B1/B2 et 4 Kio pour B3. Les adresses hors B, les trois objets Peano, la transaction Shim et les octets DDR sont ceux de la référence. Le compte S2MM B passe de **720 à 540 exécutions par cœur** sur M512. Le nombre de descripteurs installés passe de 524 à 556, avec les mêmes 160 lancements de canaux. Les octets cumulés aux cœurs restent à 94 371 840 par entrée.

| ABBA à noyau et octets identiques, 80 appels par bras | Quatre B de 4 Kio | B en 4/8/4 Kio |
|---|---:|---:|
| Latence HRX | 465,034 µs | **472,719 µs** |
| Jusqu’à C INT16 lisible | 551,970 µs | **560,995 µs** |
| TOPS utiles HRX | 24,839 | **24,435** |

Les deux paires régressent de 11,255 et 5,745 µs HRX. La médiane ajoute **7,685 µs** (+1,65 %). Les 3 932 160 codes INT16 concordent avec l’oracle et la référence. Le Worker émet **19 920 paquets** par cœur contre **20 040** au témoin. La campagne modifie aussi les dépendances de crédit et l’ordre des microtuiles indépendantes pour rendre le tampon commun tôt. Elle ne répartit pas leur coût. Le PDI témoin est le même que celui mesuré à 454,174 µs dans la campagne de référence.

Un modèle de crédits, sans contrôle du Worker, des banques, du Shim et du drain C, a aussi évalué le format 4/4/8 Kio. Le B0 indépendant reste possible. L’ordre avec A0 consommé en premier n’apporte aucun gain sur 4/8/4 dans les trois hypothèses de cadence testées. L’ordre qui traite les huit microtuiles des bandes simples en premier impose de tenir quatre A jusqu’à la seconde moitié du groupe. Il demanderait un anneau A explicite pour empêcher IRON d’ajouter un cinquième tampon. Il régresse également dans le modèle de crédits. Journaux et modèles sous `.work/int8-wi-renewal/`. Banc K128 SRS INT16 avec `--compare-int16-residency bands-mixed`.

### Effet du nombre de descripteurs à Worker identique

Dans le témoin, deux descripteurs contigus écrivent B1 puis B2 dans le même tampon de 8 Kio. Le premier prend le crédit du tampon, le second publie B12 après sa propre écriture. Le générateur CDO impose un champ d’acquisition et de restitution dans tout descripteur verrouillé. Les deux opérations de valeur zéro requises dans la version fractionnée laissent le verrou de disponibilité à zéro entre les deux écritures. Le candidat transfère le même tampon avec un seul descripteur. Le calcul demande B12 uniquement après la publication complète dans les deux bras. Les 32 Workers, les adresses, les crédits visibles et la transaction Shim correspondent. Les noyaux gardent leur empreinte. Seul le chaînage S2MM B change, avec **620 → 556 descripteurs installés** et **720 → 540 exécutions par cœur**.

| ABBA à Worker et ordre identiques, 80 appels par bras | Deux descripteurs | Un descripteur |
|---|---:|---:|
| Latence HRX | 454,420 µs | **457,455 µs** |
| Jusqu’à C INT16 lisible | 541,220 µs | **546,116 µs** |

Le descripteur unique coûte 10,900 µs dans la première paire et gagne 3,565 µs dans la seconde. La médiane ajoute **3,036 µs**. Le contrôle ne montre donc aucun gain reproductible du seul regroupement B12 à calendrier constant. Même la paire favorable donne environ 20 ns par descripteur supprimé si le delta est réparti uniformément. Cette valeur n’est pas un temps de service individuel ni une borne matérielle. Les 3 932 160 codes correspondent à l’oracle et au témoin. Journal `.work/int8-wi-renewal/abba-bd.json`, option `--compare-int16-residency bands-bd`.

**English summary.** A 4/8/4 KiB B schedule keeps a separate next-B0 buffer and reduces S2MM descriptor executions per core from 720 to 540. The matched HRX latency rises from 465.034 to 472.719 µs. With the same worker and L1 placement, grouping B12 shows no reproducible gain. Every INT16 code remains bit-exact. The reference remains at 25.43 useful TOPS and 454.174 µs HRX.
