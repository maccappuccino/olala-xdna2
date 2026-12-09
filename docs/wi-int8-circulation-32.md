# Circulation des opérandes Wi INT8 sur 32 tuiles

L’Architecte et le Chercheur XDNA2 ont repris les acquis sur Wi M512 de la couche 0 d’Olala. La forme est 512 × 1536 × 7680, dont 7 344 sorties apprises. Les **11 551 113 216 opérations utiles** demandent 385,037 µs pour atteindre 30 TOPS. Le PDI de référence mesure **454,174 µs et 25,433 TOPS**. Le critère de sélection de cette étude est un potentiel d’au moins 70 µs, soit un budget de 384,174 µs. Les calculs à 1,8 GHz utilisent le HCLK déclaré comme hypothèse. [Référence Wi](int8-wi-reemploi.md) · [Fréquences déclarées](audit-materiel-xdna2.md)

## Acquis et transformations

Wi est déjà **Output-stationary** sur un bloc C64×64. Les partiels INT32 restent en L1 entre les paires K128, A et B sont diffusés orthogonalement et les fenêtres K sont résidentes en MemTile. Le noyau garde quatre accumulateurs vectoriels en cours de paire, puis écrit le scratch entre paires. Le SRS INT16 unique, les poids préparés hors ligne et le recouvrement par crédits existent déjà. K256×6 implique cinq écritures et cinq relectures complètes de C32, soit **157,286 Mo** d’accès L1. Le noyau et le Worker comptent 276,73 µs d’émission théorique et la différence avec HRX vaut 177,44 µs. Elle regroupe les différents transferts, attentes et frontières de soumission.

- **Striking the Balance** apporte la carte multi-niveaux et le témoin de capacité des banques. Son point INT8→INT16 à 30,77 TOPS porte sur 4096 × 4320 × 4480, avec tuile 128 × 72 × 112. Les opérandes en double tampon et C16 occupent 63 232 octets. Un C32 exact occuperait 91 904 octets dans le même schéma. L’épilogue d’Olala impose le SRS unique après toute la réduction. [Striking the Balance, §4.2 et §5.2](https://arxiv.org/html/2512.13282v1#S4.SS2)
- **FastTPS** utilise l’ordre des poids fixé par le consommateur et fusionne l’épilogue avec les accumulateurs. **FastFlowLM** utilise deux banques de BD pour armer le tour suivant avant l’attente du précédent, avec une carte explicite des canaux MemTile. La transformation retenue adapte ce principe aux poids L1 réutilisés pendant 32 blocs M16. [FastTPS, §3.2](https://arxiv.org/html/2607.11211v1#S3.SS2) · [FastFlowLM, séquence DMA épinglée](https://github.com/ROCm/FastFlowLM/blob/6bf60adaf6308fb13c2254b18aaf0ba35e65ab02/flm-dev-kit/FLM_DLL/detail/qwen3vl_flash/qwen3vl_flash_sequence.cpp#L648-L721)
- **Ascend** emploie Split-K avec réduction atomique vers la mémoire globale pour les formes pauvres en blocs M/N. Wi a 960 blocs de sortie et remplit déjà les 32 tuiles. Ici Split-K sert à loger B en L1 et à transmettre directement les partiels INT32 par la cascade, avec 24 liens. Le contrôle K96/BF16 archivé utilisait deux étages, des marqueurs à la place des MAC et un autre épilogue. [Ascend, §4.3.3](https://www.mdpi.com/2073-431x/15/1/39) · [Cascade K96 archivée](mamba-roofline-cascade.md)

## Comparatif avant compilation

Les volumes ci-dessous sont logiques et exprimés en Mo décimaux. Le DDR vaut **20,447 Mo** dans chaque cas, dont 0,786 A, 11,796 B et 7,864 C. Le travail matriciel physique reste à 368 640 vmac par cœur à répartition égale, soit **204,8 µs** au plafond d’une vmac par cycle et de 1,8 GHz. Les mémoires sont des budgets de placement pour les variantes analytiques.

| Architecture | A / B reçus aux cœurs | A / B lus par les MemTiles | Réduction réseau | L1 et MemTiles sources |
|---|---:|---:|---:|---|
| Output-stationary C64×64, référence | 94,372 / 94,372 | 11,796 / 23,593 | 0 | L1 60 Kio de données et 768 o de pile. A192 + B192 + C64 = 448 Kio. |
| Weight-stationary pur K1536, N32 | 188,744 / 47,186 | 23,593 / 11,796 | 0 | L1 B48 + A8 + C32 4 + C16 2 = 62 Kio, hors pile. A192 + B96 + jusqu’à C64 = 352 Kio. |
| Output/Weight-stationary M128×N64 | 94,372 / 47,186 | 11,796 / 11,796 | 0 | L1 A8 + B20 + union C34 = 62 Kio, hors pile. A192 + B192 + C128 = 512 Kio. |
| Split-K2 spatial sans résidence B | 94,372 / 94,372 | 11,796 / 47,186 | 15,729 | L1 de l’ordre de 60 Kio si la réduction consomme le partiel au fil de l’eau. A192 + B192 + C64 = 448 Kio. |
| Split-K2 K768 avec B stationnaire | 94,372 / 23,593 | 11,796 / 11,796 | 15,729 | L1 B48 simple + A12 double + C16 1 Kio et 768 o de pile. A192 + B192 + jusqu’à C64 = 448 Kio. |
| Split-K4 K384 avec B stationnaire | 94,372 / 11,796 | 11,796 / 11,796 | 47,186 | L1 B48 double + A12 double + C16 2 en queue et 768 o de pile. A192 + B192 + C64 = 448 Kio. |

Le **Weight-stationary pur** impose 409,6 µs de service A par cœur à 8 octets/cycle et 1,8 GHz. La paire **M128×N64** divise B par deux. La réduction maximale du temps de service B au même débit est de 102,4 µs. Le modèle de crédits, avec moins de slots A, n’atteint aucun gain de 70 µs parmi les scénarios compatibles avec le temps de référence. **Split-K2 seul** ajoute une réduction à une grille pleine. **K768 à B stationnaire** impose 51,2 µs de chargement B par cœur au débit nominal, avec un tampon unique qui ne peut amortir entièrement son renouvellement.

**K384×4 a été retenu.** Il réduit de 720 à 15 les remplissages B par cœur, supprime le scratch C32 et garde un vrai ping-pong A et B. Le service B passe de 204,8 à 25,6 µs par cœur au plafond. La cascade déplace 1,966 Mo par lien, soit 17,07 µs par lien à 64 octets/cycle. Les cœurs centraux doivent lire et renvoyer les partiels au fil de chaque microtuile, avec une FIFO cascade de quatre mots au maximum entre cœurs. La cible exige au moins 7,68 Go/s utiles par canal A de cœur et 53,22 Go/s DDR agrégés si les directions se partagent la capacité, ou 56,1 Go/s avec 20 µs exposées aux frontières. La réduction du trafic et du scratch ouvre ce scénario, et le débit effectivement accessible ainsi que la fraction des attentes supprimées restent à mesurer. [Cascade, DMA et mémoire AIE-ML v2](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Comparison-of-AIE-Generations) · [Ports de la grille](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AXI4-Stream-Interconnect)

## Résultat expérimental sur Krackan

Le graphe IRON route huit chaînes verticales de quatre cœurs. Les Buffers B des MemTiles alternent par fenêtre de 96 Kio avec quatre paires de crédits distinctes. Les B de 24 Kio en L1 sont gardés sur 32 blocs M16. Les quatre MemTiles sources ont **448 Kio de buffers, 6 MM2S, 3 S2MM et 22 BD**. Les quatre autres ont **256 Kio, 5 MM2S, 2 S2MM et 20 BD**. Les queues tiennent avec 63 488 octets de données et 768 octets de pile, avec dernière adresse exclusive à 65 536. Peano émet les trois noyaux sans déversement vectoriel. Le comptage conservateur des paquets du corps central correspond à **250,4 µs** à 1,8 GHz, hors Worker et attentes. Graphe (journal local `../.work/int8-wi-cascade-k384/graph.py`) · Noyau (journal local `../.work/int8-wi-cascade-k384/kernel.cc`) · Comptage (journal local `../.work/int8-wi-cascade-k384/issue-budget.json`)

| ABBA Wi M512 | Output-stationary de référence | K384×4 et B stationnaire | Écart |
|---|---:|---:|---:|
| HRX | 449,325 µs | 519,557 µs | **+70,232 µs** |
| Jusqu’à INT16 lisible | 527,281 µs | 597,493 µs | +70,212 µs |
| Jusqu’à BF16 disponible | 1 021,144 µs | 1 073,837 µs | +52,693 µs |
| TOPS utiles HRX | 25,708 | 22,233 | −3,475 |

Les deux paires ajoutent **78,352 et 63,693 µs HRX**. Le Validateur indépendant confirme les **3 932 160 codes INT16** et les mots BF16, le même ordre de sortie et la même transaction Shim octet par octet. Les deux bras tournent sur les mêmes BO, avec trois chauffes puis 40 appels par bloc. La vérification INT16 couvre la sortie de fin de chaque bloc, et l’oracle intégral ainsi que le changement de disposition A/B s’exécutent hors chronométrage. La latence HRX couvre dispatch et synchronisation. ABBA (journal local `../.work/int8-wi-cascade-k384/abba.jsonl`)

La division par huit du trafic B aux cœurs est acquise dans le graphe. Le surcoût mesuré agrège les effets du pipeline en cascade, de la contre-pression et du drain C. Aucune mesure n’en sépare les contributions. Le candidat doit désormais retirer plus de **135 µs** pour satisfaire le critère de sélection. Le drain C unique représente 68,3 µs de service au plafond du canal, hors attente. Le recouvrement de ce seul service nominal ne suffit pas à justifier un nouveau portage. Archiver cette réalisation, conserver le sixième slot B avec chevauchement C comme acquis ainsi que **25,433 TOPS à 454,174 µs** comme référence. Les variantes DMA de phase, de double multicast et de crédits précédemment testées restent archivées. [Acquis DMA](hgemm-ascend-wi-xdna2.md)

**English summary.** Wi already used output-stationary partial sums and orthogonal multicast. The selected four-stage K384 cascade made B stationary in L1, reduced core-facing B traffic eightfold and removed the INT32 scratch between K groups. It preserved DDR traffic, the Shim transaction and bitwise INT16/BF16 parity. On Krackan its matched HRX latency rose from 449.325 to 519.557 µs. The 25.433 useful TOPS image remains the reference.
