# Consommateurs AIE, admission causale et appel INT8 natif

## Quarante-huit têtes sur état de préfixe

Le [rejeu compact](../scripts/mamba-prepare-qk.py) utilise les états et phases de chacune des 48 têtes issus du premier fragment Olala de 128 tokens. Ils sont figés au début du second fragment. La projection B/C alimente les consommateurs AIE par FIFO. Ils appliquent le gain RMS et les biais, puis calculent par rang un élément de contribution V × K et une lecture Q × S. Ils ne produisent pas de panneaux Q/K élargis. Le cœur réutilise le RMS commun et les coefficients chargés. L'état n'évolue pas pendant ce contrôle. Il ne valide ni une trajectoire de phase par token ni la récurrence entière.

| M128/N1024 et 48 têtes | Transit DDR | FIFO locale |
| --- | ---: | ---: |
| Médiane HRX | 3 630,873 µs | **3 473,385 µs** |
| Médiane appel hôte | 3 986,917 µs | **3 816,609 µs** |

Sur deux blocs chauds par mode, les **49 152 scalaires FP32** concordent bit à bit. Leur écart L2 relatif est de **7,45 × 10⁻⁸** face à l'oracle appliqué à la projection. Le plan local retire **512 Kio DDR logiques** de B/C brut. Il conserve **216 Kio de coefficients** et **192 Kio de résultat**. L'avantage HRX est de 157,49 µs. Les 3,47 ms concernent une contraction partielle sur quatre tuiles de projection. Ils ne laissent pas de marge démontrée pour la couche entière. Pour une phase évolutive, un sidecar dense sin/cos dépasserait le détour éliminé. Préférer la propagation locale de la phase à partir des entrées compactes et la formulation matricielle causale par blocs. Ne pas généraliser le point par point aux 64 canaux de lecture par tête.

## Admission sans attente d'un partenaire

Le [rejeu d'admission](../scripts/replay-weight-arena.py) groupe seulement les fragments contigus d'une même séquence et couche, déjà prêts avec leurs dépendances satisfaites. Il réutilise les tranches de l'arène. Il n'attend pas l'arrivée d'un partenaire. Sur la trace causale enregistrée, le second fragment est publié **651,45 µs** après le premier. Les deux modes gardent deux M128. La date de publication HRX est un indice du rejeu et ne décrit pas la disponibilité de tous les producteurs du modèle.

Un scénario de **quatre fragments supposés co-prêts** avec des activations Olala réelles permet de tester le chemin positif. Quatre M128 deviennent un M512. Les **3 932 160 mots BF16** concordent. La médiane HRX passe de **1 668,160 à 869,286 µs**. Les poids B liés diminuent de **53,08 à 13,27 Mo**. La dernière publication, sur l'horloge de rejeu, passe de **1 741,942 à 934,289 µs**. La première publication recule de **437,271 à 934,289 µs**. Une admission serveur doit vérifier l'échéance du premier consommateur et la disponibilité des entrées à la même couche. Le rejeu utilise une horloge virtuelle avec des temps de service matériels. Il n'établit aucun taux de co-arrivée sur Olala complet.

## Appel natif et sortie INT8 consommée sur 32 tuiles

Le [banc INT8](../scripts/mamba-int8-projection.py) réutilise les poids Olala persistants et les mêmes entrées M512. La voie HRX directe conserve ses liaisons et publie A et B avant la série. Elle évite la maintenance conservatrice de tous les BO par appel dans le chemin IRON générique. La première exécution directe a donné des sorties incomplètes. Le contrôle corrigé publie explicitement les BO avant la série et invalide C pour la lecture. Ne pas omettre ces opérations de visibilité.

| Périmètre M512, K1536, N7344 utile | HRX | Appel hôte | TOPS utiles à l'appel |
| --- | ---: | ---: | ---: |
| IRON générique, sortie BF16 complète, contrôle | 712,668 µs | 1 063,373 µs | 10,86 |
| HRX direct, publication de C après la série | 702,539 µs | 702,879 µs | 16,43 |
| HRX direct, invalidation de C à chaque appel | 721,178 µs | **818,704 µs** | **14,11** |
| HRX direct, sommes quadratiques FP32 vectorisées et publication à chaque appel | 798,044 µs | **801,284 µs** | **14,42** |

Les deux sorties complètes sont exactes sur les 48 lignes contrôlées. La dernière variante consomme la projection BF16 arrondie dans l'épilogue et publie une somme de carrés FP32 partielle par ligne et bloc N64. Elle ne produit pas la norme complète ni la sortie du mélangeur. Les 48 lignes sont vérifiées dans la tolérance. Son drain passe de **7,50 Mio à 240 Kio**, soit 32 fois moins. Ses opérations supplémentaires ralentissent HRX de **76,87 µs**. Sur l'appel publié, le bilan reste proche avec **17,42 µs** de gain observé. La réduction scalaire antérieure du même diagnostic prenait **2,436 ms HRX** avec le drain compact. La vectorisation est donc nécessaire pour exploiter ce type de frontière. Les mesures sont issues de séries successives, avec 25 appels après échauffement. Elles excluent la production native dynamique de A et la mise en ordre hôte après publication.

L'appel direct est à réutiliser dans les bancs à BO immuables et avec publication explicite. Le consommateur INT8 reste une sonde de réduction de drain à remplacer par une opération requise par Olala. Les cibles **30–35 TOPS INT8 utiles** et **17,7–20,6 TFLOPS BFP16** restent ouvertes. Aucun de ces passages ne mesure les octets du bus DDR ni le rendement d'Olala complet.

Journaux locaux `.work/results/quantized-tile.lqIUP6G0/`, `.work/native-weight-arena/progressive-observed-plan.json`, `.work/native-weight-arena/progressive-ready-hardware.json`, `.work/results/quantized-tile.{Qszhl1yL,rQUdUX3h,LTzxp6KH,YPpgwYNe,hqgPh1G0}/`. L'arène et les profils stables restent inchangés.

**English summary.** A compact AIE probe consumes real carried state for all 48 heads with state and phase held fixed. Admission batches only fragments already ready and trades earlier first publication for faster completion in the co-ready scenario. Explicit HRX publication narrows the host gap, while vectorized local RMS partials reduce the output drain without establishing a full-model gain.
