# BF16 et chevauchement CPU/XDNA 2 sur Olala

## Préremplissage BF16 sur le modèle complet

Le moteur expérimental et son plugin sont compilés à part sous `.work/bf16-xdna/`. L’option `OLALA_XDNA2_NATIVE_BF16=1` ouvre le chemin de projection fusionnée aux deux poids BF16 d’une couche Mamba. Le plugin copie les lignes BF16 contiguës, concatène les deux matrices et complète le tampon HRX résident. Les conversions des activations F32 vers BF16 et de la sortie BF16 vers F32 restent nécessaires. Le profil de production Safe2 à 303,98 t/s conserve son binaire, son plugin et ses poids.

Le GGUF BF16 officiel, SHA-256 `b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747`, est le même dans les quatre passages CPU/NPU/NPU/CPU. Six cœurs physiques et trois répétitions par charge.

| Profil BF16 | Prompt 512 | Prompt 512 + génération 32 | SoC J/token sur 512 + 32 |
|---|---:|---:|---:|
| CPU A | 332,97 t/s | 173,51 t/s | 0,1594 |
| XDNA 2 A | 357,96 t/s | 180,78 t/s | 0,1475 |
| XDNA 2 B | 356,87 t/s | 174,22 t/s | 0,1548 |
| CPU B | 328,54 t/s | 173,60 t/s | 0,1553 |

En moyenne des deux passages par profil, le débit progresse de 8,1 % au préremplissage et de 2,3 % sur la charge combinée. La baisse observée de 3,9 % en énergie SoC par token mérite confirmation sur davantage de passages. Chaque benchmark NPU confirme 116 dispatchs de 512 lignes, échauffement inclus. La génération n’effectue aucun dispatch NPU. Sur quatre blocs WikiText-2 de 512 tokens, la perplexité est de 10,9916 contre 10,9570 sur BF16 CPU. La KL moyenne est de 0,001426 et l’accord du premier token de 99,12 %. Données dans `.work/results/bf16-xdna.HzPsktXF/`.

Le chargement initial des poids de projection Mamba prend **38,30 ms en BF16** contre **122,48 ms depuis Safe2**, sur un passage avec le même plugin et les mêmes programmes. Le chronomètre mesure la copie ou la conversion et le remplissage CPU des BO, hors allocation, flush et chargement du modèle. Les deux chemins occupent 684 195 840 octets de poids BF16 résidents dans HRX. Le gain de préparation intervient une fois par couche. Les débits après échauffement n’incluent pas ce coût. Données dans `.work/results/bf16-xdna.4wys1oUS/`.

## Experts routés sur une même requête

Le banc utilise les poids réels Safe2 de la couche 0 et deux activations F32 synthétiques de 1 536 éléments. Il reproduit la sigmoïde du routeur, le biais de sélection, les six plus grands scores avec départage stable et la normalisation des six coefficients. Les mêmes identifiants sont utilisés dans chaque profil. Trois experts sont exécutés sur le NPU et trois sur le CPU. Le résultat pondéré conserve l’ordre du routeur. Le banc couvre la branche des experts routés jusqu’à leur réduction dans l’espace latent. Le routeur, la projection latente amont et le chargement des poids sont hors fenêtre chronométrée. Les poids sont déquantifiés depuis Safe2 puis préparés en BF16. Le contrôle CPU utilise NumPy FP32 et reproduit les arrondis BF16 des projections et de l’intermédiaire.

Les appels HRX passent par un seul pilote de stream. `hrx_stream_flush` soumet le travail, `hrx_stream_query` interroge la terminaison et `hrx_stream_wait` attend la position soumise. Pour la chaîne de plusieurs dispatchs avec ce SDK et ce pilote, `flush` prend environ 1,74 ms et le stream est généralement déjà terminé à son retour. Soumettre la seule montée prend 4–5 µs et les requêtes restent en vol avant et après le calcul CPU dans 25 cas sur 25. Attendre la montée après le calcul CPU réduit l’attente médiane de 566 à 460 µs sur le pilote Zen 5. La chaîne restante conserve les intermédiaires dans des tampons HRX. Fusionner seulement ReLU et carré supprime un dispatch et un tampon intermédiaire. Cela ramène la variante segmentée asynchrone de 1 753 à 1 333 µs. Les deux chaînes restent derrière le contrôle CPU du banc.

## Un seul dispatch pour le bloc expert BF16

Le prototype répartit les experts NPU sur autant de colonnes distinctes, avec un cœur par colonne. L’entrée BF16 reste disponible pendant la projection montante. Le DMA alimente une FIFO à deux tampons avec des blocs de poids de taille identique pour les deux projections. Les activations montantes sont arrondies en BF16, passées par ReLU² et arrondies de nouveau en BF16. L’intermédiaire reste en SRAM AIE jusqu’à sa consommation par la projection descendante. La sortie est rapatriée pour la somme pondérée avec les experts CPU. Un seul dispatch par requête termine les trois experts NPU. Les trois poids experts emballés occupent environ 3,41 Mio par requête et 6,82 Mio pour les deux emplacements de ce banc, hors autres buffers. Le format BF16 de cet opérateur ne requantifie pas l’intermédiaire en INT8.

| Placement et mode, médiane de 25 répétitions | CPU seul | Bloc mixte sérialisé | Bloc mixte asynchrone | Asynchrone et préparation du prochain tampon |
|---|---:|---:|---:|---:|
| Pilotage et experts CPU sur le même Zen 5 | 265 µs | 344 µs | 222 µs | 219 µs |
| Pilote Zen 5c, experts CPU sur un Zen 5 | 461 µs | 457 µs | 241 µs | 231 µs |

Dans la première série asynchrone, l’attente suivie de la lecture passe de 224 à 102 µs. Le stream est encore en vol avant et après le travail CPU dans 25 essais sur 25. Le double tampon prépare les activations de la seconde requête dans un BO distinct pendant ce même intervalle et attend avant de réutiliser un emplacement. La préparation ne prend qu’environ 2 µs et l’écart de latence avec la variante asynchrone simple est faible. Le gain de 17,5 % en latence face au contrôle NumPy est mesuré sur cette branche de couche. Le temps CPU diffère entre les deux dispositifs de pilotage et ne permet pas d’attribuer l’écart au seul cœur pilote. Le maximum d’erreur relative L2 du résultat pondéré face au contrôle CPU est de 0,344 %. Les mesures ne chronomètrent pas le chevauchement à l’intérieur des tuiles entre DMA et opérations arithmétiques. Données dans `.work/results/async-experts.kYh8HhPn/`.

Le contrôle suivant utilise les vrais produits GGML CPU Q8_0 × Q8_0 et Q6_K × Q8_K, avec le ReLU² F32 et sans déquantification des poids CPU. Le bloc NPU reste BF16. Sur un seul Zen 5, les six experts CPU terminent en **94 µs**, contre **215 µs** en mixte asynchrone. Séparer le pilote sur Zen 5c donne 223 µs pour le contrôle CPU et 229 µs pour le mixte double tampon. Sur le placement à un seul Zen 5, le recouvrement réduit la latence mixte de 282 à 215 µs. L’erreur L2 relative maximale est de 0,33 % face au contrôle quantifié. Le bénéfice face à NumPy ne se reproduit donc pas face à GGML. Données dans `.work/results/async-experts.bEXSJZID/`.

## Contention et placement

Une copie CPU de 32 Mio entre deux tampons préalloués, sur un Zen 5, est comparée avant et pendant l’exécution du même bloc NPU. Le pilote reste sur un Zen 5c. Sur 25 passages alternés, le stream est en vol au début de la copie dans les 25 cas. La médiane de la copie passe de 1 340 à 1 366 µs, soit environ 50,1 à 49,1 GB/s de lectures et écritures logiques. La fenêtre entre soumission et terminaison HRX vaut 233 µs seule et 234 µs avec copie. La copie est beaucoup plus longue que l’exécution NPU. Ce banc renseigne la contention de cette fenêtre, sans mesurer la bande passante DDR du modèle ou la contention entre plusieurs contextes. Données dans `.work/results/async-experts.IwsspxOM/`.

Le point de départ pour le moteur complet est de garder les poids CPU en Q8_0/Q6_K, le routeur et l’état récurrent en FP32 et le premier bloc expert NPU fusionné en BF16. Les tests précédents d’INT8 natif isolé étaient plus lents que BF16. Une version INT8 du bloc doit appliquer des échelles d’activation FP32 après ReLU², conserver les partiels sur l’array et démontrer un gain sur les projections routées réelles. Sa comparaison doit inclure l’accès dynamique aux experts, le coût des tampons résidents, le GGML SIMD comme contrôle, les logits et l’énergie par token sur Olala complet. Strix Point et Strix Halo restent à valider sur matériel. [Formats et placement](quantification-xdna2.md)
