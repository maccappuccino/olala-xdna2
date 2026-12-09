# CPU Ryzen AI 5 340 et décodage Olala

Essais sous Linux `7.0.0-44-generic`, GCC 15.2, fork OVH `7c8d1e7` avec les patches locaux et GGUF Q8_0 safe2 de SHA-256 `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7`. Les profils XDNA 2, Vulkan et HIP existants sont conservés.

## SIMD observé dans le modèle complet

Un audit séparé a intercepté les appels aux symboles GGML exportés pendant un décodage de huit tokens. Le désassemblage de la bibliothèque native identifie les instructions des chemins appelés. Les compteurs matériels sont inaccessibles avec les droits de la session, ce qui empêche de mesurer la part des cycles par instruction.

| Chemin observé | Instructions dans la bibliothèque native |
|---|---|
| Q8_0 × Q8_0, largeur observée 1 536 | `vpdpbusd` en YMM, encodage VEX, pour le produit entier VNNI. `vfmadd231ps` en YMM pour appliquer les échelles et accumuler. Sans VNNI, `vpmaddubsw` et `vpmaddwd` prennent le relais. |
| Q6_K × Q8_K, largeur observée 768 | Dépaquetage des poids Q6_K et produits `vpmaddubsw`/`vpmaddwd` sur 256 bits, puis FMA FP32. Ce noyau ne remplace pas ses produits par `vpdpbusd`. |
| BF16 × BF16, largeur observée 3 072 | `vdpbf16ps` en ZMM, avec accumulation FP32. La compilation AVX2 élargit les opérandes BF16 en FP32. |
| Produit FP32 et récurrence Mamba | Le produit FP32 emploie des FMA en ZMM. La récurrence FP32 utilise la largeur 16 du backend AVX-512, applique les portes et replie la contraction de rang 4 avec les coefficients de sortie avant d’accumuler sur l’axe d’état. |

L’audit confirme aussi le chemin `OLALA_MOE` fusionné. Il route les tokens puis consomme les lignes de poids des experts sélectionnés directement dans leurs formats GGUF. Les formes SIMD dépendent du format de chaque projection. L’encodage VEX de `vpdpbusd` confirme une opération VNNI de 256 bits dans ce binaire, même avec AVX-512 actif. Il ne faut pas attribuer ce calcul à des produits entiers de 512 bits.

## Compilations contrôlées

Même `llama-bench`, même modèle, six threads sur les CPU logiques 0 à 5, Flash Attention actif et repack désactivé. Les trois variantes reconstruisent uniquement `libggml-cpu`, puis le chargeur vérifie que le benchmark utilise la bibliothèque attendue. Les deux contrôles `-march=native` encadrent la série. Chaque cellule donne la moyenne et l’écart-type de trois répétitions, avec des charges séparées.

| Compilation CPU | Prompt 512, t/s | Décodage 64, t/s |
|---|---:|---:|
| `-march=native`, avant | 272,17 ± 5,85 | 33,47 ± 0,24 |
| `-march=znver5 -mno-avx512f -mno-avxvnni` | 196,88 ± 9,88 | 32,73 ± 0,57 |
| `-march=znver5 -mno-avx512vnni -mno-avxvnni` | 243,30 ± 4,45 | 33,62 ± 0,13 |
| `-march=znver5` | 270,56 ± 6,19 | 33,55 ± 0,15 |
| `-march=native`, après | 273,15 ± 5,05 | 33,55 ± 0,18 |

L’ajout du groupe AVX-512, BF16 compris, apporte environ 24 % au prompt entre les deux variantes sans VNNI. Réactiver ensemble les deux extensions VNNI ajoute environ 11 % au prompt à ISA de base identique. Ce plan n’isole pas la contribution BF16 dans le groupe AVX-512 ni celle de chaque encodage VNNI. Sur 64 tokens générés, tous les profils tiennent dans une plage de 0,89 t/s. Le ciblage explicite Zen 5 se situe dans la variation du profil natif. Données dans `.work/results/cpu-isa.RIxVLl2G/`.

## Topologie et lecture mémoire

AMD spécifie trois Zen 5 et trois Zen 5c. Sur cet hôte, les CPU 0/2/4 ont les plafonds de fréquence et scores CPPC les plus élevés. Les CPU 1/3/5 ont le plafond inférieur. Les frères SMT sont décalés de six. Les masques `taskset` limitent les threads à ces groupes, avec migrations possibles à l’intérieur du masque. [Fiche AMD du Ryzen AI 5 340](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-5-340.html)

| Placement natif | Threads | Décodage 64, t/s |
|---|---:|---:|
| Zen 5, un thread par cœur | 3 | 32,19 ± 0,03 |
| Zen 5c, un thread par cœur | 3 | 30,66 ± 0,43 |
| Trois Zen 5 et un Zen 5c | 4 | 31,39 ± 0,24 |
| Trois Zen 5 et deux Zen 5c | 5 | 32,91 ± 0,52 |
| Six cœurs physiques | 6 | 33,47–33,55 |
| Trois Zen 5 avec SMT | 6 | 32,32 ± 0,04 |
| Tous les cœurs avec SMT | 12 | 29,45 ± 3,17 |

Six threads physiques donnent le meilleur débit natif de cette série. Trois Zen 5 seuls en livrent 96 %. Le SMT sur ces trois cœurs ajoute peu de débit et le SMT sur l’ensemble de la puce dégrade le résultat. Cette mesure porte sur un seul flux de décodage court.

La lecture séquentielle de 512 Mio, après échauffement et avec un checksum à chaque passage, atteint des médianes de 62,07 GB/s sur les trois Zen 5, 61,84 sur les trois Zen 5c, 61,10 sur six cœurs physiques et 60,61 avec SMT complet. Le plateau dès trois cœurs éclaire la faible progression du décodage. Pour situer son ordre de grandeur, l’inventaire GGUF donne 1,625 GB de poids potentiellement lus par token en comptant les poids denses hors table d’embeddings et les matrices de six experts sur 256 par couche. À 33,55 t/s, une lecture intégrale de ce sous-ensemble à chaque token représenterait environ 54,5 GB/s. Le chiffre est une estimation de volume logique. Le cache, le choix réel des experts, les lectures de l’état et le trafic des activations empêchent d’en déduire le trafic DDR exact. La micro-mesure séquentielle est un repère de débit, distinct du modèle d’accès d’Olala. Données dans `.work/results/cpu-runtime.ulslKNir/`.

## Conséquences pour XDNA 2

Le CPU exploite le poids quantifié là où il est stocké, maintient la récurrence dans le même graphe et passe près de 30 ms par token sur cette charge. Le port HIP atteint 17,54 t/s avec la récurrence spécialisée. Les 4 % gagnés face à son chemin générique indiquent que ce noyau ne suffit pas à combler l’écart global. Le port et le backend diffèrent du contrôle CPU, et cette série ne décompose pas les coûts HIP entre lancements, accès mémoire, routage et calcul.

La récurrence XDNA 2 à deux passes atteint 17,10 t/s. À elle seule, l’attente HRX moyenne de 786 µs sur 29 couches représente environ 23 ms par token, avant empaquetage et recopie du cache CPU. Cette attente inclut calcul AIE et DMA. Les quelque 25 µs d’enregistrement et de soumission par couche représentent moins de 1 ms par token. Une optimisation limitée au nombre de soumissions hôte laisse donc l’essentiel du coût mesuré.

Deux cibles en découlent pour les prochains essais. Replier la contraction de rang 4 avec les coefficients de sortie sur AIE, comme dans le chemin CPU, permet d’évaluer une seule réduction finale et un flux de retour plus compact. Le précédent essai fusionnait les boucles tout en gardant quatre contractions distinctes. Un bloc MoE INT8 doit conserver les poids compacts, exploiter la sélection des six experts au sein d’une même image et garder le ReLU² et la requantification entre les deux produits sur l’array. Le gain doit être mesuré sur Olala complet, avec les compteurs HRX et les logits appariés au CPU. [Mesures XDNA 2](history/status-2026-12-08.md) · [Étude Radeon](radeon.md)

### Balayage Mamba avec deux tokens par chargement d’état

Le noyau AVX-512 conserve l’état intermédiaire dans les registres entre deux tokens et garde l’ordre des FMA pour un token donné. Les exports KLD de quatre blocs WikiText-2 sont identiques à leur contrôle, à compilation égale, avec 464 dispatchs M128 par passage. Les exports du contrôle proviennent d’une autre compilation que les essais MoE précédents et diffèrent entre ces compilations.

Sur Olala complet, en ABBA avec les noyaux experts pairs et FastFlowLM M128, la variante donne 210,42 contre 213,53 tokens/s, 7,33 contre 7,46 tokens/J SoC, 465 contre 459 ms de pause P95 et 4 109 contre 4 066 ms de TTFT tardif. Les 32 complétions concordent et les passages comptent 696–725 dispatchs M128. Variante écartée. Journaux `.work/results/mamba-paired-tokens-quality.1VvCRqbq/`, `.work/results/mamba-paired-tokens.cfveH9Y0/` et `.work/results/xdna-server.{ny_461ky,xu_a375d,1slw4_a4,ay_reztz}/`.

Le banc serveur réutilise la [procédure ABBA](serveur-xdna2.md#ordonnancement-cpu-des-experts) avec la bibliothèque `moe-locality-pair-q8-mamba-paired-tokens` et le commutateur `OLALA_MAMBA_PAIR_TOKENS`.

```bash
python3 -B scripts/build-moe-locality.py --paired-dot --q8-paired-dot --mamba-paired-tokens
```
