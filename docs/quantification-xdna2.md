# Poids Olala et quantification XDNA 2

## Identité du modèle de référence

Tous les profils historiques ci-dessous chargent le même fichier `Olala-v1.0-mini-7A1B-q8_0-safe2.gguf` de **6 876 038 592 octets**, SHA-256 `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7`, dans la révision GGUF `f0bade9a063e59c30c6418b1f1e38700a93fc6c9`. Le nombre `model_size` de 6 870 036 224 dans les JSON correspond à la taille des tenseurs. Le fichier contient 614 tenseurs F32, 231 Q8_0, 108 BF16 et 36 Q6_K. [GGUF officiel](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9)

| Profil | Vérification locale |
|---|---|
| CPU OVH et variantes SIMD | `.work/results/cpu-isa.RIxVLl2G/`, fork `7c8d1e7` |
| XDNA 2 stable, préremplissage à 303,98 t/s | `.work/results/radeon.p9uVSbG1/npu.json`, même fork et plugin natif HRX |
| Vulkan OVH et Vulkan communautaire | `.work/results/radeon.p9uVSbG1/vulkan-ovh.json` et `vulkan-community.json`, forks `7c8d1e7` et `208ffdd` |
| HIP générique et Mamba spécialisé | `.work/results/hip-decode.n3u0Y6AU/`, fork `4c5348b` |

## Poids, activations et accumulateurs

| Chemin | Poids et activations au calcul |
|---|---|
| GGML CPU | Les poids Q8_0 et Q6_K restent dans leurs blocs GGUF. Les produits correspondants transforment les activations F32 en Q8_0 ou Q8_K et appliquent les échelles aux produits entiers. Le chemin BF16 arrondit les activations au BF16 et accumule en FP32. Le routeur F32 et l’état récurrent Mamba restent en FP32. |
| Préremplissage XDNA 2 stable | Les deux projections Mamba Q8_0 du fichier sont déquantifiées en FP32 puis converties en BF16 lors de la préparation des poids, concaténées et mises en tampons HRX. Le plugin arrondit directement les activations F32 en BF16, complète les lots et reconvertit les sorties BF16 en F32. Les poids déjà BF16 peuvent être copiés directement quand la disposition convient. L’essai distinct `OLALA_XDNA2_ACT_Q8=1` quantifie puis déquantifie les activations via Q8_0 avant leur conversion en BF16. Le GEMM HRX de cet essai reste BF16. |
| Récurrence XDNA 2 expérimentale | Le processeur prépare en FP32 l’état, K, V, Q et les portes. L’AIE conserve un état FP32 dans ses tampons de travail et renvoie une sortie FP32. Aucun poids de projection BF16, INT8 ou INT4 n’entre dans cette tuile de récurrence. |
| MoE HRX antérieur | Poids Q8_0/Q6_K déquantifiés depuis le GGUF puis arrondis en BF16. Activations et intermédiaires GEMV BF16. Le ReLU² est calculé dans l’hôte et arrondi en BF16, ou exécuté dans la chaîne de kernels HRX selon le profil. |
| Vulkan et HIP | Les formats sérialisés restent ceux du GGUF. Les kernels choisissent une représentation de calcul selon la projection, la forme et le matériel. Dans les chemins quantifiés, l’activation peut être repaquetée pour le produit entier. Les marquages Olala à plage élargie préservent les activations sensibles sur les chemins concernés. L’état Mamba est FP32 dans les deux backends. Le GEMV HIP spécialisé RDNA4 à échelles FP32 n’est pas le noyau mesuré sur `gfx1152`. |
| Tuiles entières AIE de la campagne précédente | Activations INT8 synthétiques, poids INT8 ou deux poids INT4 signés par octet. Instructions AIE2P MMUL et sortie INT32. Le contrôle MoE séparé simulait les échelles en FP32 sur le CPU avec les poids safe2 déquantifiés. |
| Nouvelle projection INT8 AIE | BF16 original élargi exactement en FP32 pour calculer des échelles symétriques par groupe de 32 poids. Codes INT8 et échelles stockées en FP16. Activation quantifiée dynamiquement en INT8 par vecteur. La tuile accumule chaque groupe en INT32, applique l’échelle de poids en FP32 sur l’AIE et renvoie la projection FP32. Le banc applique l’échelle d’activation côté hôte. |

## Source BF16 et disposition AIE

La nouvelle expérience prend les poids BF16 dans le GGUF officiel de 13 594 188 096 octets, SHA-256 `b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747`. OVH publie ce fichier comme conversion BF16 du modèle Safetensors. Les matrices d’experts sont lues directement en BF16, avec un élargissement exact en FP32 avant la quantification INT8. La chaîne n’utilise aucun GGUF préquantifié. La politique de contrôle laisse les 29 blocs Mamba, le routeur et le reste des poids dans leur précision d’origine. [Modèle original](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/blob/b40f816/model.safetensors) · [Conversion GGUF de l’éditeur](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/blob/main/README.md)

Les experts ont des plages contiguës et une adresse calculable à partir de leur indice. Une tuile contient huit sorties. Les poids viennent par groupes de 32 entrées et fragments de 8 × 8 en ordre K-major, suivis par les échelles dans leur ordre de consommation. Le pas est de 3 264 octets à K=384 et 6 528 à K=768. Le début des experts, des tuiles et des tableaux d’échelles est aligné sur 64 octets sans bourrage supplémentaire pour ces deux formes. Un expert montant et descendant utilisent ensemble 626 688 octets, soit 6,25 % de plus que les seuls codes INT8 et 46,875 % de moins que les mêmes poids BF16. Pour six experts dans chacune des 36 couches, cela représente 135,4 MB de poids actifs, face à 254,8 MB en BF16 et environ 119,9 MB pour les experts safe2. Cette disposition est prévue pour ne lire que les experts sélectionnés. Une hausse du débit face à safe2 exigerait aussi de modifier les débits de mouvement ou le format descendant.

Le prototype valide séparément une projection montante et une descendante. Il utilise un cœur par colonne, un partage des tuiles de sortie contigu par DMA et une activation distribuée depuis le même tampon hôte. Il consomme une activation et exploite une ligne de la tuile 8 × 8. Une étape ultérieure grouperait les experts sélectionnés et conserverait le ReLU², la requantification et le produit descendant sur l’array. Le contrôle GGUF mixte utilise le CPU pour isoler l’impact de la quantification des matrices d’experts. Le format des activations et le code d’exécution diffèrent entre ce contrôle et la projection AIE.

## Adaptation aux variantes XDNA 2

Le placement expérimental lit la géométrie AIE via les ioctl rapportés par `fastflow probe --json`. Il compile les puissances de deux qui divisent le nombre de tuiles de sortie et respectent le nombre de colonnes détecté. Chaque candidat doit reproduire la référence numérique avant d’entrer dans le classement par latence médiane. Le JSON enregistre la révision du périphérique, le firmware, la géométrie et le meilleur nombre de colonnes par forme. Le format de poids conserve ses tuiles de huit sorties et reste indépendant du placement choisi. La même archive se relit avec une partition différente sans réécriture des poids.

Krackan est la cible minimale. MLIR-AIE décrit Strix Point, Strix Halo et Krackan avec une géométrie NPU2 de huit colonnes et six rangées, dont des rangées dédiées aux transferts et à la mémoire. L’intérêt des variantes supérieures est donc à étudier en mesurant la partition allouée, le nombre de cœurs actifs par colonne, le débit DMA et la contention mémoire. La géométrie déclarée ne garantit pas la disponibilité de tous les canaux sous un même contexte. Sur Krackan, le précédent graphe Mamba a compilé à 16 cœurs et épuisé les canaux des Memory Tiles à 24 et 32. Pour MoE, la piste suivante est de répartir plusieurs experts par colonne ou de partager les activations entre ses cœurs, puis de mesurer les ressources consommées. [Géométrie MLIR-AIE](https://github.com/Xilinx/mlir-aie/blob/main/docs/Devices.md) · [Profils XDNA HRX](https://github.com/ROCm/hrx-system/blob/main/libamdf/docs/xdna.md)

Les variantes à mémoire plus large peuvent conserver davantage de jeux de poids et d’états de séquences dans des tampons hôte mappés. À titre d’exemple, AMD annonce jusqu’à 256 GB/s et 128 GB de LPDDR5x pour sa plateforme Halo basée sur le Max+ 395. Ces chiffres décrivent la mémoire système. L’efficacité des transactions AIE et du routage MoE doit être mesurée localement. Un réglage réutilisable devra inclure la révision du périphérique, le pilote, le firmware, le SDK, la disponibilité des ressources et la forme de la charge. Strix Point et Strix Halo restent à valider sur matériel. [Plateforme AMD Halo](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html) · [Matrice de qualification FastFlow](https://rocm.github.io/FastFlow-SDK/reference/hardware/)

## Projections mesurées sur Krackan

FastFlow SDK 0.1.0 détecte `17f0` révision `0x20`, huit colonnes, six rangées et firmware `1.1.2.64`. Le banc teste trois experts de la couche 0 par projection, puis mesure la médiane de 25 appels synchrones après échauffement. Chaque placement INT8 reproduit la référence groupée NumPy dans les tolérances du banc.

| Projection, µs par appel | INT8, 1 colonne | 2 colonnes | 4 colonnes | 8 colonnes | GEMV BF16 IRON |
|---|---:|---:|---:|---:|---:|
| Montante, 384 → 768 | 1 900 | 1 046 | 618 | 420 | 160 |
| Descendante, 768 → 384 | 1 893 | 1 040 | 623 | 410 | 164 |

Chaque projection lit 313 344 octets de poids contre 589 824 en BF16. Le maximum d’erreur relative L2 face à BF16 élargi en FP32 est de 0,73 % en montée et de 2,91 % en descente, sur les entrées synthétiques du banc. Le prototype INT8 utilise une seule ligne utile par multiplication 8 × 8 et applique les échelles par groupe avec du calcul scalaire. La quantification et les huit colonnes ne compensent pas ce coût face au GEMV BF16. Le compilateur signale que certains DMA d’entrée sont attendus indirectement par le drainage de la sortie. Les tests répétés ont terminé et la synchronisation doit être réexaminée avant une intégration dans un flux chaîné. Rapports dans `.work/results/quantized-expert.zZeoR1iZ/`.

## Comparaison du modèle complet sur CPU

L’essai avec les deux projections expertes en Q8_0 produit des logits non finis sur les quatre blocs WikiText-2 de 512 tokens. Pour les trois experts testés de la couche 0, les codes et échelles Q8_0 du GGUF correspondent octet pour octet à ceux du format AIE après remise en ordre. Le résultat du modèle complet met en évidence le risque du chemin d’activation Q8_0 à échelle FP16, en particulier après ReLU². Le format AIE expérimental utilise une échelle d’activation FP32 et n’a été testé qu’en projection isolée. L’essai GGUF tout Q8_0 reste rejeté. [Analyse des activations dans le fork OVH](https://github.com/OVHai-LLM/llama.cpp/blob/main/docs/olala.md)

Le deuxième GGUF passe directement 36 tenseurs montants de BF16 vers Q8_0 et 36 descendants vers Q6_K. Les autres tenseurs, y compris les projections Mamba et les poids F32 du routeur, sont vérifiés octet pour octet. Q6_K emploie le chemin d’activation Q8_K à échelle FP32. Ce candidat fait 7 839 865 152 octets et porte le SHA-256 `f18e86a3c91c25fdfd387cf11f91733eddc6db1bf9cee1e39d67b7683ade131c`.

| CPU, six threads physiques | Taille fichier | Prompt 512 | Décodage 64 | SoC J/token sur 512 + 32 | KL / accord du premier token face à BF16 |
|---|---:|---:|---:|---:|---:|
| BF16 officiel | 13,59 GB | 314,66 t/s | 22,70 t/s | 0,1527 | Référence |
| BF16 hors experts, Q8_0 en montée et Q6_K en descente | 7,84 GB | 321,20 t/s | 23,52 t/s | 0,1583 | 0,002851 / 98,73 % |
| Safe2, deux passages de contrôle | 6,88 GB | 263,91–270,28 t/s | 33,61–33,64 t/s | 0,1867–0,1886 | 0,003758 / 97,94 % |

Trois répétitions de débit par charge, quatre répétitions par fenêtre énergétique. Le candidat réutilise les logits BF16 du premier passage. La perplexité vaut 10,96 en BF16, 10,99 avec les experts quantifiés et 10,91 en safe2 sur ce même échantillon anglais. Le candidat gagne environ 3,6 % en décodage face au BF16 et perd environ 30 % face à safe2. L’énergie SoC sur la charge combinée est inférieure à safe2 dans cette série. L’écart avec BF16 est faible par rapport à la dispersion de 0,016 J/token du candidat. Le capteur ne couvre pas l’énergie à la prise. Les débits de préremplissage CPU BF16 dépassent les anciens 303,98 t/s du profil NPU safe2 sur cette taille de prompt, avec un autre modèle et une série distincte.

Le format natif INT8 AIE n'est pas branché au moteur complet. La quantification mixte GGUF établit un contrôle de qualité et de coût CPU. Les résultats se trouvent dans `.work/results/bf16-mixed.KwK6Y4kC/` et `.work/results/bf16-mixed.Vz2tKJOP/`. La décision de conserver safe2 pour le profil stable repose sur son débit de décodage et sur l’écart du prototype INT8 face au GEMV BF16 sur AIE.

## Alternatives GGUF de l’éditeur

OVH publie également Q6_K (6,31 GB) et Q5_K_M (5,99 GB). Sur son propre échantillon de prédiction du prochain token, l’éditeur rapporte 96,9 % d’accord entre safe2 et BF16, 95,1 % pour Q6_K et 93,1 % pour Q5_K_M. Son Q4_K_M a été retiré après évaluation. Les mesures de vitesse publiées sur Apple Metal ne se transposent pas à Krackan. Ces formats sont des comparateurs CPU potentiels. Leurs blocs et échelles ne correspondent pas au format natif AIE testé ici. [Mesures publiées par OVH](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/blob/main/README.md)
