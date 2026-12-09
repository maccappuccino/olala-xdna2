# Débit concurrent CPU/XDNA 2 sur Olala BF16

## Banc et périmètre

Le banc utilise un seul modèle GGUF BF16 officiel, SHA-256 `b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747`, et deux contextes dans le même processus. Le premier préremplit un prompt de 512 tokens. Le second poursuit deux séquences indépendantes, chacune initialisée par 64 tokens puis mesurée sur 48 pas de décodage glouton. Les états des deux contextes restent séparés. En mode concurrent, le préremplissage démarre sur une autre tâche pendant le décodage CPU. Une seule tâche demande des exécutions HRX. Le banc n’inclut ni réseau, ni file d’admission, ni duplication des poids par processus.

Le décodage traite les deux séquences dans des appels successifs avec lot 1 ou dans le même appel GGML avec lot 2. Le regroupement porte sur leurs tokens courants. Chaque séquence conserve sa position, son état Mamba et son KV. Les séquences ont des prompts différents. La durée agrégée va du début de la première phase à la fin de la dernière. Le P95 de décodage mesure les intervalles entre pas terminés, y compris le premier pas après la préparation du contexte, qui reste hors fenêtre. Les résultats représentent une rafale à charge fixe, avec un échauffement et trois répétitions, sur les cœurs physiques de Krackan.

Le contrôle CPU utilise le même moteur optimisé, Flash Attention et `-march=native`, avec le même réglage de repack désactivé que les essais précédents. Seules les projections Mamba de préremplissage sont déportées dans la variante XDNA 2. Le compteur HRX atteste 29 exécutions par lot pris en charge et zéro pour les lots d’un token. Les horodatages du moteur utilisent `CLOCK_MONOTONIC`. Le script intègre le capteur SoC `amdgpu` sur les mêmes fenêtres. La mesure mémoire est le pic RSS du processus. Les poids BF16 résidents HRX du profil NPU ont déjà été mesurés à 652,5 Mio. Le RSS et les tampons HRX sont rapportés séparément pour éviter de les compter deux fois. [Profil BF16 et mesures HRX](asynchronisme-xdna2.md)

## Préremplissage indépendant et lot de décodage

| Placement, lot de décodage | Débit agrégé | Préremplissage | Intervalle P95 de décodage | SoC J/token |
|---|---:|---:|---:|---:|
| CPU séquentiel, six cœurs, lot 2 | 149,52 t/s | 1,60 s | 51,8 ms | 0,167 |
| NPU puis CPU séquentiels, six cœurs, lot 2 | 154,87 t/s | 1,46 s | 51,7 ms | 0,156 |
| CPU concurrent, préremplissage Zen 5c, lot 1 | 120,57 t/s | 5,04 s | 100,6 ms | 0,154 |
| CPU concurrent, préremplissage Zen 5c, lot 2 | 142,48 t/s | 4,27 s | 60,7 ms | 0,133 |
| NPU concurrent, préremplissage aidé par Zen 5c, lot 1 | 127,60 t/s | 4,34 s | 101,6 ms | 0,146 |
| NPU concurrent, préremplissage aidé par Zen 5c, lot 2 | 162,32 t/s | 3,75 s | 62,9 ms | 0,126 |
| CPU concurrent, préremplissage Zen 5, lot 2 | 173,53 t/s | 3,50 s | 64,7 ms | 0,107 |
| NPU concurrent, préremplissage aidé par Zen 5, lot 2 | 187,20 t/s | 3,25 s | 64,9 ms | 0,113 |

Avec XDNA 2 et les mêmes masques, passer le décodage du lot 1 au lot 2 augmente le débit global de 27,2 % et le débit des deux séquences en décodage de 20,15 à 33,68 t/s. Donner les trois Zen 5 au préremplissage et les trois Zen 5c au décodage augmente encore le débit agrégé. Sur ce placement, l’ajout de XDNA 2 apporte 7,9 % de débit par rapport au CPU concurrent, avec un coût SoC par token supérieur d’environ 5 %. Le recouvrement atteint 2,99 s. Le temps par prompt reste supérieur au parcours séquentiel, et le débit décodage seul baisse de 38,89 à 32,15 t/s face à la référence séquentielle CPU à six cœurs.

Les variantes à un seul prompt donnent le même dernier token classé premier. La KL mesurée sur les derniers logits du prompt est de l’ordre de 7,4 × 10⁻⁷ avec XDNA 2 face à GGML CPU. Les deux trajectoires de décodage de 48 pas correspondent au contrôle sur les trois répétitions. Ce contrôle vérifie la séparation des états sur ces entrées synthétiques. Le contrôle qualité BF16 sur quatre blocs WikiText-2 reste celui de la campagne précédente. Données dans `.work/results/request-overlap.JDse3BO6/`, `.work/results/request-overlap.Ib7MlJXl/` et `.work/results/request-overlap.sp5SP2vY/`.

## Deux prompts de 256 tokens

Le lot de décodage reste à deux séquences sur les Zen 5c. Deux prompts distincts, l’un anglais et l’autre français, sont traités sur les Zen 5. Les prompts sont déjà disponibles à l’ouverture de la fenêtre. Aucune temporisation de formation du lot n’est ajoutée.

| Préremplissage des deux prompts | Débit agrégé | Premier prompt prêt | Deux prompts prêts | SoC J/token |
|---|---:|---:|---:|---:|
| CPU, lot de deux | 172,59 t/s | 3,52 s | 3,52 s | 0,1074 |
| XDNA 2, deux appels de 256 | 186,34 t/s | 1,69 s | 3,26 s | 0,1112 |
| XDNA 2, un lot de deux | 190,32 t/s | 3,19 s | 3,19 s | 0,1120 |

Le lot XDNA 2 divise les dispatchs de projection par deux, de 232 à 116 avec l’échauffement. Le débit agrégé progresse de 2,1 % face aux deux appels XDNA 2 et de 10,3 % face au lot CPU apparié. Le premier prompt attend environ 1,51 s de plus qu’en traitement séparé. Le coût SoC par token reste proche entre les deux profils XDNA 2 et dépasse ici celui du contrôle CPU. Le pic RSS reste proche de 13,1 Gio pour les trois variantes. Les deux derniers logits de préremplissage conservent leurs premiers tokens classés. La divergence KL moyenne face au contrôle CPU vaut 6,95 × 10⁻⁷ pour les deux variantes NPU. Les deux séquences CPU décodées en parallèle restent identiques au contrôle.

Le profil HRX donne 2,57 ms de soumission et attente par projection 256, contre 4,90 ms par projection 512. Rapportée à la paire de prompts, cette phase passe donc d’environ 149 à 142 ms, dans un préremplissage d’environ 3,2 s. Les projections du lot 512 lient une seule fois les tampons de poids de chaque couche, au lieu de deux. Le volume de plages liées n’est pas un compteur de lectures DDR. Le débit progresse moins que le nombre de soumissions parce que l’AIE traite toujours les mêmes 512 positions et que le CPU exécute les opérations restantes. Données dans `.work/results/request-overlap.Z0P8cjLP/`.

## Conséquences pour le serveur

Une file prête à décoder suffisamment remplie peut alimenter des lots de plusieurs séquences CPU. Cela amortit une partie de la lecture des poids et limite les appels du graphe. Le préremplissage est un autre goulot. Il a besoin à la fois du NPU pour les projections Mamba et de cœurs CPU pour les experts et le reste du graphe. Réserver les cœurs rapides au préremplissage a donné plus de débit global sur Krackan, alors que le chemin tout CPU à six cœurs reste plus rapide par requête.

Une politique de placement peut choisir un profil en fonction du nombre de séquences prêtes et du budget de latence. Pour un unique prompt ou une réponse interactive prioritaire, le chemin séquentiel conserve la latence de préremplissage la plus courte de la série. Quand plusieurs requêtes sont déjà en vol, utiliser un contexte de préremplissage et un contexte de décodage partagé permet le recouvrement sans transfert d’état de séquence entre deux processus. Ce banc maintient des séquences différentes dans les deux contextes. Une implémentation serveur doit définir comment une requête fraîchement préremplie rejoint ensuite le lot de décodage, ou utiliser un ordonnancement par pas conservant ses états dans le même contexte. Le coût de cette transition et l’équité sous charge restent à mesurer.

L’ordre des prochains essais découle des contrôles existants. Un GEMV INT8 à une ligne utile dans une tuile 8 × 8 et à échelles scalaires par groupe sous-utilise les AIE. Il n’est pas utile de répéter ce test isolé. Le bloc BF16 fusionné démontre le recouvrement de la soumission mais reste derrière GGML Q8_0/Q6_K sur les experts routés. La première cible pour un nouveau GEMV entier est une géométrie réellement efficace à très petit M, ou des tokens déjà groupés par expert, avec échelles FP32 quand la plage d’activation l’exige. Réutiliser les poids par lot et éviter des chargements d’état redondants sont des leviers que l’ordonnanceur peut exploiter avant de changer de format.

Les profils Safe2 et BF16 demeurent indépendants de ce banc. Les masques examinés correspondent à la numérotation Zen 5/Zen 5c de l’hôte et sont configurables. Strix Point et Strix Halo restent à valider sur matériel. [Formats et portabilité XDNA 2](quantification-xdna2.md)

## Rejeu FastFlowLM et localité MoE

Le même banc peut utiliser la compilation BF16 Boundary avec un bundle FastFlowLM local. Les profils séquentiel et concurrent exécutent chacun les projections NPU et partagent le même GGUF. Le compteur FastFlowLM est vérifié à la fin de chaque exécution.

```bash
export OVERLAP_FLM_BUNDLE="$PWD/.work/results/bf16-boundary.k9sofr3A/shared"
bash scripts/request-overlap-job.sh --prefill-cpus 0,2,4 --decode-cpus 1,3,5 \
  --profile serial-npu-b2 --profile overlap-npu-b2
OVERLAP_MOE_PAIRED_DOT=1 bash scripts/request-overlap-job.sh --prefill-cpus 0,2,4 --decode-cpus 1,3,5 \
  --profile serial-npu-b2 --profile overlap-npu-b2
```

Compiler le noyau pair avec la procédure du serveur avant de l’activer. Les masques ci-dessus donnent les trois Zen 5 au préremplissage et les trois Zen 5c au décodage sur Krackan. Le temps de recouvrement correspond à l’intersection des deux phases horodatées. [Compilation MoE et comparaison serveur](serveur-xdna2.md#localité-des-experts-bf16)

The same two-context benchmark supports the local FastFlowLM bundle and the paired BF16 MoE kernel. It verifies NPU dispatches and compares the serialized and overlapping workloads on the same weights. The overlap metric measures the intersection of the two host phases.

En ABBA, avec le noyau pair, le recouvrement des phases vaut environ 3,61 s. Les deux mesures concurrentes donnent 135,36–137,88 t/s et 8,52–8,61 tokens/J SoC. Le débit séquentiel varie de 115,01 à 162,00 t/s et le P95 de décodage est systématiquement plus bas. Les contrôles successifs changent aussi de débit, ce qui empêche d’attribuer l’écart du mode concurrent au noyau pair. Les huit fichiers de logits coïncident bit pour bit.

In the ABBA run, the paired-kernel phases overlapped for about 3.61 seconds. Concurrent runs reached 135.36–137.88 tokens/s and 8.52–8.61 tokens/J, with larger decode gaps than serial execution. Throughput drifted across controls. The eight prefill logit files were bit-identical.
