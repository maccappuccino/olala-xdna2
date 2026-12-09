# Format natif persistant d’Olala

Le format est un cache dérivé du GGUF de référence. Il prépare hors ligne les dispositions que le CPU et le NPU consomment directement. L’installation peut conserver les deux représentations sur disque. Le chargeur choisit, pour chaque tenseur, les seules plages à mapper et à lier au périphérique. Le gain recherché porte sur les repaquetages, les copies et les lectures réellement exposés.

## Première version et identité

La première intégration ajoute un manifeste au bundle FastFlowLM Mamba déjà utilisé. Les programmes, transactions et `layer-<n>.bfp16` conservent leurs noms et leur format. Le lanceur expérimental vérifie la compatibilité avec le modèle choisi avant le chargement HRX. Les profils stables continuent d’utiliser leurs points d’entrée actuels. [Exporteur existant](../scripts/export-flm-mamba.py) · [Disposition EBS8](bfp16-fastflowlm.md)

| Partie du contrat | Champs à conserver |
|---|---|
| Identité | Version du schéma, empreinte SHA-256 du GGUF, recette et révision de l’exporteur, version de l’ABI dispositif et architecture cible |
| Image et transactions | Chemins relatifs, taille et empreinte de chaque fichier, forme admissible, rôle de l’image et identification du point d’entrée quand elle diffère entre transactions |
| Vue d’un tenseur | Couche, rôle et tenseurs GGUF d’origine, forme logique, dimensions physiques et padding, ordre des panneaux, type sérialisé, offset, taille et alignement |
| Domaine numérique | BF16 réordonné à bits identiques, Q8_0 reblocable avec codes et échelles intacts, ou BFP16 EBS8 dérivé avec recette d’arrondi explicite |

Un identifiant de vue inclut la recette, le rôle et la disposition. Les empreintes de contenu permettent de partager les octets entre vues, y compris entre formes lorsque l’export a confirmé leur identité. Le manifeste ne contient ni adresse virtuelle, ni poignée HRX, ni état propre à une requête. Toute image incompatible, tranche hors limites ou empreinte divergente invalide le cache concerné. Vérifier la taille et la description attendue des tranches avant de les lier, y compris l’absence de dépassement dans le calcul des offsets. [Poids partagés entre les formes](bfp16-fastflowlm.md#formes-de-préremplissage-dans-le-même-processus)

## Préparation et partage CPU/NPU

1. Référencer une plage du GGUF pour les tenseurs consommables dans leur disposition d’origine. Un reblocage BF16 préserve chaque mot de 16 bits. Un reblocage Q8_0 préserve chaque groupe de 32 codes et son échelle FP16, en documentant la permutation inverse. Le BFP16 transforme les valeurs et reste une vue distincte soumise à sa validation numérique.
2. Construire la disposition native hors ligne, par couche ou tenseur. Écrire dans un répertoire temporaire du dépôt, vérifier le résultat puis publier un bundle immuable par renommage. Une exportation interrompue laisse le bundle précédent utilisable. Les lecteurs gardent la génération ouverte le temps de leurs travaux.
3. Mapper les plages CPU en lecture seule et partager les pages entre contextes lorsque les dispositions concordent. Lier la même plage au NPU seulement si le runtime sait importer la mémoire correspondante avec les garanties requises. Sinon, remplir un BO persistant une seule fois au chargement, en comptant la copie et son empreinte mémoire. Libérer les pages CPU d’une disposition de remplacement uniquement lorsque les chemins actifs, dont le repli, ne s’en servent plus. La résidence d’un BO en mémoire partagée ne prouve pas la résidence des panneaux dans les tuiles AIE.

Le rapport d’export indique les octets du GGUF simplement référencés, les octets dérivés uniques et les éventuels doublons. Le chargeur distingue les plages mappées, les BO d’hôte alloués, les copies au chargement et les transferts par lot. Les mesures de RAM par processus se lisent avec ces compteurs. [Remplacement et libération de pages testés](serveur-xdna2.md#remplacement-résident-et-décodage-creux)

## Sélection dynamique et évolution

Pour le MoE, la table de poids se dérive du manifeste, par triplet `(couche, expert, projection)`. Elle donne les offsets et tailles de montée et de descente dans une arène, séparément des ID top-6, lignes de tokens et coefficients produits à chaque pas. Le CPU peut sélectionner les tranches au premier jalon. Un routage AIE ultérieur doit démontrer que l’ABI permet la même indirection, avec des offsets bornés et une propriété des tampons garantie jusqu’à la fin des commandes. Le lot sélectionne des vues existantes et ne produit aucun nouveau fichier. [Sélection par l’hôte et limites actuelles](brique-native-experts.md) · [Indirection NPU](hy-memory-olala.md)

Les surfaces temporaires, le KV et l’état Mamba FP32 relèvent d’un contrat runtime séparé, identifié par slot, position et époque. L’état d’un slot devient lisible après la fin confirmée de ses écritures. Les plans et les images peuvent évoluer indépendamment du GGUF et demander de nouvelles vues identifiées dans le manifeste. La consolidation des fichiers dans une arène commune vient après la validation du manifeste actuel et de la liaison de tranches, avec un budget de mémoire et de latence apparié.

Les contrôles minimaux couvrent le rejet d’un mauvais modèle, d’une image incompatible et d’un fichier tronqué, la reconstruction exacte des formats à reblocage sans perte, puis la parité des sorties pour le bundle existant. Un changement de disposition ou de chargement se juge ensuite sur le même GGUF avec le temps de chargement, les copies, le débit et les tokens/J d’Olala complet.

## Première réalisation

Le [scelleur et vérificateur de bundle](../scripts/olala-native-bundle.py) couvre les 29 projections d'entrée Mamba. Il recalcule hors ligne les panneaux avec le packer FastFlowLM et exige une égalité bit à bit avec les fichiers en place. M128, M256 et M512 partagent une seule représentation de B, avec K1536, N7680 et échelles EBS8. Le bundle historique emploie déjà des liens entre fichiers locaux. Le manifeste ne duplique pas leurs octets et conserve leurs empreintes. L'identité du GGUF complet est inscrite à l'export. Au chargement, le contrôle lit et vérifie seulement les tenseurs Mamba pertinents, les poids empaquetés et les images demandées. Aucun packer AIE ni quantificateur n'est appelé par le vérificateur. Le chargement HRX continue de remplir ses BO selon le chemin existant. Les empreintes vérifient un cache local de confiance. Elles ne constituent pas une signature de provenance externe.

```bash
bundle=.work/results/bf16-boundary.k9sofr3A/shared
model=.work/models/Olala-v1.0-mini-7A1B-bf16.gguf
export PYTHONPATH="$PWD/.work/bf16-boundary/llama.cpp/gguf-py"
export TMPDIR="$PWD/.work/tmp" NPU_CACHE_HOME="$PWD/.work/cache/npu"
.work/iron/bin/python -B scripts/olala-native-bundle.py seal "$bundle" "$model" \
  --manifest .work/olala-native-mamba.json
SERVER_FLM_BUNDLE="$bundle" SERVER_FLM_NATIVE_MANIFEST=.work/olala-native-mamba.json \
  bash scripts/xdna-server.sh flm adaptive128native
```

Le contrôle hors ligne rejette une disposition modifiée, une empreinte de tenseur source différente, un payload ou une transaction d'empreinte différente. Le test fonctionnel du serveur a chargé le manifeste, exécuté **29 dispatchs M128** et produit un token. Aucun résultat de performance n'est attribué à ce test. Journal `.work/native-bundle-smoke/server.log`.

L'[archive B/C compacte](../scripts/mamba-prepare-qk.py) est une autre vue expérimentale. `--compact-bc --compact-ranks 4 --compact-export <dossier>` prépare 1 769 472 octets BFP16EBS8 pour les quatre rangs de la couche 0. Le rejeu `--compact-weights <dossier>` les valide et les lie sans reconditionnement. Avec `--compact-check-only --compact-paired` et le producteur A natif, les résultats DDR/FIFO concordent sur Krackan. Journal `.work/results/quantized-tile.GOKgCE9r/`. Les deux représentations BFP16 ne sont pas équivalentes par découpage direct. La vue compacte est réservée au rejeu tant que son coût de coexistence avec la projection complète n'est pas justifié.

L'[exporteur INT8 Olala](../scripts/export-native-mamba-int8.py) produit hors ligne la disposition B du noyau expérimental INT8 à B résident, K128/N64, huit colonnes. La recette est symétrique par canal de sortie et encode les échelles FP32 dans l'ordre lu par le noyau. Sur la couche 0, elle a produit 12 165 120 octets avec reconstruction exacte des codes et échelles depuis les panneaux, et une erreur L2 relative de **0,778 % sur les poids**. C'est une vue expérimentale. Son exécution sur le NPU, la production dynamique INT8 de A et la qualité sur le modèle restent à vérifier. [Étude de sélection et calibration](quantification-selective-olala.md)

**English summary.** The opt-in manifest binds existing FastFlowLM weights and programs to the original Olala tensors. One shared BFP16 pack serves the three prefill shapes. The compact BC replay also consumes an offline archive directly, and an experimental INT8 export validates the packed integer codes and scales offline. The manifest does not replace the GGUF or change the stable loading path.

L’[arène physique versionnée](disposition-poids-xdna2.md) rassemble les mêmes tranches et prépare le plan logique par colonne sans réexporter les panneaux.
