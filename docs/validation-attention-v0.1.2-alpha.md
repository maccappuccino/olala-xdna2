# Candidat portable v0.1.2-alpha — Qwen3 et Ministral 8B

Le profil `qwen3-qo` cible le GGUF officiel Qwen3 1.7B Q8_0. Le profil `ministral8b-qo` cible le GGUF officiel Ministral 3 8B Instruct 2512 Q8_0. Le catalogue associe chaque profil à l’empreinte du GGUF. L’entrée du 3B reste distincte, avec CPU non vérifié et hybride non pris en charge. Falcon reste en attente.

```bash
llama-xdna2 run qwen3:1.7b-Q8_0 --backend cpu --reasoning disabled
llama-xdna2 chat qwen3:1.7b-Q8_0 --backend hybrid --npu-profile qwen3-qo --reasoning disabled
llama-xdna2 serve --model ministral-3:8b-Q8_0 --backend hybrid --npu-profile ministral8b-qo --port 8080
llama-xdna2 bench --model ministral-3:8b-Q8_0 --backend hybrid --npu-profile ministral8b-qo
```

Le chemin du GGUF local peut remplacer l’identifiant. Le backend hybride requiert le profil correspondant. La délégation vise les projections d’attention Q et O, pour les lots de préremplissage de 512 tokens, et couvre 28 couches sur Qwen3 et 34 sur Ministral 8B. Les fractions de lot, le reste du graphe et le décodage sont exécutés sur CPU. Les commandes affichent le contrat du profil au démarrage puis les compteurs HRX à la fermeture lorsqu’une délégation a eu lieu. Le contrôle `bench` des deux profils construit un prompt qui dépasse 512 tokens et exige des dispatchs pour Q et O.

## Intégration et droits de redistribution

La garde du graphe reprend les formes Q/O historiques pour des poids Q8_0 et des activations F32 contiguës, sans LoRA et à M512. Le greffon HRX publie les 64 premiers octets de C avant la soumission et invalide C après la synchronisation, comme les deux greffons de recherche corrigés. Les images et transactions sont copiées depuis les caches archivés et contrôlées par SHA-256. Les deux opérations d’un modèle partagent la même image et la même transaction, avec des contextes de projection distincts.

L’[inventaire AIE](portable-attention-aie-provenance.json) enregistre les empreintes des objets et des dépendances, les 64 ELF de tuiles et les sections CDO. Le réassemblage des trois CDO archivés par image reproduit les deux PDI bit pour bit, chacun embarqué une fois dans son XCLBIN. L’audit a vérifié 1 886 entrées de dépendances sur les deux constructions. Les objets identifiés proviennent de `linalg/mm.cc`, `zero/zero.cc`, `datamovement/cast_f32_bf16.cc`, du démarrage CRT0/CRT1 et du module LLVM généré. La composition des ELF correspond à ces entrées et à leurs symboles attendus.

Les sources de noyaux MLIR-AIE et le démarrage Peano relèvent d’Apache-2.0 avec exception LLVM. L’AIE API et le runtime AIE relèvent de MIT, et IRON d’Apache-2.0. Ces licences permettent la redistribution binaire avec leurs notices. Le lot conserve les onze notices de la base portable, dont la notice LLVM, les licences AIE/IRON et celle de HRX. Le SDK officiel 0.1.0 fournit les révisions épinglées. Les poids GGUF restent distribués par leurs éditeurs et sont fournis séparément du lot logiciel. [Manifeste du SDK](https://github.com/ROCm/FastFlow-SDK/blob/fastflow-sdk-v0.1.0/manifests/versions.toml) · [GGUF Ministral 8B officiel](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/tree/0102285ad796bd99af90f58de616092e5630e970)

## Contrôles de qualification

Le candidat est installé depuis l’archive locale et son SHA-256 dans un espace Bubblewrap avec un préfixe utilisateur vierge. Le dépôt et le réseau extérieur sont absents de l’espace de noms. Les fichiers d’entrée sont les GGUF et les références historiques montés en lecture seule. La passe CPU est réalisée sans exposer `/dev/accel`, puis le seul périphérique ajouté pour les contrôles hybrides est celui de la classe accel. Le test de parité charge les bibliothèques de l’installation et une copie isolée de l’outil perplexité construit avec le même moteur.

La comparaison utilise les logits CPU archivés et les mêmes blocs WikiText-2 de 512 tokens, six threads fixés aux CPU 0–5, un slot et Flash Attention. Le greffon active le contrôle historique de L2 relative échantillonnée avec le plafond de 1 %. Les compteurs de dispatch constituent un contrôle séparé. Les débits imprimés par `bench` servent à vérifier le fonctionnement de la commande sur un passage court.

| Modèle | Blocs | Accord top-1 CPU | Accord top-1 hybride | KLD moyenne hybride | PPL hybride | L2 max. Q / O | Dispatchs par projection |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 1.7B Q8_0 | 4 | 100,000 % | 98,235 % | 0,002419 | 15,508416 | 0,344238 % / 0,438783 % | 112 |
| Ministral 3 8B Instruct Q8_0 | 2 | 100,000 % | 99,412 % | 0,000226 | 6,619674 | 0,286987 % / 0,394987 % | 68 |

Les statistiques hybrides reproduisent les valeurs archivées à la précision affichée. Les PPL CPU recalculées, 15,543411 et 6,625826, concordent avec les anciennes valeurs 15,5434 et 6,6258 à leur précision d’affichage. La PPL de référence interne relue par le comparateur Qwen présente le décalage déjà visible dans le journal historique. Pour Qwen, la comparaison porte sur la PPL recalculée et sur l’accord top-1 et la KLD face au même fichier de référence.

Sur chaque modèle, `run` a retrouvé « Camille » au second tour en français. `chat` et le flux SSE HTTP ont répondu « Paris ». Le serveur a traité un lot de 512 tokens avec exactement deux tokens générés. Les compteurs Q/O en hybride ont confirmé 28 dispatchs par projection pour Qwen, et 68 par projection pour Ministral, dont 34 pour le lot explicite et 34 pour le premier lot de son template de chat. Les contrôles CPU ont fonctionné avec le périphérique NPU masqué. Le mauvais profil et la demande hybride pour le 3B ont été refusés explicitement.

Olala Safe2 conserve ses 29 dispatchs sur chacun des lots de 128, 256 et 512 tokens. BF16 HIGHEST conserve ses 29 dispatchs M512. Les programmes Safe2 et les notices sont identiques au lot BF16 précédemment validé. Les RUNPATH des binaires et du greffon sont relatifs à `$ORIGIN`. Le lot ne requiert ni IRON ni Peano à l’exécution.

Après réinstallation du lot final, les quatre tests du gestionnaire GGUF passent. `bench` sur Ministral à 1 024 tokens de contexte confirme 34 dispatchs M512 pour Q et 34 pour O. Ce contrôle utilise le passage simple, car le template de ce modèle fournit déjà assez de tokens pour atteindre M512. Qwen garde quatre répétitions du passage pour franchir ce seuil.

Les passes sérialisées sur Krackan (Ubuntu 26.04, noyau `7.0.0-48-generic`) ont conservé Ubuntu Balanced, NPU Default et un taint noyau de zéro. Les journaux du noyau sont restés vides sur les fenêtres surveillées. Les trois empreintes et la signature du lot public v0.1.1-alpha ont été revérifiées avec la clé publique existante.

Le lot local et ses journaux sont dans `.work/attention-v0.1.2-alpha/`. SHA-256 de l’archive binaire locale `9f1f374bbb9ba713a3e0cba8d9ee1bd2c83105ba63a9e67c0e7c502ed97a9b73`.
