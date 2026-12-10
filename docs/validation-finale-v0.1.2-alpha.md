# Validation finale de llama-xdna2 v0.1.2-alpha

Les contrôles ont utilisé les archives seules, dans des préfixes neufs sous Bubblewrap. Les essais étaient hors réseau, avec les modèles de test montés en lecture seule et le dépôt de recherche absent de l’espace isolé. Le shell de test n’avait accès qu’au runtime, au lot, aux entrées de test et, pour les essais hybrides, au périphérique NPU. Les essais ont été sérialisés par le verrou du projet.

## Correction d’assemblage

Le lot Krackan de l’étape 7 installait correctement le logiciel, puis `run` échouait avec `TypeError: run() got an unexpected keyword argument 'generic'`. L’installateur commun passait `generic=False` au module Krackan, dont la signature venait de l’étape précédente. La copie finale de travail reprend le module Python déjà livré dans l’archive générique. Ce module conserve la branche Krackan quand `generic=False`. Seuls `llama_xdna2_ui.py` et son entrée dans le manifeste interne diffèrent. La comparaison de tous les membres et liens confirme que le CLI, le serveur, les bibliothèques, le greffon HRX, les images et les transactions sont identiques. Le lot générique et l’installateur commun sont identiques octet pour octet aux fichiers de l’étape 7.

## Résultats

- **Générique CPU.** Dans une racine Ubuntu 24.04.5 avec glibc 2.39, kernel CPU GGML `zen4` sélectionné sur le processeur physique de Krackan. Le NPU était masqué, et NumPy et `ml_dtypes` absents. `doctor`, recherche et affichage du catalogue, import, liste, retrait, refus d’un téléchargement indisponible, `run`, `chat`, `serve` et `bench` passent. La deuxième réponse de la conversation retrouve « Camille ». Le serveur répond en SSE avec `[DONE]` et respecte `max_tokens: 1` avec le motif d’arrêt `length`. Le serveur local de test couvre une coupure, la reprise HTTP, une plage invalide et le rejet d’une empreinte erronée. QEMU `qemu64` sélectionne le kernel `x64` et génère deux tokens avec le modèle de test. L’essai Haswell AVX2 reste celui de la [qualification générique](validation-cpu-generic-v0.1.2-alpha.md).
- **Krackan CPU/NPU.** Ubuntu 26.04, noyau `7.0.0-48-generic`, pilote `amdxdna`, firmware `1.1.2.64`. `doctor` confirme l’accès en lecture/écriture au NPU. Sans le périphérique, le CPU répond et l’hybride est refusé. Un profil incompatible est également refusé. Le dialogue hybride Safe2 retrouve « Camille » au second tour. Le serveur résident répond « Paris » en SSE, puis s’arrête proprement. Les compteurs ci-dessous correspondent à une requête de 512 tokens suivie de deux tokens de sortie. Les résultats des qualifications précédentes couvrent les comparaisons de logits, les métriques numériques et les autres parcours par profil.
- Les journaux du noyau sont vides sur les fenêtres instrumentées des deux passes finales. Le taint est resté à zéro pendant la passe Krackan. Ubuntu Balanced et NPU Default ont été vérifiés avant et après.

| Profil | Déport observé | Qualification précédente |
|---|---:|---|
| `safe2` | 29 M512 | [Safe2](moteur-portable-v0.1.1-alpha.md) |
| `bf16-highest` | 29 M512 | [HIGHEST](validation-bf16-highest-v0.1.2-alpha.md) |
| `bf16-medium` | 29 M512 | [MEDIUM](validation-bf16-medium-v0.1.2-alpha.md) |
| `bf16-resident` | 29 appels, 116 fenêtres causales | [Résident](validation-bf16-resident-v0.1.2-alpha.md) |
| `qwen3-qo` | 28 Q et 28 O M512 | [Qwen3 et Ministral](validation-attention-v0.1.2-alpha.md) |
| `ministral8b-qo` | 34 Q et 34 O M512 | [Qwen3 et Ministral](validation-attention-v0.1.2-alpha.md) |

## Intégrité et périmètre

Les manifestes internes couvrent 32 fichiers pour le générique et 94 pour Krackan. Les dépendances ELF système du générique sont glibc, libstdc++, libgcc_s et libgomp. Krackan ajoute le runtime HRX embarqué. Le mixer résident requiert aussi Python, NumPy et `ml_dtypes`, installés séparément. Les deux installations utilisent le même script Python et fonctionnent sans IRON ni Peano. Les chemins de chargement ELF sont relatifs à `$ORIGIN`. Certaines chaînes de diagnostic de compilation Krackan conservent une référence relative à `olala-xdna2/.work/`. Aucun fichier de cet emplacement n’est nécessaire à l’exécution.

Les trois archives sont contrôlées par inventaire, signatures de format, recherche de secrets et manifeste interne. Elles excluent GGUF, poids, caches et fichiers privés. Le lot générique livre trois textes de licence et le lot Krackan en livre treize. Les inventaires de provenance AIE confirmés lors des qualifications restent applicables aux objets inchangés. L’[archive source](sources-v0.1.2-alpha.md) documente ses entrées externes.

Les huit URL des deux catalogues ciblent des révisions Hugging Face épinglées. Le gestionnaire ouvre l’URL du catalogue, suit la redirection de l’hébergeur et vérifie taille et SHA-256. Une requête HEAD au point de téléchargement officiel Safe2 a confirmé 6 876 038 592 octets et le SHA-256 `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7`. Les générations utilisent les GGUF locaux. Aucun téléchargement intégral n’a été relancé. [Olala Safe2, révision épinglée](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9)

Le lot local définitif est sous `.work/validation-finale-v0.1.2-alpha/artifacts/`. Son manifeste couvre les deux archives binaires, les sources et l’installateur. La clé publique RSA 3 072 bits retrouve l’empreinte SPKI de publication `ea494f3394a15759830da4d1880eb14c935418aff78317c3eef2b7b5628b1e41`. La signature et les trois empreintes du lot local publié v0.1.1-alpha ont été revérifiées avec cette clé. Les commandes de signature manuelle utilisent OpenSSL RSA/SHA-256. Le lot signé est accessible sur [la préversion GitHub](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.2-alpha). Les journaux restent sous `.work/validation-finale-v0.1.2-alpha/{generic,krackan}/logs/`.
