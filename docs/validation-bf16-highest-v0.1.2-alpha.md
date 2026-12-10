# Candidat portable Olala BF16 IRON HIGHEST v0.1.2-alpha

La réintégration reprend le garde BF16 validé dans le moteur de recherche. Le nœud de préremplissage accepte une paire de poids BF16 contigus lorsque le profil active `OLALA_XDNA2_NATIVE_BF16`. Les gardes de forme, de type d’activation et de taille de lot restent en place, ainsi que l’admission historique des paires Q8_0. Le greffon HRX et les trois couples XCLBIN/transaction Safe2 sont réutilisés. [Audit des écarts](audit-portable-v0.1.2-alpha.md) · [Référence numérique IRON HIGHEST](bfp16-fastflowlm.md#modèle-complet-et-qualité)

## Sélection du profil

Le lot local se trouve dans `.work/bf16-highest-v0.1.2-alpha/`. `--npu-profile` sélectionne un profil hybride et vérifie l’identité du GGUF par son entrée de catalogue, y compris si le fichier est fourni par chemin. `safe2` reste la valeur par défaut. Choisir `bf16-highest` explicitement pour Olala BF16. Le CPU est sélectionné avec `--backend cpu`, sans option de profil ni besoin d’un NPU. La cible CPU reste Zen 5 Krackan.

```bash
llama-xdna2 run olala:BF16 --backend cpu
llama-xdna2 chat olala:BF16 --backend hybrid --npu-profile bf16-highest
llama-xdna2 serve olala:BF16 --backend hybrid --npu-profile bf16-highest
llama-xdna2 bench olala:BF16 --backend hybrid --npu-profile bf16-highest
```

Le sélecteur de profils associe les options d’exécution au modèle admis. Il permet d’ajouter des contrats distincts à l’avenir. Une demande incompatible échoue avant le lancement. Le profil HIGHEST conserve les projections d’entrée Mamba fusionnées sur NPU pour les lots admissibles et le décodage sur CPU.

## Validation sur Krackan

Installation depuis l’archive dans un environnement isolé sans réseau ni montage du dépôt de recherche. Les fixtures GGUF, WikiText-2 et logits archivés étaient montées séparément en lecture seule. `run`, `chat`, `serve` avec streaming SSE et `bench` ont réussi en CPU avec le périphérique NPU masqué, puis en hybride avec accès au périphérique. Les tests de conversation et HTTP en français ont répondu Paris. Le profil BF16 a compté 29 dispatchs M512 sur chacun de ces passages hybrides. Le banc court a compté 29 dispatchs M256 et 29 M512. Les sélections incompatibles ont été refusées par le lanceur.

Le serveur **Safe2 Q8_0 par défaut** a été contrôlé avec trois requêtes de préremplissage à 128, 256 et 512 tokens, deux tokens générés par requête et 29 dispatchs par forme. Les quatre tests du gestionnaire GGUF restent au vert.

Les contrôles numériques ont repris les quatre blocs WikiText-2 raw de 512 tokens du contrôle historique, avec le même GGUF BF16 officiel et les logits CPU archivés. Le comparateur a été construit avec le moteur du candidat et n’est pas livré dans le lot.

| Profil comparé à la référence CPU archivée | Accord top-1 | KLD moyenne | PPL du candidat | Dispatchs M512 |
|---|---:|---:|---:|---:|
| BF16 portable CPU | 100,000 % | −0,000001 | 10,956997 | 0 |
| BF16 portable IRON HIGHEST | 99,118 % | 0,001426 | 10,991590 | 116 |
| BF16 IRON HIGHEST archivé | 99,118 % | 0,001426 | 10,991590 | 116 |

La KLD médiane affichée est de 0,000196 sur le portable et de 0,000197 dans l’archive. La comparaison établit la parité sur les métriques du contrôle et son périmètre. Les tests matériels ont été sérialisés sous le verrou Krackan avec Ubuntu Balanced et NPU Default. Le taint du noyau est resté à zéro. Les seules nouvelles entrées du journal noyau relevaient du Wi-Fi.

## Portabilité et licences

Le binaire et les bibliothèques chargées utilisent des RUNPATH relatifs à `$ORIGIN`. Les six fichiers de programmes AIE, le runtime HRX, les notices et l’inventaire AIE sont identiques au lot Safe2 de référence. Le greffon est recompilé à partir du même fichier source épinglé. Le garde BF16 repris appartient au code hôte du projet. Les conditions de redistribution des objets AIE et du runtime demeurent celles de l’[audit de provenance Safe2](moteur-portable-v0.1.1-alpha.md#origine-et-droits-des-programmes-safe2). Les poids BF16 restent distribués séparément par leur éditeur. [GGUF et licence à la révision épinglée](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9)

Les journaux et le manifeste SHA-256 du lot local sont sous `.work/bf16-highest-v0.1.2-alpha/`. Les archives signées v0.1.1-alpha ont repassé la vérification OpenSSL et SHA-256.

**English.** The portable candidate adds explicit `--npu-profile bf16-highest` for the official Olala BF16 GGUF. Safe2 remains the default hybrid profile. CPU and hybrid run, chat, serve and bench passed in an isolated installation, with the CPU run unable to access an NPU. The four-block comparison reproduced the archived hybrid top-1, mean KL divergence, perplexity and dispatch count.
