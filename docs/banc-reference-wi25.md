# Revalidation Wi INT8 et Olala complet sur Krackan

Campagne du 9 décembre 2026 sur un Sapphire Edge IA avec Ryzen AI 5 340 et Radeon 840M, sous Linux 7.0.0-44-generic. Les six cœurs physiques sont épinglés sur 0–5 pour Olala complet. Ubuntu Balanced et la politique shmem globale `never` sont conservés. Le GGUF BF16 officiel est vérifié par SHA-256. Journaux et empreintes (journal local `../.work/results/wi25-refresh.Xz0LsCVL/fingerprints.txt`)

## Wi INT8 isolé

La projection M512 de la couche 0 calcule 512 × 1536 × 7680, dont 7 344 sorties apprises. Les **11 551 113 216 opérations utiles** excluent le remplissage et comptent deux opérations par MAC. Le PDI K128/K×4, groupé K256 avec SRS INT16, est celui de la campagne historique de **25,433 TOPS à 454,174 µs**. Le harnais réutilise le BO B et publie A par appel. Il sépare dispatch/synchronisation HRX, visibilité CPU et reconstruction BF16. [PDI historique et oracle](int8-wi-reemploi.md#k128-en-paires-k256-et-restitution-anticipée-des-bandes)

| Frontière | Médiane des 120 appels | P95 | TOPS utiles à la médiane |
|---|---:|---:|---:|
| Dispatch et synchronisation HRX | 465,299 µs | 512,568 µs | **24,825** |
| Sortie INT16 lisible par le CPU | 551,020 µs | 611,598 µs | 20,963 |
| Sortie reconstruite en BF16 | 1 122,465 µs | 1 408,723 µs | 10,291 |

Les trois processus recréent les BO et mesurent 40 appels après trois chauffes. Leurs médianes HRX sont de **469,139, 467,159 et 461,444 µs**, soit **24,622, 24,726 et 25,033 TOPS**. Les sorties finales INT16 et BF16 de chaque série ont les empreintes exactes de la référence. La mesure HRX n’inclut pas le packing hôte, la reconstruction des sorties ni l’inférence du modèle. Série 1 (journal local `../.work/results/wi25-refresh.Xz0LsCVL/wi-1.jsonl`) · Série 2 (journal local `../.work/results/wi25-refresh.Xz0LsCVL/wi-2.jsonl`) · Série 3 (journal local `../.work/results/wi25-refresh.Xz0LsCVL/wi-3.jsonl`)

## Olala complet avec le même GGUF BF16

Trois profils partagent le même binaire `llama-bench` au commit `7c8d1e7`, le même GGUF, six cœurs physiques et un microbatch de 512. La charge combine 512 tokens de préremplissage et 32 tokens de génération. L’ordre est CPU, IRON, mixer, mixer, IRON, CPU. Deux répétitions mesurées par lancement produisent quatre observations par profil. Le débit combiné et les tokens/J divisent le total de tokens par le temps ou l’énergie cumulés. Les débits de phase sont des médianes estimées au marqueur de lancement du décodage. La télémétrie SoC inclut la plateforme, dont le CPU et le NPU. Script exécuté (journal local `../.work/results/wi25-refresh.Xz0LsCVL/full-bench.sh`)

| Profil | Préremplissage estimé t/s | Décodage estimé t/s | Combiné t/s | Tokens/J SoC |
|---|---:|---:|---:|---:|
| CPU, six cœurs | 313,44 | 22,23 | 176,90 | 5,93 |
| IRON HIGHEST BF16 | 335,17 | 22,28 | **184,01** | 6,34 |
| Mixer résident 8/24 M512 BF16, expérimental | 287,09 | 22,26 | 168,83 | **7,09** |

Les journaux d’IRON montrent 29 couches résidentes et 87 dispatchs M512 par processus, chauffe comprise. Le worker résident traite 87 requêtes et 348 fenêtres causales par processus sur les mêmes 29 couches. Le mixer résident fournit **11,9 % de tokens/J de plus** qu’IRON HIGHEST et son débit combiné est **8,25 % plus bas**. Le Wi INT8 isolé reste une brique expérimentale. Le NPU des deux profils complets utilise les projections BF16 établies. IRON (journal local `../.work/results/wi25-refresh.Xz0LsCVL/iron-a.log`) · Worker résident (journal local `../.work/results/wi25-refresh.Xz0LsCVL/live-a.worker.log`)

| Qualité sur quatre blocs WikiText-2 de 512 tokens | PPL | Top-1 face au CPU | KLD moyenne face au CPU |
|---|---:|---:|---:|
| CPU | 10,9570 | Référence | Référence |
| IRON HIGHEST | 10,9916 | 99,118 % | 0,001426 |
| Mixer résident 8/24 M512 | 10,9755 | 98,137 % | 0,002750 |

Les dix rangées de logits FP32 et les six états du mixer ont été comparés sur les deux séquences intercalées de 1 025 tokens. Tous sont exacts face au précédent contrôle du même profil. Les mesures de qualité modèle concernent ces profils BF16. Qualité IRON (journal local `../.work/results/wi25-refresh.Xz0LsCVL/iron-ppl.log`) · Qualité du mixer (journal local `../.work/results/wi25-refresh.Xz0LsCVL/live-ppl.log`) · Continuité (journal local `../.work/results/wi25-refresh.Xz0LsCVL/live-state.log`)

## Bilan historique de publication

Une note technique peut annoncer **environ 25 TOPS INT8 utiles côté HRX sur la projection Wi M512 d’Olala, avec sortie INT16**. Le chiffre historique de 25,433 TOPS et la nouvelle médiane de 24,825 TOPS doivent figurer ensemble, avec le P95, la frontière BF16 et la configuration matérielle. Une release reproductible demande un checkout autonome avec le cœur Peano, le générateur IRON, le harnais et la recette de reconstruction des opérandes depuis le GGUF vérifié. Au moment du bilan, ces sources expérimentales sont locales et le harnais charge un PDI archivé sous `.work`. Les fichiers de modèles, de poids et les résultats bruts sont exclus par Git. Aucune reconstruction depuis un checkout propre n’a été exécutée.

Cette décision décrivait le périmètre isolé de la campagne du 9 décembre. Le [dossier v0.1.0-alpha](v0.1.0-alpha.md) consigne la validation ultérieure des 30 TOPS groupés, le résultat isolé distinct et la reconstruction depuis un checkout propre.

**English summary.** In three fresh processes and 120 timed runs, the archived Wi INT8 image achieved a pooled 24.825 useful TOPS at the HRX boundary and 10.291 useful TOPS through BF16 reconstruction. The historical 25.433 TOPS remains the best established reference. Full Olala measurements used separate BF16 NPU paths with the same GGUF and six physical CPU cores. The prototype result supports an approximately 25 TOPS technical note. The later alpha dossier records the clean-checkout rebuild and the 30 TOPS batched milestone separately.
