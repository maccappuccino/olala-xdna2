# Interface de llama-xdna2 v0.1.1-alpha

Le lot local `.work/ui-v0.1.1-alpha/` ajoute `run`, `chat`, `serve` et `bench` à la commande installée. Les exécutables llama.cpp, bibliothèques, greffon HRX et images Safe2 proviennent du [moteur portable qualifié](moteur-portable-v0.1.1-alpha.md). Le [magasin GGUF](gestionnaire-gguf-v0.1.1-alpha.md) est partagé avec l’étape 5.

## Installation et conversation

Depuis le dossier du lot, après vérification de la provenance de `SHA256SUMS` :

```bash
read -r digest archive < SHA256SUMS
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"

llama-xdna2 run olala:Q8_0 --backend hybrid
llama-xdna2 run olala:Q8_0 --backend cpu
llama-xdna2 chat --model /chemin/modele.gguf --backend cpu
llama-xdna2 chat --backend cpu
```

`run` et `chat` ouvrent la même conversation. Les réponses s’affichent au fil de la génération et les tours partagent leur historique jusqu’à `/clear`. `/exit`, la fin de l’entrée ou Ctrl+C ferment le programme. Une référence catalogue absente du magasin propose le téléchargement vérifié. `--yes` confirme explicitement ce téléchargement. Sans référence ni chemin, un terminal interactif propose les modèles installés et ceux disponibles au téléchargement.

`--context` fixe la fenêtre de contexte et `--max-tokens` le budget de génération, raisonnement compris. Les valeurs par défaut sont 4 096 et 256 tokens. `--temperature` règle l’échantillonnage. `--reasoning default|disabled|enabled|low|medium|high` est transmis lorsque le template GGUF expose le réglage choisi. Les templates avec un simple interrupteur de raisonnement n’acceptent que `default`, `enabled` et `disabled`. Un réglage absent du template produit une erreur. La ligne `Prompt … | Generation …` du moteur affiche les débits de préremplissage et de génération.

## Backend et serveur

Les quatre commandes exigent `--backend cpu` ou `--backend hybrid`. Olala Q8_0 Safe2 reste le seul modèle qualifié, par empreinte exacte. Sur CPU, un autre GGUF peut être essayé avec le statut `unverified` affiché. En hybride, une incompatibilité, un NPU inaccessible ou une image Safe2 manquante produit une erreur. Pour un modèle qualifié, XDNA2 traite les projections d’entrée Mamba fusionnées des lots de préremplissage éligibles de 96 à 512 tokens. Le CPU traite les lots courts, les autres opérations, la récurrence et le décodage. Le greffon publie les compteurs par forme à la fermeture lorsqu’il a dispatché des opérations. Le banc hybride retourne une erreur si son unique requête ne déclenche aucun dispatch.

```bash
llama-xdna2 serve --model olala:Q8_0 --backend hybrid --port 8080
```

Le serveur natif écoute par défaut sur `127.0.0.1`. Il expose `/v1/models` et `/v1/chat/completions`, y compris le streaming SSE avec `"stream": true`. Les clients envoient l’historique dans `messages` pour poursuivre une conversation. Les valeurs `--max-tokens` et `--temperature` initialisent les réglages du serveur. L’API peut recevoir ses propres paramètres par requête. Le préremplissage et le décodage sont visibles dans les journaux du serveur et les données de temps du moteur. L’interface Web native reste activable sur les binaires qui la contiennent. Le paquet Safe2 qualifié a été construit sans ses ressources Web.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"olala:Q8_0","messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}],"max_tokens":24,"stream":true}'
```

## Contrôle de débit court

```bash
llama-xdna2 bench --model olala:Q8_0 --backend hybrid
```

`bench` exécute une seule question française avec le même moteur et affiche les débits et les compteurs de cette requête. Le budget par défaut est de 8 tokens, plafonné à 32, avec une fenêtre de 512 à 4 096 tokens. Cette mesure reflète l’exécution du prompt donné, sur la machine du moment.

## Validation sur Krackan

Les contrôles ont utilisé le lot installé dans un espace isolé sans accès au dépôt, le magasin GGUF existant et le périphérique NPU réel. La vérification a pris le verrou partagé Krackan. Le journal noyau est resté vide, le taint est resté à zéro et les modes Ubuntu Balanced et NPU Default ont été vérifiés avant et après.

- `run` CPU a retenu « Camille » au second tour. `chat` a chargé le GGUF par son chemin, répondu « Paris » et fermé à la fin de l’entrée. Le menu interactif et Ctrl+C ont été vérifiés avec un pseudo-terminal.
- Le serveur hybride a listé `olala:Q8_0`, répondu « La capitale de la France est Paris. » puis envoyé « La Seine traverse Paris. » en SSE sur le tour suivant. Il a compté 29 dispatchs M256 et 29 M512. La racine HTTP a renvoyé 404 avec le paquet qualifié.
- Le banc hybride par défaut a répondu « La Seine », compté 29 dispatchs M256 et 29 M512 et affiché 242,5 tokens/s en préremplissage et 31,8 en génération sur ce passage.
- Le lancement hybride avec Qwen3 et le lancement sans accès au NPU ont été refusés. Une demande de modèle absent annulée à la confirmation ne crée aucun fichier partiel. Les quatre tests du gestionnaire GGUF restent au vert.

Les résultats sont sous `.work/ui-v0.1.1-alpha/logs/`. Le [contrôle fonctionnel](../tests/check_inference_ui.py) utilise les exécutables installés et les interfaces publiques.

**English.** `run` and `chat` are equivalent multi-turn, streaming terminal interfaces. Select the backend explicitly, then pass a catalog reference, a GGUF path, or use the interactive picker. `serve` exposes the native OpenAI-compatible llama.cpp API on localhost by default. `bench` runs one short prompt and checks observed XDNA2 dispatches in hybrid mode.
