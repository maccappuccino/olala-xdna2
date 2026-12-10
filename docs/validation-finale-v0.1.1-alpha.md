# Validation finale de llama-xdna2 v0.1.1-alpha

## Parcours utilisateur indépendant

Le Validateur indépendant a suivi le README avec un préfixe et un magasin de modèles initialement vides. L’environnement isolé ne voyait ni le dépôt ni ses environnements de compilation. Git, les compilateurs, CMake, IRON, Peano et sudo étaient indisponibles pour la procédure utilisateur. Le lot candidat était celui des interfaces validées.

| Vérification | Résultat observé |
|---|---|
| Intégrité et authenticité | SHA-256 de l’archive conforme. L’installateur accepte le manifeste signé avec la clé de test et refuse un manifeste altéré ou une empreinte erronée. |
| Installation et diagnostic | Installation dans `~/.local` sans compilation ni privilège. `doctor` indique CPU et NPU disponibles, avec `amdxdna`, firmware `1.1.2.64` et ouverture en lecture-écriture du périphérique. |
| Téléchargement et magasin | Téléchargement HTTPS de la révision officielle Olala Safe2 après confirmation. Taille de 6 876 038 592 octets. SHA-256 revérifié indépendamment, `0bb4560fa6800b41d16a15507ad1843ca17c0849ce0cc989bca337dcf55136d7`. Import d’un GGUF local sous alias, recherche, liste, informations et suppression confirmée ou annulée. |
| Conversation et choix du backend | Deux tours en français en CPU puis en hybride. « Paris » et le prénom « Nadia » sont retrouvés, avec conservation du contexte. L’hybride compte 29 dispatchs M256 et 29 M512. Qwen3 est refusé pour le backend hybride. |
| HTTP, streaming et limites | Le `curl` du README reçoit 11 événements SSE JSON, dont neuf portent le texte « La capitale de la France est Paris. », puis `[DONE]`. `/v1/models` expose Olala Safe2. `max_tokens=1` produit un token et l’arrêt `length`, avec un marqueur structurel Olala visible dans ce cas extrême. Le CLI refuse un budget nul. La racine HTTP retourne 404. Le serveur compte 29 dispatchs M128 et 29 M512. |
| Banc court du README | 238,7 tokens/s en préremplissage et 31,8 en décodage sur un passage, avec 29 dispatchs M256 et 29 M512. |
| Réinstallation et confidentialité | Réinstallation, désinstallation et nouvelle installation réussies. Le GGUF et les données témoins subsistent. Le magasin et le dossier des références ont le mode `0700`. |

Le contrôle a utilisé Ubuntu 26.04 x86_64, Krackan, le noyau `7.0.0-48-generic`, Ubuntu Balanced et NPU Default. Le journal noyau est resté vide pendant les essais et le taint est resté à zéro. Curl était absent de l’OS d’essai. Le validateur a extrait le client Ubuntu séparément, sans installation système, pour exécuter l’exemple exact du README. Le rapport indépendant et ses journaux figurent dans `.work/validation-finale-independante/`. [GGUF officiel à sa révision épinglée](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9)

## Contrôle apparié avec le moteur de recherche

Un passage court par condition, sérialisé sous le verrou Krackan. Même modèle Safe2, même question française, six threads, contexte de 2 048, température 0, graine 42, raisonnement désactivé et budget de huit tokens. Les quatre passages répondent « La Seine ». Les deux passages hybrides enregistrent les mêmes 58 dispatchs XDNA 2. Le journal noyau est également resté vide pendant cette séquence.

| Moteur et backend | Préremplissage, tokens/s | Décodage, tokens/s |
|---|---:|---:|
| Recherche, CPU | 242,9 | 31,9 |
| Portable, CPU | 258,9 | 31,8 |
| Recherche, hybride | 242,7 | 31,8 |
| Portable, hybride | 244,8 | 31,8 |

Le contrôle court ne montre pas de régression manifeste. La dispersion et les performances sous charge restent hors de ce périmètre. Résultats bruts dans `.work/release-v0.1.1-alpha/check/paired.json` et les quatre journaux adjacents.

## Fichiers à arbitrer

Le [lot local](telechargements-v0.1.1-alpha.md) contient les archives binaire et source, l’installateur et leur manifeste commun. L’archive binaire est identique à celle de l’étape 6. Les notices et l’inventaire AIE sont présents. Les contrôles de contenu n’ont trouvé ni poids ni clé privée ni identifiant d’accès dans les deux archives. Certains ELF contiennent des noms relatifs de fichiers sources dans leurs diagnostics, dont `olala-xdna2/.work/portable-0.1.1-alpha/fork/…`. Leur résolution dynamique utilise des chemins relatifs à `$ORIGIN`. L’exécution isolée confirme qu’ils ne requièrent pas ces fichiers.

L’archive des [sources](sources-v0.1.1-alpha.md) a été extraite et son manifeste interne vérifié. Les dépendances de compilation amont restent obtenues auprès de leurs éditeurs. La [procédure de signature](signature-v0.1.1-alpha.md) a été exercée sur le manifeste commun des trois fichiers avec une clé RSA de test éphémère. Le lot est non signé pour l’arbitrage. Aucune clé de publication durable n’a été créée. Aucun tag, push ni publication n’a été effectué.
