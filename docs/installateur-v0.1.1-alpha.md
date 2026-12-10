# Installer llama-xdna2 v0.1.1-alpha

`olala-xdna2` est le nom du dépôt, `llama-xdna2` celui du moteur et de la commande, et **Olala** celui du LLM de référence. Le projet est indépendant de l’amont officiel `ggml-org/llama.cpp`. Son moteur dérive du fork OVH et de llama.cpp/GGML, avec leurs attributions et leurs licences conservées. La recherche du 10 décembre 2026 n’a trouvé aucun nom exact parmi les dépôts GitHub publics retournés ni dans les registres PyPI, npm et crates.io interrogés. Le dépôt au nom voisin `mistrjirka/llama.cpp-xdna2` existe. Ce relevé établit l’usage public observé. La disponibilité juridique et les noms privés restent hors du périmètre de cette vérification. [Amont officiel](https://github.com/ggml-org/llama.cpp) · [Dépôt au nom voisin](https://github.com/mistrjirka/llama.cpp-xdna2) · [Recherche GitHub](https://github.com/search?q=llama-xdna2+in%3Aname&type=repositories)

## Lot local et commandes disponibles

Le lot se trouve dans `.work/installer-v0.1.1-alpha/`. Il comprend l’installateur autonome, l’archive du [moteur binaire validé](moteur-portable-v0.1.1-alpha.md) et sa somme SHA-256. L’installation s’effectue depuis ces fichiers copiés dans un dossier quelconque. Elle requiert Python 3.11 ou plus récent et les dépendances d’exécution d’Ubuntu 26.04, dont Bash, `realpath`, glibc 2.43 et les bibliothèques C++, GCC et OpenMP.

```bash
archive=llama-xdna2-v0.1.1-alpha-linux-x86_64-krackan.tar.gz
digest=708be8bca047fb4616efb382d4405917ce9f26fc56a189afdf7d57959c3a2579
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"
llama-xdna2 --version
llama-xdna2 --help
llama-xdna2 doctor
python3 install-llama-xdna2.py uninstall
```

Le même appel `install` réinstalle le paquet ou active la version fournie par le lot suivant. Ajouter `--prefix "/chemin/utilisateur"` à `install` et à `uninstall` pour changer l’emplacement. La commande est alors dans `<préfixe>/bin/`. L’installateur affiche l’ajout au `PATH` de la session lorsque nécessaire. Il demande une empreinte de confiance ou un manifeste signé et vérifie l’archive avant extraction. Il contrôle ensuite le manifeste interne, l’espace nécessaire et les dépendances. Les opérations sur un préfixe prennent un verrou. Le lien `current` est remplacé atomiquement après validation et la génération précédente reste sur disque. La désinstallation retire les générations gérées et leur lien, et préserve les fichiers utilisateur.

Le mode de signature détachée utilise OpenSSL CLI et une clé publique reçue par un canal de confiance indépendant du lot. Il remplace l’option `--sha256`.

```bash
python3 install-llama-xdna2.py install --archive "$archive" \
  --checksums SHA256SUMS --signature SHA256SUMS.sig --public-key projet.pem
```

Le lot local utilise le SHA-256 ci-dessus. La signature a été exercée avec une clé de test éphémère. Une clé de publication de confiance et sa diffusion relèvent d’une décision de publication.

## Diagnostic et validation

`doctor` examine séparément l’ISA Krackan, glibc et le chargement ELF côté CPU, puis le noyau, le pilote AMD, le firmware actif et l’ouverture du périphérique en lecture-écriture côté NPU. Sa sortie indique les prérequis manquants. Son code vaut `0` si les deux sont disponibles, `1` si le CPU est indisponible, `2` si seul le NPU est indisponible. Le contrôle NPU ouvre le périphérique et le referme sans soumettre de travail. La qualification de cette version se limite à Krackan sous Ubuntu 26.04, noyau `7.0.0-48-generic` et firmware `1.1.2.64`.

Installation, réinstallation et désinstallation réussies hors réseau, sans montage du dépôt, dans la valeur par défaut `~/.local` d’un premier espace utilisateur et un second préfixe contenant un espace. Les deux essais ont conservé les fichiers modèles et données témoins, vérifié les octets livrés et protégé une commande homonyme préexistante. Une somme incorrecte et une signature altérée ont été rejetées en conservant la version active. Le premier espace masquait `/dev/accel` et le second utilisait le périphérique physique. Le journal noyau est resté vide pendant les contrôles. Les résultats sont dans `.work/installer-v0.1.1-alpha/logs/`.

## Contrat prévu pour les modèles et les backends

Le moteur reçoit un **GGUF résolu** et un **backend explicitement choisi**. Olala est une entrée du futur catalogue et sa spécialisation Safe2 appartient au greffon. Le chemin local du GGUF, l’entrée catalogue et la sélection interactive doivent aboutir au même résultat de résolution. Une entrée catalogue identifiera le modèle, sa variante, la quantification exacte, la révision, le fichier, sa taille, son SHA-256, sa provenance et sa licence. Les poids contrôlés pourront vivre sous `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, indépendamment du préfixe des binaires. Les GGUF locaux resteront à l’emplacement choisi par l’utilisateur. Le gestionnaire futur devra demander confirmation avant tout téléchargement.

Le résolveur de compatibilité devra confronter l’architecture et les types de tenseurs dans l’en-tête GGUF aux capacités de la version du moteur et du greffon, du backend demandé et de l’hôte. Le nom de fichier ou la seule famille Q4/Q5/Q8 ne suffit pas. Le catalogue pourra déclarer précisément BF16, Q8_0, Q5_K, Q4_K et leurs variantes. La découverte d’un GGUF local sur CPU reposera sur les capacités du chargeur, indépendamment de son inscription au catalogue. Le backend public `hybrid` désignera une exécution qui inclut un chemin NPU qualifié pour le couple modèle/variante. Un couple incompatible ou un NPU indisponible doit remonter l’erreur et laisser à l’utilisateur le choix de relancer explicitement sur `cpu`.

| État du couple modèle/backend | Sens | Exemple à ce stade |
|---|---|---|
| Spécifiquement optimisé | Chemin spécialisé livré et qualifié sur la cible | Olala Q8_0 Safe2, hybride Krackan |
| Compatible | Chargement et contrôle fonctionnel réussis pour ce backend | Olala Q8_0 Safe2, CPU |
| Expérimental | Prototype ou validation partielle, distinct de la distribution qualifiée | Qwen3 1.7B Q8_0 hybride, prototype de recherche séparé |
| Non pris en charge | Capacité absente dans la version ou incompatibilité établie | Hybride demandé avec un GGUF dont la disposition ne correspond à aucun greffon livré |

Un couple encore inconnu reste à vérifier et ne peut pas être annoncé compatible. Les modèles et quantifications BF16, Q8, Q5 et Q4 font chacun l’objet de preuves séparées avant d’être déclarés pris en charge.

La surface future comprend `model list`, `model search`, `model pull olala:Q8_0` et `chat --model REF --backend cpu|hybrid`. Une `REF` peut être `olala:Q8_0`, `qwen3:1.7b-Q8_0` ou un chemin vers un GGUF. Le choix interactif du modèle produira la même `REF`. L’étape 4 livre uniquement l’installateur et `--version`, `--help`, `doctor`.

**English.** Install the offline package with Python and a trusted SHA-256 or a signed checksum manifest. The installer uses a user-owned prefix, retains the previous binary generation on reinstall or update, and leaves user data and models in place. `doctor` reports CPU and NPU availability separately. The planned model interface will resolve catalog names or local GGUF paths and check the requested backend against the model variant and host capabilities. Olala is the optimized reference model.
