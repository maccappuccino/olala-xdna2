# Gestionnaire GGUF de llama-xdna2 v0.1.1-alpha

Le lot local `.work/model-manager-v0.1.1-alpha/` ajoute le gestionnaire et son catalogue au [moteur portable qualifié](moteur-portable-v0.1.1-alpha.md). Les exécutables, bibliothèques, greffon HRX et images Safe2 proviennent du même paquet binaire. L’installateur accepte le lot sur un préfixe vide ou en mise à jour de l’étape 4. La commande exposée reste `llama-xdna2`.

## Utilisation

Depuis le dossier du lot, après vérification de la provenance de `SHA256SUMS` :

```bash
read -r digest archive < SHA256SUMS
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"

llama-xdna2 model search
llama-xdna2 model search Q5
llama-xdna2 model info olala:Q8_0
llama-xdna2 model import /chemin/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf
llama-xdna2 model list
llama-xdna2 model pull olala:Q8_0
llama-xdna2 model remove olala:Q8_0
```

`pull` accepte une référence complète ou un nom suivi de `--quantization`. `pull olala` sélectionne la variante recommandée. Un choix ambigu retourne la liste des références possibles. Si le fichier est déjà enregistré et intègre, `pull` réutilise le fichier local. Pour un téléchargement, la commande affiche la source, la taille et la licence puis demande une confirmation. `remove` demande également confirmation. L’option `--yes` confirme explicitement l’opération dans un script.

`info` affiche les métadonnées et les déclarations de compatibilité en JSON. Pour un modèle inscrit localement, il relit les empreintes des fichiers. `list` fournit un inventaire rapide et vérifie la présence et la taille de chaque fichier. `import` copie un GGUF local dans le magasin, contrôle son en-tête et les étendues des tenseurs, et calcule le SHA-256. Si celui-ci correspond à un artefact du catalogue, la référence et les métadonnées officielles sont reprises. Les autres fichiers reçoivent une référence locale ou le nom passé à `--name`, et leur compatibilité reste à vérifier. Les GGUF scindés s’importent en désignant l’une des parties nommées `NAME-NNNNN-of-NNNNN.gguf` avec toutes les parties réunies dans le même dossier. Leur point d’entrée est la première partie.

## Catalogue et compatibilité

Le [catalogue JSON versionné](../catalog/gguf-v1.json) contient par variante l’architecture, le nombre d’éléments des tenseurs, la quantification, la taille, la source officielle, le dépôt GGUF, la révision, le SHA-256, la licence et les états des deux backends. L’option `model --catalog FICHIER` permet d’ajouter des modèles ou des miroirs sous des références distinctes. Les entrées supplémentaires restent expérimentales et ne peuvent pas attribuer une validation à un backend. Les champs `optimized`, `validated`, `experimental` et `unsupported` signifient respectivement optimisé, validé, expérimental et non pris en charge. La compatibilité par backend peut aussi être `unverified`.

| Variante | CPU portable | Hybride portable |
|---|---|---|
| Olala Q8_0 Safe2, recommandé | Validé | Validé sur Krackan |
| Olala BF16 et Q5_K_M | À vérifier | À vérifier |
| Olala Q4_K_M | À vérifier | À vérifier. Aucun GGUF officiel Q4 à la révision épinglée |
| Qwen3 1.7B Q8_0 | À vérifier | Hors du greffon Safe2 livré |
| Falcon H1R 7B Q8_0 et Q4_K_M | À vérifier | Hors du greffon Safe2 livré |
| Ministral 3 3B Q8_0, texte | À vérifier | Hors du greffon Safe2 livré |

La qualification est attachée à l’empreinte du fichier, au moteur et au backend. Les prototypes de recherche ne s’appliquent pas à cette distribution. Les générations précédentes des fichiers officiels et les diverses quantifications ont leurs propres empreintes. Pour Ministral, le catalogue crédite Mistral AI pour le modèle et ggml-org pour la conversion GGUF. Le projecteur vision est distinct. [Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/tree/f0bade9a063e59c30c6418b1f1e38700a93fc6c9) · [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) · [Falcon H1R](https://huggingface.co/tiiuae/Falcon-H1R-7B-GGUF/tree/2dc053e015a9e3c5b954aa81e00aaed24bef830f) · [Ministral 3 GGUF](https://huggingface.co/ggml-org/Ministral-3-3B-Instruct-2512-GGUF/tree/742ab8db17d5c8ee5dc8f5afb5acfc2da1c33b26)

## Stockage et reprise

Le magasin est sous `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, indépendamment du préfixe d’installation. Une désinstallation ou un changement de version conserve ce magasin. Plusieurs références peuvent partager les mêmes octets. La suppression de la dernière référence retire la copie gérée et laisse intact tout fichier source importé.

Le téléchargement vérifie l’espace libre, affiche l’avancement et conserve un fichier `.part` lié au SHA-256 attendu. Relancer la même commande reprend au dernier octet reçu si le serveur confirme une réponse `206` et un `Content-Range` cohérent. Un serveur qui répond avec le fichier complet déclenche une reprise depuis zéro. Une incohérence de plage est signalée et préserve le partiel. Un fichier dont le SHA-256 diffère est écarté. L’objet n’est inscrit dans l’inventaire qu’après vérification et activation atomique sous verrou. Un catalogue téléchargeable doit épingler une taille et un SHA-256.

## Vérification de l’étape 5

La suite [de tests](../tests/test_model_manager.py) vérifie les six commandes sur le lanceur installé. Elle couvre notamment une coupure HTTP réelle sur localhost, une reprise `206`, une plage incohérente, un serveur qui renvoie `200`, une mauvaise empreinte et le refus avant confirmation. Elle couvre aussi les imports GGUF scindés, l’intégrité après modification locale et les suppressions de références partagées. Les imports réels d’Olala Safe2 et de Qwen3 utilisent les fichiers déjà présents. Leurs références et objets restent présents après désinstallation et réinstallation. La matrice portable conserve la seule qualification de l’étape 3. Le téléchargement public a été contrôlé par ses métadonnées. Les transferts de test utilisent uniquement le serveur local.

**English.** The installed model manager searches a versioned catalog, imports local GGUF files, resumes verified downloads, reports compatibility, and removes models after confirmation. The content-addressed store lives under the user's XDG data directory and survives upgrades and uninstall. Olala Q8_0 Safe2 is the only variant qualified with the packaged engine. Split GGUF files are imported as a set. The model commands do not execute inference.
