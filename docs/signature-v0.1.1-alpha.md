# Proposition de signature de publication pour llama-xdna2

Le lot à arbitrer comporte l’archive binaire Linux x86_64 Krackan, l’archive des sources, l’installateur autonome et un fichier `SHA256SUMS` commun. La signature détachée de ce fichier couvre les trois fichiers. La construction du lot et la validation locale se font sans la clé de publication. La clé durable reste à créer et à approuver sur le poste de signature.

## Créer la clé de publication

Utiliser une clé RSA de 3 072 bits compatible avec le vérificateur OpenSSL de l’installateur. Générer la clé sur un poste de signature hors ligne, dans un répertoire privé chiffré et séparé du dépôt. OpenSSL demande la phrase de passe au terminal. Conserver une sauvegarde chiffrée hors ligne et désigner les personnes habilitées à signer. Le fichier privé reste sur les supports de signature.

```bash
umask 077
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 \
  -aes-256-cbc -out release-private.pem
openssl pkey -in release-private.pem -pubout -out llama-xdna2-release-public.pem
openssl pkey -pubin -in llama-xdna2-release-public.pem -outform DER |
  openssl dgst -sha256
```

Communiquer la clé **publique** et son empreinte SPKI SHA-256 par un canal officiel indépendant des fichiers à télécharger. Documenter le détenteur, la date d’activation et le canal où sera publiée une révocation ou une rotation. Lors d’une rotation normale, faire authentifier la nouvelle empreinte par la clé précédente et par ce canal. En cas de compromission, révoquer via ce canal et rétablir séparément la confiance.

## Signer un lot approuvé

Sur le poste de signature, comparer le manifeste aux trois artefacts visés par l’arbitrage. Dans le dossier public du lot, utiliser une référence à la clé chiffrée conservée ailleurs.

```bash
sha256sum --strict -c SHA256SUMS &&
  openssl dgst -sha256 -sign "$release_private_key" -out SHA256SUMS.sig SHA256SUMS
```

Une publication autorisée inclurait les archives, l’installateur, `SHA256SUMS`, `SHA256SUMS.sig` et la clé publique. Le manifeste ne contient que les fichiers qu’il couvre. La clé privée, sa phrase de passe et ses sauvegardes restent hors du lot.

## Vérifier avant toute exécution

Après comparaison de l’empreinte publique avec celle du canal indépendant, vérifier la signature du manifeste puis les trois fichiers. Cette vérification protège aussi l’installateur lui-même, avant son exécution.

```bash
openssl dgst -sha256 -verify llama-xdna2-release-public.pem \
  -signature SHA256SUMS.sig SHA256SUMS &&
  sha256sum --strict -c SHA256SUMS
```

L’installateur peut vérifier à nouveau le manifeste avant extraction.

```bash
python3 install-llama-xdna2.py install \
  --archive llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz \
  --checksums SHA256SUMS --signature SHA256SUMS.sig \
  --public-key llama-xdna2-release-public.pem
```

[Documentation OpenSSL pour la génération](https://docs.openssl.org/3.5/man1/openssl-genpkey/) · [Clés PEM et DER](https://docs.openssl.org/3.5/man1/openssl-pkey/) · [Signatures et vérification](https://docs.openssl.org/3.5/man1/openssl-dgst/)
