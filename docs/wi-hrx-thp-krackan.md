# Qualification des THP shmem des BO HRX sur Krackan

## Constat sur Linux 7.0.0-44-generic

Le relevé direct du 9 décembre 2026 donne `shmem_enabled=[never]` au niveau global et `hugepages-2048kB/shmem_enabled=[within_size]` au niveau de la taille. Il diffère du snapshot où la taille 2 Mio était sur `inherit`. Le protocole relève les deux valeurs avant chaque bras et restaure la valeur réellement lue. Le harnais charge le XCLBIN et la transaction archivés du Wi M512 à 25,43 TOPS, avec contrôle SHA-256. [Harnais](../scripts/wi-hrx-thp.py) · [Référence](int8-wi-reemploi.md#un-curseur-pour-les-deux-vecteurs-de-poids)

Python appelle `hrx_buffer_allocate` puis `hrx_buffer_map_with_mode` en mode persistant. GDB a observé `CREATE_BO(type=1, vaddr=0)` pour A, B et C, soit des `AMDXDNA_BO_SHMEM` GEM natifs. Un BO de **64 Mio**, de type `DEV_HEAP`, apparaît à l’ouverture du contexte. `strace` confirme des vues `MAP_SHARED|MAP_FIXED` sur `/dev/accel/accel0`. Dans cette capture, l’allocation de B tente `MAP_LOCKED`, reçoit `EAGAIN` puis réessaie sans ce flag. La limite memlock observée est de 8 Mio. [Code AMD XDNA](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/amdxdna_gem.c) · [UAPI](https://github.com/torvalds/linux/blob/v7.0/include/uapi/drm/amdxdna_accel.h)

| BO | Taille exacte | Folios de 2 Mio entiers possibles avec within_size |
|---|---:|---:|
| A | 786 432 o | 0 |
| B | 11 796 480 o | 5 |
| C | 7 864 320 o | 3 |

Les trois adresses des BO testés sont alignées sur 4 Kio et décalées modulo 2 Mio. `smaps` donne `VmFlags: … pf de dd …`, `KernelPageSize=4 kB`, `MMUPageSize=4 kB`, `THPeligible=0` et `ShmemPmdMapped=0`. Ces vues DRM sont mappées en pages CPU de 4 Kio. Les compteurs de ces vues par PFN ne donnent pas la taille des folios physiques de leur fichier GEM. Les sondes locales sont dans `.work/wi-hrx-thp/{probe.strace,probe.json,create-bo.log}`. [Helpers GEM](https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/drm_gem_shmem_helper.c) · [Documentation THP](https://docs.kernel.org/admin-guide/mm/transhuge.html)

**Le réglage par taille est un candidat de contrôle négatif pour ces BO.** En amont Linux v7.0, GEM épingle ses folios via `drm_gem_get_pages → shmem_read_folio_gfp`. La lecture noyau arrive sans VMA à `shmem_allowable_huge_orders`, qui renvoie la politique du montage shmem interne avant de consulter les réglages par taille d’un VMA shmem anonyme. Passer seulement de `inherit` à `within_size` à 2 Mio, en gardant le global sur `never`, devrait laisser ce chemin inchangé. Le relevé à `within_size` par taille donne déjà zéro dans les compteurs globaux 2 Mio observés. La preuve par BO reste un audit des PFN et des flags de folios. Le module Ubuntu chargé a la srcversion `2AA7392A3D81D77FCF935F4`. Son mapping est qualifié par observation directe, et les branches d’allocation sont documentées ici à partir de Linux amont v7.0. [GEM get_pages](https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/drm_gem.c#L623-L668) · [Politique shmem sans VMA](https://github.com/torvalds/linux/blob/v7.0/mm/shmem.c#L1712-L1751)

Le NPU est rattaché à `ivhd0`. L’amont AMD XDNA lie le processus par SVA et récupère un PASID à l’ouverture DRM. Le domaine par défaut `identity` du groupe 24 ne décrit pas cette liaison par processus. La PMU locale `amd_iommu_0` expose des événements d’accès et de défaut de cache de traduction PTE/PDE, ainsi que des filtres périphérique et PASID. Ces compteurs donnent une indication sur les accès de traduction, sans identifier la taille de chaque entrée NPU. L’accès non privilégié est restrictif (`perf_event_paranoid=4`). Les folios physiques, les PTE CPU et les traductions du contexte NPU restent trois observations distinctes. [Liaison SVA dans AMD XDNA](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/amdxdna_pci_drv.c#L58-L82) · [PMU IOMMU amont](https://github.com/torvalds/linux/blob/v7.0/arch/x86/events/amd/iommu.c)

Un contrôle sans trace, 3 chauffes puis 12 appels, a donné **483,353 µs HRX**, **569,830 µs jusqu’à C lisible** et **1 141,314 µs jusqu’au consommateur BF16** sous la politique actuelle. L’allocation/mapping par BO a pris **0,252 / 2,564 / 1,652 ms** pour A/B/C et leur remplissage **0,735 / 0,726 / 0,332 ms**. Les sorties INT16 et BF16 correspondent aux hachages de la référence. Ce passage valide le harnais sous une seule politique. Journal local (journal local `../.work/wi-hrx-thp/current.json`)

## Étape 1 — Vérifier les folios avant l’ABBA

Sous `never` global et `within_size` à 2 Mio, la trace des allocations de folios shmem couvre intégralement les BO A, B et C, avec respectivement **192, 2 880 et 1 920 pages d’ordre 0**. Le filtre retient les piles contenant `shmem_alloc_folio`, `shmem_read_folio_gfp` et `drm_gem_get_pages`. Les deux allocations supplémentaires d’ordres 3 et 2 proviennent de `__kvmalloc_node_noprof` dans `drm_gem_get_pages`, qui alloue les tableaux de pointeurs. Résultat local (journal local `../.work/wi-hrx-thp/global-never-orders-verified.jsonl`)

Sous `within_size` global et à 2 Mio, la trace couvre à nouveau tous les octets. A utilise des folios de **256 et 512 Kio**. B utilise **cinq folios de 2 Mio** et un de chaque taille **256 Kio et 1 Mio**. C utilise **trois folios de 2 Mio** et un de chaque taille **512 Kio et 1 Mio**. Ce contraste qualifie l’ABBA. La capture mesure les allocations du backing shmem. La granularité de traduction du NPU reste à établir. Résultat local (journal local `../.work/wi-hrx-thp/global-within-size-orders.jsonl`)

Depuis le dépôt, dans un shell Bash, réserver un créneau Krackan. Le verrou couvre l’ouverture du contexte et la vie des BO. Le harnais tourne en utilisateur courant.

```bash
mkdir -p .work/wi-hrx-thp
export TMPDIR="$PWD/.work/tmp" XDG_CACHE_HOME="$PWD/.work/cache"
export XDG_CONFIG_HOME="$PWD/.work/config" XDG_DATA_HOME="$PWD/.work/data"
export XDG_STATE_HOME="$PWD/.work/state" NPU_CACHE_HOME="$PWD/.work/cache/npu"
export OPENBLAS_NUM_THREADS=1
wi() {
  flock -w 120 .work/results/decode-state.lock timeout 100 \
    .work/iron/bin/python -B scripts/wi-hrx-thp.py "$@"
}
policy_size=/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/shmem_enabled
policy_global=/sys/kernel/mm/transparent_hugepage/shmem_enabled
cat "$policy_global" "$policy_size"
```

Le contraste demandé utilise `policy_target=$policy_size`, A=`inherit` et B=`within_size`. Le global doit rester à `never` pour retrouver le A décrit dans le snapshot. Le **contraste alternatif susceptible d’atteindre les GEM natifs** utilise `policy_target=$policy_global`, A=`never` et B=`within_size`, avec le réglage de taille conservé identique entre bras. Le global agit sur le montage interne et peut autoriser d’autres tailles de folios dans le chemin GEM sans VMA. Cette portée élargie demande un arbitrage séparé. La RAM disponible et la buddy list restent des indicateurs de contexte. [Réglage global et montage interne](https://github.com/torvalds/linux/blob/v7.0/mm/shmem.c#L5166-L5189)

Dans le shell du contraste validé, sauvegarder la valeur active et rendre la restauration explicite. Les seules écritures privilégiées proposées visent le fichier choisi.

```bash
policy_target=$policy_size
policy_a=inherit
policy_b=within_size
# Pour le contraste global distinct après arbitrage, utiliser à la place
# policy_target=$policy_global
# policy_a=never
# policy_b=within_size
saved_policy=$(sed -n 's/.*\[\([^]]*\)\].*/\1/p' "$policy_target")
test -n "$saved_policy" || exit 1
sudo -v || exit 1
set_wi_policy() {
  printf '%s\n' "$1" | sudo tee "$policy_target" >/dev/null || return
  cat "$policy_global" "$policy_size"
}
restore_wi_policy() {
  set_wi_policy "$saved_policy"
}
trap restore_wi_policy EXIT
```

Pour chaque valeur, effectuer un passage d’allocation seul. Attendre la ligne JSON d’allocation puis faire l’audit physique pendant que le processus détient toujours les BO. Répéter avec `elig-B` et `$policy_b`, puis attendre la fin effective du processus. Le lecteur ne publie que des totaux. `ShmemHugePages` et les compteurs 2 Mio sont des vérifications globales auxiliaires. `pagemap` et `kpageflags` fournissent une preuve par BO, distincte de l’IOMMU. Consigner une catégorie non observable si le noyau n’expose pas ces données. [Documentation pagemap et kpageflags](https://docs.kernel.org/admin-guide/mm/pagemap.html)

```bash
set_wi_policy "$policy_a" || exit 1
wi --arm elig-A --calls 0 --hold 35 > .work/wi-hrx-thp/elig-A.json &
wi_pid=$!
for attempt in {1..30}; do
  test -s .work/wi-hrx-thp/elig-A.json && break
  kill -0 "$wi_pid" 2>/dev/null || break
  sleep 1
done
sudo /usr/bin/python3 -I -B scripts/wi-hrx-thp.py \
  --audit-physical .work/wi-hrx-thp/elig-A.json | tee .work/wi-hrx-thp/elig-A-folios.jsonl
wait "$wi_pid"
```

Un contraste physique attribuable dans B, C ou le tas pertinent justifie l’ABBA chronométré. Une répartition identique qualifie un contrôle négatif de la politique testée. L’audit PFN du harnais couvre A/B/C et ajoute le candidat au tas si une seule vue de 64 Mio sur le périphérique DRM est trouvée. Si la qualification s’arrête ici, exécuter `restore_wi_policy && trap - EXIT`.

### Repli si pagemap n’expose pas les vues DRM

Sur le premier bras global `never`, les vues A/B/C sont valides et accessibles au runtime, mais pagemap a exposé zéro entrée présente sur 192, 2 880 et 1 920 entrées attendues. La taille physique reste inconnue par cette méthode. Le harnais rapporte désormais chaque BO non observable séparément. Un second chemin arme le processus avec `--start-file` avant tout appel HRX. Un `perf record -g --clockid mono -e kmem:mm_page_alloc -p PID` enregistre l’ordre des allocations une fois le fichier signal créé. Le dépouillement `--audit-alloc-trace REPORT PERF_SCRIPT` filtre les piles GEM/shmem et les fenêtres de temps d’allocation de chaque BO. Une couverture exacte des octets est exigée pour qualifier le résultat. Cette capture est un diagnostic d’allocation hors chronométrage. [Tracepoint d’allocation du noyau](https://github.com/torvalds/linux/blob/v7.0/include/trace/events/kmem.h#L168-L194)

## Étape 2 — Mesurer un contraste avéré

Faire un seul cycle **A1, B1, B2, A2**, avec 40 appels par bras et 3 chauffes. Chaque bras, y compris B2, démarre un nouveau processus qui recrée le contexte et les BO A/B/C. Garder les mêmes conditions thermiques, l’affinité, le profil d’alimentation et la limite memlock. Chronométrer hors GDB, hors strace et hors audit PFN privilégié.

```bash
set_wi_policy "$policy_a" || exit 1
wi --arm A1 --calls 40 > .work/wi-hrx-thp/A1.json || exit 1
set_wi_policy "$policy_b" || exit 1
wi --arm B1 --calls 40 > .work/wi-hrx-thp/B1.json || exit 1
wi --arm B2 --calls 40 > .work/wi-hrx-thp/B2.json || exit 1
set_wi_policy "$policy_a" || exit 1
wi --arm A2 --calls 40 > .work/wi-hrx-thp/A2.json || exit 1
restore_wi_policy && trap - EXIT
```

Comparer les paires A1/B1 et A2/B2, la dispersion des appels, `alloc_ns`, `map_ns`, `populate_ns`, la première publication et la préparation hôte. Les deux premiers champs chronomètrent les appels API HRX séparément. Le premier peut inclure un mmap interne de libhrx. Le temps `hrx` couvre dispatch et synchronisation. Les deux frontières murales incluent respectivement l’invalidation de C et le consommateur BF16. Chaque bras doit restituer les hachages INT16 bloqué et BF16 ordonné de référence. Utiliser `--expect-global never` ou `--expect-global within_size` pour contrôler la politique sur chaque bras de l’ABBA global. Le protocole garde les paramètres de swap, de compactage, d’IOMMU et de démarrage.

## Résultat de l’ABBA sur Krackan

Les quatre processus ont recréé les BO avec le même PDI, la même transaction et les mêmes données Olala. Chaque bras fournit 40 appels après trois chauffes. Les codes INT16 et la sortie BF16 ordonnée correspondent bit à bit à la référence. Le réglage global `never` a été restauré avant A2 et vérifié après le cycle. A1 (journal local `../.work/wi-hrx-thp/A1.json`) · B1 (journal local `../.work/wi-hrx-thp/B1.json`) · B2 (journal local `../.work/wi-hrx-thp/B2.json`) · A2 (journal local `../.work/wi-hrx-thp/A2.json`)

| Temps en µs | A1 `never` | B1 `within_size` | B2 `within_size` | A2 `never` | B1 − A1 | B2 − A2 |
|---|---:|---:|---:|---:|---:|---:|
| Allocation API des trois BO | 3 901,674 | 2 252,347 | 2 283,948 | 4 195,342 | −1 649,327 | −1 911,394 |
| Mapping API des trois BO | 207,780 | 210,512 | 214,220 | 208,520 | +2,732 | +5,700 |
| Remplissage des trois BO | 1 834,768 | 1 769,190 | 1 816,709 | 1 919,574 | −65,578 | −102,865 |
| Première publication des trois BO | 310,046 | 324,885 | 327,644 | 330,175 | +14,839 | −2,531 |
| Préparation hôte avant HRX | 73 862,327 | 73 835,389 | 74 375,555 | 74 400,724 | −26,938 | −25,169 |
| HRX, médiane | 452,565 | 470,194 | 458,235 | 448,385 | +17,629 | +9,850 |
| Jusqu’à C lisible, médiane | 538,276 | 556,215 | 543,836 | 535,161 | +17,940 | +8,675 |
| Consommateur BF16 seul, médiane | 573,880 | 616,487 | 578,464 | 568,614 | +42,608 | +9,850 |
| Jusqu’à BF16 disponible, médiane | 1 111,560 | 1 170,028 | 1 143,974 | 1 103,900 | +58,468 | +40,074 |

Le gain moyen sur l’allocation est de **1,780 ms par création des trois BO**. La moyenne des médianes par bras augmente de **13,739 µs HRX** (+3,05 %) et de **49,271 µs jusqu’à BF16 disponible** (+4,45 %). L’amorçage du contexte est de 5,535 ms en B2 contre 140 à 146 ms dans les trois autres processus. Cette dispersion empêche d’attribuer un gain d’amorçage au réglage global. Le cycle mesure une projection Wi, avec une seule observation de l’allocation et une vérification finale des sorties par bras. La granularité de traduction du NPU reste inconnue. Le Validateur indépendant a confirmé la comparaison. Le contrôle DMA reprend sous `never` à crédits B0 constants.

**English summary.** Global `within_size` produced physically larger shmem folios for all three native GEM buffers. In the matched Wi ABBA, it saved 1.780 ms on buffer allocation and added 13.739 µs to HRX and 49.271 µs to BF16-ready latency on average. All outputs remained bitwise identical. The global policy was restored to `never`. NPU translation granularity remains unobserved.
