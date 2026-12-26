# Data Cleaning & Processing Report

Initial rows: 10544
1) Kept vente only: dropped 363, remaining 10181
2) Non-home (immeuble): 56 dropped
2) Non-home (terrain): 15 dropped
2) Non-home (commercial): 8 dropped
2) Non-home (multi-unit): 38 dropped
2) Non-home (recherche): 4 dropped
2) Total non-residential/multi-unit dropped: 121, remaining 10060
3) Dropped 0 missing-ID rows and 0 duplicate IDs, remaining 10060
4) Thousands heuristic: 458 scaled x1000, 32 invalidated; placeholder prices invalidated: 22
5) Bounds prix_dt [50000 ; 10000000]: 294 invalidated
5) Bounds surface_m2 [30 ; 2500]: 232 invalidated
5) Bounds nb_chambres [0 ; 10]: 104 invalidated
5) Bounds nb_salles_bain [0 ; 8]: 41 invalidated
6) prix_m2 bounds [300 ; 15000]: 15 surfaces invalidated (<300), 11 prices invalidated (>15000)
7) PII masked and verified clean in titre and description_brute
8) Deduplicated: 0 exact content, 156 fallback key (total dropped 156), remaining 9904
9) Statistical outliers flagged (IQR x2.5 within type_bien): 73

Locations: inferred 23/585 missing governorates
Locations: fixed 23 city/governorate conflicts
Locations: 18 governorates, 204 cities, 7 regions (rare gouv grouped: 91, rare ville grouped: 371)
Floors: 3907/9904 numeric floors resolved
Amenities & signals extracted (6 amenities, 7 signals)
Surface (houses): land found 694/2089, built used 412, land-only invalidated 284
S+N enforced (nb_pieces = nb_chambres + 1): filled 5 from title S+N, 220 from description
Grouping: 1242 shared groupe_bien groups assigned
Processed 9904 rows