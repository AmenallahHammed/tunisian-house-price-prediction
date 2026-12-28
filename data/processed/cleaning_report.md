# Data Cleaning & Processing Report

Initial rows: 11546
1) Kept vente only: dropped 363, remaining 11183
2) Non-home (immeuble): 59 dropped
2) Non-home (terrain): 16 dropped
2) Non-home (commercial): 8 dropped
2) Non-home (multi-unit): 51 dropped
2) Non-home (recherche): 4 dropped
2) Total non-residential/multi-unit dropped: 138, remaining 11045
3) Dropped 0 missing-ID rows and 0 duplicate IDs, remaining 11045
4) Thousands heuristic: 464 scaled x1000, 32 invalidated; placeholder prices invalidated: 24
5) Bounds prix_dt [50000 ; 10000000]: 308 invalidated
5) Bounds surface_m2 [30 ; 2500]: 238 invalidated
5) Bounds nb_chambres [0 ; 10]: 104 invalidated
5) Bounds nb_salles_bain [0 ; 8]: 42 invalidated
6) prix_m2 bounds [300 ; 15000]: 16 surfaces invalidated (<300), 11 prices invalidated (>15000)
7) PII masked and verified clean in titre and description_brute
8) Deduplicated: 0 exact content, 189 fallback key (total dropped 189), remaining 10856
9) Statistical outliers flagged (IQR x2.5 within type_bien): 80

Locations: inferred 31/744 missing governorates
Locations: fixed 24 city/governorate conflicts
Locations: 19 governorates, 215 cities, 7 regions (rare gouv grouped: 85, rare ville grouped: 395)
Floors: 4347/10856 numeric floors resolved
Amenities & signals extracted (6 amenities, 7 signals)
Surface (houses): land found 855/2385, built used 545, land-only invalidated 328
S+N enforced (nb_pieces = nb_chambres + 1): filled 4 from title S+N, 218 from description
Grouping: 183 shared groupe_bien groups assigned
Processed 10856 rows