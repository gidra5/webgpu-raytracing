# Which local visibility decisions can we trust?

The [first sweep](README.md#main-sweep) measured recall. This analysis asks the inverse question. Given a particular answer from a local test, how often was that answer correct?

The source is the 32 recorded 9 x 9 confusion matrices per variant in `.cache/coverage-sweep/results.json` from `node scripts/benchmark-coverage.mjs`. Rows are BVH layers and columns are the [local rule](../../../scripts/support/coverage-checks.wgsl) outputs. There are 107,840,587 point visits per rule, including repeat visits. The [counts](raster-decisions.csv) include stationary and moving slices. For each local result, sum its column and divide its diagonal entry by that sum to get precision. Column 8 means the local method abstained. The standalone benchmark dropped these samples. Never interpret abstention as evidence of occlusion.

## When the rule returns front

All quantities except the error count are percentages. The last two columns condition on abstentions only. BVH unassigned means the point was not assigned to any of the eight display layers.

| Rule | Calls returning front | Correct among front answers | Wrong front count | Front among abstentions | BVH unassigned among abstentions |
|---|---:|---:|---:|---:|---:|
| Id | 59.9199 | 97.7610 | 1,446,825 | 38.6898 | 3.7165 |
| Coplanar | 61.8150 | 97.7865 | 1,475,559 | 35.7168 | 3.8966 |
| Across | 61.8350 | 97.7864 | 1,476,093 | 35.6844 | 3.8986 |
| Neighbors | 74.5408 | 93.2761 | 5,405,058 | 17.8972 | 5.8000 |
| Cross | 30.7250 | 99.9484 | 17,092 | 62.6143 | 2.1631 |
| Vote | 46.1318 | 99.2192 | 388,453 | 52.5609 | 2.7762 |
| Object | 73.4053 | 87.3226 | 10,035,559 | 37.5481 | 5.2820 |
| Plane | 49.5527 | 99.1651 | 446,155 | 49.4500 | 2.9619 |
| Target | 46.1263 | 99.2309 | 382,548 | 52.5556 | 2.7861 |
| Block | 45.8436 | 99.8322 | 82,962 | 52.2903 | 2.7718 |
| Prefilter | 45.8436 | 99.8322 | 82,962 | 52.2903 | 2.7718 |
| CheckedNeighbors | 70.0832 | 99.1752 | 623,354 | 15.3091 | 5.0122 |
| CenterBlock | 58.8347 | 99.5447 | 288,878 | 37.6977 | 3.6453 |
| Lookup | 59.9199 | 97.7610 | 1,446,800 | 63.5111 | 6.2722 |
| Rank | 64.1180 | 95.4414 | 3,152,075 | 63.4518 | 6.3947 |
| Rank9 | 71.1409 | 98.9646 | 794,357 | 58.1528 | 19.1639 |
| Rank9Plane | 71.1409 | 98.9646 | 794,357 | 58.1528 | 19.1639 |

## When the rule returns a deeper layer

The first accuracy column asks whether the sample was anywhere other than front, including unassigned. The rest require exact depth rank. Each numbered column conditions on the predicted layer. Percentages are rounded, so inspect the error counts for near-perfect tests.

| Rule | Deeper predictions | Actually front | Correctly excluded front % | Right rank % | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lookup | 21,401,789 | 2,864,101 | 86.617469 | 63.1667 | 67.4371 | 68.3338 | 53.2703 | 43.9494 | 33.8589 | 25.8738 | 18.1797 |
| Rank | 16,787,768 | 2 | 99.999988 | 63.9078 | 68.3300 | 63.1303 | 46.5309 | 38.8579 | 34.2664 | 35.3541 | 49.3601 |
| Rank9 | 24,295,870 | 15 | 99.999938 | 85.8856 | 90.6818 | 88.4020 | 80.0051 | 71.8204 | 63.3031 | 55.0259 | 47.0051 |
| Rank9Plane | 24,295,870 | 15 | 99.999938 | 85.8856 | 90.6818 | 88.4020 | 80.0051 | 71.8204 | 63.3031 | 55.0259 | 47.0051 |

## Which extra tests change the answer?

These rules are nested by construction in the [sweep definitions](../../../scripts/support/coverage-sweep.mjs). Subtract the counts of front answers for the narrower rule from the broader rule, separately by BVH result. This isolates the incremental decisions. Unrelated rules cannot be intersected from marginal matrices.

| Front accepted by first rule only | Points | BVH front | BVH deeper | BVH unassigned | Front % |
|---|---:|---:|---:|---:|---:|
| Coplanar minus Id | 2,043,670 | 2,014,936 | 26,959 | 1,775 | 98.5940 |
| Across minus Coplanar | 21,584 | 21,050 | 515 | 19 | 97.5259 |
| Neighbors minus Across | 13,701,994 | 9,773,029 | 3,916,812 | 12,153 | 71.3256 |
| Id minus Cross | 31,483,941 | 30,054,208 | 1,420,119 | 9,614 | 95.4588 |
| Vote minus Target | 5,905 | 0 | 0 | 5,905 | 0.0000 |
| Target minus Block | 304,836 | 5,250 | 299,416 | 170 | 1.7222 |
| Neighbors minus CheckedNeighbors | 4,807,067 | 25,363 | 4,757,038 | 24,666 | 0.5276 |
| Id minus CenterBlock | 1,170,276 | 12,329 | 1,146,053 | 11,894 | 1.0535 |

All 5,905 majority matches failing target validation were unassigned by the reference. The next 304,836 rejections by the blocker check included 5,250 genuinely front points. The code tests competitors through target distance plus tolerance. A hit in that band is inconclusive. The matrices do not record the ray-level reason for individual discrepancies.

## Geometric conditions for exact decisions

- **Center identity.** Exact when the lookup represents the actual ray or a proven region of constant first-hit identity covering the ray, and the target matches the accepted intersection. Require the same camera and clip range, material acceptance, sidedness, position tolerance, coverage and depth-tie conventions. Raster edge rules and BVH tolerances can differ even at a shared ray.
- **Cross, majority, object, plane and neighboring IDs.** Finite center samples cannot certify the unsampled area. Insert a thin blocker crossing only the query ray and all votes remain identical. For a convex opaque triangle, matching surrounding hits can prove footprint inclusion inside their convex hull. They cannot prove absence of another surface. Object and plane tests also need the actual target identity and intersection.
- **Target validation.** A definitive failure under identical intersection and acceptance arithmetic excludes the target at every rank. A success proves the target can be hit. To prove front, also exclude every earlier candidate. Treat numerical ambiguities as unknown.
- **Blockers.** A distinct accepted intersection strictly before the target on the actual clipped ray suffices to rule out front if acceptance agrees with the reference. For BVH parity, account for transform and hierarchy rounding, edge and depth ties, and alpha. A miss on a partial list cannot prove front. A conservative plane bound can exclude that one candidate only.
- **Lookup and rank.** A layer index transfers only when the ordered prefix agrees. This is especially restrictive for scaled peels, which sample different rays. To certify rank from candidates, ensure all potentially relevant intersections up to the target were available, sort hits on the actual ray, and reproduce the reference's forward peel epsilon and tie policy. The current unordered distance deduplication can disagree for a chain of nearly coincident depths even if every candidate is present.
- **Possible fast path.** For a bounded pixel or tile, use conservative geometry coverage to certify a complete small list of possible blockers. A list with overflow, omitted cutouts, ambiguous depth order or unresolved floating-point issues requires fallback. A single opaque covering target with all other candidates provably behind it is the cheapest positive case. This information is stronger than a uniform neighborhood. The previous [conservative tile experiment](reuse.md) proved clearance using a separate scene traversal and did not pay off on Emerald.
