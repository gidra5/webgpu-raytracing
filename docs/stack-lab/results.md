# Benchmark results

2199 geometry rows, 603 paired migrations, 81 trajectories, 21 timing profiles and 426 memory skips. Only runs with successful completion are included.

## Scaled Stack with relaxed depth ties at 1440p and eight layers

| Scene | Writer | Median ms | P95 ms | Deeper recall % | Front coverage changes | Equal-depth ties | Depth changes | Max float32 steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bistro-exterior | Previous scaled Stack | 11.78 | 12.44 | 99.567 | 0 | 0 | 0 | 0 |
| bistro-exterior | Clustered, split, reduced rescans | 11.06 | 12.47 | 99.561 | 0 | 11 | 8 | 4 |
| bistro-exterior | Clustered + 1.08× overflow cutoff | 10.32 | 10.72 | 99.428 | 0 | 11 | 8 | 4 |
| bistro-exterior | Clustered + 1.50× overflow cutoff | 10.29 | 15.65 | 99.521 | 0 | 11 | 8 | 4 |
| emerald-day | Previous scaled Stack | 24.22 | 25.61 | 99.747 | 0 | 0 | 0 | 0 |
| emerald-day | Clustered, split, reduced rescans | 20.38 | 20.58 | 99.732 | 0 | 29 | 46 | 29 |
| emerald-day | Clustered + 1.08× overflow cutoff | 19.30 | 19.89 | 99.142 | 0 | 29 | 46 | 29 |
| emerald-day | Clustered + 1.50× overflow cutoff | 19.42 | 19.79 | 99.573 | 0 | 29 | 46 | 29 |


## Emerald 1440p at eight layers with exact front matches

| Scope | Minimum recall % | Fastest | Median ms | P95 ms | Lowest measured memory | MiB |
| --- | --- | --- | --- | --- | --- | --- |
| allRecall | 99.8 | lab+split+wide+short | 24.20 | 24.38 | lab+block2 | 1661.8 |
| allRecall | 99 | lab+split+wide+short | 24.20 | 24.38 | lab+block2 | 1661.8 |
| allRecall | 98 | lab+split+wide+short | 24.20 | 24.38 | lab+block2 | 1661.8 |
| allRecall | 97 | lab+split+wide+short | 24.20 | 24.38 | lab+block2 | 1661.8 |
| requestedRecall | 99.8 | lab+r3+thin+wide+short+pack+scale100 | 34.32 | 34.69 | lab+r2+scale100 | 1761.8 |
| requestedRecall | 99 | lab+r3+thin+wide+short+pack+scale50+split | 17.50 | 17.96 | lab+r3+thin+wide+short+pack+split+sparse+scale50+pool4 | 660.3 |
| requestedRecall | 98 | lab+r3+thin+wide+short+pack+scale50+split | 17.50 | 17.96 | lab+r3+thin+wide+short+pack+split+sparse+scale50+pool4 | 660.3 |
| requestedRecall | 97 | lab+r3+thin+wide+short+pack+scale50+split | 17.50 | 17.96 | lab+r3+thin+wide+short+pack+split+sparse+scale50+pool4 | 660.3 |


## Single migration with the same cached radiance

| Run | Shading | Variant | Survival | Extra losses | Recovered | New holes | Repeat vs Stack | vs Stack | vs peel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse | 99.544% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest | 99.544% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+prior | 99.498% | 160 | 17 | 3 | 0.0000% | 1.6679% | 1.6679% |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly | 99.544% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly+slack50 | 99.544% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+confirm | 99.544% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse | 98.918% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest | 98.916% | 6 | 0 | 1 | 0.0000% | 0.0089% | 0.0089% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+prior | 98.774% | 439 | 10 | 63 | 0.0000% | 0.4007% | 0.4007% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly | 98.913% | 15 | 0 | 3 | 0.0000% | 0.0148% | 0.0148% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly+slack50 | 98.914% | 11 | 0 | 3 | 0.0000% | 0.0103% | 0.0103% |
| reuse-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+confirm | 98.915% | 12 | 3 | 4 | 0.0000% | 0.0282% | 0.0282% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+prior | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly+slack50 | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-bistro-exterior | preset | lab+r3+thin+wide+sparse+short+split+longest+confirm | 92.857% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse | 91.524% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest | 91.522% | 5 | 0 | 2 | 0.0000% | 0.0408% | 0.0408% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+prior | 91.522% | 5 | 0 | 2 | 0.0000% | 0.0408% | 0.0408% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly | 91.522% | 5 | 0 | 2 | 0.0000% | 0.0408% | 0.0408% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+spillonly+slack50 | 91.522% | 5 | 0 | 2 | 0.0000% | 0.0408% | 0.0408% |
| ties-audit-emerald-day | preset | lab+r3+thin+wide+sparse+short+split+longest+confirm | 91.522% | 5 | 0 | 2 | 0.0000% | 0.0408% | 0.0408% |
| verify-hdr-emerald-day-75 | diffuse | lab+wide+short | 91.435% | 4 | 0 | 1 | 0.0000% | 0.0585% | 0.0585% |
| verify-hdr-emerald-day-75 | diffuse | lab+double | 89.348% | 6429 | 202 | 1746 | 0.0000% | 2.0234% | 2.0234% |
| verify-hdr-emerald-day-75 | diffuse | lab+mid+slots | 91.437% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| verify-hdr-emerald-day-75 | diffuse | lab+split+wide+short | 91.435% | 4 | 0 | 1 | 0.0000% | 0.0585% | 0.0585% |
| verify-hdr-emerald-day-75 | diffuse | lab+r3+thin+wide+short+split+sparse | 91.435% | 4 | 0 | 1 | 0.0000% | 0.0585% | 0.0585% |
| verify-hdr-emerald-day-75 | diffuse | lab+r3+thin+wide+short+split+block2 | 91.435% | 4 | 0 | 1 | 0.0000% | 0.0585% | 0.0585% |
| verify-hdr-emerald-day-75 | preset | lab+wide+short | 91.417% | 5 | 0 | 1 | 0.0000% | 0.0010% | 0.0010% |
| verify-hdr-emerald-day-75 | preset | lab+double | 89.315% | 6470 | 197 | 1844 | 0.0000% | 1.9085% | 1.9085% |
| verify-hdr-emerald-day-75 | preset | lab+mid+slots | 91.419% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| verify-hdr-emerald-day-75 | preset | lab+split+wide+short | 91.417% | 5 | 0 | 1 | 0.0000% | 0.0010% | 0.0010% |
| verify-hdr-emerald-day-75 | preset | lab+r3+thin+wide+short+split+sparse | 91.417% | 5 | 0 | 1 | 0.0000% | 0.0010% | 0.0010% |
| verify-hdr-emerald-day-75 | preset | lab+r3+thin+wide+short+split+block2 | 91.417% | 5 | 0 | 1 | 0.0000% | 0.0010% | 0.0010% |
| verify-matched-emerald-day | diffuse | lab+r3+thin+wide+sparse | 91.447% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |
| verify-matched-emerald-day | preset | lab+r3+thin+wide+sparse | 91.438% | 0 | 0 | 0 | 0.0000% | 0.0000% | 0.0000% |


## Emerald after one migration with no new samples

| Variant | Stack | Candidate | Absolute error | Repeat error |
| --- | --- | --- | --- | --- |
| lab+double | ![stack](paired-512-8-0-preset-preset-stack.png) | ![lab+double](paired-512-8-0-preset-preset-lab-double.png) | ![lab+double-error](paired-512-8-0-preset-preset-lab-double-error.png) | ![repeat-error](paired-512-8-0-preset-preset-repeat-error.png) |
| lab+r3+thin+wide+short+split+sparse | ![stack](paired-512-8-0-preset-preset-stack.png) | ![lab+r3+thin+wide+short+split+sparse](paired-512-8-0-preset-preset-lab-r3-thin-wide-short-split-sparse.png) | ![lab+r3+thin+wide+short+split+sparse-error](paired-512-8-0-preset-preset-lab-r3-thin-wide-short-split-sparse-error.png) | ![repeat-error](paired-512-8-0-preset-preset-repeat-error.png) |


## Paired migration and return trajectories

| Run | Width | K | Shading | Policy | Variant | Survival | Extra losses | Recovered | Stack cohort left | Variant cohort left | Repeat RMSE | Variant RMSE | Temporal RMSE | Frames to coverage recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replay1 | 512 | 8 | preset | preset | lab+wide+short | 92.101% | 0 | 0 | 16.35% | 16.38% | 102.73% | 92.12% | 130.89% | – |
| verify-catalog-bistro-exterior | 512 | 8 | preset | preset | lab+wide+short | 92.832% | 0 | 0 | 20.48% | 20.44% | 74.40% | 74.44% | 105.02% | – |
| verify-catalog-bistro-exterior | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse | 92.832% | 0 | 0 | 20.48% | 20.45% | 74.40% | 74.41% | 105.62% | – |
| verify-catalog-bistro-exterior | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+block2 | 92.832% | 0 | 0 | 20.48% | 20.37% | 74.40% | 74.11% | 104.49% | – |
| verify-catalog-bistro-exterior | 512 | 8 | diffuse | preset | lab+wide+short | 92.883% | 0 | 0 | 20.45% | 20.40% | 103.66% | 103.17% | 145.92% | – |
| verify-catalog-bistro-exterior | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+sparse | 92.883% | 0 | 0 | 20.45% | 20.38% | 103.66% | 103.71% | 146.53% | – |
| verify-catalog-bistro-exterior | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+block2 | 92.883% | 0 | 0 | 20.45% | 20.45% | 103.66% | 103.59% | 146.30% | – |
| verify-catalog-emerald-day | 512 | 8 | preset | preset | lab+wide+short | 91.535% | 4 | 0 | 23.94% | 23.97% | 44.53% | 45.16% | 57.13% | – |
| verify-catalog-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse | 91.535% | 4 | 0 | 23.94% | 23.92% | 44.53% | 44.81% | 57.24% | – |
| verify-catalog-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+block2 | 91.535% | 4 | 0 | 23.94% | 23.95% | 44.53% | 44.81% | 57.31% | – |
| verify-catalog-emerald-day | 512 | 8 | diffuse | preset | lab+wide+short | 91.544% | 10 | 1 | 23.84% | 23.87% | 44.39% | 43.88% | 56.42% | – |
| verify-catalog-emerald-day | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+sparse | 91.544% | 10 | 1 | 23.84% | 23.90% | 44.39% | 44.42% | 56.73% | – |
| verify-catalog-emerald-day | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+block2 | 91.544% | 10 | 1 | 23.84% | 23.76% | 44.39% | 44.28% | 56.87% | – |
| verify-catalog-half-bistro-exterior | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse+scale50 | 92.483% | 0 | 0 | 18.31% | 18.31% | 74.89% | 75.49% | 106.75% | – |
| verify-catalog-half-bistro-exterior | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+sparse+scale50 | 92.504% | 0 | 0 | 18.15% | 18.21% | 104.05% | 103.68% | 146.20% | – |
| verify-catalog-half-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse+scale50 | 90.695% | 0 | 0 | 20.75% | 20.73% | 44.32% | 44.46% | 57.02% | – |
| verify-catalog-half-emerald-day | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+sparse+scale50 | 90.738% | 0 | 0 | 20.42% | 20.46% | 44.17% | 44.05% | 57.11% | – |
| verify-cohort-KeepFirst-128 | 512 | 8 | diffuse | KeepFirst | lab+r3+thin+wide+short+split+sparse+scale50 | 94.391% | 0 | 0 | 5.38% | 5.41% | 9.62% | 9.58% | 6.56% | – |
| verify-cohort-ReplaceOldest-128 | 512 | 8 | preset | ReplaceOldest | lab+r3+thin+wide+short+split+sparse+scale50 | 90.302% | 0 | 0 | 0.06% | 0.06% | 90.81% | 83.80% | 87.27% | – |
| verify-cohort-ReplaceOldest-32 | 512 | 8 | preset | ReplaceOldest | lab+r3+thin+wide+short+split+sparse+scale50 | 90.355% | 0 | 0 | 0.17% | 0.17% | 91.67% | 89.01% | 111.40% | – |
| verify-cohort-UniformReservoir-32 | 512 | 8 | diffuse | UniformReservoir | lab+r3+thin+wide+short+split+sparse+scale50 | 94.389% | 0 | 0 | 26.41% | 26.30% | 10.49% | 10.50% | 11.80% | 2 |
| verify-diffuse | 512 | 8 | diffuse | preset | lab+wide+short | 94.826% | 0 | 0 | 40.99% | 40.85% | 13.48% | 13.38% | 18.25% | – |
| verify-diffuse | 512 | 8 | diffuse | preset | lab+r3+thin+wide+short+split+block2 | 94.826% | 0 | 0 | 40.99% | 40.86% | 13.48% | 13.28% | 18.36% | – |
| verify-exposure-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse | 91.520% | 3 | 1 | 23.93% | 24.01% | 44.74% | 44.93% | 57.40% | – |
| verify-exposure-half-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+short+split+sparse+scale50 | 90.719% | 0 | 0 | 20.63% | 20.66% | 44.45% | 44.26% | 56.86% | – |
| verify-matched-emerald-day | 512 | 8 | diffuse | preset | lab+r3+thin+wide+sparse | 91.447% | 0 | 0 | 37.93% | 38.01% | 56.40% | 56.55% | 68.68% | – |
| verify-matched-emerald-day | 512 | 8 | preset | preset | lab+r3+thin+wide+sparse | 91.438% | 0 | 0 | 38.01% | 37.94% | 56.89% | 56.68% | 69.36% | – |


## Migration-only comparison from identical inputs

| Run | Width | K | Shading | Policy | Candidates | Highest survival (first equal) | Tied | Net vs repeat | Lost vs Stack | Recovered vs Stack | Most evictions | Lost vs Stack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| replay1 | 512 | 8 | preset | preset | 1 | lab+wide+short | 1 | 0 | 0 | 0 | lab+wide+short | 0 |
| reuse-audit-bistro-exterior | 512 | 8 | preset | preset | 6 | lab+r3+thin+wide+sparse | 5 | 0 | 0 | 0 | lab+r3+thin+wide+sparse+short+split+longest+prior | 160 |
| reuse-audit-emerald-day | 512 | 8 | preset | preset | 6 | lab+r3+thin+wide+sparse | 1 | 0 | 0 | 0 | lab+r3+thin+wide+sparse+short+split+longest+prior | 439 |
| ties-audit-bistro-exterior | 512 | 8 | preset | preset | 6 | lab+r3+thin+wide+sparse | 6 | 0 | 0 | 0 | lab+r3+thin+wide+sparse | 0 |
| ties-audit-emerald-day | 512 | 8 | preset | preset | 6 | lab+r3+thin+wide+sparse | 1 | 0 | 0 | 0 | lab+r3+thin+wide+sparse+short+split+longest | 5 |
| verify-catalog-bistro-exterior | 512 | 8 | preset | preset | 3 | lab+wide+short | 3 | 0 | 0 | 0 | lab+wide+short | 0 |
| verify-catalog-bistro-exterior | 512 | 8 | diffuse | preset | 3 | lab+wide+short | 3 | 0 | 0 | 0 | lab+wide+short | 0 |
| verify-catalog-emerald-day | 512 | 8 | preset | preset | 3 | lab+wide+short | 3 | -4 | 4 | 0 | lab+wide+short | 4 |
| verify-catalog-emerald-day | 512 | 8 | diffuse | preset | 3 | lab+wide+short | 3 | -9 | 10 | 1 | lab+wide+short | 10 |
| verify-catalog-half-bistro-exterior | 512 | 8 | preset | preset | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-catalog-half-bistro-exterior | 512 | 8 | diffuse | preset | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-catalog-half-emerald-day | 512 | 8 | preset | preset | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-catalog-half-emerald-day | 512 | 8 | diffuse | preset | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-cohort-KeepFirst-128 | 512 | 8 | diffuse | KeepFirst | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-cohort-ReplaceOldest-128 | 512 | 8 | preset | ReplaceOldest | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-cohort-ReplaceOldest-32 | 512 | 8 | preset | ReplaceOldest | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-cohort-UniformReservoir-32 | 512 | 8 | diffuse | UniformReservoir | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-diffuse | 512 | 8 | diffuse | preset | 2 | lab+wide+short | 2 | 0 | 0 | 0 | lab+wide+short | 0 |
| verify-exposure-emerald-day | 512 | 8 | preset | preset | 1 | lab+r3+thin+wide+short+split+sparse | 1 | -2 | 3 | 1 | lab+r3+thin+wide+short+split+sparse | 3 |
| verify-exposure-half-emerald-day | 512 | 8 | preset | preset | 1 | lab+r3+thin+wide+short+split+sparse+scale50 | 1 | 0 | 0 | 0 | lab+r3+thin+wide+short+split+sparse+scale50 | 0 |
| verify-hdr-emerald-day-75 | 512 | 8 | diffuse | preset | 6 | lab+mid+slots | 1 | 0 | 0 | 0 | lab+double | 6429 |
| verify-hdr-emerald-day-75 | 512 | 8 | preset | preset | 6 | lab+mid+slots | 1 | 0 | 0 | 0 | lab+double | 6470 |
| verify-matched-emerald-day | 512 | 8 | diffuse | preset | 1 | lab+r3+thin+wide+sparse | 1 | 0 | 0 | 0 | lab+r3+thin+wide+sparse | 0 |
| verify-matched-emerald-day | 512 | 8 | preset | preset | 1 | lab+r3+thin+wide+sparse | 1 | 0 | 0 | 0 | lab+r3+thin+wide+sparse | 0 |
| verify-pairs-bistro-exterior | 512 | 8 | diffuse | preset | 70 | lab | 61 | 0 | 0 | 0 | lab+double | 77 |
| verify-pairs-bistro-exterior | 512 | 8 | preset | preset | 70 | lab+morton | 6 | 2 | 0 | 2 | lab+double | 52 |
| verify-pairs-emerald-day | 512 | 8 | diffuse | preset | 70 | lab+cap8 | 1 | 2 | 3 | 5 | lab+double+rank | 6395 |
| verify-pairs-emerald-day | 512 | 8 | preset | preset | 70 | lab+cap8 | 1 | 3 | 5 | 8 | lab+double | 6301 |
| verify-pairs-reference | 512 | 8 | diffuse | preset | 70 | lab | 70 | 0 | 0 | 0 | lab | 0 |
| verify-pairs-reference | 512 | 8 | preset | preset | 70 | lab | 70 | 0 | 0 | 0 | lab | 0 |


## After returning to the original view with the scene preset

| Scene | Scale | Stack | Sparse | Absolute error | Repeat error |
| --- | --- | --- | --- | --- | --- |
| emerald-day | 0.75 | ![Stack](emerald-day-75-Stack.png) | ![Sparse](emerald-day-75-Sparse.png) | ![Sparse error](emerald-day-75-Sparse-error.png) | ![Repeat error](emerald-day-75-Repeat-error.png) |
| emerald-day | 0.5 | ![Stack](emerald-day-50-Stack.png) | ![Sparse](emerald-day-50-Sparse.png) | ![Sparse error](emerald-day-50-Sparse-error.png) | ![Repeat error](emerald-day-50-Repeat-error.png) |
| bistro-exterior | 0.75 | ![Stack](bistro-exterior-75-Stack.png) | ![Sparse](bistro-exterior-75-Sparse.png) | ![Sparse error](bistro-exterior-75-Sparse-error.png) | ![Repeat error](bistro-exterior-75-Repeat-error.png) |
| bistro-exterior | 0.5 | ![Stack](bistro-exterior-50-Stack.png) | ![Sparse](bistro-exterior-50-Sparse.png) | ![Sparse error](bistro-exterior-50-Sparse-error.png) | ![Repeat error](bistro-exterior-50-Repeat-error.png) |


## Integrated timing after warm-up

| Run | Width | K | Shading | Variant | GPU median ms | P95 | Max | Still ms/frame | Moving ms/frame | Initial MiB | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reuse-app-emerald-day | 2560 | 8 | preset | application | 315.17 | 419.38 | 450.08 | 315.39 | 497.96 | 5702.1 | 5878.2 |
| ties-app-emerald-day | 2560 | 8 | preset | application | 344.22 | 439.91 | 525.42 | 310.99 | 507.19 | 5702.1 | 5878.2 |
| verify-1440-bistro-exterior | 2560 | 8 | preset | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 209.43 | 267.13 | 286.36 | 131.95 | 213.60 | 4545.0 | 4545.0 |
| verify-1440-bistro-exterior | 2560 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 191.83 | 234.91 | 239.13 | 116.81 | 195.84 | 4395.0 | 4395.0 |
| verify-1440-emerald-day | 2560 | 8 | preset | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 252.20 | 314.51 | 326.73 | 168.93 | 280.42 | 4894.6 | 4972.9 |
| verify-1440-emerald-day | 2560 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 245.25 | 287.39 | 296.55 | 152.01 | 269.79 | 4773.2 | 4822.8 |
| verify-app-emerald-day | 2560 | 8 | preset | application | 330.52 | 421.59 | 449.71 | 321.09 | 511.83 | 5691.9 | 5868.0 |
| verify-control-emerald-day-50 | 2560 | 8 | preset | stack | 275.56 | 332.22 | 337.27 | 258.89 | 409.98 | 5844.0 | 6020.1 |
| verify-control-emerald-day-50 | 2560 | 8 | diffuse | stack | 278.98 | 317.40 | 331.44 | 239.36 | 370.13 | 5722.7 | 5834.3 |
| verify-control-emerald-day-75 | 2560 | 8 | preset | stack | 345.55 | 416.46 | 444.83 | 318.08 | 522.46 | 6274.2 | 6450.3 |
| verify-control-emerald-day-75 | 2560 | 8 | diffuse | stack | 322.98 | 404.85 | 457.96 | 309.60 | 496.76 | 6152.9 | 6264.5 |
| verify-integrated-50 | 512 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 12.55 | 15.40 | 15.56 | 5.89 | 17.59 | 187.2 | 213.2 |
| verify-integrated-75 | 512 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale75 | 15.00 | 18.95 | 19.63 | 4.62 | 19.61 | 242.3 | 268.3 |
| verify-packed | 512 | 8 | diffuse | lab+r3+thin+wide+short+pack | 14.79 | 17.93 | 18.57 | – | – | 247.4 | 273.4 |
| verify-packed-emerald-day-50 | 2560 | 8 | preset | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 281.68 | 330.74 | 351.31 | 249.47 | 374.72 | 4894.6 | 5070.7 |
| verify-packed-emerald-day-50 | 2560 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 250.55 | 323.60 | 371.39 | 238.61 | 354.76 | 4773.2 | 4884.8 |
| verify-packed-emerald-day-75 | 2560 | 8 | preset | lab+r3+thin+wide+short+pack+split+sparse+scale75 | 330.95 | 438.59 | 456.51 | 324.24 | 514.13 | 5766.4 | 5942.5 |
| verify-packed-emerald-day-75 | 2560 | 8 | diffuse | lab+r3+thin+wide+short+pack+split+sparse+scale75 | 329.36 | 404.43 | 422.21 | 315.34 | 496.96 | 5645.1 | 5756.7 |
| verify-profile | 512 | 8 | diffuse | stack | 14.89 | 18.31 | 18.70 | 4.52 | 20.26 | 279.6 | 305.6 |
| verify-profile | 512 | 8 | diffuse | lab+wide+short | 14.21 | 18.18 | 19.13 | 4.54 | 19.73 | 342.3 | 342.3 |
| verify-profile | 512 | 8 | diffuse | lab+r3+thin+wide+short+split+sparse | 14.68 | 18.45 | 18.75 | 4.54 | 20.56 | 338.9 | 338.9 |


## Camera sweeps at 97% requested recall or higher

| Run | Width | K | Stack ms | Fastest | Median ms | P95 | Requested % | Lowest memory | MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matrix-bistro-exterior-0 | 512 | 2 | 2.52 | lab+r3+thin+wide+short+pack+scale50 | 2.16 | 2.75 | 99.766 | compactStack1 | 51 |
| matrix-bistro-exterior-0 | 512 | 4 | 2.50 | lab+split+wide+short | 2.17 | 2.72 | 99.649 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 58 |
| matrix-bistro-exterior-0 | 512 | 8 | 2.57 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.98 | 2.01 | 99.704 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 62 |
| matrix-bistro-exterior-0 | 512 | 16 | 2.75 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 2.02 | 2.32 | 99.705 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 70 |
| matrix-bistro-exterior-0 | 1920 | 2 | 12.70 | lab+r3+thin+wide+short+pack+scale50 | 5.93 | 6.48 | 99.704 | compactStack1 | 406 |
| matrix-bistro-exterior-0 | 1920 | 4 | 11.74 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 6.12 | 6.80 | 99.690 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 347 |
| matrix-bistro-exterior-0 | 1920 | 8 | 11.06 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.44 | 5.76 | 99.691 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 391 |
| matrix-bistro-exterior-0 | 1920 | 16 | 10.70 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.89 | 6.43 | 99.692 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 475 |
| matrix-bistro-exterior-0 | 2560 | 2 | 20.29 | lab+r3+thin+wide+short+pack+scale50 | 9.59 | 10.38 | 99.545 | compactStack1 | 691 |
| matrix-bistro-exterior-0 | 2560 | 4 | 18.35 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 9.66 | 10.26 | 99.552 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 571 |
| matrix-bistro-exterior-0 | 2560 | 8 | 16.83 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 8.36 | 9.03 | 99.553 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 648 |
| matrix-bistro-exterior-0 | 2560 | 16 | 68.72 | lab+short | 16.46 | 263.39 | 99.576 | lab+block2 | 2962 |
| matrix-bistro-exterior-1 | 512 | 2 | 3.42 | lab+r3+thin+wide+short+pack+scale50 | 2.81 | 2.84 | 99.766 | compactStack1 | 215 |
| matrix-bistro-exterior-1 | 512 | 4 | 3.64 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 3.04 | 12.83 | 99.709 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 164 |
| matrix-bistro-exterior-1 | 512 | 8 | 4.17 | lab+r3+thin+wide+short+pack+scale50 | 2.92 | 3.39 | 99.704 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 201 |
| matrix-bistro-exterior-1 | 512 | 16 | 7.38 | lab+r3+thin+wide+short+pack+scale50 | 2.97 | 3.56 | 99.705 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 273 |
| matrix-bistro-exterior-1 | 1920 | 2 | 20.83 | lab+r3+thin+wide+short+pack+scale50 | 10.41 | 11.14 | 99.704 | compactStack1 | 2038 |
| matrix-bistro-exterior-1 | 1920 | 4 | 21.58 | lab+r3+thin+wide+short+pack+split+sparse+scale75 | 17.15 | 17.90 | 99.672 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1380 |
| matrix-emerald-day-0 | 512 | 2 | 6.67 | lab+r3+thin+wide+short+pack+scale50 | 6.25 | 6.87 | 99.837 | lab+r3+thin+wide+short+pack+scale50 | 79 |
| matrix-emerald-day-0 | 512 | 4 | 7.02 | lab+r3+thin+wide+short+pack+scale50 | 6.31 | 6.96 | 99.856 | lab+r3+thin+wide+short+pack+scale50 | 85 |
| matrix-emerald-day-0 | 512 | 8 | 7.33 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.67 | 6.28 | 99.858 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 88 |
| matrix-emerald-day-0 | 512 | 16 | 7.55 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.66 | 6.32 | 99.858 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 96 |
| matrix-emerald-day-0 | 1920 | 2 | 19.78 | – | – | – | – | – | – |
| matrix-emerald-day-0 | 1920 | 4 | 20.41 | – | – | – | – | – | – |
| matrix-emerald-day-0 | 1920 | 8 | 20.34 | – | – | – | – | – | – |
| matrix-emerald-day-0 | 1920 | 16 | 23.00 | – | – | – | – | – | – |
| matrix-emerald-day-0 | 2560 | 2 | 29.68 | lab+r3+thin+wide+short+pack+scale50 | 17.84 | 19.90 | 99.658 | lab+r3+thin+wide+short+pack+scale50 | 739 |
| matrix-emerald-day-0 | 2560 | 4 | 30.03 | lab+r3+thin+wide+short+pack+scale50 | 19.19 | 19.89 | 99.693 | lab+r3+thin+wide+short+pack+scale50 | 852 |
| matrix-emerald-day-0 | 2560 | 8 | 29.41 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 17.93 | 18.67 | 99.697 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 674 |
| matrix-emerald-day-1 | 512 | 2 | 8.40 | lab+r3+thin+wide+short+pack+scale50 | 7.87 | 8.58 | 99.837 | lab+r3+thin+wide+short+pack+scale50 | 242 |
| matrix-emerald-day-1 | 512 | 4 | 9.53 | lab+r3+thin+wide+short+pack+scale50 | 7.93 | 8.60 | 99.856 | lab+r3+thin+wide+short+pack+scale50 | 296 |
| matrix-emerald-day-1 | 512 | 8 | 9.88 | lab+r3+thin+wide+short+pack+split+sparse+scale75 | 7.86 | 8.49 | 99.867 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 227 |
| matrix-emerald-day-1 | 512 | 16 | 13.41 | lab+r3+thin+wide+short+pack+scale50 | 7.95 | 8.64 | 99.858 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 299 |
| matrix-emerald-day-1 | 1920 | 2 | 30.37 | – | – | – | – | – | – |
| matrix-reference-0 | 512 | 2 | 4.15 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.22 | 1.87 | 99.913 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 32 |
| matrix-reference-0 | 512 | 4 | 2.19 | lab+split | 0.43 | 0.45 | 99.949 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 35 |
| matrix-reference-0 | 512 | 8 | 0.57 | lab+wide+short | 0.38 | 0.38 | 99.949 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 39 |
| matrix-reference-0 | 512 | 16 | 0.59 | lab+r3+thin+wide+short+pack+scale50 | 0.26 | 0.26 | 99.930 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 47 |
| matrix-reference-0 | 1920 | 2 | 1.47 | compactWide1 | 1.35 | 1.45 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 290 |
| matrix-reference-0 | 1920 | 4 | 1.88 | lab+r3+thin+wide+short+pack+scale50 | 1.17 | 1.23 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 325 |
| matrix-reference-0 | 1920 | 8 | 2.80 | lab+r3+thin+wide+short+pack+scale50 | 1.16 | 1.53 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 368 |
| matrix-reference-0 | 1920 | 16 | 4.71 | lab+r3+thin+wide+short+pack+scale50 | 1.12 | 1.21 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 453 |
| matrix-reference-0 | 2560 | 2 | 2.36 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.74 | 1.82 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 486 |
| matrix-reference-0 | 2560 | 4 | 2.95 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.81 | 1.90 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 548 |
| matrix-reference-0 | 2560 | 8 | 4.59 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.83 | 1.94 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 626 |
| matrix-reference-0 | 2560 | 16 | 29.18 | lab+r3+thin+wide+short+pack+scale50 | 1.86 | 2.21 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 776 |
| matrix-reference-1 | 512 | 2 | 4.49 | lab+r3+thin+wide+short+pack | 0.39 | 0.43 | 99.922 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 114 |
| matrix-reference-1 | 512 | 4 | 1.10 | lab+r3+thin+wide+short+pack+scale50 | 0.36 | 0.37 | 99.930 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 142 |
| matrix-reference-1 | 512 | 8 | 1.09 | lab+split+wide+short | 1.02 | 13.51 | 99.949 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 179 |
| matrix-reference-1 | 512 | 16 | 2.15 | lab+r3+thin+wide+short+pack+scale50 | 0.86 | 0.87 | 99.930 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 251 |
| matrix-reference-1 | 1920 | 2 | 3.34 | lab+r3+thin+wide+short+pack+scale50 | 1.88 | 2.01 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1067 |
| matrix-reference-1 | 1920 | 4 | 5.11 | lab+r3+thin+wide+short+pack+scale50 | 2.13 | 2.49 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1357 |
| matrix-reference-1 | 1920 | 8 | 70.86 | lab+split | 16.40 | 17.13 | 100.000 | lab+block2 | 4831 |
| matrix-reference-1 | 2560 | 2 | 5.51 | lab+r3+thin+wide+short+pack+scale50 | 3.14 | 3.78 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1806 |
| motion-bistro-exterior-0 | 512 | 2 | 2.55 | lab+r3+thin+wide+short+pack+scale50 | 2.53 | 3.23 | 99.785 | lab+r3+thin+wide+short+pack+scale50 | 53 |
| motion-bistro-exterior-0 | 512 | 4 | 2.56 | lab+r3+thin+wide+short+pack+scale50 | 3.23 | 3.51 | 99.750 | lab+r3+thin+wide+short+pack+scale50 | 59 |
| motion-bistro-exterior-0 | 512 | 8 | 2.62 | lab+split+wide+short | 2.28 | 2.75 | 99.679 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 62 |
| motion-bistro-exterior-0 | 1920 | 2 | 13.40 | lab+r3+thin+wide+short+pack+scale50 | 6.03 | 6.78 | 99.983 | lab+reject0 | 414 |
| motion-bistro-exterior-0 | 1920 | 4 | 12.33 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 6.11 | 6.99 | 99.980 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 347 |
| motion-bistro-exterior-0 | 1920 | 8 | 10.98 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.85 | 6.32 | 99.981 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 391 |
| motion-bistro-exterior-0 | 2560 | 2 | 21.31 | lab+r3+thin+wide+short+pack+scale50 | 10.04 | 10.49 | 99.985 | lab+reject0 | 705 |
| motion-bistro-exterior-0 | 2560 | 4 | 18.61 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 9.78 | 10.72 | 99.982 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 571 |
| motion-bistro-exterior-0 | 2560 | 8 | 16.78 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 8.53 | 9.27 | 99.983 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 648 |
| motion-bistro-exterior-1 | 512 | 2 | 3.51 | lab+r3+thin+wide+short+pack+scale50 | 3.22 | 3.79 | 99.785 | lab+r3+thin+wide+short+pack+scale50 | 217 |
| motion-bistro-exterior-1 | 512 | 4 | 3.71 | lab+r3+thin+wide+short+pack+scale50 | 3.57 | 4.39 | 99.750 | lab+r3+thin+wide+short+pack+scale50 | 271 |
| motion-bistro-exterior-1 | 512 | 8 | 4.19 | lab+r3+thin+wide+short+pack+scale50 | 3.04 | 3.46 | 99.747 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 201 |
| motion-bistro-exterior-1 | 1920 | 2 | 20.97 | lab+r3+thin+wide+short+pack+scale50 | 10.87 | 11.37 | 99.983 | lab+reject0 | 2046 |
| motion-bistro-exterior-1 | 1920 | 4 | 21.84 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 11.49 | 12.21 | 99.980 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1380 |
| motion-emerald-day-0 | 512 | 2 | 6.91 | lab+r3+thin+wide+short+pack+scale50 | 6.02 | 6.69 | 99.812 | lab+r3+thin+wide+short+pack+scale50 | 79 |
| motion-emerald-day-0 | 512 | 4 | 6.83 | lab+r3+thin+wide+short+pack+scale50 | 6.08 | 6.78 | 99.831 | lab+r3+thin+wide+short+pack+scale50 | 85 |
| motion-emerald-day-0 | 512 | 8 | 7.27 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 5.46 | 6.17 | 99.834 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 88 |
| motion-emerald-day-0 | 1920 | 2 | 20.03 | lab+r3+thin+wide+short+pack+scale50 | 12.67 | 13.26 | 99.733 | lab+r3+thin+wide+short+pack+scale50 | 447 |
| motion-emerald-day-0 | 1920 | 4 | 20.12 | lab+r3+thin+wide+short+pack+scale50 | 13.42 | 14.02 | 99.760 | lab+r3+thin+wide+short+pack+scale50 | 510 |
| motion-emerald-day-0 | 1920 | 8 | 19.93 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 12.42 | 13.04 | 99.765 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 417 |
| motion-emerald-day-0 | 2560 | 2 | 29.73 | lab+r3+thin+wide+short+pack+scale50 | 17.70 | 21.22 | 99.718 | lab+r3+thin+wide+short+pack+scale50 | 739 |
| motion-emerald-day-0 | 2560 | 4 | 29.78 | lab+r3+thin+wide+short+pack+scale50 | 19.30 | 22.73 | 99.747 | lab+r3+thin+wide+short+pack+scale50 | 852 |
| motion-emerald-day-0 | 2560 | 8 | 29.38 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 17.97 | 18.91 | 99.750 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 674 |
| motion-emerald-day-1 | 512 | 2 | 8.20 | lab+r3+thin+wide+short+pack+scale50 | 7.91 | 8.35 | 99.812 | lab+r3+thin+wide+short+pack+scale50 | 242 |
| motion-emerald-day-1 | 512 | 4 | 8.80 | lab+r3+thin+wide+short+pack+scale50 | 7.63 | 8.46 | 99.831 | lab+r3+thin+wide+short+pack+scale50 | 296 |
| motion-emerald-day-1 | 512 | 8 | 9.42 | lab+r3+thin+wide+short+pack+scale50 | 7.64 | 8.47 | 99.834 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 227 |
| motion-emerald-day-1 | 1920 | 2 | 29.98 | lab+r3+thin+wide+short+pack+scale50 | 21.54 | 27.97 | 99.733 | lab+r3+thin+wide+short+pack+scale50 | 2078 |
| motion-reference-0 | 512 | 2 | 0.24 | compactWide1 | 0.24 | 0.25 | 99.972 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 32 |
| motion-reference-0 | 512 | 4 | 0.30 | lab+short | 0.27 | 0.29 | 99.982 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 35 |
| motion-reference-0 | 512 | 8 | 3.62 | lab+wide+short | 0.53 | 0.56 | 99.982 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 39 |
| motion-reference-0 | 1920 | 2 | 2.17 | lab+wide+short | 1.72 | 2.18 | 99.977 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 290 |
| motion-reference-0 | 1920 | 4 | 2.66 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1.75 | 2.25 | 99.978 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 325 |
| motion-reference-0 | 1920 | 8 | 3.87 | lab+r3+thin+wide+short+pack+scale50 | 1.74 | 2.12 | 99.978 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 368 |
| motion-reference-0 | 2560 | 2 | 3.79 | lab+wide+short | 2.06 | 2.14 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 486 |
| motion-reference-0 | 2560 | 4 | 2.99 | lab+r3+thin+wide+short+pack+scale50 | 1.90 | 1.99 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 548 |
| motion-reference-0 | 2560 | 8 | 4.62 | lab+r3+thin+wide+short+pack+scale50 | 1.84 | 2.06 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 626 |
| motion-reference-1 | 512 | 2 | 4.61 | lab+wide+short | 0.43 | 0.45 | 99.972 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 114 |
| motion-reference-1 | 512 | 4 | 0.93 | lab+r3+thin+wide+short+pack+scale50 | 0.36 | 0.38 | 99.974 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 142 |
| motion-reference-1 | 512 | 8 | 1.48 | lab+r3+thin+wide+short+pack+scale50 | 0.99 | 1.05 | 99.974 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 179 |
| motion-reference-1 | 1920 | 2 | 3.34 | lab+r3+thin+wide+short+pack+scale50 | 2.05 | 2.34 | 99.973 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1067 |
| motion-reference-1 | 1920 | 4 | 5.28 | lab+r3+thin+wide+short+pack+scale50 | 2.15 | 2.29 | 99.978 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1357 |
| motion-reference-1 | 1920 | 8 | 68.95 | lab+split | 9.19 | 9.93 | 99.985 | lab+block2 | 4831 |
| motion-reference-1 | 2560 | 2 | 5.87 | lab+r3+thin+wide+short+pack+scale50 | 3.21 | 3.84 | 100.000 | lab+r3+thin+wide+short+pack+split+sparse+scale50 | 1806 |


Each cohort is the set present on the first frame of a separate live trajectory. Survival and additional losses use the common checkpoint instead. Error values are medians over frames against Stack. A dash means a value was unavailable or coverage had not recovered by the final capture. Review the full CSV files for stage, coverage and recall details.
