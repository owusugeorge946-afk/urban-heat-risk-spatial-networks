# Urban surface heat-risk spatial networks

Accra, Lagos, Abidjan and Freetown, 2024.

## Current analysis

`02_COLAB_NETWORK_ANALYSIS.py` independently reconstructs queen adjacency and Gaussian similarity weights from the final 500 m node attributes, checks the retained edges against the stored networks, calculates high-HRI connectivity and solves the HRI propagation fixed point. It requires the primary R02C node and edge Parquet files, which are not deposited by this commit.

| City | Nodes | Candidate edges | Retained edges |
|---|---:|---:|---:|
| Accra | 15317 | 60093 | 51099 |
| Lagos | 15651 | 61212 | 49667 |
| Abidjan | 8694 | 34080 | 28176 |
| Freetown | 395 | 1445 | 1308 |
| Total | 40057 | 156830 | 130250 |

## Running the baseline verification

Install Python dependencies: numpy, pandas, pyarrow, networkx, scipy, scikit-learn.

Prepare a directory containing Nodes/{city}_primary_nodes.parquet, Edges/{city}_primary_candidate_edges.parquet and Edges/{city}_primary_retained_edges.parquet for each city.

```sh
python 02_COLAB_NETWORK_ANALYSIS.py --input /path/to/R02C_Baseline_Reconciliation --output baseline_verification
```

In Google Colab, mount Google Drive first if the inputs are stored there.

## Scope and limitations

This repository update provides post-aggregation baseline verification, high-HRI connectivity and propagation analysis. It does not yet provide the complete inputs or executable scripts for fractional raster aggregation, community and null-model experiments, common standardisation, matched extents, resolution sensitivity, priority controls or Landsat temporal coverage. The updated script has not been executed against the final input files. Land-cover classification provenance and independent intervention validation remain unresolved. HRI is city-normalised; structural perturbation is not evidence of physical cooling.

The earlier workflow is preserved in legacy/02_COLAB_NETWORK_ANALYSIS_v1.py. Earlier version-specific archives refer to the historical workflow rather than the current manuscript.
