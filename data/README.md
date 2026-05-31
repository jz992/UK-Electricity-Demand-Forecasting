# Dataset

This project uses the NESO UK Historic Demand Data.

Dataset source:

https://www.neso.energy/data-portal/historic-demand-data

Download one or more historic demand CSV files, rename the main file to:

```text
uk_demand.csv
```

Place it here:

```text
data/uk_demand.csv
```

The target column used in this project is `ND`, which represents National Demand.

The repository also includes `sample_uk_demand.csv`, a small synthetic sample used only to verify that the code runs end to end. Replace it with real NESO data for interview results.
