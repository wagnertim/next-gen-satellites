
# Next-Generation Satellite Product Tools

This set of routines was initially developed for the short course titled "Preparing for the Capabilities of New and Next-Generation Satellite Products" held as part of the 107th Annual Meeting of the American Meteorological Society in Denver, Colorado, USA. 



## Documentation



These tools are designed for exploring hyperspectral and multispectral sounder data provided by EUMETSAT satellites. These two tools are each standalone tools for directly interacting with data via graphical interfaces. 

* `spectral_viewer.py` — Side-by-side explorer for **IASI**, **IASI-NG**, and **MTG-S1 IRS** (PC-reconstructed) using pre-extracted relative `.npz` subsets.
* `irs_multispectral.py` — Single-sensor **MTG-S1 IRS** viewer with principal component reconstruction, WMO RGB composites, spatial/channel differences, and clear-sky synthetic weighting functions.

## Expected Layout

```text
.
├── spectral_viewer.py
├── irs_multispectral.py
├── RSP_OPE_BASEEV_MTS1+IRS_20260420121402_V3.h5
└── storm_20261023_subset/
    ├─lac4
    ├── iasi_subset.npz
    ├── iasi_ng_subset.npz
    └── irs_subset.npz

```
## Requirements

The following python packages are required.

```text
numpy
scipy
matplotlib
cartopy
PyQt5
xarray
h5netcdf
netCDF4
```
In addition, the `RSP_OPE_BASEEV_MTS1+IRS_20260420121402_V3.h5` file is required to reconstruct the IRS radiances from their principal components. The software does this automatically upon loading. 

## Data

The data intended for use with this program originated from EUMETSAT. The data can be downloaded at the following link:

[https://uwmadison.box.com/s/cz3z56p6i6kzu73rpwoar6lsequv8txr](https://uwmadison.box.com/s/cz3z56p6i6kzu73rpwoar6lsequv8txr)

Unzip and untar the data into the same directory where you plan to run the code. This will create the `storm_20261023_subset` directory, in which are found the `lac4` directory containining an entire local area coverage (LAC) view from IRS, as well as subsets of IRS, IASI, and IASI-NG in npz binary format.

## License

[MIT](https://choosealicense.com/licenses/mit/)


## Authors

- Tim Wagner, Cooperative Institute for Meterological Satellite Studies, Space Science and Engineering Center, University of Wisconsin-Madison
- Substantial contributions to this code were achieved through use of the Google Gemini assistant.
