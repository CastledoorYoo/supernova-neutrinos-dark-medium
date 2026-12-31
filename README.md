# Propagation of supernova neutrinos in a dark medium

Reproduce Figures 2–4 of the paper [arxiv:2612.48220](https://arxiv.org/abs/2612.48220). The scripts compute the maps directly from the Einasto halo model. No input files are needed.

## Run

From this directory, use Python 3.12 and the package versions in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python figures.py
```

| Figure | Quantity | File |
| --- | --- | --- |
| 2 | Time delays due to the squared-mass shift and vector potential | `propagation_timing_response.pdf` |
| 3 | Angular deflections due to the vacuum mass and vector potential | `propagation_angular_response.pdf` |
| 4 | Arrival-time difference for a massless neutrino–antineutrino pair | `charge_timing_delta_t.pdf` |

[halo.py](halo.py) computes the five maps on a 0.1 kpc grid using the equations in Section 3 and Appendix A. [figures.py](figures.py) draws the panels and places the labels.

## SN 1987A

The star marks the position of SN 1987A in the plane containing the source, Earth and the Galactic center. The Galactic center is at the origin and Earth is at $(8.178, 0)$ kpc.

The function `sn1987a_position()` in [halo.py](halo.py) uses the [ICRS position at J2016](https://arxiv.org/abs/2511.07394) and the [distance of 51.4 kpc](https://arxiv.org/abs/astro-ph/0309416). The first row of the [Gaia rotation matrix, Eq. (4.62)](https://gea.esac.esa.int/archive/documentation/GDR3/Data_processing/chap_cu3ast/sec_cu3ast_intro/ssec_cu3ast_intro_tansforms.html) gives the direction of the Galactic center. If $\psi$ is the angle between the two directions as seen from Earth, the map coordinates are

$$
(x_{\rm SN}, y_{\rm SN})=(R_\oplus-D\cos\psi,\ D\sin\psi)
=(0.825986,\ 50.871484)\ \mathrm{kpc}.
$$
