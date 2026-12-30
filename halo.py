"""Leading-order fields for Figures 2-4, from Section 3 and Appendix A."""

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import gamma, gammainc


# Einasto parameters from Section 3. Distances are in kpc and masses in solar masses.
EARTH_RADIUS = 8.178
HALO_RADIUS = 3.86
HALO_MASS = 6.2e10  # M_h in the density normalization
ETA = 0.91

ENERGY_EV = 10e6  # observed at Earth
MASS2_EV2 = 0.1
INDUCED_MASS2_EV2 = 0.1
POTENTIAL_EV = -1.0  # neutrino potential for Eq. (3.5) and Figure 4

KPC_M = 3.085677581491367e19
C_M_S = 299792458.0
SECONDS_PER_KPC = KPC_M / C_M_S
ARCSEC_PER_RAD = 180 * 3600 / np.pi
G_OVER_C2 = 6.67430e-11 * 1.98847e30 / (KPC_M * C_M_S**2)
DENSITY_EXPONENT_AT_EARTH = (EARTH_RADIUS / HALO_RADIUS)**ETA
TOTAL_HALO_MASS = HALO_MASS * gamma(3 / ETA) / ETA


def sn1987a_position():
    """Locate the star in the plane of Earth, the Galactic center and SN 1987A."""
    # ICRS at J2016, Tegkelidis et al. (2025). Right ascension is in hours.
    ra = np.deg2rad(15 * (5 + 35 / 60 + 27.9884 / 3600))
    dec = np.deg2rad(-(69 + 16 / 60 + 11.1134 / 3600))
    distance = 51.4  # kpc, Panagia (2005)

    # First row of the Gaia DR3 rotation matrix, Eq. (4.62).
    center = [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132]
    source = [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    cos_psi = np.dot(center, source)  # psi is the angular separation seen from Earth.
    x = EARTH_RADIUS - distance * cos_psi
    y = distance * np.sqrt(1 - cos_psi**2)
    return x, y


def compute_maps():
    """Calculate only the five plotted quantities on the 0.1 kpc grid."""
    x = np.linspace(-60, 60, 1201)
    y = np.linspace(0, 60, 601)

    def source_mask(heights, outer_radius):
        radius = np.hypot(x, heights[:, None])
        distance = np.hypot(x - EARTH_RADIUS, heights[:, None])
        return (radius <= outer_radius) & (distance >= 0.2)

    # Figures 2 and 3 allow for roundoff at the 60 kpc edge.
    inside = source_mask(y, 60 + 1e-10)
    rule = quadrature(192)
    fields = np.full((5, len(y), len(x)), np.nan)
    for row, height in enumerate(y):
        keep = inside[row]
        fields[:, row, keep] = path_integrals(x[keep], height, rule)
        if (row + 1) % 100 == 0:
            print(f"Computed {row + 1} of {len(y)} rows", flush=True)

    C1, G, gravity, g_earth, J = fields
    delay_ms = 1e3 * SECONDS_PER_KPC / (2 * ENERGY_EV**2)

    # Mirror the lowest 5 kpc. All five maps are symmetric about y = 0.
    mirrored = np.flatnonzero((y > 0) & (y <= 5))[::-1]

    def reflect(field):
        return np.concatenate([field[mirrored], field])

    # Figure 4 uses a strict 60 kpc boundary and a massless pair.
    y4 = np.linspace(-5, 60, 651)
    inside4 = source_mask(y4, 60)
    difference_s = 2 * SECONDS_PER_KPC * (POTENTIAL_EV / ENERGY_EV)**3 * J

    return {
        "x": x, "y": np.r_[-y[mirrored], y], "y4": y4,
        # Fig. 2, Eq. (3.7)
        "T_mu_ms": reflect(delay_ms * INDUCED_MASS2_EV2 * C1),
        "T_V_ms": reflect(delay_ms * POTENTIAL_EV**2 * G),
        # Fig. 3, Eqs. (3.11)-(3.12)
        "a0_arcsec": reflect(ARCSEC_PER_RAD * MASS2_EV2 / ENERGY_EV**2 * abs(gravity)),
        "a_med_arcsec": reflect(ARCSEC_PER_RAD * abs(POTENTIAL_EV / ENERGY_EV) * abs(g_earth)),
        # Fig. 4, Eq. (3.13). A negative value means the neutrino arrives first.
        "delta_t_us": 1e6 * np.where(inside4, reflect(difference_s), np.nan),
    }


def quadrature(order):
    """Gauss–Legendre weights and a matrix for integrals up to each node."""
    nodes, weights = leggauss(order)
    polynomials = legvander(nodes, order)
    # Integrals of P_k from -1 to each node, followed by the nodal projection.
    integrated = np.empty((order, order))
    integrated[:, 0] = nodes + 1
    degrees = np.arange(1, order)
    integrated[:, 1:] = (polynomials[:, 2:] - polynomials[:, :-2]) / (2 * degrees + 1)
    projection = (np.arange(order) + 0.5)[:, None] * polynomials[:, :-1].T * weights
    return nodes, weights, integrated @ projection


def radial_density_integral(x):
    """Integrate f along the Galactic axis, including paths through the center."""
    def primitive(position):
        power = (np.abs(position) / HALO_RADIUS)**ETA
        return np.sign(position) * gammainc(1 / ETA, power)

    scale = np.exp(DENSITY_EXPONENT_AT_EARTH) * HALO_RADIUS * gamma(1 / ETA) / ETA
    return scale * np.abs(primitive(EARTH_RADIUS) - primitive(x))


def path_integrals(x, y, rule):
    """Return C1, G, the gravity integral, g(D) and J for one row of sources."""
    if y == 0:
        zero = np.zeros_like(x)
        return radial_density_integral(x), zero, zero, zero, zero

    nodes, weights, prefix_matrix = rule
    x = x[:, None]  # Broadcast each source position over the quadrature nodes.
    distance = np.hypot(EARTH_RADIUS - x, y)
    tangent_x = (EARTH_RADIUS - x) / distance
    normal_offset = EARTH_RADIUS * y / distance
    impact = abs(normal_offset)
    along_start = x * tangent_x - y**2 / distance
    along_end = EARTH_RADIUS * tangent_x

    # Measure 'along' from closest approach. A sinh grid resolves the inner halo.
    start = np.arcsinh(along_start / impact)
    end = np.arcsinh(along_end / impact)
    t = (start + end) / 2 + (end - start) / 2 * nodes
    along = impact * np.sinh(t)
    radius = impact * np.cosh(t)
    s = along - along_start
    jacobian = (end - start) / 2 * radius

    def integral(values):
        return np.sum(values * (jacobian * weights), axis=1)

    def prefix(values):
        return (jacobian * values) @ prefix_matrix.T

    # Eq. (3.1). The normalized density f is unity at Earth.
    power = (radius / HALO_RADIUS)**ETA
    f = np.exp(DENSITY_EXPONENT_AT_EARTH - power)
    f_prime = -f * ETA * power / radius
    f_second = f * ETA * power * (ETA * power + 1 - ETA) / radius**2
    transverse = normal_offset / radius
    f_perp = f_prime * transverse
    f_along = f_prime * along / radius
    f_perp_perp = f_second * transverse**2 + f_prime / radius * (1 - transverse**2)

    # Eqs. (3.8)-(3.10). Each prefix integral runs from the source to s.
    g = prefix(s * f_perp) / s
    G = integral(g**2)
    g_earth = integral(s / distance * f_perp)

    # Eq. (3.14). Moving the endpoint rotates the normal, giving -s*f_along.
    d_perp_g = prefix(s**2 * f_perp_perp - s * f_along) / s**2
    d_perp_G = 2 * prefix(s * g * d_perp_g) / s
    J = integral(f * g**2 + g * d_perp_G)

    # Eq. (3.11). Spherical gravity: dPhi/dr = (G/c^2) M(<r)/r^2.
    enclosed_mass = TOTAL_HALO_MASS * gammainc(3 / ETA, power)
    phi_perp = G_OVER_C2 * enclosed_mass * normal_offset / radius**3
    gravity = integral(s / distance * phi_perp)
    return integral(f), G, gravity, g_earth, J
