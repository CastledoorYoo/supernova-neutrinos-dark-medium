"""Reproduce Figures 2, 3 and 4 of Propagation of supernova neutrinos in a dark medium."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LogNorm, SymLogNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D, Bbox

from halo import EARTH_RADIUS, compute_maps, sn1987a_position

plt.switch_backend("Agg")
OUTPUT = Path(__file__).resolve().parent / "figures"
SN_1987A = sn1987a_position()

BLUE = '#235c8c'
BACKGROUND = '#edf0f2'
TEXT_SIZE, LABEL_SIZE = 22, 24
# Match the printed sizes of Figs. 2 and 3 when Fig. 4 spans 80% of the text width.
CHARGE_FONT_SCALE = 1.18
CHARGE_TEXT_SIZE = TEXT_SIZE * CHARGE_FONT_SCALE
CHARGE_LABEL_SIZE = LABEL_SIZE * CHARGE_FONT_SCALE


def apply_style():
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'font.size': TEXT_SIZE, 'axes.labelsize': LABEL_SIZE,
        'xtick.labelsize': TEXT_SIZE, 'ytick.labelsize': TEXT_SIZE,
        'axes.linewidth': 1., 'axes.edgecolor': '#25292d',
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'lines.linewidth': 2., 'pdf.fonttype': 42,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.formatter.use_mathtext': True,
    })


def palette(signed=False):
    if signed:
        colors = [BLUE, '#9ec3d6', '#ffffff', '#efa573', '#c85040']
        cmap = LinearSegmentedColormap.from_list('signed', colors, N=513)
    else:
        colors = ['#fff5df', '#f8d5ad', '#efa573', '#dc7351', '#c85040']
        cmap = LinearSegmentedColormap.from_list('positive', colors)
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    cmap.set_bad(BACKGROUND)
    return cmap


def number_math(value):
    """Write small contour labels as powers of ten."""
    if value == 0 or abs(value) > 0.01:
        return f'{value:g}'
    mantissa, exponent = f'{value:.0e}'.split('e')
    power = rf'10^{{{int(exponent)}}}'
    if mantissa in ('1', '-1'):
        return ('-' if value < 0 else '') + power
    return mantissa + r'\times' + power


def number(value, pos=None):
    return f'${number_math(value)}$'


def galaxy(ax, charge=False, timing=False):
    """Add reference circles, the Galactic center and Earth to a panel."""
    text_size = CHARGE_TEXT_SIZE if charge else TEXT_SIZE
    theta = np.linspace(-np.pi, np.pi, 1441)
    for radius in [10, 20, 30, 40, 50]:
        ax.plot(radius * np.cos(theta), radius * np.sin(theta),
                ls=(0, (3, 5)), lw=.6 if charge else .55,
                c='#64717a' if charge else '#58616a', alpha=.38,
                zorder=2 if charge else 1)
    ax.plot(60 * np.cos(theta), 60 * np.sin(theta), color='#25292d', lw=1., zorder=4)
    ax.plot(0, 0, marker='P', linestyle='None', mec='black', mfc='white',
            ms=12, mew=1.1, zorder=7)
    ax.plot(EARTH_RADIUS, 0, 'o', mec='black', mfc='white', ms=9 if charge else 8, zorder=7)
    gc_offset = (-14, 13) if timing else (-9, 17)
    if charge:
        gc_offset = (-29, 24)
    ax.annotate('GC', (0, 0), xytext=gc_offset, textcoords='offset points',
                ha='right', fontsize=text_size, zorder=8)
    ax.annotate('Earth', (EARTH_RADIUS, 0), xytext=(10, 0), textcoords='offset points',
                fontsize=text_size, va='center', zorder=8)
    ax.set(xlim=(-60, 60), ylim=(-5, 60), xticks=[-60, -30, 0, 30, 60],
           yticks=[0, 20, 40, 60],
           xlabel=r'$x_{\rm SN}\ [\mathrm{kpc}]$',
           ylabel=r'$y_{\rm SN}\ [\mathrm{kpc}]$', aspect='equal')
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(direction='in', labelsize=text_size)


def save(fig, stem, bounds=None):
    path = OUTPUT / (stem + ".pdf")
    fig.savefig(path, dpi=600, bbox_inches=bounds)
    plt.close(fig)
    print(f"Saved {path.name}", flush=True)


def response_pair(data, kind):
    """Figures 2 and 3. Each panel gives the field, range, ticks, contours and labels."""
    x, y = data["x"], data["y"]
    panels = {
        'timing': [
            ('T_mu_ms', (.1, 3.), [.1, .3, 1., 3.], [.3, 1., 3.],
             r'T_\mu', r'\mathrm{ms}', [(28., 20.), (-5., 28.)]),
            ('T_V_ms', (.01, 110.), [.01, .1, 1., 10., 100.], [1., 10., 100.],
             r'T_V', r'\mathrm{ms}', [(29., 25.), (3., 35.)])],
        'angular': [
            ('a0_arcsec', (1e-18, 1e-16), [1e-18, 1e-17, 1e-16], [1e-17, 3e-17],
             r'a_0', r'\mathrm{arcsec}', [(41., 10.), (27., 26.)]),
            ('a_med_arcsec', (.001, .12), [.001, .01, .1], [.01, .03, .1],
             r'a_{\mathrm{med}}', r'\mathrm{arcsec}', [(27., 29.), (5., 24.), (-39., 18.)])],
    }
    fig = plt.figure(figsize=(14., 3.35))
    for index, (key, limits, ticks, contours, parameter, unit, label_points) in enumerate(panels[kind]):
        ax = fig.add_axes([0.064 + 0.50 * index, 0.235, 0.295, 0.70])
        ax.set_rasterization_zorder(0)
        raw = np.ma.masked_invalid(data[key])
        lo, hi = limits
        data_min, data_max = raw.min(), raw.max()
        present = [level for level in contours if data_min < level < data_max]
        colored = np.ma.where(raw <= 0., lo / 2, raw)
        extend = 'both' if data_max > hi else 'min'
        filled = ax.contourf(x, y, colored, levels=np.geomspace(lo, hi, 97),
                             norm=LogNorm(lo, hi), cmap=palette(), extend=extend,
                             zorder=-2, antialiased=False, corner_mask=True)
        lines = ax.contour(x, y, raw, levels=present, colors='black',
                           linewidths=.95, zorder=3)
        ax.clabel(lines, present, inline=True, inline_spacing=5, fmt=number,
                  fontsize=TEXT_SIZE, manual=label_points)
        galaxy(ax, timing=(kind == 'timing'))
        ax.scatter(*SN_1987A, marker='*', s=220, ec='black', fc=BLUE, zorder=9)
        if index == 0:
            ax.annotate('SN\n1987A', SN_1987A, xytext=(9., 40.), textcoords='data',
                        ha='center', va='center', fontsize=20, linespacing=.9, zorder=10)
        box = ax.get_position()
        cax = fig.add_axes([box.x1+.010, box.y0, .012, box.height])
        bar = fig.colorbar(filled, cax=cax, extendrect=True, extendfrac=.026)
        bar.set_ticks(ticks)
        labels = []
        for tick in ticks:
            prefix = r'\leq ' if tick == lo else ''
            value = f'{tick:g}' if kind == 'timing' else number_math(tick)
            labels.append(f'${prefix}{value}$')
        bar.set_ticklabels(labels)
        bar.ax.tick_params(labelsize=TEXT_SIZE, direction='in', width=.8)
        bar.ax.minorticks_off()
        bar.set_label(rf'${parameter}\ [{unit}]$', fontsize=LABEL_SIZE, labelpad=7)
    save(fig, f"propagation_{kind}_response")


def label_charge_contours(ax, x, y, field):
    # Stagger the labels on the wider part of the contours, away from the GC.
    anchors = [(-48., 5.394), (-40.5, 7.486), (-52., 11.165),
               (1.3255767687327304, 28.3),
               (-12.75596877543764, 42.8), (-15.7, 25.4641385569588),
               (-36., 27.89910038216344)]
    levels = [-.3, -.1, -.03, -.01, -.003, .003, .01, .03, .1, .3]
    lines = ax.contour(x, y, field, levels=levels, colors='black', linewidths=.75,
                       linestyles='solid', zorder=4)
    labels = ax.clabel(lines, manual=anchors, fmt=number, fontsize=CHARGE_TEXT_SIZE,
                       inline=True, inline_spacing=5)
    # Exclude the radial row, where the delay vanishes, to trace the curve separating the two signs.
    zero = ax.contour(x, y, np.ma.masked_where(y == 0, np.ma.masked_invalid(field)),
                      levels=[0], colors='black', linewidths=1.25, zorder=5)
    zero_labels = ax.clabel(zero, levels=[0], manual=[(-26., 6.389)],
                            fmt=lambda value: '0', fontsize=CHARGE_TEXT_SIZE, inline=True)
    for label in [*labels, *zero_labels]:
        label.set_path_effects([pe.withStroke(linewidth=1.5, foreground='white')])

    # Inline labels interrupt their own contour. At the sign change, also
    # clear neighboring strokes under the text, leaving the color field intact.
    renderer = ax.figure.canvas.get_renderer()
    rect = MplPath.unit_rectangle()
    paths = [rect]
    for label in [*labels, *zero_labels]:
        text = label.get_text()
        if text not in (number(.1), number(.03), '0'):
            continue
        w, h, _ = renderer.get_text_width_height_descent(
            text, label.get_fontproperties(), ismath=text.startswith('$'))
        pad = renderer.points_to_pixels(2.4)
        center = ax.transData.transform(label.get_position())
        # Reverse the winding of the label rectangles to make holes in the clip.
        box = (Affine2D().translate(-.5, -.5).scale(-(w + 2*pad), h + 2*pad)
               .rotate_deg(label.get_rotation()).translate(*center))
        paths.append(rect.transformed(box + ax.transAxes.inverted()))
    clip = MplPath.make_compound_path(*paths)
    for contours in (lines, zero):
        contours.set_clip_path(clip, ax.transAxes)


def charge_map(data):
    """Figure 4. Use a linear scale within 1 ns of zero and logarithmic tails."""
    x, y = np.meshgrid(data["x"], data["y4"])
    field = data["delta_t_us"]
    fig, ax = plt.subplots(figsize=(14., 8.2))
    fig.subplots_adjust(left=.098, right=.794, bottom=.181, top=.883)
    norm = SymLogNorm(linthresh=.001, linscale=.7, vmin=-.5, vmax=.5, base=10)
    dx = data["x"][1] - data["x"][0]
    dy = data["y4"][1] - data["y4"][0]
    drawing = ax.imshow(np.ma.masked_invalid(field), origin='lower',
                        extent=[-60-dx/2, 60+dx/2, -5-dy/2, 60+dy/2],
                        cmap=palette(signed=True), norm=norm, interpolation='bilinear',
                        resample=True, rasterized=True, zorder=1)
    label_charge_contours(ax, x, y, field)
    galaxy(ax, charge=True)
    ax.xaxis.label.set_size(CHARGE_LABEL_SIZE)
    ax.yaxis.label.set_size(CHARGE_LABEL_SIZE)
    ax.scatter(*SN_1987A, marker='*', s=240, c=BLUE, edgecolors='black', linewidths=.8, zorder=9)
    ax.annotate('SN 1987A', SN_1987A, xytext=(10, 0), textcoords='offset points',
                fontsize=20*CHARGE_FONT_SCALE, ha='left', va='center', zorder=10,
                path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
    box = ax.get_position()
    cax = fig.add_axes([box.x1+.016, box.y0, .018, box.height])
    bar = fig.colorbar(drawing, cax=cax)
    bar.ax.tick_params(labelsize=CHARGE_TEXT_SIZE)
    bar.set_ticks([-.5, -.1, -.01, -.001, 0, .001, .01, .1, .5])
    bar.ax.yaxis.set_major_formatter(FuncFormatter(number))
    bar.set_label(r'$\delta t_{\nu\bar\nu}\ [\mu\mathrm{s}]$', fontsize=CHARGE_LABEL_SIZE, labelpad=8)
    bar.minorticks_off()
    bounds = Bbox.from_extents(14.*.02666666666666667, 8.2*.10466439135381114,
                              14.*(1-.05366666666666667), 8.2*(1-.122))
    save(fig, 'charge_timing_delta_t', bounds)


def main():
    OUTPUT.mkdir(exist_ok=True)
    x, y = SN_1987A
    print(f"SN 1987A at (x, y) = ({x:.6f}, {y:.6f}) kpc", flush=True)
    data = compute_maps()
    apply_style()
    response_pair(data, "timing")
    response_pair(data, "angular")
    charge_map(data)


if __name__ == "__main__":
    main()
