"""The complex error function as RooFit computes it: ``RooHeterogeneousMath``'s Faddeeva function.

A decay convolved with a Gaussian resolution is, in closed form, the
Faddeeva function ``w(z) = exp(-z^2) erfc(-iz)`` of a complex argument made
of the decay's lifetime and frequency and the resolution's width. RooFit
computes it with Manuel Schiller's approximation - a Fourier sum, a
continued fraction far from the origin and Taylor series near the poles of
the sum - and so does this module, operation for operation and on NumPy
arrays, with the C library's ``exp``, ``cos`` and ``sin`` that ROOT calls
(:mod:`xrdroot.random.libm`), so that a convolution here has ROOT's value to
the last bit - ROOT's on the same C library, since two libraries' ``cos``
can differ in the last place, and a sum that cancels can make that several.

:func:`eval_cerf` is ``evalCerf``, ``exp(-u^2) w(swt c + i(u+c))``, which is
what ``RooGaussModel`` asks for; along the imaginary axis it is a real
``exp * erfc``, and where the argument is far below the real axis it is
``evalCerfApprox``, which cancels the divergence by hand.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from pyroofit._random import libm

from . import mathsfuncs as mf

__all__ = ["eval_cerf", "eval_cerf_approx", "faddeeva", "faddeeva_fast"]

#: ``npi11``: ``n pi`` for the eleven terms of the fast Fourier sum.
NPI = np.array(
    [
        0.00000000000000000e00,
        3.14159265358979324e00,
        6.28318530717958648e00,
        9.42477796076937972e00,
        1.25663706143591730e01,
        1.57079632679489662e01,
        1.88495559215387594e01,
        2.19911485751285527e01,
        2.51327412287183459e01,
        2.82743338823081391e01,
        3.14159265358979324e01,
    ]
)
#: ``a11``: the Fourier coefficients' prefactors.
A = np.array(
    [
        4.43113462726379007e-01,
        3.79788034073635143e-01,
        2.39122407410867584e-01,
        1.10599187402169792e-01,
        3.75782250080904725e-02,
        9.37936104296856288e-03,
        1.71974046186334976e-03,
        2.31635559000523461e-04,
        2.29192401420125452e-05,
        1.66589592139340077e-06,
        8.89504561311882155e-08,
    ]
)
#: ``taylorarr11``: per pole, three complex Taylor coefficients, the highest order first.
TAYLOR = np.array(
    [
        -1.00000000000000000e00,
        0.00000000000000000e00,
        0.00000000000000000e-01,
        1.12837916709551257e00,
        1.00000000000000000e00,
        0.00000000000000000e00,
        -5.92741768247463996e-01,
        -7.19914991991294310e-01,
        -6.73156763521649944e-01,
        8.14025039279059577e-01,
        8.57089811121701143e-01,
        4.00248106586639754e-01,
        1.26114512111568737e-01,
        -7.46519337025968199e-01,
        -8.47666863706379907e-01,
        1.89347715957263646e-01,
        5.39641485816297176e-01,
        5.97805988669631615e-01,
        4.43238482668529408e-01,
        -3.03563167310638372e-01,
        -5.88095866853990048e-01,
        -2.32638360700858412e-01,
        2.49595637924601714e-01,
        5.77633779156009340e-01,
        3.33690792296469441e-01,
        3.97048587678703930e-02,
        -2.66422678503135697e-01,
        -3.18469797424381480e-01,
        8.48049724711137773e-02,
        4.60546329221462864e-01,
        1.42043544696751869e-01,
        1.24094227867032671e-01,
        -8.31224229982140323e-02,
        -2.40766729258442100e-01,
        2.11669512031059302e-02,
        3.48650139549945097e-01,
        3.92113167048952835e-02,
        9.03306084789976219e-02,
        -1.82889636251263500e-02,
        -1.53816215444915245e-01,
        3.88103861995563741e-03,
        2.72090310854550347e-01,
        7.37741897722738503e-03,
        5.04625223970221539e-02,
        -2.87394336989990770e-03,
        -9.96122819257496929e-02,
        5.22745478269428248e-04,
        2.23361039070072101e-01,
        9.69251586187208358e-04,
        2.83055679874589732e-02,
        -3.24986363596307374e-04,
        -6.97056268370209313e-02,
        5.17231862038123061e-05,
        1.90681117197597520e-01,
        9.01625563468897100e-05,
        1.74961124275657019e-02,
        -2.65745127697337342e-05,
        -5.22070356354932341e-02,
        3.75952450449939411e-06,
        1.67018782142871146e-01,
        5.99057675687392260e-06,
        1.17993805017130890e-02,
        -1.57660578509526722e-06,
        -4.09165023743669707e-02,
        2.00739683204152177e-07,
        1.48879348585662670e-01,
    ]
).reshape(11, 3, 2)
#: ``npi24``: ``n pi`` for the twenty-four terms of the default Fourier sum.
NPI24 = np.array(
    [
        0.00000000000000000e00,
        3.14159265358979312e00,
        6.28318530717958623e00,
        9.42477796076937935e00,
        1.25663706143591725e01,
        1.57079632679489656e01,
        1.88495559215387587e01,
        2.19911485751285518e01,
        2.51327412287183449e01,
        2.82743338823081380e01,
        3.14159265358979312e01,
        3.45575191894877278e01,
        3.76991118430775174e01,
        4.08407044966673141e01,
        4.39822971502571036e01,
        4.71238898038469003e01,
        5.02654824574366899e01,
        5.34070751110264865e01,
        5.65486677646162761e01,
        5.96902604182060728e01,
        6.28318530717958623e01,
        6.59734457253856590e01,
        6.91150383789754557e01,
        7.22566310325652381e01,
    ]
)
#: ``a24``: the default Fourier coefficients' prefactors.
A24 = np.array(
    [
        2.95408975150919351e-01,
        2.75840233292177106e-01,
        2.24573955224615873e-01,
        1.59414938273911733e-01,
        9.86657664154541869e-02,
        5.32441407876394143e-02,
        2.50521500053936495e-02,
        1.02774656705395366e-02,
        3.67616433284484716e-03,
        1.14649364124223309e-03,
        3.11757015046197595e-04,
        7.39143342960301455e-05,
        1.52794934280083630e-05,
        2.75395660822107089e-06,
        4.32785878190124515e-07,
        5.93003040874588113e-08,
        7.08449030774820400e-09,
        7.37952063581678089e-10,
        6.70217160600200704e-11,
        5.30726516347079005e-12,
        3.66432411346763929e-13,
        2.20589494494103148e-14,
        1.15782686262855878e-15,
        5.29871142946730499e-17,
    ]
)
#: ``taylorarr24``: per pole, six complex Taylor coefficients, the highest order first.
TAYLOR24 = np.array(
    [
        0.00000000000000000e00,
        3.00901111225470030e-01,
        5.00000000000000000e-01,
        0.00000000000000000e00,
        0.00000000000000000e00,
        -7.52252778063675076e-01,
        -1.00000000000000000e00,
        0.00000000000000000e00,
        0.00000000000000000e00,
        1.12837916709551256e00,
        1.00000000000000000e00,
        0.00000000000000000e00,
        -2.22423508493755306e-01,
        1.87966717746229722e-01,
        3.41805419240637620e-01,
        3.42752593807919281e-01,
        4.66574321730757746e-01,
        -5.59649213591058126e-01,
        -8.05759710273191043e-01,
        -5.38989366115424140e-01,
        -4.88914083733395177e-01,
        9.80580906465856827e-01,
        9.33757118080975945e-01,
        2.82273885115127743e-01,
        -2.60522586513312893e-01,
        -4.26259455096092768e-02,
        1.36549702008863347e-03,
        4.39243227763478850e-01,
        6.50591493715480751e-01,
        -1.23422352472779051e-01,
        -3.43379903564271338e-01,
        -8.13862662890748934e-01,
        -7.96093943501906653e-01,
        6.11271022503935724e-01,
        7.60213717643090980e-01,
        4.93801903948967946e-01,
        -1.18249853727020182e-01,
        -1.90471659765411389e-01,
        -2.59044664869706842e-01,
        2.69333898502391977e-01,
        4.99077838344125724e-01,
        2.64644800189074991e-01,
        1.26114512111568738e-01,
        -7.46519337025968177e-01,
        -8.47666863706379892e-01,
        1.89347715957263657e-01,
        5.39641485816297228e-01,
        5.97805988669631638e-01,
        4.94825297066481470e-02,
        -1.71428212158876186e-01,
        -2.97766677111471589e-01,
        1.60773286596649669e-02,
        1.88114210832460688e-01,
        4.11734391195006488e-01,
        3.98540613293909829e-01,
        -4.63321903522162737e-01,
        -6.99522070542463625e-01,
        -1.32412024008354584e-01,
        3.33997185986131762e-01,
        6.01983450812696774e-01,
        1.18367078448232327e-01,
        -6.09533063579086876e-02,
        -1.74762998833039002e-01,
        -1.39098099222000199e-01,
        -6.71534655984154516e-02,
        3.34462251996496707e-01,
        4.37429678577360037e-01,
        -1.59613865629038010e-01,
        -4.71863911886034659e-01,
        -2.92759316465055763e-01,
        1.80238737704018298e-01,
        5.42834914744283248e-01,
        8.87698096005701265e-02,
        2.84339354980994892e-02,
        -3.18943083830766430e-02,
        -1.53946887977045865e-01,
        -1.71825061547624863e-01,
        1.70734367410600357e-01,
        3.33690792296469418e-01,
        3.97048587678703949e-02,
        -2.66422678503135724e-01,
        -3.18469797424381473e-01,
        8.48049724711137792e-02,
        4.60546329221462880e-01,
        2.99767046276705092e-02,
        5.34659695701718216e-02,
        4.53131030251822595e-02,
        -9.37915401977138657e-02,
        -1.57982359988083770e-01,
        3.82170507060760750e-02,
        1.98891589845251709e-01,
        1.17546677047049353e-01,
        -1.27514335237079307e-01,
        -2.72741112680307096e-01,
        3.47906344595283745e-02,
        3.82277517244493215e-01,
        -7.35922494437203385e-03,
        3.72011290318534638e-02,
        5.66783220847204700e-02,
        -3.21015398169199467e-02,
        -1.00308737825172550e-01,
        -2.57695148077963510e-02,
        9.67294850588435312e-02,
        1.18174625238337508e-01,
        -5.21266530264988537e-02,
        -2.08850084114630852e-01,
        1.24443217440050984e-02,
        3.19239968065752278e-01,
        -1.66126772808035325e-02,
        1.46180329587665327e-02,
        3.85927576915247317e-02,
        1.18910471133003228e-03,
        -4.94003498320899834e-02,
        -3.93468443660139125e-02,
        3.92113167048952840e-02,
        9.03306084789976260e-02,
        -1.82889636251263484e-02,
        -1.53816215444915250e-01,
        3.88103861995563746e-03,
        2.72090310854550321e-01,
        -1.21245068916826879e-02,
        1.59080224420074480e-03,
        1.91116222508366032e-02,
        1.05879549199053308e-02,
        -1.97228428219695315e-02,
        -3.16962067712639392e-02,
        1.34110372628315159e-02,
        6.18045654429108804e-02,
        -5.52574921865441829e-03,
        -1.14259663804569450e-01,
        1.05534036292203497e-03,
        2.37326534898818275e-01,
        -5.96835002183177497e-03,
        -2.42594931567031210e-03,
        7.44753817476594224e-03,
        9.33450807578394340e-03,
        -6.52649522783026442e-03,
        -2.08165802069352028e-02,
        3.89988065678848654e-03,
        4.12784313451549159e-02,
        -1.44110721106127920e-03,
        -8.76484782997757478e-02,
        2.50210184908121317e-04,
        2.11131066219336638e-01,
        -2.24505212235034208e-03,
        -2.38114524227619464e-03,
        2.36375918970809342e-03,
        5.97324040603806287e-03,
        -1.81333819936645374e-03,
        -1.28126250720444045e-02,
        9.69251586187208332e-04,
        2.83055679874589725e-02,
        -3.24986363596307395e-04,
        -6.97056268370209314e-02,
        5.17231862038123035e-05,
        1.90681117197597533e-01,
        -6.76887607549779080e-04,
        -1.48589685249767055e-03,
        6.22548369472046927e-04,
        3.43871156746448697e-03,
        -4.26557147166379928e-04,
        -7.98854145009655382e-03,
        2.06644460919535526e-04,
        2.03107152586353215e-02,
        -6.34563929410856994e-05,
        -5.71425144910115840e-02,
        9.32252179140502411e-06,
        1.74167663785025822e-01,
        -1.67596437777156159e-04,
        -8.05384193869903230e-04,
        1.37627277777023797e-04,
        1.97652692602724072e-03,
        -8.54392244879459661e-05,
        -5.23088906415977196e-03,
        3.78965577556493490e-05,
        1.52191559129376333e-02,
        -1.07393019498185642e-05,
        -4.79347862153366305e-02,
        1.46503970628861799e-06,
        1.60471011683477688e-01,
        -3.45715760630978768e-05,
        -4.31089554210205511e-04,
        2.57350138106549750e-05,
        1.19449262097417520e-03,
        -1.46322227517372248e-05,
        -3.61303766799909391e-03,
        5.99057675687392269e-06,
        1.17993805017130894e-02,
        -1.57660578509526727e-06,
        -4.09165023743669684e-02,
        2.00739683204152170e-07,
        1.48879348585662680e-01,
        -5.99735188857573457e-06,
        -2.42949218855805041e-04,
        4.09249090936269712e-06,
        7.67400152727128150e-04,
        -2.14920611287648030e-06,
        -2.60710519575546237e-03,
        8.17591694958640928e-07,
        9.38581640137393057e-03,
        -2.00910914042737733e-07,
        -3.54045580123653822e-02,
        2.39819738182594504e-08,
        1.38916449405613707e-01,
        -8.80708505155966644e-07,
        -1.46479474515521499e-04,
        5.55693207391871913e-07,
        5.19165587844615467e-04,
        -2.71391142598826734e-07,
        -1.94439427580099565e-03,
        9.64641799864928426e-08,
        7.61536975207357993e-03,
        -2.22357616069432960e-08,
        -3.09762939485679067e-02,
        2.49806920458212564e-09,
        1.30247401712293209e-01,
        -1.10007111030476384e-07,
        -9.35886150886691790e-05,
        6.46244096997824350e-08,
        3.65267193418479053e-04,
        -2.95175785569292528e-08,
        -1.48730955943961077e-03,
        9.84949251974795531e-09,
        6.27824679148707154e-03,
        -2.13827217704781565e-09,
        -2.73545766571797952e-02,
        2.26877724435352188e-10,
        1.22627158810895268e-01,
        -1.17302439957657549e-08,
        -6.24890956722053375e-05,
        6.45231881609786151e-09,
        2.64799907072561563e-04,
        -2.76943921343331643e-09,
        -1.16094187847598377e-03,
        8.71074689656480761e-10,
        5.24514377390761233e-03,
        -1.78730768958639403e-10,
        -2.43489203319091525e-02,
        1.79658223341365992e-11,
        1.15870972518909890e-01,
        -1.07084502471985393e-09,
        -4.31515421260633342e-05,
        5.54152563270547882e-10,
        1.96606443937168352e-04,
        -2.24423474431542337e-10,
        -9.21550077887211042e-04,
        6.67734377376211531e-11,
        4.43201203646827017e-03,
        -1.29896907717633168e-11,
        -2.18236356404862761e-02,
        1.24042409733678521e-12,
        1.09836276968151847e-01,
        -8.38816525569060643e-11,
        -3.06091807093959787e-05,
        4.10033961556230815e-11,
        1.48895624771753501e-04,
        -1.57238128435253898e-11,
        -7.42073499862065688e-04,
        4.43938379112418823e-12,
        3.78197089773957404e-03,
        -8.21067867869285833e-13,
        -1.96793607299577226e-02,
        7.46725770201828693e-14,
        1.04410965521273061e-01,
        -5.64848922712870473e-12,
        -2.22021942382507703e-05,
        2.61729537775838594e-12,
        1.14683068921649989e-04,
        -9.53316139085394853e-13,
        -6.05021573565916950e-04,
        2.56116039498542230e-13,
        3.25530796858307207e-03,
        -4.51482829896525008e-14,
        -1.78416955716514287e-02,
        3.91940313268087119e-15,
        9.95054815464739978e-02,
        -3.27482357793897657e-13,
        -1.64138890390689868e-05,
        1.44278798346454526e-13,
        8.96362542918265352e-05,
        -5.00524303437266482e-14,
        -4.98699756861136173e-04,
        1.28274026095767206e-14,
        2.82359118537843946e-03,
        -2.16009593993917101e-15,
        -1.62538825704327504e-02,
        1.79368667683853709e-16,
        9.50473084594884166e-02,
    ]
).reshape(24, 6, 2)

#: The fast variant's numbers of terms - sum, Taylor series, continued fraction - and its ``tm``.
N, NTAYLOR, NCF, TM = 11, 3, 3, 8.0
#: ``9/1000000``: how close to a pole - squared - a point must be for its Taylor series to be used.
MAXNORM = 9.0 / 1000000.0
#: ``1/sqrt(pi)`` and ``2 sqrt(pi)`` as RooFit spells them.
ISQRTPI, TWOSQRTPI = 5.64189583547756287e-01, 3.54490770181103205e00

Array = Any


def _cexp(re: Array, im: Array) -> tuple[Array, Array]:
    """``cexp``: ``exp(re + i im)`` as its real and imaginary parts."""
    e = libm.exp(re)
    return e * libm.cos(im), e * libm.sin(im)


class _Family(NamedTuple):
    """One approximation's constants: its Fourier terms, poles and ``tm``."""

    npi: np.ndarray
    a: np.ndarray
    taylor: np.ndarray
    n: int
    ntaylor: int
    ncf: int
    tm: float


#: Manuel Schiller's fast approximation - eleven terms, three Taylor orders, three fraction steps.
_FAST = _Family(NPI, A, TAYLOR, N, NTAYLOR, NCF, TM)
#: The default (CERNLIB) approximation - twenty-four terms, six Taylor orders, nine fraction steps.
_SLOW = _Family(NPI24, A24, TAYLOR24, 24, 6, 9, 12.0)


def _taylor(zre: Array, zim: Array, fam: _Family) -> tuple[Array, Array, Array]:
    """Where a point is close to a pole of the sum: that pole's Taylor series, and where that is."""
    zim2 = zim * zim
    dnsing = fam.tm * zre / fam.npi[1]
    near = (zim2 < MAXNORM) & (dnsing * dnsing < (fam.n - 0.5) * (fam.n - 0.5))
    nsing = np.where(near, np.abs(dnsing) + 0.5, 0.0).astype(np.int64)
    zmnpire = np.abs(zre) - fam.npi[nsing]
    near &= zmnpire * zmnpire + zim2 < MAXNORM
    coeffs = fam.taylor[nsing]
    sumre, sumim = coeffs[..., 0, 0], coeffs[..., 0, 1]
    for i in range(1, fam.ntaylor):
        re = sumre * zmnpire - sumim * zim
        im = sumim * zmnpire + sumre * zim
        sumre, sumim = re + coeffs[..., i, 0], im + coeffs[..., i, 1]
    return near, sumre, np.where(zre < 0.0, -sumim, sumim)


def _fraction_steps(z2re: Array, z2im: Array, ncf: int) -> tuple[Array, Array, Array]:
    """The continued fraction's ``ncf`` steps, from the innermost out."""
    cfre, cfim, cfnorm = np.ones_like(z2re), np.zeros_like(z2re), np.ones_like(z2re)
    for k in range(ncf, 0, -1):
        cfre = +(k / 2.0) * cfre / cfnorm
        cfim = -(k / 2.0) * cfim / cfnorm
        if k & 1:
            cfre, cfim = cfre - z2re, cfim - z2im
        else:
            cfre = cfre + 1.0
        cfnorm = cfre * cfre + cfim * cfim
    return cfre, cfim, cfnorm


def _continued_fraction(zre: Array, zim: Array, negimz: Array, ncf: int) -> tuple[Array, Array]:
    """``w(z)`` far from the origin, for ``Im z >= 0`` - flipped back if ``z`` was below."""
    z2re, z2im = (zre + zim) * (zre - zim), 2.0 * zre * zim
    cfre, cfim, cfnorm = _fraction_steps(z2re, z2im, ncf)
    sumre = (zim * cfre - zre * cfim) * ISQRTPI / cfnorm
    sumim = -(zre * cfre + zim * cfim) * ISQRTPI / cfnorm
    ez2re, ez2im = _cexp(-z2re, -z2im)
    return (
        np.where(negimz, 2.0 * ez2re - sumre, sumre),
        np.where(negimz, 2.0 * ez2im - sumim, sumim),
    )


def _numerators(tmzre: Array, tmzim: Array) -> tuple[Array, ...]:
    """``1 -/+ exp(i tm z)``, and each times ``tm z``: the numerators of the Fourier sum's terms."""
    eitmzre, eitmzim = _cexp(-tmzim, tmzre)
    n = (1.0 - eitmzre, -eitmzim, 1.0 + eitmzre, +eitmzim)
    return (
        *n,
        tmzre * n[0] - tmzim * n[1],
        tmzre * n[1] + tmzim * n[0],
        tmzre * n[2] - tmzim * n[3],
        tmzre * n[3] + tmzim * n[2],
    )


def _fourier_term(
    i: int,
    numer: tuple[Array, ...],
    tmzre: Array,
    imtmz2: Array,
    reimtmzm2: Array,
    reimtmzm22: Array,
    fam: _Family,
) -> tuple[Array, Array]:
    """The ``i``-th term of the Fourier sum, real and imaginary parts, as the sum takes it away."""
    j = 4 + ((i << 1) & 2)
    wk = imtmz2 + (fam.npi[i] + tmzre) * (fam.npi[i] - tmzre)
    f = 2.0 * fam.tm * fam.a[i] / (wk * wk + reimtmzm22)
    return f * (numer[j] * wk + numer[j + 1] * reimtmzm2), f * (
        numer[j + 1] * wk - numer[j] * reimtmzm2
    )


def _fourier_terms(zre: Array, zim: Array, znorm: Array, fam: _Family) -> tuple[Array, Array]:
    """The Fourier sum's real and imaginary parts, before they are turned into ``w(z)``."""
    tmzre, tmzim = fam.tm * zre, fam.tm * zim
    numer = _numerators(tmzre, tmzim)
    reimtmzm2 = -2.0 * tmzre * tmzim
    shared = (tmzre, tmzim * tmzim, reimtmzm2, reimtmzm2 * reimtmzm2)
    sumre = (-fam.a[0] / znorm) * (numer[0] * zre + numer[1] * zim)
    sumim = (-fam.a[0] / znorm) * (numer[1] * zre - numer[0] * zim)
    for i in range(fam.n):
        re, im = _fourier_term(i, numer, *shared, fam)
        sumre, sumim = sumre - re, sumim - im
    return sumre, sumim


def _fourier(
    zre: Array, zim: Array, znorm: Array, negimz: Array, fam: _Family
) -> tuple[Array, Array]:
    """``w(z)`` from the Fourier sum, for ``Im z >= 0`` - flipped back if ``z`` was below."""
    sumre, sumim = _fourier_terms(zre, zim, znorm, fam)
    ez2re, ez2im = _cexp(-(zre + zim) * (zre - zim), -2.0 * zre * zim)
    return (
        np.where(negimz, 2.0 * ez2re + sumim / TWOSQRTPI, -sumim / TWOSQRTPI),
        np.where(negimz, 2.0 * ez2im - sumre / TWOSQRTPI, sumre / TWOSQRTPI),
    )


def _faddeeva(z: Array, fam: _Family) -> Array:
    """``faddeeva_smabmq_impl`` for one family of constants, operation for operation."""
    z = np.asarray(z, dtype=np.complex128)
    zre, zim = np.real(z).astype(np.float64), np.imag(z).astype(np.float64)
    with np.errstate(all="ignore"):
        near, tre, tim = _taylor(zre, zim, fam)
        negimz = zim < 0.0
        fre, fim = np.where(negimz, -zre, zre), np.abs(zim)
        znorm = fre * fre + zim * zim
        cre, cim = _continued_fraction(fre, fim, negimz, fam.ncf)
        sre, sim = _fourier(fre, fim, znorm, negimz, fam)
    far = znorm > fam.tm * fam.tm
    re = np.where(near, tre, np.where(far, cre, sre))
    im = np.where(near, tim, np.where(far, cim, sim))
    found = _complex(re, im)
    return found if found.ndim else complex(found)


def faddeeva_fast(z: Array) -> Array:
    """``RooHeterogeneousMath::faddeeva_fast``: ``w(z)``, to about 1e-13, for complex ``z``."""
    return _faddeeva(z, _FAST)


def faddeeva(z: Array) -> Array:
    """``RooHeterogeneousMath::faddeeva``: ``w(z)`` by the default twenty-four-term sum."""
    return _faddeeva(z, _SLOW)


def _complex(re: Array, im: Array) -> Array:
    """The complex numbers of parts ``re`` and ``im``, put together without any arithmetic."""
    re, im = np.broadcast_arrays(np.asarray(re, dtype=np.float64), np.asarray(im, dtype=np.float64))
    found = np.empty(re.shape, dtype=np.complex128)
    found.real, found.imag = re, im
    return found


def _cdiv(a: Array, b: Array, c: Array, d: Array) -> tuple[Array, Array]:
    """``(a + ib) / (c + id)`` as libc++ divides: the divisor scaled by a power of two first."""
    biggest = np.maximum(np.abs(c), np.abs(d))
    exponent = np.frexp(biggest)[1] - 1
    scale = np.where(np.isfinite(biggest) & (biggest != 0), exponent, 0).astype(np.int64)
    c, d = np.ldexp(c, -scale), np.ldexp(d, -scale)
    denom = c * c + d * d
    return np.ldexp((a * c + b * d) / denom, -scale), np.ldexp((b * c - a * d) / denom, -scale)


def eval_cerf_approx(swt: Array, u: Array, c: Array) -> Array:
    """``evalCerfApprox``: ``erf(z) ~ exp(-z^2)/(sqrt(pi) z)``, which cancels ``exp(y^2)`` by hand.

    Every complex operation is spelt out as libc++ performs it - ``exp`` as
    ``exp(re) (cos, sin)``, division with its power-of-two scaling - so the
    result is ROOT's to the bit.
    """
    swt, u, c = (np.asarray(one, dtype=np.float64) for one in (swt, u, c))
    rootpi = math.sqrt(math.atan2(0.0, -1.0))
    zre, zim = swt * c, u + c
    zsqre, zsqim = (zre + zim) * (zre - zim), 2.0 * zre * zim
    evre, evim = _cexp(-zsqre - u * u, -zsqim)
    e2re, e2im = _cexp(zsqre, zsqim)
    mre, mim = _cdiv(-e2re, -e2im, (u + c) * rootpi, (-zre) * rootpi)
    tre = mre + 1.0
    found = _complex(2.0 * (evre * tre - evim * mim), 2.0 * (evre * mim + evim * tre))
    return found if found.ndim else complex(found)


def eval_cerf(swt: Array, u: Array, c: Array) -> Array:
    """``evalCerf``: ``exp(-u^2) w(swt c + i(u + c))``, with its numerically safe forms."""
    swt, u, c = np.broadcast_arrays(*(np.asarray(one, dtype=np.float64) for one in (swt, u, c)))
    z = u + c
    found = np.zeros(z.shape, dtype=np.complex128)
    safe = z > -4.0
    axis, general = safe & (swt == 0.0), safe & (swt != 0.0)
    with np.errstate(all="ignore"):
        if axis.any():
            found[axis] = libm.exp(c[axis] * (c[axis] + 2.0 * u[axis])) * mf.erfc(z[axis])
        if general.any():
            w = np.atleast_1d(faddeeva_fast(_complex(swt[general] * c[general], z[general])))
            scale = libm.exp(-u[general] * u[general])
            found[general] = _complex(scale * w.real, scale * w.imag)
        if not safe.all():
            found[~safe] = eval_cerf_approx(swt[~safe], u[~safe], c[~safe])
    return found if found.ndim else complex(found)
