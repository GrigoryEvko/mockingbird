"""The Newton-Schulz schedules and the constants of the Mockingbird step, no Triton.

The kernels (``mockingbird.kernels._ns16_schedule``) and the torch path
(``mockingbird.functional``) read the schedules from this module. Thus the two paths
have one source, and ``import mockingbird.functional`` needs no Triton.

The certified schedules. A search over the coefficients of each step designed them
for the robust scaling: the S4 norm, the fp16 body and the fp8 split storage of X in
each step. A certificate bounds each output
singular value for each finite input, under a measured model of the rounding errors.
The safety factor s is the multiple of those errors that the certificate absorbs. The
class S4 has s >= 4 for a short side m <= 2048 and s >= 3.3 at m = 7168, a band error
of at most 1.02e-3 on [0.004, 1/1.0125], and an overshoot of at most 1.00102. The lift
edge is the least normalized singular value that gets an output of 0.99 or more. The
loss is 1 − gain / largest lift on 1 024 rows of DeepSeek-V3 gradients at the short
sides 7168 / 2048 / 1536:

==============  =====  ===========  =========  ==================  ========
Schedule        Steps  s            Lift edge  Loss (%)            NS time
==============  =====  ===========  =========  ==================  ========
CERT6_ROBUST    6      4.29 / 3.57  1.18e-3    0.83 / 0.25 / 1.18  1
CERT7_ROBUST    7      4.15 / 4.14  5.02e-4    0.13 / 0.01 / 0.23  1.16
==============  =====  ===========  =========  ==================  ========

The certificate assumes the split in each step. Thus a kernel plan with fewer residual
steps (``mockingbird.kernels._ns16_tiles.split_flags``) has measured errors only.

Public names: :data:`CERT6_ROBUST`, :data:`CERT7_ROBUST`, :data:`CERTIFIED`,
:data:`ORTHO_MARGIN`, :data:`ORTHO_EPS`, :data:`MUON_SCALE`, :data:`NORMUON_FLOOR`,
``Schedule``.
"""

from __future__ import annotations

__all__ = [
    "CERT6_ROBUST",
    "CERT7_ROBUST",
    "CERTIFIED",
    "MUON_SCALE",
    "NORMUON_FLOOR",
    "ORTHO_EPS",
    "ORTHO_MARGIN",
]

#: The (a, b, c) of each step: X ← a·X + (b·A + c·A A)·X with A = X Xᵀ.
Schedule = tuple[tuple[float, float, float], ...]

#: The certified 6-step schedule of the class S4, the production schedule. s = 4.29
#: (3.57 at a short side of 7168), band error 9.69e-4, lift edge 1.18e-3, gain after
#: step 1 194, κ 39.2, overshoot 1.00097.
CERT6_ROBUST: Schedule = (
    (7.713836073304445, -18.109203234304683, 11.759928808987265),
    (4.029349049448734, -2.4637524419210606, 0.3865342951444445),
    (3.556790587371959, -2.160580051276173, 0.33647189659207244),
    (3.173214415783281, -2.2765431684502397, 0.44970147658080745),
    (2.2844073865321888, -1.6275101526617093, 0.40523811687249006),
    (1.8684713274709053, -1.224920369917123, 0.35674055037137486),
)

#: The certified 7-step schedule of the class S4, 1.16 times the NS time of
#: CERT6_ROBUST. s = 4.15 (4.14 at a short side of 7168), band error 8.2e-6, lift edge
#: 5.02e-4, gain after step 1 475, κ 36.8, overshoot 1.000008.
CERT7_ROBUST: Schedule = (
    (7.986680462622052, -20.251095346319797, 14.676220699028363),
    (3.344618014864079, -1.540511686103452, 0.18220221483900878),
    (3.8629511851403593, -2.603742446933497, 0.45518263648502527),
    (3.849983457100523, -2.672825294193377, 0.5005569221457886),
    (2.525248473758981, -1.5526898063293293, 0.28521648487179274),
    (2.068376659326642, -1.4534949843582121, 0.4146836884265273),
    (1.8292270759381286, -1.1601877686883373, 0.3309486939107844),
)

#: The certified schedules by name: the values of ``Mockingbird(ns_schedule=...)``.
CERTIFIED: dict[str, Schedule] = {"cert6": CERT6_ROBUST, "cert7": CERT7_ROBUST}

#: The margin and the epsilon of the input normalization: X0 = G / (N·margin + eps).
ORTHO_MARGIN = 1.0125
ORTHO_EPS = 1e-7
#: The Muon scale of the update: U = 0.2·sqrt(max(rows, cols))·NorMuon(F).
MUON_SCALE = 0.2
#: The floor of the NorMuon state and of the norm of the scaled update.
NORMUON_FLOOR = 1e-10
