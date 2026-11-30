"""
Ensemble/committee reweighting of MD trajectories, via either the linear
(cumulant-expansion) approximation of Eq. 24 (default) or the exact
importance-sampling reweighting of Eq. 22, from:

    Imbalzano, Zhuang, Kapil, Rossi, Kovacs, Jinnouchi, Ceriotti,
    "Uncertainty estimation for molecular dynamics and sampling",
    J. Chem. Phys. 154, 074102 (2021). https://doi.org/10.1063/5.0036522
    (arXiv:2011.08828)

Notation from the paper (Sec. II.C, "On-the-fly uncertainty of
thermodynamic averages"):

    Vbar(q)        reference/baseline potential that actually drove the
                   trajectory (e.g. the committee-mean potential, or
                   whatever baseline you ran the MD with)
    V^(i)(q)       potential energy of committee/LLPR member i at
                   configuration q
    h^(i)(q)       V^(i)(q) - Vbar(q)
    a(q)           any observable of interest

    Eq. 22 (exact importance-sampling reweighting):
        <a>_{V^(i)} = <w^(i) a>_Vbar / <w^(i)>_Vbar ,
        w^(i)(q) = exp[-beta * h^(i)(q)]

    Eq. 24 (linear / first-order cumulant-expansion approximation):
        <a>_{V^(i)} ~= <a>_Vbar - beta * Cov_Vbar(a, h^(i))

    Cumulant form (log of the Eq. 22 ratio, truncated), with
    h~ = h - <h> and <.>_a the average over frames weighted by the
    observable a (for a histogram bin: weighted by that bin's counts):

        ln(<a>_i/<a>) = ln<e^{-beta h~}>_a - ln<e^{-beta h~}>
                      ~ -beta (<h>_a - <h>)                              (order 1)
                        + beta^2/2 (Var_a(h) - Var(h))                   (order 2)

Select which one is used via the `reweighting` argument to
`EnsembleReweightedAnalysis`/`EnsembleReweightedInterRDF`:

* `reweighting="cumulant1"` / `"cumulant2"` -- truncate the cumulant
  expansion of ln(<a>_i/<a>) after the first / second term (see above)
  instead of Taylor-expanding the ratio. The result is exp(...) of that
  log-ratio, hence never negative for a count histogram. Order 2 is exact if
  h is Gaussian *given a* (even for beta*std(h) >> 1, where Eq. 24 is not
  valid); the unconditional h of these LLPR ensembles is Gaussian to high
  accuracy. Order 1 equals Eq. 24 to first order in beta*Cov(a,h)/<a>.
  Both need only running sums of a, a*h, a*h^2 (O(1) memory in trajectory
  length). Bins with fewer than `cumulant_min_counts` pairs in total are
  left at the baseline (their conditional mean/variance of h come from a few
  frames and exp() of them is unstable).
  Test results (Na/Cl/Li, both models, h scaled by alpha so the exact Eq. 22
  is a usable benchmark): order 2 reduces the truncation error 2-5x versus
  Eq. 24 / order 1 while beta*std(h) <~ 1.5, but at the real beta*std(h) ~ 3.3-3.6
  the order-2 term is multiplied by beta^2/2 ~ 5-6.5 and its noise (Var_a(h)
  from few events) dominates: g_max/g(r_infl) noise floors rise 2-3x and
  g_min becomes unusable. Order 1 is stable (same sigma as Eq. 24, no negative
  g). Use order 2 only once std(h) is reduced (e.g. local/first-shell h).

* `reweighting="linear"` (default) -- Eq. 24. Avoids exponentiating
  h^(i) (which is numerically unstable and dominated by rare frames
  when |beta*h^(i)| gets large) at the cost of being only a linear
  approximation. Valid as long as beta * h^(i) stays small over the
  sampled ensemble -- see `results.validity` (beta*std(h^(i))) for an
  on-the-fly diagnostic of that assumption; values above ~1 mean the
  linearization itself may be untrustworthy.

* `reweighting="exact"` -- Eq. 22. No linearization error, but the
  importance weights w^(i)(q) = exp[-beta*h^(i)(q)] can be dominated by
  a handful of frames when beta*h^(i) varies a lot, giving a high-
  variance (effectively low-sample-size) estimate even though it's
  unbiased. Weights are computed once, up front, for all frames (the
  energies are already fully materialized in memory, so this needs no
  extra trajectory pass) and stabilized per committee member by
  subtracting each member's min(beta*h^(i)) before exponentiating --
  every weight is then in (0, 1], so this cannot overflow; it can still
  *underflow* to 0 for outlier frames, which is the correct behavior
  (those frames genuinely contribute ~nothing under V^(i)). The shift
  is a per-model multiplicative constant common to numerator and
  denominator of Eq. 22, so it exactly cancels and introduces no bias.
  See `results.ess_fraction` (Kish effective-sample-size fraction) for
  an on-the-fly diagnostic of how much a given committee member's
  estimate is dominated by a small subset of frames; low values (e.g.
  <0.1) mean the exact reweighted estimate for that member is noisy
  even though it isn't systematically biased the way Eq. 24 can be.

Both diagnostics (`results.validity` and `results.ess`/`ess_fraction`)
are always computed regardless of which scheme is selected, since both
are cheap and informative when deciding whether to trust a given
member's reweighted result or switch schemes.

Both classes below only accumulate running first/second moments (plus,
for Eq. 22, running weighted sums) frame by frame (O(1) memory in
trajectory length), so they scale to long trajectories without needing
to hold the full trajectory or the full per-frame observable history in
memory.

Two classes are provided:

* `EnsembleReweightedAnalysis` -- generic AnalysisBase subclass. Override
  `_compute_observable()` to return a(q) for the current frame (any 1-D
  array; a scalar observable is just a length-1 array) and you get Eq. 24
  reweighting onto every committee member for free.

* `EnsembleReweightedInterRDF` -- ready-to-use subclass wired up for
  MDAnalysis.analysis.rdf.InterRDF, since that was the concrete use case
  from our earlier conversation. It reweights the *raw pair-count
  histogram* frame by frame (that's the correct quantity to which Eq. 24
  applies -- see the docstring on `_normalize` for why), then reapplies
  InterRDF's own shell-volume/density normalization to get back to g(r).

ASSUMPTIONS / THINGS TO DOUBLE-CHECK FOR YOUR DATA
---------------------------------------------------
1. `energies` must be *total configurational potential energy* per frame
   per committee member (not per-atom, not kinetic energy), in a
   consistent unit across the whole array.
2. `reference_energies`, if you pass it, must be the actual potential
   energy that drove the trajectory at each frame (in the same units and
   frame order as `energies`). If you don't have it logged, passing
   `reference_energies=None` falls back to using the per-frame ensemble
   mean as Vbar -- only exactly correct if the trajectory really was
   driven by the committee-mean potential.
3. Frame indexing: by default the energies (and reference_energies)
   arrays are assumed indexed by the trajectory's *absolute* frame
   number (`ts.frame`), i.e. row i <-> trajectory frame i, covering the
   whole trajectory in order. If your LLPR energies were only computed
   for a subset/stride of frames (e.g. every 10th frame, to save cost),
   pass `frame_index` (the array of absolute trajectory frame numbers
   each row corresponds to -- this is exactly what a `frame_index`
   column in your npz is for) and then call `.run(frames=frame_index)`
   rather than `.run(start=..., stop=..., step=...)`, so the trajectory
   is only iterated over the frames you actually have energies for.
4. `results.count` / `results.rdf` naming assumes the "modern" Results-API
   InterRDF (MDAnalysis >= 2.0). If you're on an older MDAnalysis, swap
   `self.results.count` / `self.results.rdf` for the corresponding
   pre-2.0 attribute names (`self.count`, `self.rdf`) throughout
   `EnsembleReweightedInterRDF`.
"""

import warnings

import numpy as np
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.rdf import InterRDF

# Boltzmann constant in a few common MLIP energy units.
# Add your own if `energies` is in something else (Ry, Hartree, ...).
_KB = {
    "eV": 8.617333262e-5,        # eV / K
    "kJ/mol": 8.314462618e-3,    # kJ / (mol K)
    "kcal/mol": 1.987204259e-3,  # kcal / (mol K)
}


class EnsembleReweightedAnalysis(AnalysisBase):
    """
    Generic on-the-fly Eq. 24 (linear/cumulant-expansion) reweighting of a
    per-frame observable a(q), computed while iterating the trajectory
    once, onto every member of an ensemble of committee/LLPR potentials.

    Subclass this and implement `_compute_observable()`; everything else
    (moment accumulation, beta, reweighting, uncertainty aggregation) is
    handled here.

    Parameters
    ----------
    atomgroup : MDAnalysis.AtomGroup
        Provides the trajectory to iterate (``atomgroup.universe.trajectory``).
    energies : array_like, shape (n_frames, M) or (n_frames,)
        Per-frame, per-committee-member potential energies V^(i)(q).
        A 1-D array is treated as a single-member "ensemble" (M=1).
    temperature : float
        Temperature (K) the trajectory was run at.
    energy_unit : {"eV", "kJ/mol", "kcal/mol"}, default "eV"
        Unit of `energies` / `reference_energies`, used to pick kB so that
        beta = 1/(kB*T) has consistent units.
    reference_energies : array_like, shape (n_frames,), optional
        The actual Vbar(q) that drove the trajectory. If omitted, the
        per-frame ensemble mean is used instead (see assumption #2 above).
    frame_index : array_like of int, shape (n_frames,), optional
        Absolute trajectory frame number that each row of `energies` /
        `reference_energies` corresponds to (see assumption #3 above). If
        omitted, row i is assumed to be trajectory frame i (i.e. the
        energies cover every frame of the trajectory, in order).
    reweighting : {"linear", "exact"}, default "linear"
        Which reweighting scheme to report in `results.reweighted` /
        `results.mean` / `results.std`: "linear" is Eq. 24 (first-order
        cumulant expansion), "exact" is Eq. 22 (importance-sampling
        exponential reweighting). See the module docstring for the
        tradeoffs. `results.validity` and `results.ess`/`ess_fraction`
        (the diagnostics for each scheme) are always computed regardless
        of this choice.
    """

    def __init__(self, atomgroup, energies, temperature, energy_unit="eV",
                 reference_energies=None, frame_index=None, reweighting="linear",
                 cumulant_min_counts=500, n_blocks=0, verbose=False, **kwargs):
        super().__init__(atomgroup.universe.trajectory, verbose=verbose, **kwargs)
        self._ag = atomgroup
        self._init_ensemble(energies, temperature, energy_unit, reference_energies,
                             frame_index, reweighting, cumulant_min_counts, n_blocks)

    def _init_ensemble(self, energies, temperature, energy_unit, reference_energies,
                        frame_index=None, reweighting="linear", cumulant_min_counts=500,
                        n_blocks=0):
        self._cumulant_min_counts = cumulant_min_counts
        self._n_blocks = int(n_blocks or 0)
        energies = np.asarray(energies, dtype=float)
        if energies.ndim == 1:
            energies = energies[:, None]
        self._E_ens = energies                      # (n_frames_ens, M)
        self._n_models = self._E_ens.shape[1]

        self._E_ref = (None if reference_energies is None
                        else np.asarray(reference_energies, dtype=float))

        if frame_index is None:
            self._frame_index = None
            self._frame_to_row = None
        else:
            self._frame_index = np.asarray(frame_index, dtype=int)
            if self._frame_index.shape[0] != self._E_ens.shape[0]:
                raise ValueError(
                    f"frame_index has {self._frame_index.shape[0]} entries but "
                    f"energies has {self._E_ens.shape[0]} rows; they must match "
                    "1:1 (frame_index[i] is the trajectory frame for row i)."
                )
            self._frame_to_row = {int(f): i for i, f in enumerate(self._frame_index)}

        if energy_unit not in _KB:
            raise ValueError(f"energy_unit must be one of {list(_KB)}, got {energy_unit!r}")
        self._beta = 1.0 / (_KB[energy_unit] * temperature)

        if reweighting not in ("linear", "exact", "cumulant1", "cumulant2"):
            raise ValueError("reweighting must be 'linear', 'exact', 'cumulant1' or "
                             f"'cumulant2', got {reweighting!r}")
        self._reweighting = reweighting

        if self._E_ref is None:
            warnings.warn(
                "No reference_energies given: using the per-frame ensemble "
                "mean as Vbar. This is only exact if the trajectory was "
                "actually driven by the committee-mean potential.",
                stacklevel=3,
            )

        # Eq. 22 importance weights w^(i)(q) = exp[-beta*h^(i)(q)], computed
        # once for every energy-bearing frame up front (energies are already
        # fully in memory -- no extra trajectory pass needed). Stabilized per
        # committee member by subtracting that member's min(beta*h^(i)) so
        # every weight lands in (0, 1] (see module docstring); this shift is
        # a per-model constant that cancels exactly in the Eq. 22 ratio.
        e_ref_all = self._E_ens.mean(axis=1) if self._E_ref is None else self._E_ref
        beta_h_all = self._beta * (self._E_ens - e_ref_all[:, None])   # (n_frames_ens, M)
        self._weights = np.exp(-(beta_h_all - beta_h_all.min(axis=0)))  # (n_frames_ens, M)

    # ------------------------------------------------------------------ #
    # Override in subclasses
    # ------------------------------------------------------------------ #
    def _compute_observable(self):
        """Return a(q) for the current frame as a 1-D np.ndarray."""
        raise NotImplementedError

    def _normalize(self, mean_a):
        """
        Map the accumulated <a>_Vbar (raw per-frame-mean observable) to
        physical units, e.g. shell-volume/density normalization for a
        histogram -> g(r). Must be an elementwise *linear* rescaling of
        `mean_a` (true for any accumulate-then-divide-by-constants
        normalization); the reweighted values reuse this same mapping via
        ratio-scaling in `_conclude`, so a nonlinear normalize() here will
        silently give wrong reweighted results. Default: identity.
        """
        return mean_a

    # ------------------------------------------------------------------ #
    # AnalysisBase hooks
    # ------------------------------------------------------------------ #
    def _prepare(self):
        n_frames_traj = len(self._trajectory)
        if self._frame_index is None:
            # Direct-indexing mode: energies must cover the whole trajectory.
            if self._E_ens.shape[0] != n_frames_traj:
                raise ValueError(
                    f"energies has {self._E_ens.shape[0]} rows but the "
                    f"trajectory has {n_frames_traj} frames, and no "
                    "frame_index was given to align them. Either pass "
                    "frame_index (recommended if your energies were only "
                    "computed for a subset/stride of frames), or make sure "
                    "energies has one row per trajectory frame."
                )
            if self._E_ref is not None and self._E_ref.shape[0] != n_frames_traj:
                raise ValueError(
                    f"reference_energies has {self._E_ref.shape[0]} rows but "
                    f"the trajectory has {n_frames_traj} frames."
                )
        else:
            # frame_index mode: just sanity-check the indices are in range;
            # _get_frame_energies() will raise a clear error if this analysis
            # ends up visiting a trajectory frame with no matching energies
            # (e.g. because you called .run() with start/stop/step instead
            # of frames=frame_index).
            if self._frame_index.min() < 0 or self._frame_index.max() >= n_frames_traj:
                raise ValueError(
                    f"frame_index has values outside [0, {n_frames_traj}) -- "
                    "it must contain trajectory frame numbers."
                )
        self._sum_a = None      # (K,)          running sum of a
        self._sum_h = np.zeros(self._n_models)          # (M,)
        self._sum_h2 = np.zeros(self._n_models)          # (M,)  for the validity diagnostic
        self._sum_ah = None      # (M, K)        running sum of outer(h, a) -- Eq. 24
        self._sum_ah2 = None     # (M, K)        running sum of outer(h^2, a) -- cumulant2
        self._h0 = None          # (M,)          per-member shift of h (first frame), see _accumulate
        self._sum_w = np.zeros(self._n_models)           # (M,)  running sum of w^(i) -- Eq. 22
        self._sum_w2 = np.zeros(self._n_models)           # (M,)  for the ESS diagnostic
        self._sum_wa = None      # (M, K)        running sum of outer(w, a) -- Eq. 22
        self._n = 0
        # optional contiguous-block sums (sampling uncertainty by block averaging /
        # jackknife): frames are assigned to n_blocks consecutive blocks of equal
        # length in the order they are analysed.
        self._blk = None
        if self._n_blocks:
            self._block_len = int(np.ceil(self.n_frames / self._n_blocks))

    def _get_frame_energies(self):
        frame = self._ts.frame
        if self._frame_to_row is None:
            row = frame
        else:
            row = self._frame_to_row.get(frame)
            if row is None:
                raise KeyError(
                    f"Trajectory frame {frame} has no entry in frame_index -- "
                    "this analysis is only valid on frames that have "
                    "committee/LLPR energies. Run it with "
                    "`.run(frames=<your frame_index array>)` instead of "
                    "start/stop/step, or with a start/stop/step that only "
                    "visits frames present in frame_index."
                )
        e_ens = self._E_ens[row]
        e_ref = e_ens.mean() if self._E_ref is None else self._E_ref[row]
        return e_ens, e_ref, row

    def _accumulate(self, a):
        """Call this once per frame with a(q) (1-D array) already computed."""
        a = np.asarray(a, dtype=float).ravel()
        e_ens, e_ref, row = self._get_frame_energies()
        h = e_ens - e_ref  # (M,)
        # All moments below are shift-invariant (covariances / variances), so
        # accumulate with h shifted by its value on the first frame. Raw h has a
        # per-member offset of several eV against fluctuations of ~0.1 eV, and
        # sums of h*a, h^2*a would otherwise lose digits to cancellation.
        if self._h0 is None:
            self._h0 = h.copy()
        h = h - self._h0
        w = self._weights[row]  # (M,) -- Eq. 22 importance weight, always tracked

        if self._sum_a is None:
            self._sum_a = np.zeros_like(a)
            self._sum_ah = np.zeros((self._n_models, a.shape[0]))
            self._sum_ah2 = np.zeros((self._n_models, a.shape[0]))
            self._sum_wa = np.zeros((self._n_models, a.shape[0]))

        self._sum_a += a
        self._sum_h += h
        self._sum_h2 += h * h
        self._sum_ah += np.outer(h, a)
        self._sum_ah2 += np.outer(h * h, a)
        self._sum_w += w
        self._sum_w2 += w * w
        self._sum_wa += np.outer(w, a)
        if self._n_blocks:
            if self._blk is None:
                B, M, K = self._n_blocks, self._n_models, a.shape[0]
                self._blk = dict(n=np.zeros(B), a=np.zeros((B, K)), h=np.zeros((B, M)),
                                 h2=np.zeros((B, M)), ah=np.zeros((B, M, K)),
                                 ah2=np.zeros((B, M, K)), w=np.zeros((B, M)),
                                 w2=np.zeros((B, M)), wa=np.zeros((B, M, K)))
            b = min(self._n // self._block_len, self._n_blocks - 1)
            blk = self._blk
            blk["n"][b] += 1
            blk["a"][b] += a
            blk["h"][b] += h
            blk["h2"][b] += h * h
            blk["ah"][b] += np.outer(h, a)
            blk["ah2"][b] += np.outer(h * h, a)
            blk["w"][b] += w
            blk["w2"][b] += w * w
            blk["wa"][b] += np.outer(w, a)
        self._n += 1

    def _single_frame(self):
        self._accumulate(self._compute_observable())

    def _conclude(self):
        n = self._n
        mean_a = self._sum_a / n                              # (K,)
        mean_h = self._sum_h / n                               # (M,)

        # Eq. 24 (linear/cumulant) reweighted mean -- always computed, cheap.
        mean_ah = self._sum_ah / n                              # (M, K)
        cov_ah = mean_ah - np.outer(mean_h, mean_a)               # (M, K)  Cov_Vbar(a, h^(i))
        linear_mean_a = mean_a[None, :] - self._beta * cov_ah      # (M, K)  Eq. 24

        # Eq. 22 (exact importance-sampling) reweighted mean -- always
        # computed too; self._sum_w > 0 whenever n > 0 since every weight is
        # in (0, 1] and at least the max-weight frame per model is ~1.
        exact_mean_a = self._sum_wa / self._sum_w[:, None]          # (M, K)  Eq. 22

        # Cumulant forms: ln(<a>_i/<a>) truncated after order 1 / 2 (module
        # docstring). cond_mean = <h>_a - <h>, var_cond = Var_a(h), both with
        # frames weighted by a (bins with no counts keep ratio 1 -> g stays 0).
        var_h = self._sum_h2 / n - mean_h**2
        sum_a = self._sum_a                                       # (K,)
        has_counts = sum_a > 0
        safe_sum_a = np.where(has_counts, sum_a, 1.0)
        m1_a = self._sum_ah / safe_sum_a                           # (M, K)  <h>_a (shifted)
        m2_a = self._sum_ah2 / safe_sum_a                          # (M, K)  <h^2>_a (shifted)
        cond_mean = m1_a - mean_h[:, None]
        var_cond = m2_a - m1_a**2                                  # Var_a(h)
        log_ratio1 = -self._beta * cond_mean
        log_ratio2 = log_ratio1 + 0.5 * self._beta**2 * (var_cond - var_h[:, None])

        if self._reweighting in ("cumulant1", "cumulant2"):
            log_ratio = log_ratio1 if self._reweighting == "cumulant1" else log_ratio2
            # Bins with only a handful of pairs in the whole trajectory give a
            # conditional mean/variance of h from a few frames; exp() of that
            # (esp. the order-2 term, multiplied by beta^2/2 ~ 5-7) can reach
            # e^{10..15} and creates fake peaks. Leave those bins at baseline.
            enough = sum_a >= self._cumulant_min_counts
            n_masked = int((has_counts & ~enough).sum())
            if n_masked:
                warnings.warn(
                    f"cumulant reweighting: {n_masked} bin(s) with 0 < counts < "
                    f"{self._cumulant_min_counts} left at baseline (g not reweighted there).",
                    stacklevel=2,
                )
            log_ratio = np.where(enough[None, :], log_ratio, 0.0)
            if np.any(np.abs(log_ratio) > 10.0):
                warnings.warn(
                    f"|ln(<a>_i/<a>)| > 10 in some bin (max {np.abs(log_ratio).max():.1f}) "
                    f"with reweighting='{self._reweighting}': that bin has too few "
                    "contributing frames to estimate the conditional mean/variance of h.",
                    stacklevel=2,
                )
            ratio = np.exp(log_ratio)
            reweighted_mean_a = ratio * mean_a[None, :]
        else:
            reweighted_mean_a = linear_mean_a if self._reweighting == "linear" else exact_mean_a
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.divide(reweighted_mean_a, mean_a,
                                   out=np.ones_like(reweighted_mean_a),
                                   where=(mean_a != 0))

        baseline = self._normalize(mean_a)
        reweighted = baseline[None, :] * ratio                    # (M, K), physical units

        # Diagnostic 1 (for Eq. 24): how large is beta * h^(i) typically?
        # Eq. 24 is a first-order expansion in this quantity, so values >~ 1
        # mean the linear approximation may be unreliable for that member.
        validity = self._beta * np.sqrt(np.maximum(var_h, 0.0))     # (M,)

        # Diagnostic 2 (for Eq. 22): Kish effective sample size -- how many
        # "genuinely independent" frames the importance weights amount to.
        # Low ess_fraction means exact reweighting for that member is being
        # dominated by a handful of frames (high variance, though unbiased).
        ess = (self._sum_w ** 2) / self._sum_w2                     # (M,)  in [1, n]
        ess_fraction = ess / n                                       # (M,)  in (0, 1]

        if self._reweighting == "linear" and np.any(validity > 1.0):
            warnings.warn(
                "beta * std(h^(i)) > 1 for at least one committee member "
                f"(max={validity.max():.2f}); the Eq. 24 linear reweighting "
                "may be inaccurate there -- consider reweighting='exact' "
                "(Eq. 22) or a shorter/better-matched reference trajectory "
                "for that member.",
                stacklevel=2,
            )
        if self._reweighting == "exact" and np.any(ess_fraction < 0.1):
            warnings.warn(
                "Kish ESS fraction < 0.1 for at least one committee member "
                f"(min={ess_fraction.min():.3g}); the Eq. 22 exact reweighting "
                "for that member is dominated by a small subset of frames -- "
                "unbiased, but high-variance. Consider more/longer sampling, "
                "or reweighting='linear' if beta*std(h) (results.validity) "
                "is small for that member.",
                stacklevel=2,
            )

        self.results.baseline = baseline               # (K,)   unweighted, Vbar-driven
        self.results.reweighted = reweighted            # (M, K) per-committee-member
        self.results.mean = reweighted.mean(axis=0)       # (K,)   ensemble mean
        self.results.std = (reweighted.std(axis=0, ddof=1)
                             if self._n_models > 1 else np.zeros_like(baseline))
        self.results.reweighting_method = self._reweighting  # linear / exact / cumulant1 / cumulant2
        self.results.validity = validity                 # (M,)   beta * std(h^(i)) diagnostic
        self.results.ess = ess                            # (M,)   Kish effective sample size
        self.results.ess_fraction = ess_fraction           # (M,)   ess / n
        if self._blk is not None:
            # raw per-block sums (h shifted by h_shift, weights stabilized with the
            # global per-member shift) -- enough to recompute every estimator on any
            # union of blocks (leave-one-block-out jackknife, per-block estimates)
            for key, val in self._blk.items():
                setattr(self.results, f"block_{key}", val)
            self.results.h_shift = self._h0
            self.results.beta = self._beta


class EnsembleReweightedInterRDF(EnsembleReweightedAnalysis, InterRDF):
    """
    Committee/LLPR-ensemble-reweighted radial distribution function
    on top of MDAnalysis.analysis.rdf.InterRDF, via Eq. 24 (linear) or
    Eq. 22 (exact) reweighting -- see `reweighting` below and the module
    docstring for the tradeoffs.

    Usage is identical to InterRDF plus the ensemble/energy arguments:

        rdf = EnsembleReweightedInterRDF(
            g1, g2,
            energies=E_ens,                # (n_frames, M)
            reference_energies=E_ref,       # (n_frames,) -- the logged Vbar
            temperature=300.0,
            energy_unit="eV",
            nbins=150, range=(0.0, 15.0),
            reweighting="linear",           # or "exact"
        )
        rdf.run()

    Results
    -------
    results.rdf              (nbins,)   standard, unweighted g(r) (InterRDF as usual)
    results.reweighted       (M, nbins) g(r) per committee member, per `reweighting`
    results.mean             (nbins,)   mean g(r) across committee members
    results.std              (nbins,)   std of g(r) across committee members
                                         -> epistemic uncertainty band on g(r)
    results.reweighting_method  str     "linear" or "exact", whichever was used
    results.validity         (M,)       beta*std(h^(i)) diagnostic (Eq. 24), always computed
    results.ess               (M,)      Kish effective sample size (Eq. 22), always computed
    results.ess_fraction      (M,)      ess / n_frames, always computed
    """

    def __init__(self, g1, g2, energies, temperature, energy_unit="eV",
                 reference_energies=None, frame_index=None, reweighting="linear",
                 nbins=75, range=(0.0, 15.0), exclusion_block=None,
                 cumulant_min_counts=500, n_blocks=0, verbose=False, **kwargs):
        # Go through InterRDF's own __init__ (it wires up AnalysisBase with
        # the right trajectory/verbose args and stores nbins/range/etc.);
        # then bolt on the ensemble-reweighting state directly rather than
        # also calling EnsembleReweightedAnalysis.__init__, to avoid
        # running AnalysisBase.__init__ twice through the diamond.
        InterRDF.__init__(self, g1, g2, nbins=nbins, range=range,
                           exclusion_block=exclusion_block, verbose=verbose, **kwargs)
        self._ag = g1
        self._init_ensemble(energies, temperature, energy_unit, reference_energies,
                             frame_index, reweighting, cumulant_min_counts, n_blocks)

    def _prepare(self):
        InterRDF._prepare(self)
        EnsembleReweightedAnalysis._prepare(self)

    def _single_frame(self):
        prev_count = self.results.count.copy()
        InterRDF._single_frame(self)
        frame_hist = self.results.count - prev_count   # raw per-frame pair-count histogram
        self._accumulate(frame_hist)

    def _normalize(self, mean_a):
        # `mean_a` here is the mean *per-frame raw pair-count histogram*.
        # InterRDF._conclude() turns the *cumulative* histogram
        # (self.results.count == n_frames * mean_a) into g(r) via a
        # normalization that's linear in the counts (shell volume,
        # average density and n_frames are constants w.r.t. the counts
        # themselves) -- so rather than reimplement that formula (and risk
        # drifting from whatever your installed MDAnalysis version does
        # internally), we just reuse the already-computed self.results.rdf
        # and rescale it. See `_conclude` below for how it's used.
        return self.results.rdf

    def _conclude(self):
        InterRDF._conclude(self)                 # fills self.results.rdf (unweighted g(r))
        EnsembleReweightedAnalysis._conclude(self)  # uses _normalize() -> ratio-scales results.rdf


# ----------------------------------------------------------------------- #
# Example usage
# ----------------------------------------------------------------------- #
if __name__ == "__main__":
    import MDAnalysis as mda

    # --- load your LLPR ensemble energies -------------------------------
    # Matches an npz with keys: frame_index, timestep, energy,
    # energy_uncertainty, energy_ensemble -- `energy` is Vbar (the
    # potential that drove the trajectory), `energy_ensemble` is the
    # (n_frames, M) committee/LLPR array, and `frame_index` maps each row
    # to the trajectory frame it belongs to (only needed if the energies
    # weren't computed for every single frame).
    data = np.load("llpr_ensemble_energies.npz")
    E_ens = data["energy_ensemble"]       # (n_frames, M)
    E_ref = data["energy"]                # (n_frames,)
    frame_index = data["frame_index"]     # (n_frames,) -- absolute trajectory frame numbers

    u = mda.Universe("topology.pdb", "trajectory.xtc")
    g1 = u.select_atoms("name O")
    g2 = g1

    rdf = EnsembleReweightedInterRDF(
        g1, g2,
        energies=E_ens,
        reference_energies=E_ref,
        frame_index=frame_index,
        temperature=300.0,
        energy_unit="eV",
        nbins=150,
        range=(0.0, 8.0),
    )
    # Use frames=frame_index (not start/stop/step) so the trajectory is only
    # iterated over the frames that actually have committee energies.
    rdf.run(frames=frame_index)

    r = rdf.results.bins
    g_mean, g_std = rdf.results.mean, rdf.results.std
    print("max beta*std(h) across committee members:", rdf.results.validity.max())

    # Generic (non-RDF) example: reweight a scalar CV, e.g. radius of gyration
    class EnsembleReweightedRadiusOfGyration(EnsembleReweightedAnalysis):
        def _compute_observable(self):
            return np.array([self._ag.radius_of_gyration()])

    rg = EnsembleReweightedRadiusOfGyration(
        g1, energies=E_ens, reference_energies=E_ref, frame_index=frame_index,
        temperature=300.0, energy_unit="eV",
    )
    rg.run(frames=frame_index)
    print("Rg per committee member:", rg.results.reweighted.ravel())
    print("Rg mean +/- std:", rg.results.mean[0], "+/-", rg.results.std[0])
