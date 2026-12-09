"""
recording.py
------------
Wraps a single ABF file. Responsible for:
  - Loading raw data via pyabf
  - Epoch detection and parsing
  - Per-sweep QC metric computation
  - Exposing sweep data as numpy arrays (time, voltage, current)
  - Optional per-analysis low-pass filtering (filtering is NOT stored on the
    Recording itself; callers request filtered copies)

A Recording is the lowest-level data object. It knows nothing about analysis
results or cross-file sweep collections — those live on Cell.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np


# Known channel-0 unit mislabels: (expected, found) -> factor that converts the
# stored values into the expected units. Some current-clamp files in the
# dataset store membrane voltage labelled 'pA' at 20x scale.
_UNIT_MISLABEL_SCALE = {("mv", "pa"): 1.0 / 20.0}


class UnitsRescaledWarning(UserWarning):
    """Channel-0 units were mislabelled and the data was rescaled."""


class CurrentSourceWarning(UserWarning):
    """The requested current source is unavailable or looks suspicious."""


# Never deduplicate: one warning per file per analysis call is the point.
warnings.simplefilter("always", UnitsRescaledWarning)
warnings.simplefilter("always", CurrentSourceWarning)


# Current source key for the protocol (DAC command) waveform. Any other source
# is an int: the ADC channel index of a recorded current channel.
COMMAND_SOURCE = "command"


def parse_current_source(value: str | int) -> str | int:
    """Normalise a current-source spec: ``"command"`` or a channel index >= 1."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v in (COMMAND_SOURCE, "protocol", "dac"):
            return COMMAND_SOURCE
        try:
            value = int(v)
        except ValueError:
            raise ValueError(
                f"Invalid current source {value!r}: use 'command' or a channel number."
            ) from None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(
            f"Invalid current source {value!r}: channel must be >= 1 "
            "(channel 0 is the membrane voltage)."
        )
    return int(value)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class EpochInfo:
    """Structured description of one ABF epoch within a sweep.

    Attributes
    ----------
    epoch_index : int
        Zero-based index of this epoch within the sweep.
    epoch_type : str
        ABF epoch type string, e.g. "Step", "Ramp", "Pulse".
    start_sample : int
        Sample index (within the sweep) at which this epoch begins.
    end_sample : int
        Sample index (within the sweep) at which this epoch ends (exclusive).
    start_time_s : float
        Time in seconds from sweep onset at which this epoch begins.
    end_time_s : float
        Time in seconds from sweep onset at which this epoch ends.
    level : float
        Command level for this epoch (pA for current clamp, mV for voltage
        clamp). For step epochs this is the absolute amplitude; for ramps the
        starting level.
    delta_level : float
        Per-sweep increment applied to ``level`` across the sweep family.
        Will be 0.0 for protocols that do not step the command.
    """

    epoch_index: int
    epoch_type: str
    start_sample: int
    end_sample: int
    start_time_s: float
    end_time_s: float
    level: float
    delta_level: float


@dataclass
class SweepQCMetrics:
    """First-pass quality control metrics computed from a single sweep.

    These are estimated from the *first active epoch* (typically the
    pre-stimulus baseline) and are intended to help users decide which sweeps
    to include before running any analysis.

    Attributes
    ----------
    filename : str
        Stem of the source ABF file (no directory, no extension).
    sweep_index : int
        Zero-based sweep index within the ABF file.
    starting_voltage_mV : float
        Mean voltage during the baseline epoch (mV). NaN if unavailable.
    rms_noise_mV : float
        RMS of the voltage signal during the baseline epoch (mV).
    holding_current_pA : float or None
        Mean holding current if a current channel is present in the file,
        otherwise None.
    baseline_epoch_index : int
        Which epoch was used for baseline estimation.
    notes : str
        Any warnings or issues detected during QC estimation.
    """

    filename: str
    sweep_index: int
    starting_voltage_mV: float
    rms_noise_mV: float
    holding_current_pA: Optional[float]
    baseline_epoch_index: int
    notes: str = ""


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

class Recording:
    """Wraps a single ABF file and exposes its sweeps for analysis.

    Parameters
    ----------
    filepath : str or Path
        Path to the .abf file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    RuntimeError
        If pyabf cannot open the file, or if epoch information cannot be
        parsed (fail-loud policy).

    Examples
    --------
    >>> rec = Recording("cell_01_steps.abf")
    >>> t, v, i = rec.get_sweep_arrays(sweep_index=0)
    >>> epochs = rec.get_epochs(sweep_index=0)
    >>> qc = rec.qc_metrics[0]
    """

    def __init__(
        self,
        filepath: str | Path,
        current_source: str | int = COMMAND_SOURCE,
    ) -> None:
        self.filepath = Path(filepath).resolve()
        if not self.filepath.exists():
            raise FileNotFoundError(f"ABF file not found: {self.filepath}")

        self._abf = None          # pyabf.ABF instance, loaded lazily
        self._qc_metrics: list[SweepQCMetrics] = []
        self._epochs_cache: dict[int, list[EpochInfo]] = {}
        # Where injected current comes from: COMMAND_SOURCE (the protocol's DAC
        # waveform, the default) or an ADC channel index >= 1 (a recorded
        # current channel). Set via set_current_source after loading.
        self._current_source: str | int = COMMAND_SOURCE
        self._command_cache: dict[int, np.ndarray] = {}
        self._warned_current_units = False

        # Per-sweep epoch waveforms, built once (see _load). pyabf rebuilds this
        # table on every setSweep() and each build iterates all sweeps, which is
        # O(n_sweeps) — computing it once and indexing avoids O(n_sweeps^2) loads.
        self._epoch_waveforms = None
        # True when every sweep has the same sample length (the common case),
        # which lets us read sweep data by slicing self._abf.data directly
        # instead of calling setSweep().
        self._fixed_length_sweeps = True

        self._load()
        if current_source != COMMAND_SOURCE:
            self.set_current_source(current_source)

    # ------------------------------------------------------------------
    # Current source
    # ------------------------------------------------------------------

    @property
    def current_source(self) -> str | int:
        """Active current source: ``"command"`` or a recorded ADC channel index."""
        return self._current_source

    @property
    def current_source_label(self) -> str:
        """Human-readable name of the active current source."""
        return dict(self.available_current_sources())[self._current_source]

    def available_current_sources(self) -> list[tuple[str | int, str]]:
        """Return ``(key, label)`` for every usable current source in this file.

        Always starts with the protocol waveform; then one entry per ADC
        channel after channel 0 (channel 0 is the membrane voltage).
        """
        sources: list[tuple[str | int, str]] = [
            (COMMAND_SOURCE, "Protocol waveform")
        ]
        for ch in range(1, self._abf.channelCount):
            name = self._abf.adcNames[ch] if ch < len(self._abf.adcNames) else ""
            units = self._abf.adcUnits[ch] if ch < len(self._abf.adcUnits) else ""
            label = f"Ch {ch}: {name}".rstrip(": ")
            if units:
                label += f" ({units})"
            sources.append((ch, label))
        return sources

    def set_current_source(self, source: str | int, strict: bool = False) -> str | int:
        """Choose where injected current is read from.

        Parameters
        ----------
        source : "command" or int
            ``"command"`` for the protocol waveform, or an ADC channel index.
            Numeric strings (e.g. ``"1"`` from a CLI flag) are accepted.
        strict : bool
            If True, raise ``ValueError`` when the channel is not in this file.
            Otherwise fall back to the protocol waveform with a warning.

        Returns
        -------
        The source actually applied.
        """
        source = parse_current_source(source)
        valid = {key for key, _ in self.available_current_sources()}
        if source not in valid:
            msg = (
                f"'{self.filename_full}' has no ADC channel {source} "
                f"({self._abf.channelCount} channel(s)); using the protocol waveform."
            )
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, CurrentSourceWarning, stacklevel=2)
            source = COMMAND_SOURCE
        if source != self._current_source:
            self._current_source = source
            self._warned_current_units = False
            # Holding current in the QC metrics depends on the source.
            self._qc_metrics = [
                self._compute_qc(i) for i in range(self.n_sweeps)
            ]
        return source

    def get_current_trace(self, sweep_index: int) -> np.ndarray:
        """Return the injected-current trace (pA) from the active source."""
        self._validate_sweep_index(sweep_index)
        return self._get_current_array(sweep_index)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def filename(self) -> str:
        """Stem of the ABF filename (no directory, no extension)."""
        return self.filepath.stem

    @property
    def filename_full(self) -> str:
        """Full filename including extension, no directory."""
        return self.filepath.name

    @property
    def n_sweeps(self) -> int:
        """Number of sweeps in this ABF file."""
        return self._abf.sweepCount

    @property
    def sampling_rate_hz(self) -> float:
        """Sampling rate in Hz."""
        return self._abf.dataRate

    @property
    def recorded_at(self) -> datetime | None:
        """Wall-clock acquisition start time from the ABF header.

        This is when the data was *acquired* (pyabf's ``abfDateTime``), not
        when it was analysed. It is the only field that can order two
        recordings of the same protocol within a cell. ``None`` if the header
        does not carry it.
        """
        return getattr(self._abf, "abfDateTime", None)

    @property
    def protocol_name(self) -> str:
        """Protocol name recorded in the ABF header (the Clampex protocol)."""
        return getattr(self._abf, "protocol", "unknown")

    @property
    def qc_metrics(self) -> list[SweepQCMetrics]:
        """Per-sweep QC metrics. Computed once during loading."""
        return self._qc_metrics

    @property
    def sweep_duration_s(self) -> float:
        """Duration of a single sweep in seconds."""
        return self._abf.sweepLengthSec

    @property
    def primary_units(self) -> str:
        """Units string of the primary ADC channel (channel 0), as stored."""
        return self._abf.adcUnits[0]

    def primary_scale(self, expected_units: str) -> float:
        """Return the factor converting channel 0 into ``expected_units``.

        1.0 when the stored units match. For a known mislabel (see
        ``_UNIT_MISLABEL_SCALE``) returns its correction factor. Does not
        warn; ``SweepCollection.check_units`` warns once per file.

        Raises
        ------
        ValueError
            If the stored units neither match nor are a known mislabel.
        """
        found = self.primary_units.strip().lower()
        expected = expected_units.strip().lower()
        if found == expected:
            return 1.0
        scale = _UNIT_MISLABEL_SCALE.get((expected, found))
        if scale is None:
            raise ValueError(
                f"'{self.filename_full}': channel 0 units are "
                f"'{self.primary_units}' but this analysis expects "
                f"'{expected_units}'."
            )
        return scale

    @property
    def y_label(self) -> str:
        """Label for primary ADC channel (channel 0), e.g. 'Clamp Current (pA)'."""
        try:
            self._abf.setSweep(0, channel=0)
            return self._abf.sweepLabelY
        except Exception:
            return "Signal"

    @property
    def c_label(self) -> str:
        """Label for the injected-current trace from the active source.

        The recorded channel's sweepLabelY when a channel is selected,
        otherwise the DAC command label (sweepLabelC).
        """
        try:
            if self._current_source != COMMAND_SOURCE:
                self._abf.setSweep(0, channel=self._current_source)
                return self._abf.sweepLabelY
            self._abf.setSweep(0, channel=0)
            return self._abf.sweepLabelC
        except Exception:
            return "Command"

    # ------------------------------------------------------------------
    # Core data access
    # ------------------------------------------------------------------

    def get_sweep_arrays(
        self,
        sweep_index: int,
        lowpass_hz: Optional[float] = None,
        expected_units: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (time, voltage, current) arrays for one sweep.

        Parameters
        ----------
        sweep_index : int
            Zero-based sweep index.
        lowpass_hz : float or None
            If provided, apply a zero-phase Butterworth low-pass filter at
            this cutoff frequency (Hz) to the voltage trace before returning.
            The current trace is never filtered. Raw data on the Recording is
            unmodified.
        expected_units : str or None
            Units the caller expects on channel 0 (e.g. ``"mV"``). If given,
            channel 0 is rescaled by ``primary_scale(expected_units)``, which
            raises ``ValueError`` on unknown units. None returns raw data.

        Returns
        -------
        time : np.ndarray, shape (n_samples,)
            Time in seconds from sweep onset.
        voltage : np.ndarray, shape (n_samples,)
            Membrane voltage in mV (filtered if lowpass_hz is given).
        current : np.ndarray, shape (n_samples,)
            Injected current in pA from the active current source (the
            protocol waveform by default; see ``set_current_source``).

        Raises
        ------
        IndexError
            If sweep_index is out of range.
        """
        self._validate_sweep_index(sweep_index)

        time = self._sweep_time(sweep_index)
        voltage = self._channel_data(sweep_index, channel=0).copy()
        if expected_units is not None:
            scale = self.primary_scale(expected_units)
            if scale != 1.0:
                voltage *= scale

        current = self._get_current_array(sweep_index)

        if lowpass_hz is not None:
            from wholecell.filters.lowpass import apply_lowpass
            voltage = apply_lowpass(voltage, self.sampling_rate_hz, lowpass_hz)

        return time, voltage, current

    def get_derivative(
        self,
        sweep_index: int,
        lowpass_hz: Optional[float] = None,
        expected_units: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (time, dV/dt) for one sweep in units of mV/ms.

        Parameters
        ----------
        sweep_index : int
            Zero-based sweep index.
        lowpass_hz : float or None
            Lowpass cutoff applied to voltage before differentiation.
        expected_units : str or None
            Passed through to get_sweep_arrays.

        Returns
        -------
        time : np.ndarray
            Time array aligned to the derivative (same length as voltage,
            using central differences).
        dvdt : np.ndarray
            dV/dt in mV/ms.
        """
        time, voltage, _ = self.get_sweep_arrays(
            sweep_index, lowpass_hz=lowpass_hz, expected_units=expected_units
        )
        dvdt =np.gradient(voltage, time) / 1000.0  # convert to mV/ms
        return time, dvdt

    # ------------------------------------------------------------------
    # Epoch access
    # ------------------------------------------------------------------

    def get_epochs(self, sweep_index: int) -> list[EpochInfo]:
        """Return the list of epochs for one sweep.

        Epochs are parsed from the ABF header on first access and cached.

        Parameters
        ----------
        sweep_index : int
            Zero-based sweep index.

        Returns
        -------
        list of EpochInfo
            Ordered by epoch_index.

        Raises
        ------
        RuntimeError
            If epoch information cannot be extracted from the ABF header.
            Fails loudly rather than returning empty or partial data.
        """
        self._validate_sweep_index(sweep_index)
        if sweep_index not in self._epochs_cache:
            self._epochs_cache[sweep_index] = self._parse_epochs(sweep_index)
        return self._epochs_cache[sweep_index]

    def get_epoch(self, sweep_index: int, epoch_index: int) -> EpochInfo:
        """Return a single epoch by index.

        Parameters
        ----------
        sweep_index : int
        epoch_index : int
            Zero-based epoch index within the sweep.

        Raises
        ------
        IndexError
            If epoch_index is out of range for this sweep.
        RuntimeError
            If epochs cannot be parsed.
        """
        epochs = self.get_epochs(sweep_index)
        if epoch_index < 0 or epoch_index >= len(epochs):
            raise IndexError(
                f"epoch_index {epoch_index} out of range — sweep {sweep_index} "
                f"of '{self.filename}' has {len(epochs)} epochs (0–{len(epochs)-1})."
            )
        return epochs[epoch_index]

    def get_command_waveform(self, sweep_index: int) -> np.ndarray:
        """Return the synthesised DAC command waveform for one sweep.

        Equivalent to pyabf's ``sweepC`` (DAC 0, holding level included), which
        handles all epoch types (Step, Ramp, Pulse, etc.) from the protocol's
        epoch table. Always the protocol waveform, regardless of the active
        current source.

        For epoch-table protocols the waveform is built from the epoch table
        cached at load time and memoised per sweep; ``sweepC`` itself rebuilds
        the whole table on every call, which is O(n_sweeps) per sweep.

        Parameters
        ----------
        sweep_index : int

        Returns
        -------
        np.ndarray, shape (n_samples,)
            Command waveform in the DAC units (pA for current clamp).
        """
        self._validate_sweep_index(sweep_index)
        cached = self._command_cache.get(sweep_index)
        if cached is None:
            cached = self._build_command_waveform(sweep_index)
            self._command_cache[sweep_index] = cached
        return cached.copy()

    def _build_command_waveform(self, sweep_index: int) -> np.ndarray:
        """Build one sweep's DAC 0 waveform (see get_command_waveform)."""
        if self._fixed_length_sweeps and self._epoch_waveforms is not None:
            try:
                if self._abf.abfVersion["major"] == 1:
                    source = self._abf._headerV1.nWaveformSource[0]
                    enabled = self._abf._headerV1.nWaveformEnable[0]
                else:
                    source = self._abf._dacSection.nWaveformSource[0]
                    enabled = self._abf._dacSection.nWaveformEnable[0]
                if enabled and source == 1:  # epoch-table waveform
                    wave = np.asarray(
                        self._epoch_waveforms[sweep_index].getWaveform(), dtype=float
                    )
                    return wave[: self._abf.sweepPointCount]
            except Exception:
                pass
        # Disabled DAC, stimulus file, variable-length sweeps, ...: let pyabf do it.
        self._abf.setSweep(sweep_index)
        return np.asarray(self._abf.sweepC, dtype=float).copy()

    def get_epoch_arrays(
        self,
        sweep_index: int,
        epoch_index: int,
        lowpass_hz: Optional[float] = None,
        expected_units: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (time, voltage, current) sliced to one epoch window.

        Parameters
        ----------
        sweep_index : int
        epoch_index : int
        lowpass_hz : float or None
            Passed through to get_sweep_arrays.
        expected_units : str or None
            Passed through to get_sweep_arrays.

        Returns
        -------
        time, voltage, current : np.ndarray
            Slices of the full sweep arrays corresponding to the epoch window.
        """
        epoch = self.get_epoch(sweep_index, epoch_index)
        time, voltage, current = self.get_sweep_arrays(
            sweep_index, lowpass_hz=lowpass_hz, expected_units=expected_units
        )
        sl =slice(epoch.start_sample, epoch.end_sample)
        return time[sl], voltage[sl], current[sl]

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise Recording identity to a dict (for session JSON).

        Note: raw data is not serialised — only the filepath and metadata
        needed to reload the file.
        """
        recorded_at = self.recorded_at
        return {
            "filepath": str(self.filepath),
            "filename": self.filename,
            "n_sweeps": self.n_sweeps,
            "sampling_rate_hz": self.sampling_rate_hz,
            "sweep_duration_s": self.sweep_duration_s,
            "recorded_at": recorded_at.isoformat() if recorded_at else None,
            "protocol_name": self.protocol_name,
            "primary_units": self.primary_units,
            "current_source": self._current_source,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Open the ABF file and compute QC metrics for all sweeps."""
        try:
            import pyabf
        except ImportError as exc:
            raise ImportError(
                "pyabf is required to load ABF files. "
                "Install it with: pip install pyabf"
            ) from exc

        try:
            self._abf = pyabf.ABF(str(self.filepath), loadData=True)
        except Exception as exc:
            raise RuntimeError(
                f"pyabf could not open '{self.filepath}': {exc}"
            ) from exc

        # Detect variable-length sweeps once. Fixed-length is the common case and
        # lets us slice self._abf.data directly for per-sweep reads.
        if self.n_sweeps > 1 and hasattr(self._abf, "_synchArraySection"):
            lengths = set(self._abf._synchArraySection.lLength)
            self._fixed_length_sweeps = len(lengths) == 1

        # Build the per-sweep epoch waveform table exactly once. This is the same
        # object pyabf produces on each setSweep (epochTable.epochWaveformsBySweep),
        # with per-sweep level/duration deltas already applied — so indexing it is
        # behaviour-identical to setSweep() but avoids the O(n_sweeps^2) rebuild.
        try:
            import pyabf.waveform
            self._epoch_waveforms = (
                pyabf.waveform.EpochTable(self._abf, 0).epochWaveformsBySweep
            )
        except Exception:
            self._epoch_waveforms = None

        self._qc_metrics = [
            self._compute_qc(sweep_index)
            for sweep_index in range(self.n_sweeps)
        ]

    def _channel_data(self, sweep_index: int, channel: int) -> np.ndarray:
        """Return the raw data for one sweep/channel without calling setSweep.

        For fixed-length sweeps this slices ``self._abf.data`` directly (mirroring
        pyabf's own bounds logic), avoiding the expensive per-call ``EpochTable``
        rebuild inside ``setSweep``. Falls back to ``setSweep`` for the rare
        variable-length case.

        Returns a view into ``self._abf.data``; callers that mutate or retain the
        array should ``.copy()`` it.
        """
        if self._fixed_length_sweeps:
            n = self._abf.sweepPointCount
            start = n * sweep_index
            return self._abf.data[channel, start:start + n]
        # Variable-length sweeps: let pyabf resolve the bounds.
        self._abf.setSweep(sweep_index, channel=channel)
        return self._abf.sweepY

    def _sweep_time(self, sweep_index: int) -> np.ndarray:
        """Return the time axis (s from sweep onset) for one sweep."""
        if self._fixed_length_sweeps:
            n = self._abf.sweepPointCount
        else:
            n = len(self._channel_data(sweep_index, 0))
        return np.arange(n) * self._abf.dataSecPerPoint

    def _compute_qc(self, sweep_index: int) -> SweepQCMetrics:
        """Compute QC metrics for one sweep.

        Uses the first available epoch as the baseline window. If epochs
        cannot be parsed a graceful fallback uses the first 100 ms.
        """
        notes = ""
        baseline_epoch_index = 0

        try:
            epochs = self.get_epochs(sweep_index)
            epoch = epochs[0]
            start, end = epoch.start_sample, epoch.end_sample
        except (RuntimeError, IndexError):
            notes = "Epoch parsing failed; baseline estimated from first 100 ms."
            n_samples_100ms = int(0.1 * self.sampling_rate_hz)
            start, end = 0, n_samples_100ms

        baseline_v = self._channel_data(sweep_index, channel=0)[start:end]

        starting_voltage = float(np.mean(baseline_v)) if len(baseline_v) > 0 else float("nan")
        rms_noise = float(np.std(baseline_v)) if len(baseline_v) > 0 else float("nan")

        holding_current = self._get_holding_current(sweep_index, start, end)

        return SweepQCMetrics(
            filename=self.filename,
            sweep_index=sweep_index,
            starting_voltage_mV=starting_voltage,
            rms_noise_mV=rms_noise,
            holding_current_pA=holding_current,
            baseline_epoch_index=baseline_epoch_index,
            notes=notes,
        )

    def _get_current_array(self, sweep_index: int) -> np.ndarray:
        """Return the injected-current trace from the active source."""
        if self._current_source == COMMAND_SOURCE:
            return self.get_command_waveform(sweep_index)
        ch = self._current_source
        if not self._warned_current_units:
            self._warned_current_units = True
            units = self._abf.adcUnits[ch].strip().lower()
            if units != "pa":
                warnings.warn(
                    f"'{self.filename_full}': current channel {ch} units are "
                    f"'{self._abf.adcUnits[ch]}', expected 'pA'; values are used as-is.",
                    CurrentSourceWarning,
                    stacklevel=3,
                )
        return self._channel_data(sweep_index, channel=ch).astype(float, copy=True)

    def _get_holding_current(
        self,
        sweep_index: int,
        start_sample: int,
        end_sample: int,
    ) -> Optional[float]:
        """Return mean current over a sample window, or None if it fails."""
        try:
            segment = self._get_current_array(sweep_index)[start_sample:end_sample]
            if len(segment) > 0:
                return float(np.mean(segment))
        except Exception:
            pass
        return None

    def _epochs_from_waveform(self, se) -> list[EpochInfo]:
        """Build EpochInfo list from a pyabf EpochSweepWaveform for one sweep.

        ``se`` exposes parallel lists ``p1s`` (start samples), ``p2s`` (end
        samples), ``levels`` (per-sweep command level) and ``types`` (epoch type
        strings). ``delta_level`` is 0.0 because ``levels`` already carries the
        per-sweep value.
        """
        epochs: list[EpochInfo] = []
        for i, (p1, p2, level, ep_type) in enumerate(
            zip(se.p1s, se.p2s, se.levels, se.types)
        ):
            epochs.append(EpochInfo(
                epoch_index=i,
                epoch_type=ep_type,
                start_sample=p1,
                end_sample=p2,
                start_time_s=p1 / self.sampling_rate_hz,
                end_time_s=p2 / self.sampling_rate_hz,
                level=float(level),
                delta_level=0.0,
            ))
        return epochs

    def _parse_epochs(self, sweep_index: int) -> list[EpochInfo]:
        """Parse epoch information for one sweep.

        Reads the per-sweep epoch waveform (``.p1s/.p2s/.levels/.types``) built
        once at load time. This is the same object pyabf sets as ``sweepEpochs``
        after ``setSweep``, with per-sweep level/duration deltas already applied —
        so cross-sweep differences (e.g. stepped current ladders) are preserved —
        but without the O(n_sweeps) rebuild on every access.

        Falls back to ``setSweep`` + ``sweepEpochs`` if the cached table could not
        be built (variable/unusual protocols).

        Raises
        ------
        RuntimeError
            If no epoch information can be found.
        """
        # --- Primary path: cached per-sweep epoch waveforms ---
        if self._epoch_waveforms is not None:
            try:
                epochs = self._epochs_from_waveform(self._epoch_waveforms[sweep_index])
                if epochs:
                    return epochs
            except (IndexError, AttributeError):
                pass

        # --- Fallback: sweepEpochs (rebuilt via setSweep) ---
        try:
            self._abf.setSweep(sweep_index)
            epochs = self._epochs_from_waveform(self._abf.sweepEpochs)
            if epochs:
                return epochs
        except AttributeError:
            pass

        raise RuntimeError(
            f"Cannot parse epochs for sweep {sweep_index} of '{self.filename}'. "
            "Neither epochTable nor sweepEpochs is available. "
            "Verify that the ABF file was recorded with a protocol that defines epochs."
        )

    def _validate_sweep_index(self, sweep_index: int) -> None:
        if sweep_index < 0 or sweep_index >= self.n_sweeps:
            raise IndexError(
                f"sweep_index {sweep_index} out of range — "
                f"'{self.filename}' has {self.n_sweeps} sweeps (0–{self.n_sweeps - 1})."
            )

    def __repr__(self) -> str:
        return (
            f"Recording('{self.filename}', "
            f"{self.n_sweeps} sweeps, "
            f"{self.sampling_rate_hz:.0f} Hz)"
        )
