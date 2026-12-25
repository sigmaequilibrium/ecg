"""Areas under the Q wave, the QRS complex and the T wave of ECG recordings."""

__version__ = "1.0.0"


class EcgError(Exception):
    """A problem the user can fix. The command line prints it without a traceback."""


class RecordError(EcgError):
    """One record cannot be analysed. The run stores the reason and goes on."""
