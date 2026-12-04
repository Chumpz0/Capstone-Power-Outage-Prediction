"""Project policy, compatible data resolution, and validated build publication.

Local paths are independent of the hosted dataset's historical directory names.
No import downloads data, creates directories, or configures credentials.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
HF_DATASET = "DSCI-Capstone/county-outage-data"
HF_REVISION = "5c01325258aa922bf395da1e39acda7c234fefcf"
TRAIN_FIRST, TRAIN_LAST, VAL_YEAR, TEST_YEAR = 2017, 2023, 2024, 2025
TARGET_PCT, WINDOW_HOURS, HISTORY_PRIOR = 0.05, 24, 20
MIN_DAILY_SNAPSHOT_PCT = 0.90
TOP_SHARE, N_BOOT, SEED = 0.10, 1000, 42
FAMILIES = [
    "tstm_wind",
    "hail",
    "tornado",
    "high_wind",
    "flood",
    "winter",
    "ice_storm",
    "tropical",
    "cold",
    "lightning",
    "wildfire",
    "other",
]
CHECK_FAMILIES = ["tstm_wind", "winter", "high_wind", "hail", "flood", "tornado"]
BASE_FEATURES = ["month", "local_hour", "pre_peak_24h", "pct_out_at_start"]
STORM_FEATURES = [f"n_{family}" for family in FAMILIES]
HISTORY_FEATURES = ["hist_episodes", "hist_outage_rate", "hist_mean_peak"]
FEATURES = BASE_FEATURES + STORM_FEATURES + HISTORY_FEATURES
FEATURE_SET = "base_storm_history"
WANDB_ENTITY = "leslie-ortega-us-georgia-state-university"
WANDB_PROJECT = "CAPSTONE MODEL"


# Stream the file into a SHA-256 digest.
def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sealed_path(path):
    parts = PureWindowsPath(path).parts
    return any(
        "test_labels" in part or part == "test_predictions.parquet"
        or part == "holdout" or part.startswith(("holdout.previous", "holdout.staging-"))
        for part in (part.casefold().rstrip(" .") for part in parts)
    )


# Read the current commit for run provenance.
def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


@dataclass(frozen=True)
class DataSource:
    """A resolved reader path and provenance; local hashes do not verify a Hub revision."""

    path: str
    logical_path: str
    revision: str | None = None

    # Record a local file hash or the pinned remote revision.
    def metadata(self):
        result = {"path": self.path, "logical_path": self.logical_path}
        if _sealed_path(self.logical_path) or (
            not self.revision and _sealed_path(Path(self.path).resolve())
        ):
            raise ValueError("Sealed labels must not be opened for provenance checks")
        if self.revision:
            result.update(hf_dataset=HF_DATASET, hf_revision=self.revision)
        elif Path(self.path).is_file():
            result.update(sha256=sha256(self.path), hf_revision_verified=False)
        return result


@dataclass(frozen=True)
class ProjectPaths:
    """Resolve historical logical names against new local, old local, then pinned Hub paths."""

    root: Path = ROOT
    revision: str = HF_REVISION
    offline: bool = False

    # Directory for cleaned outage and storm tables.
    @property
    def interim(self):
        return self.root / "data/interim"

    # Directory for the released modeling tables.
    @property
    def processed(self):
        return self.root / "data/processed"

    # Directory for saved model runs.
    @property
    def models(self):
        return self.root / "models"

    # Directory for local build caches.
    @property
    def cache(self):
        return self.root / ".cache"

    # Return new and legacy locations without touching file contents.
    def candidates(self, logical):
        logical = str(logical).replace("\\", "/")
        rel = Path(logical)
        if PureWindowsPath(logical).anchor or ".." in rel.parts or any(c in logical for c in "*?[]:"):
            raise ValueError("Expected a project-relative logical data path")
        legacy = self.root / logical
        # Match the specific model-table prefix before the broader processed prefix.
        for prefix, directory in (
            ("processed/model_table/", "data/processed/"),
            ("processed/", "data/interim/"),
            ("data/01_raw/", "data/raw/"),
            ("data/02_combined/", "data/raw/combined/"),
            ("data/reference/", "data/external/"),
            ("holdout/", "data/holdout/"),
        ):
            if logical.startswith(prefix):
                suffix = logical[len(prefix):]
                return self.root / (directory + suffix), legacy
        return legacy, legacy

    # Prefer local data, then use the pinned remote revision when online.
    def resolve(self, logical, *, allow_holdout=False):
        logical = str(logical).replace("\\", "/")
        if _sealed_path(logical) and not allow_holdout:
            raise ValueError("Test labels are sealed until final evaluation")
        partitioned = logical in {
            "data/02_combined/eaglei_outages", "processed/outages_15min", "processed/outages_hourly",
        }
        if not partitioned and not Path(logical).suffix:
            raise ValueError("Expected a data file or a known partitioned dataset")
        for candidate in self.candidates(logical):
            resolved = candidate.resolve()
            if not resolved.is_relative_to(self.root.resolve()):
                raise ValueError("Resolved data path is outside the project")
            if _sealed_path(resolved) and not allow_holdout:
                raise ValueError("Test labels are sealed until final evaluation")
            if resolved.exists():
                if resolved.is_dir():
                    if not partitioned:
                        raise ValueError("Expected a data file")
                    if (self.root.resolve() / "data/holdout").is_relative_to(resolved):
                        raise ValueError("Partitioned dataset contains a protected location")
                return DataSource(resolved.as_posix(), logical)
        if self.offline:
            raise FileNotFoundError(f"No local copy of {logical}")
        if not self.revision or self.revision in {"main", "HEAD"}:
            raise ValueError("A fixed dataset revision is required for remote reads")
        return DataSource(
            f"hf://datasets/{HF_DATASET}@{self.revision}/{logical}",
            logical,
            self.revision,
        )


# Describe resolved sources without attributing a historical revision to local files.
def data_version(paths):
    sources = []
    for item in paths:
        source = (
            item if isinstance(item, DataSource) else DataSource(str(item), str(item))
        )
        sources.append(source.metadata())
    return {"sources": sources}


# Reject failed required invariants; diagnostic tables must be kept separate.
def require_checks(checks, *, name="dataset"):
    failed = [label for label, passed in checks.items() if not bool(passed)]
    if failed:
        raise ValueError(f"{name}: failed checks: {', '.join(failed)}")


# Publish the completed stage and retain the previous directory for recovery.
@contextmanager
def staged_directory(destination):
    destination = Path(destination).resolve()
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    previous = parent / (destination.name + ".previous")
    if previous.exists() and not destination.exists():
        rename_directory(previous, destination)
    stage = Path(
        tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=parent)
    ).resolve()
    if stage.parent != parent or previous.parent != parent:
        raise ValueError("Unsafe build paths")
    try:
        yield stage
        if previous.exists():
            shutil.rmtree(previous)
        had_previous = destination.exists()
        if had_previous:
            rename_directory(destination, previous)
        try:
            rename_directory(stage, destination)
        except OSError:
            if had_previous and not destination.exists():
                rename_directory(previous, destination)
            raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


# Retry transient Windows scanner locks, without hiding persistent publication failures.
def rename_directory(source, destination):
    for attempt in range(6):
        try:
            return source.rename(destination)
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * 2**attempt)


# Export analysis only when a caller supplies a destination; otherwise do nothing.
def export_results(tables, figures=(), directory=None):
    if directory is None:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=True)
    for name, figure in dict(figures).items():
        figure.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")


# Geography and storm taxonomy are shared policy; local hours use majority standard time.
DROPPED_TYPES = ["Drought", "Heat", "Excessive Heat"]

STATE_UTC_OFFSET = {
    "CT": -5,
    "DE": -5,
    "DC": -5,
    "FL": -5,
    "GA": -5,
    "IN": -5,
    "KY": -5,
    "ME": -5,
    "MD": -5,
    "MA": -5,
    "MI": -5,
    "NH": -5,
    "NJ": -5,
    "NY": -5,
    "NC": -5,
    "OH": -5,
    "PA": -5,
    "RI": -5,
    "SC": -5,
    "VT": -5,
    "VA": -5,
    "WV": -5,
    "AL": -6,
    "AR": -6,
    "IL": -6,
    "IA": -6,
    "KS": -6,
    "LA": -6,
    "MN": -6,
    "MS": -6,
    "MO": -6,
    "NE": -6,
    "ND": -6,
    "OK": -6,
    "SD": -6,
    "TN": -6,
    "TX": -6,
    "WI": -6,
    "AZ": -7,
    "CO": -7,
    "ID": -7,
    "MT": -7,
    "NM": -7,
    "UT": -7,
    "WY": -7,
    "CA": -8,
    "NV": -8,
    "OR": -8,
    "WA": -8,
}

TYPE_GROUPS = {
    "tstm_wind": ["Thunderstorm Wind"],
    "hail": ["Hail"],
    "tornado": ["Tornado", "Funnel Cloud"],
    "high_wind": ["High Wind", "Strong Wind"],
    "flood": [
        "Flash Flood",
        "Flood",
        "Heavy Rain",
        "Coastal Flood",
        "Lakeshore Flood",
        "Storm Surge/Tide",
        "Debris Flow",
    ],
    "winter": [
        "Winter Weather",
        "Winter Storm",
        "Heavy Snow",
        "Blizzard",
        "Lake-Effect Snow",
        "Sleet",
    ],
    "ice_storm": ["Ice Storm"],
    "tropical": ["Tropical Storm", "Hurricane (Typhoon)", "Tropical Depression"],
    "cold": ["Extreme Cold/Wind Chill", "Cold/Wind Chill", "Frost/Freeze"],
    "lightning": ["Lightning"],
    "wildfire": ["Wildfire"],
}

FEMA = {
    1: ["CT", "ME", "MA", "NH", "RI", "VT"],
    2: ["NJ", "NY", "PR", "VI"],
    3: ["DE", "MD", "PA", "VA", "DC", "WV"],
    4: ["AL", "FL", "GA", "KY", "MS", "NC", "SC", "TN"],
    5: ["IL", "IN", "MI", "MN", "OH", "WI"],
    6: ["AR", "LA", "NM", "OK", "TX"],
    7: ["IA", "KS", "MO", "NE"],
    8: ["CO", "MT", "ND", "SD", "UT", "WY"],
    9: ["AZ", "CA", "HI", "NV", "GU", "AS", "MP"],
    10: ["AK", "ID", "OR", "WA"],
}
