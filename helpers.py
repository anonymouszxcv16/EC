"""
helpers.py — Environment factory and frame preprocessor utilities.

Provides:
- make_env: factory function for JoinGym query-optimisation environments.
- PreprocessFrame: stateless frame preprocessor (resize → grayscale → binarise → flatten)
  used by the Atari/Procgen DQN pipeline.
"""

import json
import os
import re

import cv2
import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root of the JoinGym repository, relative to this file's working directory.
_JOIN_GYM_PREFIX = "../JoinGym/"


# ---------------------------------------------------------------------------
# JoinGym environment factory
# ---------------------------------------------------------------------------

def make_env(seed: int, query_ids, disable_cartesian_product: bool, enable_bushy: bool):
    """Return a thunk that constructs a seeded JoinGym environment.

    The thunk pattern is compatible with vectorised environment launchers
    (e.g. ``gym.vector.AsyncVectorEnv``).

    Parameters
    ----------
    seed:
        Integer seed forwarded to both ``action_space`` and
        ``observation_space``.
    query_ids:
        Collection of query identifiers to load.  Integer IDs resolve to the
        JOB benchmark (``imdb/job``); string IDs resolve to the JoinGym
        benchmark (``imdb/joingym``).
    disable_cartesian_product:
        Passed directly to the JoinGym environment; suppresses Cartesian-
        product join candidates when ``True``.
    enable_bushy:
        When ``True`` the bushy-tree variant is used
        (``join_optimization_bushy-v0``); otherwise the left-deep variant
        (``join_optimization_left-v0``).

    Returns
    -------
    Callable[[], gym.Env]
        A zero-argument thunk that, when called, returns a fully initialised
        and wrapped ``gym.Env``.
    """
    # ------------------------------------------------------------------
    # Load the IMDB schema
    # ------------------------------------------------------------------
    schema_regex = r"(.*)\((.*)\)"
    db_schema: dict[str, list[str]] = {}

    schema_path = os.path.join(_JOIN_GYM_PREFIX, "imdb", "schema.txt")
    with open(schema_path, "r") as f:
        for line in f:
            match = re.match(schema_regex, line.strip())
            if match is None:
                continue
            table_name = match.group(1).strip()
            columns = [col.strip() for col in match.group(2).split(",")]
            db_schema[table_name] = columns

    # ------------------------------------------------------------------
    # Choose the query directory based on the type of query IDs supplied
    # ------------------------------------------------------------------
    sample_id = next(iter(query_ids))
    benchmark = "job" if isinstance(sample_id, int) else "joingym"
    job_base_path = os.path.join(_JOIN_GYM_PREFIX, "imdb", benchmark)

    # ------------------------------------------------------------------
    # Load per-query JSON files
    # ------------------------------------------------------------------
    join_contents: dict = {}
    for qid in query_ids:
        path = os.path.join(job_base_path, f"q{qid}.json")
        with open(path, "r") as fh:
            join_contents[qid] = json.load(fh)

    # ------------------------------------------------------------------
    # Thunk
    # ------------------------------------------------------------------
    def thunk() -> gym.Env:
        env_name = (
            "join_optimization_bushy-v0"
            if enable_bushy
            else "join_optimization_left-v0"
        )
        env = gym.make(
            env_name,
            db_schema=db_schema,
            join_contents=join_contents,
            disable_cartesian_product=disable_cartesian_product,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk


# ---------------------------------------------------------------------------
# Frame preprocessor
# ---------------------------------------------------------------------------

class PreprocessFrame:
    """Stateless frame preprocessor for pixel-based RL environments.

    Pipeline (applied identically on ``reset`` and ``step``):
    1. Optional greyscale conversion (RGB → grey).
    2. Resize to ``(width, height)`` with area interpolation.
    3. Normalise to ``[0, 1]`` then binarise at threshold 0.5.
    4. Flatten to a 1-D float32 vector of length ``width * height``.

    Parameters
    ----------
    width, height:
        Target spatial dimensions after resizing.  Default: 16 × 16.
    grayscale:
        Convert RGB frames to greyscale before resizing.  Default: ``True``.
    """

    def __init__(self, width: int = 16, height: int = 16, grayscale: bool = True):
        self.width = width
        self.height = height
        self.grayscale = grayscale

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Transform a single raw frame into a flat binary vector.

        Parameters
        ----------
        frame:
            Raw observation array in ``uint8`` RGB (H × W × 3) or greyscale
            (H × W) format, as returned by the environment.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(width * height,)`` with values in
            ``{0.0, 1.0}``.
        """
        if self.grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        frame = cv2.resize(
            frame, (self.width, self.height), interpolation=cv2.INTER_AREA
        )

        # Normalise to [0, 1] then binarise.
        frame = (frame / 255.0 > 0.5).astype(np.float32)

        return frame.flatten()  # shape: (width * height,)

    # ------------------------------------------------------------------
    # Public interface (mirrors the Gymnasium reset / step API)
    # ------------------------------------------------------------------

    def reset(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess the initial observation returned by ``env.reset``.

        Parameters
        ----------
        frame:
            Raw first observation of an episode.

        Returns
        -------
        np.ndarray
            Preprocessed flat binary vector.
        """
        return self.preprocess(frame)

    def step(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess an observation returned by ``env.step``.

        Parameters
        ----------
        frame:
            Raw observation following an environment transition.

        Returns
        -------
        np.ndarray
            Preprocessed flat binary vector.
        """
        return self.preprocess(frame)