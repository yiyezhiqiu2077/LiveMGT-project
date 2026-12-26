"""Load the paper benchmark defaults for an explicit backend."""
import argparse
from pathlib import Path

from livemgt.config import load_mapping

BACKENDS = ("vanilla", "livemgt", "livemgt_distilled")


def parse_benchmark_arguments(parser, benchmark, argv, *, require_backend=False):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--config", type=Path)
    selector.add_argument("--backend", choices=BACKENDS)
    selected, _ = selector.parse_known_args(argv)
    if selected.backend is None:
        args = parser.parse_args(argv)
        if require_backend or selected.config is not None:
            parser.error("Choose --backend vanilla, livemgt, or livemgt_distilled")
        return args

    path = selected.config or Path(__file__).resolve().parents[1] / "configs/evaluation" / f"{benchmark}.yaml"
    try:
        settings = load_mapping(path)
        if settings["benchmark"] != benchmark:
            raise ValueError(f"{path} configures {settings['benchmark']}, expected {benchmark}")
        defaults = {**settings["defaults"], **settings["backends"][selected.backend]}
        unknown = set(defaults) - {action.dest for action in parser._actions}
        if unknown:
            raise ValueError(f"Unknown benchmark options in {path}: {sorted(unknown)}")
        threshold = settings["required_prefix_threshold"]
        if type(threshold) not in (float, int) or not 0 < threshold <= 1:
            raise ValueError("required_prefix_threshold must be in (0, 1]")
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.error(str(error))

    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.vanilla and selected.backend != "vanilla":
        parser.error("--vanilla cannot be paired with this backend")
    if args.condition_cache_threshold is not None:
        parser.error("Paper evaluation uses the checkpoint prefix profile; remove the threshold override")
    args.paper_prefix_threshold = threshold
    return args


def check_prefix_profile(profile, args):
    expected = getattr(args, "paper_prefix_threshold", None)
    if expected is None:
        return
    if (not profile.sparse_target or not profile.cache_conditioning
            or profile.time_conditioning != "mask_ratio"
            or profile.condition_cache_threshold != expected):
        raise ValueError(f"Paper evaluation requires a sparse mask-ratio model with prefix threshold {expected}")
