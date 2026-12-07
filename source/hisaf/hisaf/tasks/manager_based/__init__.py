"""Manager-based tasks for HiSAF (locomotion-prior training only).

The avoidance tasks never depend on this package, so an upstream rename of the
Isaac Lab velocity task must not take `import hisaf.tasks` down with it.
"""

try:
    from . import go2_flat_locomotion_basic  # noqa: F401
except Exception as exc:  # pragma: no cover - upstream task layout drift
    print(f"[HiSAF][WARN] manager-based locomotion tasks not registered: {type(exc).__name__}: {exc}")
