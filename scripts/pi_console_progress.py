"""Show Forge's reported sampling steps when an engine has no console bar."""

import logging
import sys

from tqdm import tqdm


log = logging.getLogger(__name__)
_uninstall = None


def _watch(shared):
    state_class = type(shared.state)
    original = state_class.__setattr__
    had_setter = "__setattr__" in vars(state_class)
    bar = None
    covered = False
    pending = False
    def total_bar():
        return getattr(getattr(shared, "total_tqdm", None), "_tqdm", None)

    baseline = getattr(total_bar(), "n", 0)

    def visible_sampler(active, total):
        if active is bar or active is total_bar() or getattr(active, "disable", True):
            return False
        stream = getattr(active, "fp", None)
        stream = getattr(stream, "_wrapped", stream)
        if not any(stream is dest for dest in (shared.progress_print_out, sys.stdout, sys.stderr)):
            return False
        return (getattr(active, "unit", "it") not in ("B", "bytes", "file", "files")
                and getattr(active, "total", None) in (None, total, total - 1, total + 1))

    def close():
        nonlocal bar
        if bar is not None:
            active, bar = bar, None
            active.close()

    def update(state, name, previous, value):
        nonlocal bar, covered, pending, baseline
        if name == "job":
            if previous != value:
                close()
                covered = pending = False
                baseline = getattr(total_bar(), "n", 0)
            return
        if name == "sampling_steps":
            if not pending or not value:
                return
            previous, value = 0, state.sampling_step
        if not isinstance(value, (int, float)):
            return
        if value <= 0 or value < (previous or 0):
            close()
            covered = pending = False
            baseline = getattr(total_bar(), "n", 0)
        if (value <= 0 or value == previous or not state.job
                or shared.cmd_opts.disable_console_progressbars):
            return
        total = state.sampling_steps
        if not total or total <= 0:
            pending = True
            return
        pending = False

        # A completed or stalled total from a previous stage is not coverage.
        current = getattr(total_bar(), "n", 0)
        advancing = current > baseline
        baseline = current
        if bar is None and advancing:
            return
        with tqdm.get_lock():
            other_bar = any(
                visible_sampler(active, total)
                for active in tuple(getattr(tqdm, "_instances", ()))
            )
        if other_bar:
            close()
            covered = True
            return
        if covered and value >= total:
            return  # avoid flashing a second bar for a completed native pass
        covered = False
        if bar is None:
            bar = tqdm(total=total, desc="Sampling", file=shared.progress_print_out,
                       dynamic_ncols=True)
        bar.total = total
        bar.update(min(value, total) - bar.n)
        if value >= total:
            close()

    def set_attribute(state, name, value):
        watch = name in ("sampling_step", "sampling_steps", "job") and state is shared.state
        previous = getattr(state, name, None) if watch else None
        original(state, name, value)
        if watch:
            try:
                update(state, name, previous, value)
            except (OSError, ValueError):
                log.debug("Could not write sampling progress to the console", exc_info=True)

    def restore():
        if state_class.__setattr__ is set_attribute:
            if had_setter:
                state_class.__setattr__ = original
            else:
                del state_class.__setattr__
        close()

    state_class.__setattr__ = set_attribute
    return restore


def install(*_):
    global _uninstall
    if _uninstall is None:
        from modules import shared
        _uninstall = _watch(shared)


def uninstall():
    global _uninstall
    if _uninstall is not None:
        restore, _uninstall = _uninstall, None
        restore()


try:
    from modules import script_callbacks
except ImportError:
    pass
else:
    script_callbacks.on_app_started(install)
    script_callbacks.on_script_unloaded(uninstall)
