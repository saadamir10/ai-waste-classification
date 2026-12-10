"""
Measure how much memory and processor time the project uses.

The examiners may ask "how heavy is this model to train and run?". This module
records the answer while training or inference is happening:

``ResourceMonitor``
    A background thread that wakes up once a second and records
      - the RAM used by this Python process (resident set size, in MB),
      - the CPU used by this process, both as a share of the whole machine
        (0-100%) and as "cores' worth" of work (e.g. 4.5 = four and a half
        cores fully busy),
      - the RAM and CPU used by the whole computer (all programs), in percent.
    Named events (such as "stage 2 starts") can be marked on the timeline.

``EpochTimer``
    A Keras callback that records the wall-clock time of every training epoch.

``machine_info``
    A description of the computer: CPU model, cores, RAM, operating system and
    the Python / TensorFlow versions.

Typical use::

    monitor = ResourceMonitor()
    monitor.start()
    ...                      # train or predict
    monitor.mark("stage 2 starts")
    ...
    monitor.stop()
    summary = monitor.summary()
    monitor.plot("results/combined/resources_training.png")
"""

import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import keras
import psutil

BYTES_PER_MB = 1024 * 1024


def get_cpu_model() -> str:
    """Return the processor's marketing name, e.g. "AMD Ryzen 5 5600 6-Core Processor"."""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def machine_info() -> dict:
    """Describe the computer and software versions the measurements were taken on."""
    import tensorflow as tf  # imported here so this module loads quickly in tests

    return {
        "cpu_model": get_cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpu_used": bool(tf.config.list_physical_devices("GPU")),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
    }


class ResourceMonitor:
    """
    Sample RAM and CPU usage once per ``interval`` seconds in a background thread.

    The thread only reads counters from the operating system, so it adds no
    measurable load of its own.
    """

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list[dict] = []
        self.events: list[dict] = []
        self._process = psutil.Process(os.getpid())
        self._n_logical_cores = psutil.cpu_count(logical=True) or 1
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._end_time = 0.0

    # ------------------------------------------------------------- control
    def start(self) -> "ResourceMonitor":
        """Start sampling in the background."""
        self._start_time = time.perf_counter()
        # The first cpu_percent() call only sets a reference point and returns 0,
        # so call it once now; every later call measures since the previous one.
        self._process.cpu_percent(None)
        psutil.cpu_percent(None)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sampling and take one final sample."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        self._take_sample()
        self._end_time = time.perf_counter()

    def __enter__(self) -> "ResourceMonitor":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def elapsed(self) -> float:
        """Seconds since ``start()`` was called."""
        return time.perf_counter() - self._start_time

    def mark(self, label: str) -> None:
        """Record a named event (e.g. "stage 2 starts") at the current time."""
        self.events.append({"label": label, "time_s": round(self.elapsed(), 2)})

    # ------------------------------------------------------------ sampling
    def _run(self) -> None:
        # wait() returns early as soon as stop() is called.
        while not self._stop_event.wait(self.interval):
            self._take_sample()

    def _take_sample(self) -> None:
        try:
            # Sum over all cores, so it can exceed 100% (e.g. 450% = 4.5 cores busy).
            process_cpu = self._process.cpu_percent(None)
            rss_mb = self._process.memory_info().rss / BYTES_PER_MB
        except psutil.Error:
            return
        self.samples.append({
            "time_s": round(self.elapsed(), 2),
            "process_ram_mb": round(rss_mb, 1),
            "process_cpu_percent_of_machine": round(process_cpu / self._n_logical_cores, 1),
            "process_cpu_cores_used": round(process_cpu / 100, 2),
            "system_ram_percent": psutil.virtual_memory().percent,
            "system_cpu_percent": psutil.cpu_percent(None),
        })

    # ------------------------------------------------------------- results
    def peak_ram_mb(self) -> float:
        """Highest process RAM seen so far (MB)."""
        return max((s["process_ram_mb"] for s in self.samples), default=0.0)

    def summary(self) -> dict:
        """Peak and mean values over all samples, plus the total measured time."""

        def stats(key: str) -> dict:
            values = [sample[key] for sample in self.samples]
            if not values:
                return {"mean": None, "peak": None}
            return {"mean": round(sum(values) / len(values), 2), "peak": round(max(values), 2)}

        end = self._end_time or time.perf_counter()
        return {
            "total_time_s": round(end - self._start_time, 1),
            "n_samples": len(self.samples),
            "sample_interval_s": self.interval,
            "process_ram_mb": stats("process_ram_mb"),
            "process_cpu_percent_of_machine": stats("process_cpu_percent_of_machine"),
            "process_cpu_cores_used": stats("process_cpu_cores_used"),
            "system_ram_percent": stats("system_ram_percent"),
            "system_cpu_percent": stats("system_cpu_percent"),
            "events": self.events,
        }

    def plot(self, path: Path | str, title: str = "Resource usage") -> None:
        """Save a two-panel chart: RAM over time (top) and CPU over time (bottom)."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        minutes = [s["time_s"] / 60 for s in self.samples]
        fig, (ax_ram, ax_cpu) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

        ax_ram.plot(minutes, [s["process_ram_mb"] / 1024 for s in self.samples],
                    color="tab:blue", label="This process (GB)")
        ax_ram.set_ylabel("Process RAM (GB)")
        ax_ram_pct = ax_ram.twinx()
        ax_ram_pct.plot(minutes, [s["system_ram_percent"] for s in self.samples],
                        color="tab:grey", alpha=0.6, linestyle=":", label="Whole computer (%)")
        ax_ram_pct.set_ylabel("System RAM used (%)")
        ax_ram_pct.set_ylim(0, 100)
        ax_ram.set_title("Memory")

        ax_cpu.plot(minutes, [s["process_cpu_percent_of_machine"] for s in self.samples],
                    color="tab:red", label="This process")
        ax_cpu.plot(minutes, [s["system_cpu_percent"] for s in self.samples],
                    color="tab:grey", alpha=0.6, linestyle=":", label="Whole computer")
        ax_cpu.set_ylabel("CPU used (% of all cores)")
        ax_cpu.set_ylim(0, 105)
        ax_cpu.set_xlabel("Time since start (minutes)")
        ax_cpu.set_title("Processor")

        for event in self.events:
            for ax in (ax_ram, ax_cpu):
                ax.axvline(event["time_s"] / 60, color="black", linestyle="--", linewidth=1)
            ax_cpu.text(event["time_s"] / 60, 102, f" {event['label']}", fontsize=9,
                        va="top", ha="left")

        # One legend per panel, including the line on the secondary RAM axis.
        lines, labels = ax_ram.get_legend_handles_labels()
        lines2, labels2 = ax_ram_pct.get_legend_handles_labels()
        ax_ram.legend(lines + lines2, labels + labels2, loc="lower right")
        ax_cpu.legend(loc="lower right")
        for ax in (ax_ram, ax_cpu):
            ax.grid(alpha=0.3)

        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)


class EpochTimer(keras.callbacks.Callback):
    """Keras callback that records how many seconds every epoch takes."""

    def __init__(self, stage: str):
        super().__init__()
        self.stage = stage
        self.epoch_seconds: list[float] = []
        self._epoch_start = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_seconds.append(round(time.perf_counter() - self._epoch_start, 2))
