"""定时采样 GPU 板卡功耗，并按实际训练时长估算能耗。"""

import os
from math import isfinite
import subprocess
from threading import Event, Thread
from time import perf_counter


class EnergyMonitor:
    def __init__(self, device, cfg):
        self.cfg = cfg
        self.device = device
        self.points = []
        self.failed_samples = 0
        self.stop = Event()
        self.shutdown = None
        self.source = "unavailable_cpu" if device.type == "cpu" else "unavailable_gpu"
        self.read_power = None

    def __enter__(self):
        if self.device.type == "cuda":
            visible = os.getenv("CUDA_VISIBLE_DEVICES")
            index = self.device.index or 0
            gpu = visible.split(",")[index].strip() if visible else str(index)
            try:
                import pynvml

                pynvml.nvmlInit()
                self.shutdown = pynvml.nvmlShutdown
                handle = (
                    pynvml.nvmlDeviceGetHandleByIndex(int(gpu))
                    if gpu.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(gpu)
                )
                read = lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
                read()
                self.read_power, self.source = read, "nvml"
            except (ImportError, RuntimeError, OSError, ValueError):
                pass
            except Exception as exc:
                if not type(exc).__name__.startswith("NVMLError"):
                    raise
            if self.read_power is None:
                def query_power():
                    result = subprocess.run(
                        ["nvidia-smi", "-i", gpu, "--query-gpu=power.draw",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, check=True, timeout=4,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    return float(result.stdout.strip())

                self.read_power, self.source = query_power, "nvidia-smi"
        self.started = perf_counter()
        if self.read_power is not None:
            self.thread = Thread(target=self._sample, daemon=True)
            self.thread.start()
        return self

    def _sample(self):
        while not self.stop.is_set():
            try:
                power = self.read_power()
                if isfinite(power) and power >= 0:
                    self.points.append((perf_counter() - self.started, power))
                else:
                    self.failed_samples += 1
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
                self.failed_samples += 1
            except Exception as exc:
                if not type(exc).__name__.startswith("NVMLError"):
                    raise
                self.failed_samples += 1
            self.stop.wait(self.cfg["power_sample_seconds"])

    def __exit__(self, *_):
        self.duration = perf_counter() - self.started
        self.stop.set()
        if self.read_power is not None:
            self.thread.join()
        if self.shutdown is not None:
            self.shutdown()

    def report(self):
        points = [(t, w) for t, w in self.points if t <= self.duration]
        mean = kwh = None
        if len(points) >= 2:
            samples = [(0, points[0][1]), *points, (self.duration, points[-1][1])]
            watt_seconds = sum(
                (end - start) * (first + last) / 2
                for (start, first), (end, last) in zip(samples, samples[1:])
            )
            mean = watt_seconds / self.duration
            kwh = watt_seconds / 3_600_000
        price = self.cfg["electricity_cny_per_kwh"]
        carbon = self.cfg["carbon_kg_co2_per_kwh"]
        return {
            "duration_seconds": self.duration,
            "average_power_w": mean,
            "estimated_energy_kwh": kwh,
            "estimated_electricity_cost_cny": kwh * price if kwh is not None else None,
            "estimated_carbon_kg_co2": kwh * carbon if kwh is not None else None,
            "electricity_cny_per_kwh": price,
            "carbon_kg_co2_per_kwh": carbon,
            "power_source": self.source if points else f"unavailable_{self.device.type}",
            "power_scope": "GPU board" if self.device.type == "cuda" else "CPU power unavailable",
            "measurement_window": "training loop including validation and checkpoint writes",
            "min_power_w": min((w for _, w in points), default=None),
            "max_power_w": max((w for _, w in points), default=None),
            "sample_span_seconds": points[-1][0] - points[0][0] if points else 0,
            "failed_samples": self.failed_samples,
            "power_samples": len(points),
            "power_sample_seconds": self.cfg["power_sample_seconds"],
        }
