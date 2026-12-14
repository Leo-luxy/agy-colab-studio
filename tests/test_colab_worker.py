import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import colab_worker as cw  # noqa: E402


class TestColabWorkerParsers(unittest.TestCase):
    def test_parse_nvidia_smi_csv(self):
        csv_text = "0, NVIDIA L4, 78, 42, 11264, 23034, 67, 54.20, 72.00, P0\n"
        gpus = cw.parse_nvidia_smi_csv(csv_text)
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g["index"], 0)
        self.assertEqual(g["name"], "NVIDIA L4")
        self.assertEqual(g["utilizationGpuPct"], 78.0)
        self.assertEqual(g["utilizationMemPct"], 42.0)
        self.assertEqual(g["memoryUsedMiB"], 11264.0)
        self.assertEqual(g["memoryTotalMiB"], 23034.0)
        self.assertAlmostEqual(g["memoryUsedPct"], 48.9, places=1)
        self.assertEqual(g["temperatureC"], 67.0)
        self.assertEqual(g["powerDrawW"], 54.2)
        self.assertEqual(g["powerLimitW"], 72.0)
        self.assertEqual(g["pstate"], "P0")

    def test_parse_compute_apps_csv(self):
        csv_text = "1234, /usr/bin/python3, 8192\n5678, python, 512\n"
        apps = cw.parse_compute_apps_csv(csv_text)
        self.assertEqual(len(apps), 2)
        self.assertEqual(apps[0]["pid"], 1234)
        self.assertEqual(apps[0]["processName"], "/usr/bin/python3")
        self.assertEqual(apps[0]["usedMemoryMiB"], 8192.0)

    def test_parse_colab_resources_json(self):
        payload = {
            "memoryUsageBytes": 6442450944,
            "memoryLimitBytes": 136365211648,
            "disks": [
                {"filesystem": "/dev/root", "usedBytes": 30000000000, "availableBytes": 70000000000}
            ],
            "gpus": [
                {
                    "name": "NVIDIA A100-SXM4-40GB",
                    "memoryUsedBytes": 4294967296,
                    "memoryTotalBytes": 42949672960,
                    "gpuUtilization": 0.65,
                }
            ],
        }
        parsed = cw.parse_colab_resources_json(payload)
        self.assertIsNotNone(parsed["ram"])
        self.assertEqual(parsed["ram"]["totalBytes"], 136365211648)
        self.assertIsNotNone(parsed["disk"])
        self.assertEqual(parsed["disk"]["totalBytes"], 100000000000)
        self.assertEqual(len(parsed["gpus"]), 1)
        self.assertEqual(parsed["gpus"][0]["utilizationGpuPct"], 65.0)
        self.assertAlmostEqual(parsed["gpus"][0]["memoryUsedPct"], 10.0, places=1)

    def test_parse_free_and_df(self):
        mem = "               total        used        free      shared  buff/cache   available\nMem:     136365211648 10000000000 100000000000  1000000000 26365211648 120000000000\n"
        df = "Filesystem     1B-blocks        Used   Available Use% Mounted on\n/dev/sda1   120000000000 40000000000 80000000000  34% /content\n"
        ram, disk = cw.parse_free_and_df(mem, df)
        self.assertEqual(ram["totalBytes"], 136365211648)
        self.assertEqual(ram["usedBytes"], 136365211648 - 120000000000)
        self.assertEqual(disk["totalBytes"], 120000000000)
        self.assertEqual(disk["usedBytes"], 40000000000)

    def test_parse_training_progress(self):
        p1 = cw.parse_training_progress("Epoch 3/10 | Step 250/500 | 50.0% | loss=0.3124")
        self.assertEqual(p1["epoch"], "3/10")
        self.assertEqual(p1["step"], "250/500")
        self.assertEqual(p1["progressPct"], 50.0)
        self.assertEqual(p1["loss"], 0.3124)


if __name__ == "__main__":
    unittest.main()
