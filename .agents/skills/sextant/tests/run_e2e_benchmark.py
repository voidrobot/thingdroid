"""Automated E2E benchmark evaluation runner for Sextant across multiple repositories."""

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmark_qa.json"
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
PYTHON_BIN = WORKSPACE_ROOT / ".venv" / "bin" / "python"
SEXTANT_RUN = WORKSPACE_ROOT / ".agents" / "skills" / "sextant" / "scripts" / "run.py"


def run_cmd(cmd: List[str]) -> subprocess.CompletedProcess:
    env = dict(sys.modules["os"].environ)
    env["PYTHONPATH"] = str(SEXTANT_RUN.parent)
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORKSPACE_ROOT), env=env)


def evaluate_benchmark():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmarks: List[Dict[str, Any]] = json.load(f)

    total_cases = 0
    passed_top1_file_hits = 0
    passed_recall3_file_hits = 0
    passed_line_hits = 0
    passed_shift_hits = 0

    print("=================================================================")
    print("⚓ SEXTANT END-TO-END BENCHMARK EVALUATION ACROSS MULTIPLE REPOS")
    print("=================================================================\n")

    for entry in benchmarks:
        project_rel = entry["project"]
        project_path = WORKSPACE_ROOT / project_rel
        ignore_dirs = entry.get("ignore_dirs", [])
        cases = entry.get("cases", [])

        print(f"\n📁 [Testing Repository: {project_rel}]")
        print(f"  - Target Path: {project_path}")
        print(f"  - Excluded Dirs: {ignore_dirs}")

        # 1. Sync (Initial Cold Start or Warm Sync)
        t0 = time.time()
        sync_cmd = [
            str(PYTHON_BIN),
            str(SEXTANT_RUN),
            "sync",
            "--project-path",
            str(project_path),
            "--json",
        ]
        if ignore_dirs:
            sync_cmd.extend(["--ignore-dirs"] + ignore_dirs)

        sync_res = run_cmd(sync_cmd)
        sync_elapsed = time.time() - t0

        if sync_res.returncode != 0:
            print(f"❌ Cold Start Sync Failed for {project_rel}: {sync_res.stderr}")
            sys.exit(1)

        sync_data = json.loads(sync_res.stdout)
        print(f"  ✅ Cold Start Sync Succeeded in {sync_elapsed:.2f}s (Indexed: {sync_data['indexed_files']} files)")

        # 2. Evaluate QA Queries
        for case in cases:
            total_cases += 1
            cid = case["id"]
            query = case["query"]
            exp_file = case["expected_file"]
            exp_sym = case["expected_symbol"]
            exp_start = case["expected_start_line"]

            print(f"\n  🔍 [QA Case: {cid}] \"{query}\"")
            q_cmd = [
                str(PYTHON_BIN),
                str(SEXTANT_RUN),
                "query",
                "--project-path",
                str(project_path),
                "--query",
                query,
                "--top-k",
                "3",
                "--json",
            ]
            q_res = run_cmd(q_cmd)
            if q_res.returncode != 0:
                print(f"    ❌ Query failed: {q_res.stderr}")
                continue

            results = json.loads(q_res.stdout)
            if not results:
                print(f"    ❌ No results returned for query.")
                continue

            # Check Top-1 vs Recall@3
            top1_hit = exp_file in results[0]["file_path"]
            if top1_hit:
                passed_top1_file_hits += 1
                print(f"    🎯 Top-1 File Hit: {results[0]['file_path']}")
            else:
                print(f"    ⚠️ Top-1 Miss: got '{results[0]['file_path']}', expected '{exp_file}'")

            matched_entry = None
            for rank, item in enumerate(results, start=1):
                if exp_file in item["file_path"]:
                    matched_entry = (rank, item)
                    break

            if matched_entry:
                rank, item = matched_entry
                passed_recall3_file_hits += 1
                top_start = item["line_start"]
                top_link = item["markdown_link"]
                if not top1_hit:
                    print(f"    ✅ Recall@3 File Hit at Rank #{rank}: {item['file_path']}")

                line_match = (top_start == exp_start) or (abs(top_start - exp_start) <= 2)
                if line_match:
                    passed_line_hits += 1
                    print(f"    ✅ JIT Line Hit: {top_link} (expected ~L{exp_start})")
                else:
                    print(f"    ⚠️ Line Discrepancy: expected L{exp_start}, got {top_link}")
            else:
                print(f"    ❌ Recall@3 Miss: '{exp_file}' not found in top 3 results.")

        # 3. Simulate Line Shift on First Case
        if cases:
            shift_case = cases[0]
            target_phys_file = project_path / shift_case["expected_file"]
            print(f"\n  ⚡ [Simulating Physical Line Shift (+15 lines) on {shift_case['expected_file']}]")
            orig_content = target_phys_file.read_text(encoding="utf-8")
            shift_header = "\n".join([f"# SEXTANT TEST SHIFT COMMENT {i}" for i in range(15)]) + "\n"
            target_phys_file.write_text(shift_header + orig_content, encoding="utf-8")

            try:
                # Incremental Warm Sync
                t_warm = time.time()
                warm_cmd = [
                    str(PYTHON_BIN),
                    str(SEXTANT_RUN),
                    "sync",
                    "--project-path",
                    str(project_path),
                    "--json",
                ]
                if ignore_dirs:
                    warm_cmd.extend(["--ignore-dirs"] + ignore_dirs)

                warm_res = run_cmd(warm_cmd)
                warm_elapsed = time.time() - t_warm
                warm_data = json.loads(warm_res.stdout)

                print(f"  ✅ Warm State Incremental Sync: {warm_elapsed:.2f}s (Refreshed: {warm_data['indexed_files']} files)")

                # Re-query shifted symbol
                shift_q_cmd = [
                    str(PYTHON_BIN),
                    str(SEXTANT_RUN),
                    "query",
                    "--project-path",
                    str(project_path),
                    "--query",
                    shift_case["query"],
                    "--top-k",
                    "3",
                    "--json",
                ]
                shift_res = run_cmd(shift_q_cmd)
                shift_results = json.loads(shift_res.stdout) if shift_res.stdout else []
                shifted_item = None
                for it in shift_results:
                    if shift_case["expected_file"] in it["file_path"]:
                        shifted_item = it
                        break
                if not shifted_item and shift_results:
                    shifted_item = shift_results[0]

                expected_shifted_line = shift_case["expected_start_line"] + 15

                if shifted_item and abs(shifted_item["line_start"] - expected_shifted_line) <= 2:
                    passed_shift_hits += 1
                    print(f"  🎯 JIT Real-Time Line Shift Tracking Confirmed! {shifted_item['markdown_link']} (expected ~L{expected_shifted_line})")
                else:
                    got_line = shifted_item["line_start"] if shifted_item else "None"
                    print(f"  ❌ Line shift tracking failed: got L{got_line}, expected L{expected_shifted_line}")

            finally:
                # Restore original file unconditionally
                target_phys_file.write_text(orig_content, encoding="utf-8")
                # Re-sync to restore clean index
                clean_cmd = [str(PYTHON_BIN), str(SEXTANT_RUN), "sync", "--project-path", str(project_path)]
                if ignore_dirs:
                    clean_cmd.extend(["--ignore-dirs"] + ignore_dirs)
                run_cmd(clean_cmd)
                print("  🧹 Original file and clean index restored.")

    print("\n=================================================================")
    print("📊 BENCHMARK SUMMARY")
    print("=================================================================")
    print(f"Total QA Cases: {total_cases}")
    print(f"Top-1 File Accuracy: {passed_top1_file_hits} / {total_cases} ({passed_top1_file_hits/total_cases*100:.1f}%)")
    print(f"Recall@3 File Accuracy: {passed_recall3_file_hits} / {total_cases} ({passed_recall3_file_hits/total_cases*100:.1f}%)")
    print(f"JIT Coordinate Accuracy: {passed_line_hits} / {total_cases} ({passed_line_hits/total_cases*100:.1f}%)")
    print(f"Shift Tracking Success: {passed_shift_hits} / {len(benchmarks)} ({passed_shift_hits/len(benchmarks)*100:.1f}%)")
    print("=================================================================\n")

    if passed_recall3_file_hits < total_cases or passed_line_hits < total_cases or passed_shift_hits < len(benchmarks):
        print("❌ Benchmark did not achieve 100% target. Requires debugging.")
        sys.exit(1)
    else:
        print("🎉 ALL BENCHMARKS PASSED PERFECTLY!")
        sys.exit(0)


if __name__ == "__main__":
    evaluate_benchmark()
