#!/usr/bin/env python
"""Runs on one node: keeps `slots_per_gpu` runs going on each visible GPU, pulling the next
unclaimed line from the job file. Several nodes (Slurm array tasks) can run this at the same
time on the shared filesystem; claims use atomic file creation, so no run is done twice.

A run that stops at the time limit (exit 3) is released and resumes from its checkpoint the
next time any worker picks it up. A run that crashes is retried once, then marked failed.

  python scripts/node_worker.py --jobs jobs/all.txt --walltime_h 12 --slots_per_gpu 4
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def job_id(line):
    return hashlib.sha1(line.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--walltime_h", type=float, required=True, help="Slurm --time of this job, in hours")
    ap.add_argument("--slots_per_gpu", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per run")
    ap.add_argument("--margin_min", type=float, default=20, help="stop training this long before walltime")
    ap.add_argument("--min_start_min", type=float, default=30, help="do not start new runs with less time left")
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--max_failures", type=int, default=2)
    ap.add_argument("--runner", default=os.path.join(HERE, "run_one.py"))
    a = ap.parse_args()

    t_start = time.time()
    claims = os.path.join(a.out, "_claims")
    logs = os.path.join(a.out, "_logs")
    os.makedirs(claims, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    lines = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    ngpu = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
    try:
        import torch
        ngpu = torch.cuda.device_count() or ngpu
    except Exception:
        pass
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(ngpu)))).split(",")
    slots = [(g, k) for k in range(a.slots_per_gpu) for g in gpu_ids]
    running = {}
    print(f"[worker] {len(lines)} jobs, GPUs {gpu_ids}, {len(slots)} slots", flush=True)

    def remaining_min():
        return a.walltime_h * 60 - (time.time() - t_start) / 60

    def n_fail(jid):
        p = os.path.join(claims, jid + ".failed")
        return int(open(p).read()) if os.path.exists(p) else 0

    def claim_next():
        for line in lines:
            jid = job_id(line)
            if n_fail(jid) >= a.max_failures or os.path.exists(os.path.join(claims, jid + ".done")):
                continue
            path = os.path.join(claims, jid + ".claim")
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.ctime()} {line}\n".encode())
            os.close(fd)
            return line, jid
        return None, None

    exhausted = False
    while True:
        for slot in slots:
            if slot in running or exhausted or remaining_min() < a.min_start_min:
                continue
            line, jid = claim_next()
            if line is None:
                exhausted = True
                break
            limit_h = max(0.1, (remaining_min() - a.margin_min) / 60)
            cmd = [sys.executable, a.runner, *line.split(), "--out", a.out,
                   "--data", a.data, "--threads", str(a.threads), "--time_limit_h", f"{limit_h:.3f}"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot[0], OMP_NUM_THREADS=str(a.threads))
            lf = open(os.path.join(logs, jid + ".log"), "a")
            lf.write(f"\n### {time.ctime()} {' '.join(cmd)}\n")
            lf.flush()
            running[slot] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), jid, line, lf)
            print(f"[worker] start gpu{slot[0]}.{slot[1]}: {line}", flush=True)
        for slot, (proc, jid, line, lf) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            lf.close()
            del running[slot]
            claim = os.path.join(claims, jid + ".claim")
            if rc == 0:
                os.replace(claim, os.path.join(claims, jid + ".done"))
                print(f"[worker] done: {line}", flush=True)
            elif rc == 3:
                os.remove(claim)  # checkpointed at time limit -> resumable by any worker
                print(f"[worker] checkpointed (time limit): {line}", flush=True)
            else:
                k = n_fail(jid) + 1
                open(os.path.join(claims, jid + ".failed"), "w").write(str(k))
                os.remove(claim)
                exhausted = False  # allow the retry to be picked up
                print(f"[worker] FAILED rc={rc} (attempt {k}): {line}  log: {logs}/{jid}.log", flush=True)
        if not running and (exhausted or remaining_min() < a.min_start_min):
            break
        time.sleep(10)
    print(f"[worker] finished after {(time.time()-t_start)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
