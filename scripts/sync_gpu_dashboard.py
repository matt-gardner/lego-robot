#!/usr/bin/env python3
"""Mirror direct GPU logs into the dashboard's existing remote-run format."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sched
import signal
import hashlib
import shlex
import subprocess
import sys
import tempfile
import time


STOP_GRACE = 180  # Seconds a trainer has to save after it is asked to stop.
REMOTE = """
import json, pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
running = subprocess.run(
    ['docker', 'ps', '--format', '{{.Names}}'], check=True,
    capture_output=True, text=True).stdout.splitlines()
logs = {}
paths = []
for filename in ('sft_training.json', 'trajectory_rl.json'):
    paths.extend([root / filename] if (root / filename).exists()
                 else sorted(root.glob('*/' + filename)))
for path in paths:
    log = json.loads(path.read_text())
    logs[pathlib.Path(log['run_config']['output']).name] = log
exports = [path.name for path in root.glob('*-export.json')]
print(json.dumps({'logs': logs, 'running': running, 'exports': exports,
                  'observed_at': time.time()}))
"""

REMOTE_LAUNCH = """
import json, pathlib, subprocess, sys
command = json.loads(pathlib.Path(sys.argv[1]).read_text())
name = sys.argv[2]
if (not isinstance(command, list) or not all(isinstance(item, str) for item in command)
        or command[:2] != ['docker', 'run'] or '--detach' not in command
        or '--name' not in command or command[command.index('--name') + 1] != name):
    raise ValueError('Prepared command must detach the exact named Docker trainer')
python = command.index('python')
image = command[python - 1]
expected = command[python:]
probe = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True)
if probe.returncode:
    if not any(message in probe.stderr.lower()
               for message in ('no such object:', 'no such container:')):
        raise RuntimeError(probe.stderr)
    subprocess.run(command, check=True, stdout=sys.stderr)
    probe = subprocess.run(['docker', 'inspect', name], check=True, capture_output=True, text=True)
container = json.loads(probe.stdout)[0]
if container['Config']['Image'] != image or container['Config']['Cmd'] != expected:
    raise ValueError('Existing container does not match the prepared training command')
if not container['State']['Running']:
    raise RuntimeError('Trainer is stopped; inspect its recovery before restarting')
print(json.dumps({'container': name, 'running': True}))
"""

ARMS = {
    "entity_smolvla_sft_b128_lr3e-06": "b128-lr3e6",
    "entity_smolvla_sft_b64_lr3e-06": "b64-lr3e6",
    "entity_smolvla_sft_b128_lr3e-05": "b128-lr3e5",
    "entity_smolvla_sft_b64_lr3e-05": "b64-lr3e5",
}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".sync-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream)
            stream.write("\n")
            os.fchmod(stream.fileno(), 0o644)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def sync(snapshot, output, job_id, instance_id="i-02ba0e9a61e1c68ef", container_name=None):
    observed = snapshot["observed_at"]
    if not isinstance(observed, (int, float)) or abs(time.time() - observed) > 60:
        raise ValueError("Remote observation is not current")
    result = []
    for name, log in snapshot["logs"].items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid GPU trial directory: {name}")
        trajectory = (
            re.fullmatch(r"curriculum_rl_[0-9]+", name) is not None
            or log.get("rl_estimator") in ("flow-mse", "denoising-grpo")
        )
        if trajectory:
            if container_name is None or "validation" not in log:
                raise ValueError("Trajectory mirrors require an explicit container and validation log")
            active = container_name in snapshot["running"]
            completed = bool(log["steps"] and log["steps"][-1]["step"] >= log["run_config"]["steps"])
            state = "running" if active else "completed" if completed else "failed"
            destination = output / name
            atomic_json(destination / "trajectory_rl.json", log)
            atomic_json(destination / "remote_status.json", {
                "state": state, "observed_at": observed, "heartbeat": observed,
                "job_id": job_id, "instance_id": instance_id,
                "error": None if active or completed else
                "RL trainer is not running before its configured horizon; inspect before retrying.",
            })
            result.append({"arm": name, "state": state, "updates": len(log["steps"])})
            continue
        match = re.fullmatch(
            r"entity_smolvla_sft_(?P<long>long_)?b(?P<batch>[1-9][0-9]*)_lr(?P<lr>[0-9]+e-[0-9]+)", name)
        if match is None:
            raise ValueError(f"Unrecognized GPU trial directory: {name}")
        canonical_arm = ("long-" if match["long"] else "") + f"b{match['batch']}-lr{match['lr']}"
        arm = ARMS.get(name, canonical_arm)
        active = any(f"lego-sweep-{job_id}-{candidate}" in snapshot["running"]
                     for candidate in (arm, canonical_arm))
        if container_name is not None:
            active = container_name in snapshot["running"]
        state = "running" if active else (
            log["status"] if log["status"] in ("completed", "stopped") else "failed")
        phase = log["status"] if active and log["status"] in ("training", "evaluating") else None
        destination = output / name
        atomic_json(destination / "sft_training.json", log)
        atomic_json(destination / "remote_status.json", {
            "state": state, "observed_at": observed, "heartbeat": observed,
            "phase": phase, "phase_observed_at": observed if phase is not None else None,
            "job_id": job_id, "instance_id": instance_id,
            "error": None if active or state in ("completed", "stopped") else
            "Trainer container is not running; inspect sweep runner before retrying.",
        })
        result.append({"arm": arm, "state": state, "updates": len(log["steps"])})
    if not result:
        raise ValueError("No GPU training logs found; dashboard was not updated")
    return result


def remote_request(args, program, arguments):
    try:
        response = subprocess.run([
            "ssh", "-i", "/home/claude/.ssh/lego_gpu_ed25519",
            "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UserKnownHostsFile=" + str(args.known_hosts),
            "-o", "ConnectTimeout=10", "ubuntu@" + args.host,
            "sudo -n python3 -c " + shlex.quote(program) + " " + shlex.join(arguments),
        ], check=True, capture_output=True, text=True, timeout=30)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Remote trainer/dashboard request failed: {error.stderr.strip()}") from error
    return json.loads(response.stdout)


def refresh(args):
    snapshot = remote_request(args, REMOTE, [args.remote_root])
    result = sync(snapshot, args.output, args.job_id, args.instance_id, args.container_name)
    print(json.dumps(result), flush=True)
    if args.container_name and args.container_name not in snapshot["running"]:
        if all(item["state"] == "completed" for item in result):
            return True
        raise RuntimeError("Trainer exited before completing; dashboard records its failed state")
    return (
        set(snapshot["logs"]) == set(ARMS)
        and all(log["status"] == "completed" for log in snapshot["logs"].values())
        and {f"{arm}-export.json" for arm in ARMS.values()}.issubset(snapshot["exports"])
    )


def watch(args):
    scheduler = sched.scheduler()

    def tick():
        try:
            complete = refresh(args)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            print(f"Dashboard sync failed: {error}", file=sys.stderr, flush=True)
            atomic_json(args.output / "sync_status.json", {
                "state": "error", "observed_at": time.time(), "error": str(error),
            })
        else:
            atomic_json(args.output / "sync_status.json", {
                "state": "completed" if complete else "running",
                "observed_at": time.time(), "error": None,
            })
            if complete:
                return
        scheduler.enter(20, 1, tick)

    scheduler.enter(0, 1, tick)
    scheduler.run()


def process_identity(pid):
    """Birth time + command, not PID alone (PID reuse must not adopt a stranger)."""
    probe = subprocess.run(["ps", "-p", str(pid), "-o", "lstart=,args="],
                           capture_output=True, text=True, check=False)
    return probe.stdout.strip() if probe.returncode == 0 else None


def local_watch(args):
    """Explicit native producer. Own the child, no shell/daemon.

    An ``output/STOP`` file is passed to the trainer, which finishes its step,
    saves and exits. A trainer that has not done so after three minutes, or any
    signal to this process, ends it at once; the last timed save remains.
    """
    prepared = json.loads(args.launch_command.read_text())
    if set(prepared) != {"argv", "cwd", "env", "max_seconds", "log_root"}:
        raise ValueError("Local prepared JSON requires argv,cwd,env,max_seconds,log_root")
    argv, cwd, env = prepared["argv"], Path(prepared["cwd"]), prepared["env"]
    if (not isinstance(argv, list) or not argv or
            not all(isinstance(v, str) and v and "\0" not in v for v in argv) or
            not Path(argv[0]).is_absolute() or not Path(argv[0]).is_file() or
            not cwd.is_absolute() or not cwd.is_dir() or
            not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                               for k, v in env.items())):
        raise ValueError("Local launch requires absolute executable/cwd and string argv/env")
    lifetime = prepared["max_seconds"]
    if lifetime is not None and (isinstance(lifetime, bool) or not isinstance(lifetime, (float, int)) or lifetime <= 0):
        raise ValueError("Local max_seconds must be positive, or null to run until the trainer ends")
    log_root = Path(prepared["log_root"])
    if not log_root.is_absolute():
        raise ValueError("Local log_root must be absolute")
    receipt_path = args.output / "local_process.json"
    digest = hashlib.sha256(json.dumps(prepared, sort_keys=True).encode()).hexdigest()
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        identity = process_identity(prior["pid"])
        if identity and identity == prior["identity"]:
            raise RuntimeError("Matching native trainer still alive; reconcile its existing monitor; not launching twice")
        raise RuntimeError("Existing native run receipt; inspect completion/error and use a fresh output, never retry blindly")
    # Reconcile a trainer started without this receipt too, e.g. after an interrupted launch.
    processes = subprocess.run(["ps", "-axo", "pid=,command="], check=True,
                               capture_output=True, text=True).stdout
    signature = " ".join(argv)
    if any(line.strip().partition(" ")[2].lstrip() == signature for line in processes.splitlines()):
        raise RuntimeError("Prepared native trainer already exists without receipt; inspect before retrying")
    child = None
    interrupted = False
    asked = None
    old_handlers = {}
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, stop)
    started = time.monotonic()
    try:
        with (args.output / "trainer.log").open("x") as stream:
            child = subprocess.Popen(argv, cwd=cwd, env={**os.environ, **env},
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            identity = process_identity(child.pid)
            if not identity:
                raise RuntimeError("Native trainer exited before process identity verification")
            atomic_json(receipt_path, {"pid": child.pid, "identity": identity,
                        "prepared_sha256": digest, "argv": argv, "started_at": time.time()})
            next_refresh = 0.
            while True:
                elapsed = time.monotonic() - started
                code = child.poll()
                expired = lifetime is not None and elapsed >= lifetime
                if asked is None and (args.output / "STOP").exists():
                    asked = elapsed
                    if log_root.is_dir():
                        (log_root / "STOP").touch()
                interrupted = interrupted or (asked is not None and code is None and elapsed - asked >= STOP_GRACE)
                terminal = code is not None or interrupted or expired
                if elapsed >= next_refresh or terminal:
                    logs = {}
                    for filename in ("sft_training.json", "live_input_training.json", "summary.json"):
                        path = log_root / filename
                        if path.exists():
                            value = json.loads(path.read_text())
                            # Recovery checkpoints may precede their validation. Preserve earlier
                            # matched measurements in the portable dashboard log, not just RAM history.
                            if filename == 'sft_training.json' and value.get('dense_live') and (log_root/'validation_history.json').is_file():
                                history=json.loads((log_root/'validation_history.json').read_text())
                                if history and all('step' in x and 'set_id' in x for x in history):
                                    value['validation']=history
                            atomic_json(args.output / filename, value)
                            logs[filename] = len(value.get("steps", [])) if isinstance(value, dict) else None
                    state = ("stopped" if interrupted or (asked is not None and code == 0) else "error" if expired else
                             "completed" if code == 0 else "error" if code is not None else "running")
                    status = {"state": state, "observed_at": time.time(), "heartbeat": time.time(),
                              "job_id": args.job_id, "instance_id": "native-local", "pid": child.pid,
                              "elapsed_seconds": elapsed, "returncode": code, "logs": logs,
                              "error": "lifetime exceeded" if expired else
                                       "trainer exited nonzero" if code not in (None, 0) else None}
                    atomic_json(args.output / "sync_status.json", status)
                    atomic_json(args.output / "remote_status.json", status)
                    print(json.dumps(status), flush=True)
                    next_refresh = elapsed + 20
                if terminal:
                    if expired or code not in (None, 0):
                        raise RuntimeError("Native trainer failed; inspect trainer.log and sync_status.json")
                    return
                time.sleep(.2)
    except BaseException as error:
        atomic_json(args.output / "sync_status.json", {
            "state": "error", "observed_at": time.time(), "heartbeat": time.time(),
            "job_id": args.job_id, "instance_id": "native-local", "error": str(error),
            "pid": child.pid if child is not None else None,
        })
        raise
    finally:
        if child is not None:
            # Clean descendants too, even if the group leader exited first.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--local", action="store_true", help="Opt-in native managed argv JSON; no SSH/Docker")
    parser.add_argument("--host", default="172.31.50.157")
    parser.add_argument("--instance-id", default="i-02ba0e9a61e1c68ef")
    parser.add_argument("--known-hosts", type=Path,
                        default=Path("/home/claude/.ssh/lego_gpu_known_hosts"))
    parser.add_argument("--remote-root", default="/home/ubuntu/lego-sweep/output")
    parser.add_argument("--container-name")
    parser.add_argument("--launch-command", type=Path,
                        help="Remote prepared Docker command JSON; launch and automatically mirror every 20 seconds")
    parser.add_argument("--watch", action="store_true",
                        help="Automatically sync every 20 seconds until all four exports complete")
    args = parser.parse_args()
    if args.launch_command is not None:
        if not args.local and not args.container_name:
            parser.error("--launch-command requires --container-name")
        args.watch = True
    if args.local and (args.launch_command is None or args.container_name):
        parser.error("--local requires --launch-command and forbids --container-name")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.watch:
        with (args.output / "dashboard_sync.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.local:
                local_watch(args)
                return
            if args.launch_command is not None:
                print(json.dumps(remote_request(
                    args, REMOTE_LAUNCH, [str(args.launch_command), args.container_name],
                )), flush=True)
            watch(args)
    else:
        complete = refresh(args)
        atomic_json(args.output / "sync_status.json", {
            "state": "completed" if complete else "running",
            "observed_at": time.time(), "error": None,
        })


if __name__ == "__main__":
    main()
