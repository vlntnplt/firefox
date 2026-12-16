#!/usr/bin/env python3
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""Runs the embeddings perf tests on this machine, fetches their CI runs, and puts every machine in one table.
The tests: batch (browser_ml_embeddings_batch_perf.js) and history (browser_urlbar_semantic_history_perf.js).

  embperf.py run [--rounds 3] [--label NAME] [--tests batch,history] [--backends llama.cpp,onnx-native]
  embperf.py ci REVISION [--repo try]
  embperf.py report [--all] [--csv | --html FILE]

The CI runs of a push come from:

  ./mach try fuzzy -q "'ml-perf-embeddings-batch" -q "'semantichistory-perf" --rebuild 3

Every run is a log under <out>/<label>/<revision>/<test>-<backend>-<n>.log (--out, default
artifacts/embperf/results). Copy that folder from one machine to another to merge them: report reads
whatever is there.
Standard library only. `run` is started from a Firefox checkout that has a build, and runs
`./mach perftest` on each test once per backend and round, backends alternated.
"""

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

# name: (test file, CI job name; a backend suffix may follow it)
TESTS = {
    "batch": (
        "toolkit/components/ml/tests/browser/browser_ml_embeddings_batch_perf.js",
        "ml-perf-embeddings-batch",
    ),
    "history": (
        "browser/components/urlbar/tests/browser-ml/browser_urlbar_semantic_history_perf.js",
        "semantichistory-perf",
    ),
}
# The backends to compare when --backends is not given. "default" leaves MOZ_ML_BACKENDS unset. On Linux
# semantic history runs on static embeddings unless llama.cpp is asked for, and CI has those two jobs only.
BACKENDS = {
    "batch": "llama.cpp,onnx-native",
    "history": "llama.cpp,default"
    if sys.platform.startswith("linux")
    else "llama.cpp,onnx-native",
}
CI_BACKENDS = {
    "native": "onnx-native",
    "llama": "llama.cpp",
    "wasm": "onnx",
    None: "default",
}
SUFFIX = re.compile(r"-(NATIVE|LLAMA|WASM)$")
TREEHERDER = "https://treeherder.mozilla.org/api/project"
QUEUE = "https://firefox-ci-tc.services.mozilla.com/api/queue/v1"
HEADLINES = [
    "EMBEDDINGS-QUERY-alone-latency-warm",
    "EMBEDDINGS-QUERY-while-indexing-latency-warm",
    "EMBEDDINGS-HISTORY-25-engine-run-time-warm",
    "EMBEDDINGS-SINGLE-short-engine-run-time-warm",
    "EMBEDDINGS-SINGLE-long-engine-run-time-warm",
    "EMBEDDINGS-HISTORY-25-engine-creation-time-cold",
    "EMBEDDINGS-HISTORY-25-peak-memory",
    "SEMANTICHISTORY-semantic-result-latency-warm",
    "SEMANTICHISTORY-semantic-result-latency-cold",
    "SEMANTICHISTORY-indexing-engine-run-time-warm",
    "SEMANTICHISTORY-engine-creation-time-cold",
    "SEMANTICHISTORY-peak-memory",
]


def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def slug(text):
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-").lower()


def series(path):
    """{series name: median of its samples} for one log."""
    out = {}
    for line in open(path, errors="replace"):
        m = re.search(r"perfMetrics \| (\[.*\])", line)
        if not m:
            continue
        raw = m.group(1).replace('\\"', '"')
        data = None
        for end in range(len(raw), 0, -1):
            if raw[end - 1] != "]":
                continue
            try:
                data = json.loads(raw[:end])
                break
            except ValueError:
                continue
        for d in data or []:
            values = [v for v in d.get("values", []) if v is not None]
            if values:
                out[SUFFIX.sub("", d["name"])] = statistics.median(values)
    return out


def run(args):
    top = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    rev = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"], text=True, cwd=top
    ).strip()
    cpu = cpu_name()
    where = (
        Path(args.out).resolve()
        / (args.label or slug(f"{cpu}-{platform.system()}"))
        / rev
    )
    where.mkdir(parents=True, exist_ok=True)
    (where / "meta.json").write_text(
        json.dumps(
            {
                "cpu": cpu,
                "os": platform.platform(),
                "cores": os.cpu_count(),
                "revision": rev,
            },
            indent=1,
        )
    )
    mach = [sys.executable, "mach"] if sys.platform == "win32" else ["./mach"]
    failed = 0
    for n in range(1, args.rounds + 1):
        for test in args.tests.split(","):
            command = [
                *mach,
                "perftest",
                TESTS[test][0],
                "--mochitest-extra-args=headless",
            ]
            for backend in (args.backends or BACKENDS[test]).split(","):
                taken = len(list(where.glob(f"{test}-{backend}-*.log")))
                log = where / f"{test}-{backend}-{taken + 1}.log"
                env = {k: v for k, v in os.environ.items() if k != "MOZ_ML_BACKENDS"}
                if backend != "default":
                    env["MOZ_ML_BACKENDS"] = backend
                with open(log, "w") as out:
                    code = subprocess.call(
                        command, cwd=top, stdout=out, stderr=subprocess.STDOUT, env=env
                    )
                found = len(series(log))
                failed += code != 0 or not found
                print(
                    f"round {n} {test} {backend}: exit {code}, {found} series -> {log}",
                    flush=True,
                )
    return 1 if failed else 0


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "embperf"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def ci(args):
    pushes = json.loads(
        get(f"{TREEHERDER}/{args.repo}/push/?revision={args.revision}")
    )["results"]
    if not pushes:
        sys.exit(f"No push for {args.revision} on {args.repo}")
    push = pushes[0]
    jobs = []
    while True:
        page = json.loads(
            get(
                f"{TREEHERDER}/{args.repo}/jobs/?push_id={push['id']}&count=2000&offset={len(jobs)}"
            )
        )
        jobs += page["results"]
        if len(page["results"]) < 2000:
            break
    # A job is perftest-<os>-<job name>[-<backend>][-<platform>/<build type>].
    pattern = re.compile(
        r"^perftest-[a-z0-9-]+?-("
        + "|".join(job for _, job in TESTS.values())
        + r")(?:-(native|llama|wasm))?(?:[-/]|$)"
    )
    tests = {job: test for test, (_, job) in TESTS.items()}
    jobs = [(j, pattern.match(j["job_type_name"])) for j in jobs]
    jobs = [(j, m) for j, m in jobs if m]
    if not jobs:
        sys.exit("The push has none of the perf jobs: " + ", ".join(tests))
    rev = push["revision"][:12]
    title = push["revisions"][0]["comments"].splitlines()[0]
    count = defaultdict(int)
    for job, m in sorted(jobs, key=lambda jm: jm[0]["id"]):
        test, backend = tests[m.group(1)], CI_BACKENDS[m.group(2)]
        label = slug(f"ci-{job['platform']}")
        if job["state"] != "completed":
            print(f"{label} {test} {backend}: {job['state']}, skipped")
            continue
        where = Path(args.out).resolve() / label / rev
        where.mkdir(parents=True, exist_ok=True)
        (where / "push.json").write_text(
            json.dumps({"title": title, "timestamp": push["push_timestamp"]})
        )
        count[label, test, backend] += 1
        log = where / f"{test}-{backend}-{count[label, test, backend]}.log"
        log.write_bytes(
            get(
                f"{QUEUE}/task/{job['task_id']}/runs/{job['retry_id']}/artifacts/public/logs/live_backing.log"
            )
        )
        print(
            f"{label} {test} {backend}: {job['result']}, {len(series(log))} series -> {log}"
        )
    return 0


def report(args):
    root = Path(args.out).resolve()
    arms = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for log in sorted(root.glob("*/*/*.log")):
        m = re.match(r"(?:" + "|".join(TESTS) + r")-(.+)-(\d+)\.log$", log.name)
        if not m:
            continue
        for name, value in series(log).items():
            arms[log.parent.parent.name, log.parent.name][m.group(1)][name].append(
                value
            )
    if not arms:
        sys.exit(f"No log under {root}")
    if args.html:
        return html(root, arms, args.html)
    backends = sorted({b for byBackend in arms.values() for b in byBackend})
    known = {n for byBackend in arms.values() for s in byBackend.values() for n in s}
    names = sorted(known) if args.all else [n for n in HEADLINES if n in known]
    sep = "," if args.csv else " | "

    def cell(values):
        if not values:
            return "" if args.csv else "-"
        mid = statistics.median(values)
        return (
            f"{mid:.2f}"
            if args.csv
            else f"{mid:.2f} [{min(values):.1f}..{max(values):.1f}] n={len(values)}"
        )

    head = ["machine", "revision", "series", *backends]
    ratio = len(backends) > 1 and "llama.cpp" in backends
    if ratio:
        head.append("llama.cpp / other")
    print(
        sep.join(head)
        if args.csv
        else "| " + sep.join(head) + " |\n|" + " --- |" * len(head)
    )
    for (label, rev), byBackend in sorted(arms.items()):
        for name in names:
            row = [
                label,
                rev,
                name,
                *[cell(byBackend.get(b, {}).get(name)) for b in backends],
            ]
            if ratio:
                others = [
                    byBackend[b][name]
                    for b in backends
                    if b != "llama.cpp" and byBackend.get(b, {}).get(name)
                ]
                a, b = (
                    byBackend.get("llama.cpp", {}).get(name),
                    others[0] if len(others) == 1 else None,
                )
                row.append(
                    f"{statistics.median(a) / statistics.median(b):.2f}"
                    if a and b and statistics.median(b)
                    else ""
                )
            print(sep.join(row) if args.csv else "| " + sep.join(row) + " |")
    return 0


def html(root, arms, path):
    revisions = {}
    for label, rev in arms:
        meta = root / label / rev / "push.json"
        if rev not in revisions or meta.exists():
            revisions[rev] = (
                json.loads(meta.read_text())
                if meta.exists()
                else {"title": rev, "timestamp": (root / label / rev).stat().st_mtime}
            )
    data = {
        "headlines": HEADLINES,
        "revisions": [
            {"rev": rev, **meta}
            for rev, meta in sorted(revisions.items(), key=lambda r: r[1]["timestamp"])
        ],
        "runs": [
            {"machine": label, "rev": rev, "backends": byBackend}
            for (label, rev), byBackend in sorted(arms.items())
        ],
    }
    template = (Path(__file__).parent / "embperf.html").read_text()
    Path(path).write_text(
        template.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    )
    print(f"Wrote {Path(path).resolve()}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="artifacts/embperf/results")
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--label")
    r.add_argument("--backends")
    r.add_argument("--tests", default=",".join(TESTS))
    c = commands.add_parser("ci")
    c.add_argument("revision")
    c.add_argument("--repo", default="try")
    p = commands.add_parser("report")
    p.add_argument("--all", action="store_true")
    p.add_argument("--csv", action="store_true")
    p.add_argument("--html", metavar="FILE")
    args = parser.parse_args()
    sys.exit({"run": run, "ci": ci, "report": report}[args.command](args))


if __name__ == "__main__":
    main()
