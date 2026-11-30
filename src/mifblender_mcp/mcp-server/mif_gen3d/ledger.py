# Copyright 2026 Mifsopo. All Rights Reserved.
"""jobs.jsonl: the one record of every cloud generation - what was asked, what was sent, what came back.

ONE SOURCE OF TRUTH. A job's state is the fold of its events, in order; there is no second job file to drift from it.
Events: sending (before a paid request leaves), submitted (the service's job id), unknown (the request may have
reached the service and no answer came), state (a poll's answer), stage (the next paid stage of a multi-stage job was
sent), fetched (files are in the cache), failed.

A ROW BEFORE EVERY PAID REQUEST. None of the services surveyed offers an idempotency key, and one says a
create whose answer was lost may still have run. So "sending" is written before the request; if no answer comes the
job is "unknown", and the same request key is refused until the person has looked at the service's own task list and
says retry_unknown=true - the rule rbx_asset_upload's uploads.jsonl keeps for uploads.

A TORN LINE refuses every write: these guards read this file, and a line that does not parse may be the one that says
a job was sent.
"""
import datetime
import json
import os
import threading
import time
import uuid

from . import core

_LOCK = threading.Lock()
FINAL = ("succeeded", "failed", "canceled")


def path():
    return os.path.join(core.home(), "jobs.jsonl")


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_job_id():
    return "g3_" + uuid.uuid4().hex[:12]


def read():
    """(events, error). error names the first line that is not a record."""
    p = path()
    if not os.path.exists(p):
        return [], None
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                return out, "line %d of %s is not a record (a torn write?)" % (i, p)
            if not isinstance(row, dict) or not isinstance(row.get("job"), str) or not isinstance(row.get("event"), str):
                return out, "line %d of %s is not a job record" % (i, p)
            out.append(row)
    return out, None


def append(job, event, **fields):
    """Write one event. Never holds a key: every value passes core.redact first."""
    row = {"t": now_iso(), "job": job, "event": event}
    row.update(fields)
    row = core.redact(row)
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    with _LOCK:
        with open(path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return row


def jobs():
    """({job id: folded state}, error)."""
    events, err = read()
    out = {}
    for ev in events:
        j = out.setdefault(ev["job"], {"job": ev["job"], "events": 0})
        j["events"] += 1
        for k, v in ev.items():
            if k in ("t", "event"):
                continue
            j[k] = v
        j["lastEvent"] = ev["event"]
        j["updated"] = ev["t"]
        if ev["event"] == "sending":
            j.setdefault("created", ev["t"])
            j["state"] = "sending"
        elif ev["event"] == "unknown":
            j["state"] = "unknown"
        elif ev["event"] == "fetched":
            j["fetched"] = True
    return out, err


def by_key(key, all_jobs=None):
    js = all_jobs if all_jobs is not None else jobs()[0]
    return [j for j in js.values() if j.get("key") == key]


def spent_today(provider, all_jobs=None):
    """Credits this provider's jobs were estimated at, for jobs that began today (UTC) and did not fail uncharged."""
    js = all_jobs if all_jobs is not None else jobs()[0]
    today = time.strftime("%Y-%m-%d", time.gmtime())
    total = 0.0
    for j in js.values():
        if j.get("provider") != provider or not str(j.get("created") or "").startswith(today):
            continue
        if j.get("state") == "failed" and not j.get("charged"):
            continue
        total += float(j.get("credits") or 0)
    return total
