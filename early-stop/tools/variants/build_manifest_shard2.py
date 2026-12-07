#!/usr/bin/env python3
"""Build a range-request manifest for the first N particles of an EMPIAR entry.

Usage:
  python3 -I build_manifest.py <EMPIAR-ID> [--override overrides/<ID>.json]
                               [--no-http] [--entries entries60.json]

Reads the entry from entries60.json, downloads the particle metadata file
(RELION .star or cryoSPARC .cs) into stars/<ID>/ when absent or incomplete,
orders particles by acquisition (micrograph name timestamp or running index,
ties by original row order) and writes manifests/<ID>.json.

Network use: one HEAD plus a whole-file download for the particle metadata,
then per stack one GET of bytes 0-1023 (the MRC main header; its 206 status and
Content-Range give existence and length), plus one HEAD on the first stack.
No particle image data is fetched. At most 2 requests run at once.
Stack headers are cached in manifests/cache/<ID>.stacks.json so reruns are cheap.

Override file keys (all optional): path_prefix_map, path_regex_sub, extra_base_dirs,
single_stack_row_order, sort_regex, sort_key_type, sort_on, sort_source,
companion_url, particle_file_url, comment.

Stdlib only. Downloaded files are parsed as data and never executed.
"""
import argparse
import array
import ast
import datetime
import http.client
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = [2000, 5000, 10000, 20000]
MAXN = NS[-1]
UA = "build_manifest/1.0 (python stdlib)"
MAX_FULL_SEARCHES = 8

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
MON_ALT = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"

# Built-in sort key detectors, tried in order. Named groups are described in
# key_from_match(). "last" means the last match in the name is used.
BUILTIN = [
    ("epu_timestamp",
     r"(?<!\d)(?P<ymd>20\d\d[01]\d[0-3]\d)_(?P<hms>[0-2]\d[0-5]\d(?:[0-5]\d)?)(?!\d)(?:-(?P<i1>\d+))?",
     True),
    ("date_time_other",
     r"(?<![A-Za-z])(?P<b>" + MON_ALT + r")(?P<d>[0-3]\d)_(?P<H>[0-2]\d)[._](?P<M>[0-5]\d)[._](?P<S>[0-5]\d)",
     True),
    ("date_time_other",
     r"(?<!\d)(?P<Y>20\d\d)[-_.]?(?P<m>[01]\d)[-_.]?(?P<d>[0-3]\d)[-_T. ]{1,2}(?P<H>[0-2]\d)[-_.:h]?(?P<M>[0-5]\d)[-_.:m]?(?P<S>[0-5]\d)(?!\d)",
     True),
]
NATURAL_DESC = ("natural sort of the micrograph basename: digit runs compared as integers, "
                "month names next to digits replaced by month numbers, leading cryoSPARC uid stripped")
CS_UID_RE = re.compile(r"^\d{18,}_")
MON_A = re.compile(r"(?i)(?<=\d)(" + MON_ALT + r")(?![A-Za-z])")
MON_B = re.compile(r"(?i)(?<![A-Za-z])(" + MON_ALT + r")(?=\d)")
TOKEN_RE = re.compile(r"\d+|\D+")
DATE_TOKEN_RES = [re.compile(r"(?<!\d)(20\d\d[01]\d[0-3]\d)(?!\d)"),
                  re.compile(r"(?i)(?<!\d)(\d\d(?:" + MON_ALT + r")\d\d)(?!\d)")]


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


# ----------------------------------------------------------------- HTTP

class Http:
    """Persistent HTTPS connections, one per thread, with simple retries."""

    def __init__(self):
        self.local = threading.local()
        self.count = 0
        self.lock = threading.Lock()

    def _conn(self, host, fresh=False):
        conns = getattr(self.local, "conns", None)
        if conns is None:
            conns = self.local.conns = {}
        if fresh and host in conns:
            try:
                conns[host].close()
            except Exception:
                pass
            del conns[host]
        if host not in conns:
            conns[host] = http.client.HTTPSConnection(host, timeout=60)
        return conns[host]

    def request(self, method, url, headers=None, max_body=8192):
        """Returns (status, headers dict lower-cased, body bytes). status 0 on failure."""
        u = urllib.parse.urlsplit(url)
        path = u.path + ("?" + u.query if u.query else "")
        hdrs = {"User-Agent": UA, "Accept-Encoding": "identity"}
        if headers:
            hdrs.update(headers)
        err = None
        for attempt in range(4):
            try:
                c = self._conn(u.netloc, fresh=attempt > 0)
                c.request(method, path, headers=hdrs)
                r = c.getresponse()
                body = b""
                if method != "HEAD":
                    body = r.read(max_body)
                    rest = r.read(1)
                    if rest:
                        # Server ignored the range; drop the connection rather than drain it.
                        self._conn(u.netloc, fresh=True)
                else:
                    r.read()
                with self.lock:
                    self.count += 1
                if r.status in (429, 500, 502, 503, 504):
                    err = "HTTP %d" % r.status
                    time.sleep(2 + 3 * attempt)
                    continue
                return r.status, {k.lower(): v for k, v in r.getheaders()}, body
            except Exception as e:  # network errors: retry on a new connection
                err = "%s: %s" % (type(e).__name__, e)
                time.sleep(1 + 2 * attempt)
        return 0, {"error": err or "failed"}, b""


def quote_url(base, rel):
    return base + urllib.parse.quote(rel, safe="/~!$&'()*,;=:@-._")


# ----------------------------------------------------------------- download

def ensure_particle_file(entry, http, problems):
    url = entry["particle_file_url"]
    d = os.path.join(ROOT, "stars", entry["id"])
    os.makedirs(d, exist_ok=True)
    name = os.path.basename(urllib.parse.urlsplit(url).path) or "particles"
    name = re.sub(r"[^A-Za-z0-9._+-]", "_", name)
    dest = os.path.join(d, name)
    u = urllib.parse.urlsplit(url)
    qurl = "%s://%s%s" % (u.scheme, u.netloc, urllib.parse.quote(urllib.parse.unquote(u.path), safe="/~!$&'()*,;=:@-._"))
    st, hd, _ = http.request("HEAD", qurl)
    remote = int(hd["content-length"]) if st == 200 and "content-length" in hd else None
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if remote is None:
        if have:
            problems.append("particle file HEAD returned status %s; using the local copy of %d bytes unverified" % (st, have))
            return dest
        raise SystemExit("particle file HEAD failed with status %s for %s" % (st, qurl))
    if have == remote:
        return dest
    if have > remote:
        os.remove(dest)
    log("downloading %s (%.1f MB, have %.1f MB)" % (qurl, remote / 1e6, have / 1e6))
    for attempt in range(5):
        rc = subprocess.call(["curl", "-sS", "-f", "-L", "-C", "-", "--retry", "3", "--retry-delay", "5",
                              "-A", UA, "-o", dest, qurl])
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have == remote:
            return dest
        log("curl exit %d, have %d of %d bytes, retrying" % (rc, have, remote))
        time.sleep(5)
    raise SystemExit("download incomplete: %d of %d bytes for %s" % (have, remote, qurl))


# ----------------------------------------------------------------- parsers

class Parsed:
    def __init__(self):
        self.mic_names = []       # unique sort-source names
        self.stack_names = []     # unique stack paths as written in the metadata
        self.mic_ids = array.array("I")
        self.stack_ids = array.array("I")
        self.slices = array.array("I")   # zero based
        self.sort_source = None
        self.columns = []
        self.box_px_metadata = None
        self.pixel_size_A = None
        self.pixel_size_source = None
        self.has_ctf = False
        self.has_class = False
        self.class_columns = []
        self.optics_group_count = None
        self.format = None
        self.problems = []
        self.notes = []


def _fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def parse_star(path, sort_source_pref):
    """Streaming RELION star parser. Handles 3.1+ (data_optics + data_particles) and older single block files."""
    P = Parsed()
    P.format = "relion_star"
    optics_rows = []
    optics_labels = []
    block = None
    labels = []
    in_loop = False
    particle_block = False
    ci = cm = co = None
    maxc = 0
    use_mic = True
    mic_index = {}
    stack_index = {}
    og_seen = set()
    first_row = None
    bad_rows = 0
    n_no_at = 0
    mic_ids, stack_ids, slices = P.mic_ids, P.stack_ids, P.slices
    particle_blocks_seen = 0
    kv = {}

    def setup_particle_block():
        nonlocal ci, cm, co, maxc, use_mic, particle_block
        names = [l for l in labels]
        if b"_rlnImageName" not in names:
            return False
        ci = names.index(b"_rlnImageName")
        cm = names.index(b"_rlnMicrographName") if b"_rlnMicrographName" in names else None
        co = names.index(b"_rlnOpticsGroup") if b"_rlnOpticsGroup" in names else None
        use_mic = cm is not None and sort_source_pref != "image"
        if sort_source_pref == "micrograph" and cm is None:
            P.problems.append("override asks for sort_source micrograph but _rlnMicrographName is absent; using the stack path")
        maxc = max(x for x in (ci, cm, co) if x is not None)
        P.columns = [l.decode("latin-1") for l in names]
        P.sort_source = "rlnMicrographName" if use_mic else "rlnImageName stack path"
        return True

    with open(path, "rb", buffering=1 << 22) as f:
        for raw in f:
            c0 = raw[:1]
            if c0 == b"_":
                parts = raw.split()
                if in_loop:
                    labels.append(parts[0])
                else:
                    kv[parts[0]] = parts[1] if len(parts) > 1 else b""
                continue
            if c0 == b"d" and raw.startswith(b"data_"):
                block = raw.strip()
                labels = []
                in_loop = False
                particle_block = False
                kv = {}
                continue
            if c0 == b"l" and raw.startswith(b"loop_"):
                labels = []
                in_loop = True
                particle_block = False
                continue
            if c0 == b"#" or c0 == b";":
                continue
            line = raw.strip()
            if not line:
                continue
            if not labels:
                continue
            if not particle_block:
                # first data row of a loop: decide what this block is
                if b"_rlnImageName" in labels:
                    if particle_blocks_seen and block is not None:
                        P.notes.append("more than one block with _rlnImageName; rows of block %s appended" % block.decode("latin-1"))
                    particle_blocks_seen += 1
                    setup_particle_block()
                    particle_block = True
                elif block is not None and b"optics" in block:
                    optics_labels = [l.decode("latin-1") for l in labels]
                    optics_rows.append(line.decode("latin-1").split())
                    continue
                else:
                    continue
            parts = line.split(None, maxc + 1)
            if len(parts) <= maxc:
                bad_rows += 1
                continue
            if first_row is None:
                first_row = line.split()
            img = parts[ci]
            at = img.find(b"@")
            if at >= 0:
                try:
                    sl = int(img[:at]) - 1
                except ValueError:
                    bad_rows += 1
                    continue
                sp = img[at + 1:]
            else:
                sl = 0
                sp = img
                n_no_at += 1
            sid = stack_index.get(sp)
            if sid is None:
                sid = stack_index[sp] = len(stack_index)
            key = parts[cm] if use_mic else sp
            mid = mic_index.get(key)
            if mid is None:
                mid = mic_index[key] = len(mic_index)
            if sl < 0:
                bad_rows += 1
                continue
            mic_ids.append(mid)
            stack_ids.append(sid)
            slices.append(sl)
            if co is not None:
                og_seen.add(parts[co])

    if not particle_blocks_seen:
        P.problems.append("no block with _rlnImageName found in the star file")
        return P
    if bad_rows:
        P.problems.append("%d malformed particle rows skipped" % bad_rows)
    if n_no_at:
        P.notes.append("%d rlnImageName values have no index@ prefix; treated as slice 0" % n_no_at)
    P.mic_names = [None] * len(mic_index)
    for k, v in mic_index.items():
        P.mic_names[v] = k.decode("latin-1")
    P.stack_names = [None] * len(stack_index)
    for k, v in stack_index.items():
        P.stack_names[v] = k.decode("latin-1")
    cols = set(P.columns)
    P.has_ctf = "_rlnDefocusU" in cols
    P.has_class = "_rlnClassNumber" in cols
    if P.has_class:
        P.class_columns = ["_rlnClassNumber"]
    # optics
    if optics_rows:
        P.optics_group_count = len(optics_rows)
        row = dict(zip(optics_labels, optics_rows[0]))
        if "_rlnImagePixelSize" in row:
            vals = sorted({r[optics_labels.index("_rlnImagePixelSize")] for r in optics_rows if len(r) == len(optics_labels)})
            P.pixel_size_A = _fnum(row["_rlnImagePixelSize"])
            P.pixel_size_source = "rlnImagePixelSize (data_optics)"
            if len(vals) > 1:
                P.notes.append("optics groups carry different rlnImagePixelSize values: %s" % ", ".join(vals[:8]))
        if "_rlnImageSize" in row:
            P.box_px_metadata = int(_fnum(row["_rlnImageSize"]) or 0) or None
    elif og_seen:
        P.optics_group_count = len(og_seen)
    else:
        P.optics_group_count = 0
    if first_row is not None and len(first_row) == len(P.columns):
        row = dict(zip(P.columns, [x.decode("latin-1") for x in first_row]))
        if P.pixel_size_A is None and "_rlnImagePixelSize" in row:
            P.pixel_size_A = _fnum(row["_rlnImagePixelSize"])
            P.pixel_size_source = "rlnImagePixelSize (particle row)"
        if P.pixel_size_A is None and "_rlnDetectorPixelSize" in row and "_rlnMagnification" in row:
            dp, mag = _fnum(row["_rlnDetectorPixelSize"]), _fnum(row["_rlnMagnification"])
            if dp and mag:
                P.pixel_size_A = round(dp * 1e4 / mag, 5)
                P.pixel_size_source = "rlnDetectorPixelSize*1e4/rlnMagnification (first row)"
        if P.box_px_metadata is None and "_rlnImageSize" in row:
            P.box_px_metadata = int(_fnum(row["_rlnImageSize"]) or 0) or None
    elif first_row is not None:
        P.notes.append("first particle row has %d fields for %d labels; pixel size not read from the row" % (len(first_row), len(P.columns)))
    return P


_NPY_FMT = {("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q",
            ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q",
            ("f", 2): "e", ("f", 4): "f", ("f", 8): "d", ("b", 1): "?"}


def npy_open(path):
    """Returns (file object positioned at data, fields {name: (offset, kind, size, count, endian)}, itemsize, nrows)."""
    f = open(path, "rb", buffering=1 << 22)
    magic = f.read(6)
    if magic != b"\x93NUMPY":
        f.close()
        raise ValueError("not a numpy .npy file (magic %r); cryoSPARC CSDAT or other formats are not supported" % magic)
    major, _minor = f.read(2)
    hlen = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
    header = ast.literal_eval(f.read(hlen).decode("latin-1"))
    descr = header["descr"]
    if not isinstance(descr, list):
        raise ValueError("npy is not a structured array")
    shape = header["shape"]
    nrows = shape[0] if shape else 1
    fields = {}
    off = 0
    for item in descr:
        name, t = item[0], item[1]
        if isinstance(name, tuple):
            name = name[1]
        count = 1
        if len(item) > 2:
            shp = item[2] if isinstance(item[2], tuple) else (item[2],)
            for s in shp:
                count *= s
        if not isinstance(t, str):
            raise ValueError("nested dtype in field %s not supported" % name)
        endian, kind, size = t[0], t[1], int(t[2:] or 0)
        if kind == "O":
            raise ValueError("object field %s not supported" % name)
        if kind == "U":
            size *= 4
        if endian in "|=":
            endian = "<"
        fields[name] = (off, kind, size, count, endian)
        off += size * count
    return f, fields, off, nrows


def _cs_getter(fields, name):
    off, kind, size, count, endian = fields[name]
    if kind == "S":
        return lambda buf, b: buf[b + off:b + off + size].split(b"\0", 1)[0]
    if kind == "U":
        enc = "utf-32-le" if endian == "<" else "utf-32-be"
        return lambda buf, b: buf[b + off:b + off + size].decode(enc).split("\0", 1)[0].encode("latin-1", "replace")
    st = struct.Struct(endian + ("%d" % count if count > 1 else "") + _NPY_FMT[(kind, size)])
    if count > 1:
        return lambda buf, b: st.unpack_from(buf, b + off)
    return lambda buf, b: st.unpack_from(buf, b + off)[0]


def _cs_iter(f, itemsize, nrows, chunk_rows=8192):
    left = nrows
    while left > 0:
        n = min(left, chunk_rows)
        buf = f.read(n * itemsize)
        got = len(buf) // itemsize
        if got == 0:
            break
        yield buf, got
        left -= got
        if got < n:
            break


def parse_cs(path, sort_source_pref, companion_path=None):
    """Streaming cryoSPARC .cs parser (numpy structured array) without numpy."""
    P = Parsed()
    P.format = "cryosparc_cs"
    f, fields, itemsize, nrows = npy_open(path)
    P.columns = list(fields)
    comp_mic = None
    if "blob/path" not in fields or "blob/idx" not in fields:
        f.close()
        P.problems.append("the .cs file has no blob/path and blob/idx fields (fields: %s); "
                          "set companion_url in the override to the .cs that holds them" % ", ".join(list(fields)[:12]))
        return P
    mic_field = "location/micrograph_path" if "location/micrograph_path" in fields else None
    mic_index = {}
    if mic_field is None and companion_path and sort_source_pref != "image":
        cf, cfields, citem, crows = npy_open(companion_path)
        if "uid" in cfields and "location/micrograph_path" in cfields and "uid" in fields:
            gu, gm = _cs_getter(cfields, "uid"), _cs_getter(cfields, "location/micrograph_path")
            comp_mic = {}
            for buf, got in _cs_iter(cf, citem, crows):
                for r in range(got):
                    b = r * citem
                    key = gm(buf, b)
                    mid = mic_index.get(key)
                    if mid is None:
                        mid = mic_index[key] = len(mic_index)
                    comp_mic[gu(buf, b)] = mid
            P.notes.append("micrograph path joined by uid from the companion .cs (%d rows)" % crows)
            P.columns += ["companion:" + c for c in cfields if c not in fields]
        else:
            P.problems.append("companion .cs lacks uid or location/micrograph_path; using blob/path as the sort source")
        cf.close()
    use_mic = (mic_field is not None or comp_mic is not None) and sort_source_pref != "image"
    if comp_mic is not None and use_mic:
        P.sort_source = "location/micrograph_path (companion .cs, joined on uid)"
    elif use_mic:
        P.sort_source = "location/micrograph_path"
    else:
        P.sort_source = "blob/path"
        if sort_source_pref != "image":
            P.notes.append("no location/micrograph_path field; the sort key is read from blob/path")
    gp, gi = _cs_getter(fields, "blob/path"), _cs_getter(fields, "blob/idx")
    gm = _cs_getter(fields, mic_field) if (use_mic and mic_field) else None
    gu = _cs_getter(fields, "uid") if (use_mic and comp_mic is not None) else None
    gog = _cs_getter(fields, "ctf/exp_group_id") if "ctf/exp_group_id" in fields else None
    stack_index = {}
    og_seen = set()
    missing_join = 0
    first = True
    mic_ids, stack_ids, slices = P.mic_ids, P.stack_ids, P.slices
    for buf, got in _cs_iter(f, itemsize, nrows):
        if first:
            first = False
            if "blob/shape" in fields:
                shp = _cs_getter(fields, "blob/shape")(buf, 0)
                P.box_px_metadata = int(shp[0]) if isinstance(shp, tuple) else int(shp)
            if "blob/psize_A" in fields:
                P.pixel_size_A = round(float(_cs_getter(fields, "blob/psize_A")(buf, 0)), 5)
                P.pixel_size_source = "blob/psize_A (first row)"
        for r in range(got):
            b = r * itemsize
            sp = gp(buf, b)
            sid = stack_index.get(sp)
            if sid is None:
                sid = stack_index[sp] = len(stack_index)
            if gm is not None:
                key = gm(buf, b)
                mid = mic_index.get(key)
                if mid is None:
                    mid = mic_index[key] = len(mic_index)
            elif gu is not None:
                mid = comp_mic.get(gu(buf, b))
                if mid is None:
                    missing_join += 1
                    key = b"\xff unmatched uid"
                    mid = mic_index.get(key)
                    if mid is None:
                        mid = mic_index[key] = len(mic_index)
            else:
                mid = mic_index.get(sp)
                if mid is None:
                    mid = mic_index[sp] = len(mic_index)
            mic_ids.append(mid)
            stack_ids.append(sid)
            slices.append(gi(buf, b))
            if gog is not None:
                og_seen.add(gog(buf, b))
    f.close()
    if len(mic_ids) != nrows:
        P.problems.append("npy header declares %d rows but %d were read (truncated file?)" % (nrows, len(mic_ids)))
    if missing_join:
        P.problems.append("%d particles have no uid match in the companion .cs; they sort last" % missing_join)
    P.mic_names = [None] * len(mic_index)
    for k, v in mic_index.items():
        P.mic_names[v] = k.decode("latin-1")
    P.stack_names = [None] * len(stack_index)
    for k, v in stack_index.items():
        P.stack_names[v] = k.decode("latin-1")
    P.has_ctf = "ctf/df1_A" in fields
    P.class_columns = [c for c in fields if c.endswith("/class")]
    P.has_class = bool(P.class_columns)
    P.optics_group_count = len(og_seen) if gog is not None else 0
    return P


# ----------------------------------------------------------------- sort key

DEFAULT_YEAR = 2000  # shard2 patch: override key default_year for names that carry no year


def key_from_match(m, positional=False):
    """Returns (datetime or None, extras tuple).

    Named groups: Y (4 digit year), y (2 digit year), m (month number), b (month name),
    d, H, M, S, ymd (YYYYMMDD), ymd6 (YYMMDD), hms (HHMM or HHMMSS), then i1, i2, ...
    (integers) and s1, s2, ... (strings) as secondary keys in that order.
    A date without a year uses the placeholder year 2000.
    With no named groups all groups are used in order, digits as integers.
    """
    gd = m.groupdict()
    if positional or not gd:
        ex = []
        for g in m.groups():
            if g is None:
                ex.append((0, -1, ""))
            elif g.isdigit():
                ex.append((0, int(g), ""))
            else:
                ex.append((1, 0, g))
        return None, tuple(ex)
    Y = mo = d = None
    H = M = S = 0
    if gd.get("ymd"):
        Y, mo, d = int(gd["ymd"][:4]), int(gd["ymd"][4:6]), int(gd["ymd"][6:8])
    if gd.get("ymd6"):
        Y, mo, d = 2000 + int(gd["ymd6"][:2]), int(gd["ymd6"][2:4]), int(gd["ymd6"][4:6])
    if gd.get("Y"):
        Y = int(gd["Y"])
    if gd.get("y"):
        Y = 2000 + int(gd["y"])
    if gd.get("m"):
        mo = int(gd["m"])
    if gd.get("b"):
        mo = MONTHS.get(gd["b"][:3].lower())
    if gd.get("d"):
        d = int(gd["d"])
    if gd.get("hms"):
        h = gd["hms"]
        H, M = int(h[:2]), int(h[2:4])
        S = int(h[4:6]) if len(h) >= 6 else 0
    if gd.get("H"):
        H = int(gd["H"])
    if gd.get("M"):
        M = int(gd["M"])
    if gd.get("S"):
        S = int(gd["S"])
    dt = None
    if mo and d:
        try:
            dt = datetime.datetime(Y if Y else DEFAULT_YEAR, mo, d, H, M, S)
        except ValueError:
            dt = None
    ex = []
    for k in sorted((k for k in gd if re.fullmatch(r"[is]\d+", k)), key=lambda k: (int(k[1:]), k[0])):
        v = gd[k]
        if k[0] == "i":
            ex.append((0, int(v) if v and v.isdigit() else -1, ""))
        else:
            ex.append((1, 0, v or ""))
    return dt, tuple(ex)


def natural_key(name):
    s = CS_UID_RE.sub("", name)
    s = MON_A.sub(lambda m: "%02d" % MONTHS[m.group(1).lower()], s)
    s = MON_B.sub(lambda m: "%02d" % MONTHS[m.group(1).lower()], s)
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in TOKEN_RE.findall(s))


def build_sort(mic_names, override, problems, notes):
    """Returns dict with type, regex, keys (per micrograph, comparable), dts (per micrograph or None)."""
    sort_on = override.get("sort_on", "basename")
    subj = [n if sort_on == "path" else n.replace("\\", "/").rsplit("/", 1)[-1] for n in mic_names]
    n = len(subj)

    def apply(rx, last, positional=False):
        keys, dts, miss = [None] * n, [None] * n, 0
        for i, s in enumerate(subj):
            m = None
            if last:
                for m in rx.finditer(s):
                    pass
            else:
                m = rx.search(s)
            if m is None:
                miss += 1
                continue
            dt, ex = key_from_match(m, positional)
            dts[i] = dt
            keys[i] = (0, dt or datetime.datetime.min, ex)
        return keys, dts, miss

    res = None
    if override.get("sort_regex"):
        rx = re.compile(override["sort_regex"])
        keys, dts, miss = apply(rx, False)
        has_dt = any(d is not None for d in dts)
        typ = override.get("sort_key_type") or ("date_time_other" if has_dt else "running_index")
        if miss == n:
            problems.append("override sort_regex matches no micrograph name; falling back to detection")
        else:
            res = {"type": typ, "regex": override["sort_regex"], "source": "override", "keys": keys, "dts": dts, "miss": miss}
    if res is None and override.get("sort_key_type") != "running_index":
        for typ, pat, last in BUILTIN:
            rx = re.compile(pat)
            # cheap pre-check on a sample before the full pass
            step = max(1, n // 200)
            sample = subj[::step]
            hit = sum(1 for s in sample if rx.search(s))
            if hit < 0.99 * len(sample):
                continue
            keys, dts, miss = apply(rx, last)
            if miss <= 0.01 * n:
                res = {"type": typ, "regex": pat, "source": "builtin", "keys": keys, "dts": dts, "miss": miss}
                break
    if res is None:
        keys = [(0, datetime.datetime.min, natural_key(s)) for s in subj]
        res = {"type": "running_index", "regex": NATURAL_DESC, "source": "fallback", "keys": keys,
               "dts": [None] * n, "miss": 0}
        notes.append("sort key is the fallback natural sort, not a matched timestamp; check that it follows acquisition order "
                     "or supply sort_regex in an override")
        # distinct date tokens, when the names carry one
        for rx in DATE_TOKEN_RES:
            toks = set()
            ok = 0
            for s in subj:
                m = rx.search(CS_UID_RE.sub("", s))
                if m:
                    ok += 1
                    toks.add(m.group(1).lower())
            if ok >= 0.99 * n and n:
                res["date_tokens"] = len(toks)
                break
    if res["miss"]:
        problems.append("%d of %d micrograph names do not match the sort regex; their particles sort last" % (res["miss"], n))
        big = (1, datetime.datetime.max, ())
        res["keys"] = [k if k is not None else big for k in res["keys"]]
    res["sort_on"] = sort_on
    return res


# ----------------------------------------------------------------- stack resolution

BPP = {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}


def parse_mrc_header(b):
    if len(b) < 224:
        return None
    for en in ("<", ">"):
        nx, ny, nz, mode = struct.unpack_from(en + "4i", b, 0)
        if 0 < nx < 100000 and 0 < ny < 100000 and 0 < nz < 100000000 and 0 <= mode < 200:
            nsymbt = struct.unpack_from(en + "i", b, 92)[0]
            return {"nx": nx, "ny": ny, "nz": nz, "mode": mode, "nsymbt": nsymbt,
                    "endian": "little" if en == "<" else "big",
                    "map_stamp_ok": b[208:212] == b"MAP "}
    return None


class Resolver:
    def __init__(self, entry, override, http):
        self.http = http
        m = re.match(r"(https://[^/]+/empiar/world_availability/\d+/data/)(.*)$", entry["particle_file_url"])
        if not m:
            raise SystemExit("unexpected particle_file_url: " + entry["particle_file_url"])
        self.data_root = m.group(1)
        pdir = urllib.parse.unquote(m.group(2)).rsplit("/", 1)[0] + "/" if "/" in m.group(2) else ""
        bases = []

        def add(b):
            b = b.strip("/")
            b = b + "/" if b else ""
            if b not in bases:
                bases.append(b)
        add(pdir)
        for im in entry.get("imagesets") or []:
            for k in ("directory", "picked_particles_directory"):
                v = im.get(k)
                if isinstance(v, str) and v.startswith("data") and "particle" in (im.get("category") or "").lower():
                    add(v[4:])
        parts = pdir.strip("/").split("/") if pdir else []
        for i in range(len(parts) - 1, -1, -1):
            add("/".join(parts[:i]))
        for im in entry.get("imagesets") or []:
            for k in ("directory", "picked_particles_directory"):
                v = im.get(k)
                if isinstance(v, str) and v.startswith("data"):
                    add(v[4:])
        for b in override.get("extra_base_dirs") or []:
            add(b)
        self.bases = bases[:8]
        self.subs = [(re.compile(a), b) for a, b in (override.get("path_regex_sub") or [])]
        self.pmap = override.get("path_prefix_map") or []
        self.rules = []      # learned (base, n_dropped_components)
        self.lock = threading.Lock()
        self.full_searches = 0

    def normalise(self, p):
        """Returns (cleaned relative path, mapped flag, absolute URL or None)."""
        q = p.replace("\\", "/")
        for rx, rep in self.subs:
            q = rx.sub(rep, q)
        mapped = False
        for a, b in self.pmap:
            if q.startswith(a):
                q = b + q[len(a):]
                mapped = True
                break
        if q.startswith("http://") or q.startswith("https://"):
            return q, True, q
        q = q.lstrip(">")
        comps = [c for c in q.split("/") if c not in ("", ".", "..")]
        return "/".join(comps), mapped, None

    def probe(self, url):
        """One GET of bytes 0-1023. Returns (status, total length or None, body)."""
        st, hd, body = self.http.request("GET", url, headers={"Range": "bytes=0-1023"}, max_body=1024)
        total = None
        if st == 206:
            m = re.search(r"/(\d+)\s*$", hd.get("content-range", ""))
            total = int(m.group(1)) if m else None
        elif st == 200 and hd.get("content-length", "").isdigit():
            total = int(hd["content-length"])
        return st, total, body

    def resolve(self, p):
        """Returns dict url, http_status, content_length, body, and not_probed when the search budget is spent."""
        rel, mapped, absurl = self.normalise(p)
        first = None

        def ok(url, st, cl, body):
            return {"url": url, "http_status": st, "content_length": cl, "body": body}
        if absurl:
            st, cl, body = self.probe(absurl)
            return ok(absurl, st, cl, body)
        comps = rel.split("/")
        if mapped:
            url = quote_url(self.data_root, rel)
            st, cl, body = self.probe(url)
            first = (url, st)
            if st in (200, 206):
                return ok(url, st, cl, body)
        with self.lock:
            rules = list(self.rules)
        for base, drop in rules:
            if drop >= len(comps):
                continue
            url = quote_url(self.data_root, base + "/".join(comps[drop:]))
            st, cl, body = self.probe(url)
            if first is None:
                first = (url, st)
            if st in (200, 206):
                return ok(url, st, cl, body)
        with self.lock:
            allowed = self.full_searches < MAX_FULL_SEARCHES
            if allowed:
                self.full_searches += 1
        if allowed:
            done = set(rules)
            for drop in range(len(comps)):
                for base in self.bases:
                    if (base, drop) in done:
                        continue
                    url = quote_url(self.data_root, base + "/".join(comps[drop:]))
                    st, cl, body = self.probe(url)
                    if first is None:
                        first = (url, st)
                    if st in (200, 206):
                        with self.lock:
                            if (base, drop) not in self.rules:
                                self.rules.append((base, drop))
                        return ok(url, st, cl, body)
        if first is None:
            # search budget used up and no learned rule applies: report without a request
            return {"url": None, "http_status": None, "content_length": None, "body": b"", "not_probed": True}
        return {"url": first[0], "http_status": first[1], "content_length": None, "body": b""}

    def describe(self, p):
        r = self.resolve(p)
        out = {"path": p, "url": r["url"], "http_status": r["http_status"], "content_length": r["content_length"],
               "nx": None, "ny": None, "nz": None, "mode": None, "nsymbt": None}
        if r.get("not_probed"):
            out["not_probed"] = True
        if r["http_status"] in (200, 206):
            h = parse_mrc_header(r["body"])
            if h:
                out.update({k: h[k] for k in ("nx", "ny", "nz", "mode", "nsymbt")})
                if h["endian"] != "little":
                    out["endian"] = h["endian"]
                if not h["map_stamp_ok"]:
                    out["map_stamp_missing"] = True
            else:
                out["header_error"] = "first 1024 bytes do not parse as an MRC header"
        return out


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--override")
    ap.add_argument("--entries", default=os.path.join(ROOT, "entries60.json"))
    ap.add_argument("--no-http", action="store_true", help="parse and sort only; skip stack HEAD and header requests")
    ap.add_argument("--max-n", type=int, default=NS[-1],
                    help="smoke test: list and probe only the first MAX_N particles (default 20000); the manifest is marked partial")
    a = ap.parse_args()
    global MAXN
    MAXN = max(1, min(a.max_n, NS[-1]))

    eid = a.id if a.id.upper().startswith("EMPIAR-") else "EMPIAR-" + a.id
    eid = eid.upper()
    with open(a.entries) as f:
        entries = json.load(f)
    entry = next((e for e in entries if e["id"] == eid), None)
    if entry is None:
        raise SystemExit("%s not in %s" % (eid, a.entries))
    override = {}
    opath = a.override or os.path.join(ROOT, "overrides", eid + ".json")
    if os.path.exists(opath):
        with open(opath) as f:
            override = json.load(f)
        log("using override %s" % opath)
    elif a.override:
        raise SystemExit("override file not found: " + a.override)
    known = {"path_prefix_map", "path_regex_sub", "sort_regex", "sort_key_type", "sort_on", "sort_source",
             "companion_url", "extra_base_dirs", "particle_file_url", "single_stack_row_order", "comment",
             "local_particle_file", "sparse_subset", "default_year"}
    problems, notes = [], []
    for k in override:
        if k not in known:
            problems.append("override key %s is not recognised and was ignored" % k)
    if override.get("particle_file_url"):
        entry = dict(entry, particle_file_url=override["particle_file_url"])

    http = Http()
    t0 = time.time()
    if override.get("default_year"):
        global DEFAULT_YEAR
        DEFAULT_YEAR = int(override["default_year"])
        notes.append("default_year override: names without a year are dated %d" % DEFAULT_YEAR)
    if override.get("local_particle_file"):
        # shard2 patch: a locally built subset of the remote metadata file (rows of the earliest micrographs only)
        local = os.path.join(ROOT, "stars", eid, os.path.basename(override["local_particle_file"]))
        if not os.path.exists(local):
            raise SystemExit("local_particle_file not found: " + local)
    else:
        local = ensure_particle_file(entry, http, problems)
    companion = None
    if override.get("companion_url"):
        companion = ensure_particle_file(dict(entry, particle_file_url=override["companion_url"]), http, problems)

    log("parsing %s (%.1f MB)" % (local, os.path.getsize(local) / 1e6))
    with open(local, "rb") as f:
        magic = f.read(6)
    try:
        if magic == b"\x93NUMPY":
            P = parse_cs(local, override.get("sort_source"), companion)
        else:
            P = parse_star(local, override.get("sort_source"))
    except ValueError as e:
        P = Parsed()
        P.problems.append("particle file could not be parsed: %s" % e)
    problems += P.problems
    notes += P.notes
    total = len(P.mic_ids)
    if override.get("single_stack_row_order") and total:
        # the deposit is one restacked file whose slice i is assumed to be star row i
        P.stack_names = [override["single_stack_row_order"]]
        P.stack_ids = array.array("I", bytes(4 * total))
        P.slices = array.array("I", range(total))
        notes.append("single_stack_row_order override: slice i of the one deposited stack is ASSUMED to be metadata row i; "
                     "the stack paths in the metadata were ignored")
    log("parsed %d particles, %d sort names, %d stacks in %.0f s" % (total, len(P.mic_names), len(P.stack_names), time.time() - t0))

    man = {
        "id": eid, "arm": entry.get("arm"), "particle_file_url": entry["particle_file_url"],
        "software": entry.get("software"), "metadata_format": P.format,
        "total_particles": total, "n_micrographs": len(P.mic_names),
        "n_stack_files_total": len(P.stack_names),
        "sort_source": P.sort_source,
    }
    sel_rows = []
    srt = None
    if total:
        srt = build_sort(P.mic_names, override, problems, notes)
        keys = srt["keys"]
        # particles per distinct key, then walk keys in order until MAXN is covered
        cnt = {}
        mic_ids = P.mic_ids
        per_mic = [0] * len(keys)
        for m in mic_ids:
            per_mic[m] += 1
        for i, k in enumerate(keys):
            cnt[k] = cnt.get(k, 0) + per_mic[i]
        order = sorted(cnt)
        rank = {k: r for r, k in enumerate(order)}
        acc = 0
        cut = -1
        for r, k in enumerate(order):
            acc += cnt[k]
            cut = r
            if acc >= MAXN:
                break
        mic_rank = [rank[k] for k in keys]
        chosen = bytearray(len(keys))
        for i, r in enumerate(mic_rank):
            if r <= cut:
                chosen[i] = 1
        sel = [(mic_rank[m], row) for row, m in enumerate(mic_ids) if chosen[m]]
        sel.sort()
        sel_rows = [row for _, row in sel[:MAXN]]

        dts = [d for d in srt["dts"] if d is not None]
        man["sort_key_type"] = srt["type"]
        man["sort_regex"] = srt["regex"]
        man["sort_regex_source"] = srt["source"]
        man["sort_on"] = srt["sort_on"]
        man["sort_ties"] = "original row order"
        if dts:
            man["time_span_hours"] = round((max(dts) - min(dts)).total_seconds() / 3600.0, 3)
            man["n_sessions"] = len({d.date() for d in dts})
            man["first_timestamp"] = min(dts).isoformat()
            man["last_timestamp"] = max(dts).isoformat()
            if all(d.year == 2000 for d in dts) and not re.search(r"\(\?P<(Y|y|ymd|ymd6)>", srt["regex"]):
                notes.append("micrograph names carry no year; timestamps use the placeholder year 2000")
                if {1, 12} <= {d.month for d in dts}:
                    problems.append("names without a year span both December and January; the order across the year boundary is wrong")
        else:
            man["time_span_hours"] = None
            man["n_sessions"] = srt.get("date_tokens")
        if len(order) <= 1 and len(P.mic_names) > 1:
            problems.append("no usable sort key: every micrograph name yields the same key")
    else:
        man["sort_key_type"] = None
        problems.append("no particles parsed; no usable sort key")

    # stacks referenced by the selection
    stack_local = {}
    stack_list = []
    plist = []
    for row in sel_rows:
        s = P.stack_ids[row]
        j = stack_local.get(s)
        if j is None:
            j = stack_local[s] = len(stack_list)
            stack_list.append(P.stack_names[s])
        plist.append([j, P.slices[row]])

    stacks = [{"path": p, "url": None, "http_status": None, "content_length": None,
               "nx": None, "ny": None, "nz": None, "mode": None, "nsymbt": None} for p in stack_list]
    if stack_list and not a.no_http:
        R = Resolver(entry, override, http)
        # cache of stack headers already read, so a rerun (new sort override, interrupted run) repeats no request
        cdir = os.path.join(ROOT, "manifests", "cache")
        os.makedirs(cdir, exist_ok=True)
        cpath = os.path.join(cdir, eid + ".stacks.json")
        ckey = json.dumps([override.get(k) for k in ("path_prefix_map", "path_regex_sub", "extra_base_dirs",
                                                     "single_stack_row_order", "particle_file_url")], sort_keys=True)
        cache = {}
        if os.path.exists(cpath):
            try:
                with open(cpath) as f:
                    c = json.load(f)
                if c.get("key") == ckey:
                    cache = c.get("stacks") or {}
                    R.rules = [tuple(x) for x in c.get("rules") or []]
            except Exception:
                cache = {}

        def save_cache():
            with open(cpath + ".tmp", "w") as f:
                json.dump({"key": ckey, "rules": R.rules, "stacks": cache}, f)
            os.replace(cpath + ".tmp", cpath)
        todo = [i for i, p in enumerate(stack_list) if p not in cache]
        for i, p in enumerate(stack_list):
            if p in cache:
                stacks[i] = dict(cache[p])
        log("resolving %d stacks, %d cached (bases tried: %s)" % (len(stack_list), len(stack_list) - len(todo),
                                                                   ", ".join(repr(b) for b in R.bases)))

        def keep(i, d):
            stacks[i] = d
            if d["nx"] is not None:
                cache[stack_list[i]] = d
        if todo:
            keep(todo[0], R.describe(stack_list[todo[0]]))
            if stacks[todo[0]]["http_status"] in (200, 206):
                st, hd, _ = http.request("HEAD", stacks[todo[0]]["url"])
                stacks[todo[0]]["head_status"] = st
                stacks[todo[0]]["accept_ranges"] = hd.get("accept-ranges")
            tp = time.time()
            if len(todo) > 1:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    for n, d in enumerate(ex.map(R.describe, [stack_list[i] for i in todo[1:]]), start=1):
                        keep(todo[n], d)
                        if n % 100 == 0:
                            log("  %d of %d stacks, %.1f s per stack" % (n, len(todo), (time.time() - tp) / n))
                            save_cache()
            save_cache()
        man["stack_url_rules"] = [{"base_dir": "data/" + b, "leading_path_components_dropped": d} for b, d in R.rules]
    elif a.no_http:
        notes.append("run with --no-http: stacks were not resolved")

    # checks and byte counts
    n404 = [] if a.no_http else [s for s in stacks if s["http_status"] not in (200, 206)]
    if n404:
        codes = sorted({str(s["http_status"]) for s in n404 if s["http_status"] is not None})
        skipped = sum(1 for s in n404 if s.get("not_probed"))
        problems.append("%d of %d stack files did not resolve to a URL (status %s; %d not probed after %d full searches failed); "
                        "first: %s -> %s" % (len(n404), len(stacks), ",".join(codes) or "none", skipped, MAX_FULL_SEARCHES,
                                             n404[0]["path"], n404[0]["url"]))
        if len(n404) == len(stacks) and not override.get("single_stack_row_order"):
            # look for a single restacked file next to the particle file (2 HEADs at most)
            stem = entry["particle_file_url"].rsplit(".", 1)[0]
            for ext in (".mrcs", ".mrc"):
                st, hd, _ = http.request("HEAD", stem + ext)
                if st == 200:
                    st2, _, body = http.request("GET", stem + ext, headers={"Range": "bytes=0-1023"}, max_body=1024)
                    h = parse_mrc_header(body) if st2 in (200, 206) else None
                    problems.append("a stack named like the particle file exists: %s (content length %s, nz %s, total particles %d). "
                                    "If nz equals the particle count the deposit is probably one restack in star row order; "
                                    "set single_stack_row_order in an override to use it" % (
                                        stem + ext, hd.get("content-length"), h["nz"] if h else None, total))
                    break
    norange = [s for s in stacks if s["http_status"] == 200]
    if norange:
        problems.append("%d stack URLs answered a range request with 200 instead of 206; range fetching may not work; first: %s" % (
            len(norange), norange[0]["url"]))
    nohdr = [s for s in stacks if s["http_status"] in (200, 206) and s["nx"] is None]
    if nohdr:
        problems.append("%d stack files exist but have no readable MRC header; first: %s (%s)" % (
            len(nohdr), nohdr[0]["url"], nohdr[0].get("header_error")))
    psize = []
    for s in stacks:
        b = None
        if s["nx"] is not None:
            bpp = BPP.get(s["mode"])
            if bpp is None:
                s["size_error"] = "mode %s has no fixed bytes per pixel here" % s["mode"]
            else:
                b = s["nx"] * s["ny"] * bpp
                s["bytes_per_pixel"] = bpp
                expect = 1024 + s["nsymbt"] + s["nz"] * b
                if s["content_length"] is not None and expect != s["content_length"]:
                    s["size_mismatch"] = {"expected_from_header": expect}
        psize.append(b)
    badmode = [s for s in stacks if "size_error" in s]
    if badmode:
        problems.append("%d stacks use an MRC mode without a byte size mapping (first mode %s)" % (len(badmode), badmode[0]["mode"]))
    mism = [s for s in stacks if "size_mismatch" in s]
    if mism:
        problems.append("%d stacks have a content length that differs from 1024 + nsymbt + nz*nx*ny*bytes_per_pixel; first: %s has %s, header implies %s" % (
            len(mism), mism[0]["path"], mism[0]["content_length"], mism[0]["size_mismatch"]["expected_from_header"]))
    beyond = 0
    overrun = 0
    first_bad = None
    for j, sl in plist:
        s = stacks[j]
        if s["nz"] is None or psize[j] is None:
            continue
        if sl >= s["nz"]:
            beyond += 1
            first_bad = first_bad or (s["path"], sl, s["nz"])
        if s["content_length"] is not None and 1024 + s["nsymbt"] + (sl + 1) * psize[j] > s["content_length"]:
            overrun += 1
    if beyond:
        problems.append("%d particles have a slice index beyond nz; first: slice %d in %s with nz %d" % (beyond, first_bad[1], first_bad[0], first_bad[2]))
    if overrun:
        problems.append("%d particle byte ranges end beyond the stack content length" % overrun)
    if override.get("single_stack_row_order") and stacks and stacks[0]["nz"] is not None and stacks[0]["nz"] != total:
        problems.append("single_stack_row_order: the stack has nz %d but the metadata has %d particles; the row to slice mapping is not safe" % (
            stacks[0]["nz"], total))
    boxes = sorted({(s["nx"], s["ny"]) for s in stacks if s["nx"] is not None})
    if len(boxes) > 1:
        notes.append("stacks have more than one box size: %s" % boxes[:6])
    if boxes and any(nx != ny for nx, ny in boxes):
        notes.append("non-square images in stack headers: %s" % boxes[:6])
    box = boxes[0][0] if boxes else P.box_px_metadata
    if boxes and P.box_px_metadata and P.box_px_metadata != boxes[0][0]:
        notes.append("metadata box %s differs from MRC header nx %s; box_px reports the header" % (P.box_px_metadata, boxes[0][0]))

    known_sizes = [b for b in psize if b is not None]
    modal = max(set(known_sizes), key=known_sizes.count) if known_sizes else None
    per_n = {}
    mic_of = P.mic_ids
    srt_dts = srt["dts"] if srt else []
    t_first = min((d for d in srt_dts if d is not None), default=None)
    for N in NS:
        if N > total or N > MAXN:
            continue
        sub = plist[:N]
        rows = sel_rows[:N]
        mics = {mic_of[r] for r in rows}
        nbytes = 0
        est = 0
        ranges = 0
        prev = None
        for j, sl in sub:
            b = psize[j]
            if b is None:
                est += 1
                b = modal or 0
            nbytes += b
            if prev is None or prev[0] != j or sl != prev[1] + 1:
                ranges += 1
            prev = (j, sl)
        d = {"n_micrographs_covered": len(mics), "fraction_of_total": round(N / total, 6),
             "bytes_to_fetch": nbytes if (modal is not None) else None,
             "n_stack_files": len({j for j, _ in sub}),
             "n_contiguous_ranges": ranges}
        if est:
            d["particles_with_estimated_size"] = est
        last_dt = srt_dts[mic_of[rows[-1]]] if srt_dts else None
        if last_dt is not None and t_first is not None:
            d["elapsed_hours_at_last_particle"] = round((last_dt - t_first).total_seconds() / 3600.0, 3)
        per_n[str(N)] = d
    if any("particles_with_estimated_size" in d for d in per_n.values()) and modal is not None:
        problems.append("bytes_to_fetch includes particles in unresolved stacks, estimated at %d bytes each" % modal)
    if MAXN < NS[-1]:
        problems.append("partial manifest: run with --max-n %d, so only the first %d particles are listed and probed" % (MAXN, MAXN))
    if total and modal is None and not a.no_http:
        problems.append("bytes_to_fetch is null: no stack header could be read")

    man.update({
        "first_n": per_n,
        "bytes_to_fetch_note": "particle pixel data only; add 1024 bytes per stack if headers are fetched again",
        "stack_http_status_note": "http_status is the status of a GET with Range bytes=0-1023 (206 expected); content_length is the "
                                  "total from Content-Range; the first stack also has head_status from a HEAD",
        "byte_range_formula": "start = 1024 + nsymbt + slice * nx * ny * bytes_per_pixel; length = nx * ny * bytes_per_pixel",
        "box_px": box, "box_px_metadata": P.box_px_metadata,
        "pixel_size_A": P.pixel_size_A, "pixel_size_source": P.pixel_size_source,
        "has_ctf_columns": P.has_ctf, "has_class_number_column": P.has_class, "class_columns": P.class_columns,
        "optics_group_count": P.optics_group_count,
        "n_particles_listed": len(plist),
        "problems": problems, "notes": notes,
        "override_used": override or None,
        "http_requests_made": http.count,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stacks": stacks,
        "particles_first_20000": plist,
    })
    sp = override.get("sparse_subset")
    if sp:
        # shard2 patch: the parsed file holds only the earliest micrographs; report whole-entry numbers from the
        # declared values and keep what was parsed under subset_*
        man["subset_particles_parsed"] = total
        man["subset_micrographs_parsed"] = len(P.mic_names)
        for k in ("time_span_hours", "n_sessions", "first_timestamp", "last_timestamp"):
            man["subset_" + k] = man.get(k)
            if k in sp:
                man[k] = sp[k]
        man["total_particles"] = sp["declared_total_particles"]
        man["total_particles_source"] = sp.get("declared_total_source")
        man["n_micrographs"] = sp["n_micrographs"]
        for N, d in per_n.items():
            d["fraction_of_total"] = round(int(N) / sp["declared_total_particles"], 6)
        notes.append("sparse_subset: only the metadata rows of the earliest %d micrographs were fetched (range requests on the "
                     "name-sorted star); total_particles is the declared count, not a parsed one; n_micrographs, time span and "
                     "sessions come from the directory listing of the stacks" % len(P.mic_names))
    os.makedirs(os.path.join(ROOT, "manifests"), exist_ok=True)
    out = os.path.join(ROOT, "manifests", eid + ".json")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        head = {k: v for k, v in man.items() if k not in ("stacks", "particles_first_20000")}
        s = json.dumps(head, indent=1)
        f.write(s[:-2] + ",\n \"stacks\": [\n")
        f.write(",\n".join("  " + json.dumps(x, separators=(",", ":")) for x in stacks))
        f.write("\n ],\n \"particles_first_20000\": ")
        f.write(json.dumps(plist, separators=(",", ":")))
        f.write("\n}\n")
    os.replace(tmp, out)
    summary = {k: man.get(k) for k in ("id", "total_particles", "n_micrographs", "sort_key_type", "sort_regex_source",
                                        "time_span_hours", "n_sessions", "box_px", "pixel_size_A")}
    summary["bytes_to_fetch"] = {n: d["bytes_to_fetch"] for n, d in per_n.items()}
    summary["stacks_listed"] = len(stacks)
    summary["problems"] = problems
    summary["notes"] = notes
    summary["manifest"] = out
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
