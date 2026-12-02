"""Hashes and JSON output."""
import hashlib
import json
import os


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def write_sha256sums(out_dir, name="SHA256SUMS.txt"):
    lines = []
    for fn in sorted(os.listdir(out_dir)):
        p = os.path.join(out_dir, fn)
        if fn == name or not os.path.isfile(p) or fn.endswith(".part"):
            continue
        lines.append(f"{sha256_file(p)}  {fn}\n")
    with open(os.path.join(out_dir, name), "w") as f:
        f.writelines(lines)
    return len(lines)


def check_sha256sums(out_dir, name="SHA256SUMS.txt"):
    """Return (all_ok, list of mismatched or missing files)."""
    bad = []
    with open(os.path.join(out_dir, name)) as f:
        for line in f:
            h, fn = line.strip().split("  ", 1)
            p = os.path.join(out_dir, fn)
            if not os.path.isfile(p) or sha256_file(p) != h:
                bad.append(fn)
    return (not bad), bad
