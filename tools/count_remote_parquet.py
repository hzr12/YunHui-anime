"""Analyst helper: count rating values from a remote parquet via HTTP range reads."""
import sys, io, time, collections
import requests, urllib3
urllib3.disable_warnings()
import pyarrow.parquet as pq

class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.s = requests.Session(); self.s.verify = False
        r = self.s.head(url, allow_redirects=True, timeout=90)
        self.url = r.url
        self.size = int(r.headers.get("Content-Length", 0))
        self.pos = 0
        self.n = 0
        print("resolved", r.status_code, self.size, flush=True)
    def seekable(self): return True
    def readable(self): return True
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def tell(self): return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n <= 0: return b""
        end = min(self.pos + n, self.size) - 1
        r = self.s.get(self.url, headers={"Range": "bytes=%d-%d" % (self.pos, end)}, timeout=180)
        if r.status_code not in (200, 206): raise IOError(r.status_code)
        self.n += 1
        self.pos += len(r.content)
        return r.content

url = sys.argv[1]; col = sys.argv[2]
max_rg = int(sys.argv[3]) if len(sys.argv) > 3 else None
t0 = time.time()
f = HTTPFile(url)
pf = pq.ParquetFile(f)
print("rows", pf.metadata.num_rows, "row_groups", pf.metadata.num_row_groups, flush=True)
cnt = collections.Counter(); total = 0
for i in range(pf.metadata.num_row_groups):
    if max_rg is not None and i >= max_rg: break
    tbl = pf.read_row_group(i, columns=[col])
    vals = tbl.column(0).to_pylist()
    cnt.update(v if isinstance(v, str) else str(v) for v in vals)
    total += len(vals)
    if i % 10 == 0:
        print("rg", i, "rows", total, "secs %.1f" % (time.time()-t0), "reqs", f.n, dict(cnt), flush=True)
print("TOTAL", total, dict(cnt), "secs %.1f" % (time.time()-t0), "reqs", f.n, flush=True)
