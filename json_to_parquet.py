"""
AIS JSON -> Parquet dönüştürücü (Freebird, Boğaz Hackathonu)

Kullanım:
    python json_to_parquet.py <ais_klasoru> <cikis_klasoru> [--workers 4]

Çıktı:
    <cikis>/vessels.parquet              gemi başına bir satır (gün + track_id)
    <cikis>/positions/ais_YYYY-MM-DD.parquet   konum kayıtları, gün başına bir dosya

Veri HAM bırakılır (temizlik ayrı adım). Yalnızca tipler sabitlenir.
Okuma:
    import pandas as pd
    pos = pd.read_parquet("<cikis>/positions")          # tüm günler
    ves = pd.read_parquet("<cikis>/vessels.parquet")
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

VESSEL_FIELDS = ["track_id", "ship_type", "ais_class", "a", "b", "c", "d",
                 "length_m", "beam_m", "draft_m"]

VESSEL_SCHEMA = pa.schema([
    ("date", pa.string()),
    ("track_id", pa.int64()),
    ("ship_type", pa.int16()),
    ("ais_class", pa.string()),
    ("a", pa.float32()), ("b", pa.float32()),
    ("c", pa.float32()), ("d", pa.float32()),
    ("length_m", pa.float32()), ("beam_m", pa.float32()),
    ("draft_m", pa.float32()),
    ("n_positions", pa.int32()),
])

POS_SCHEMA = pa.schema([
    ("track_id", pa.int64()),
    ("ts", pa.int64()),
    ("lat", pa.float64()),
    ("lon", pa.float64()),
    ("sog", pa.float32()),
    ("cog", pa.float32()),
    ("heading", pa.float32()),
    ("rot_raw", pa.float32()),
    ("rot_deg_min", pa.float32()),
])


def _num(x):
    """Sayıya çevrilemeyen her şeyi None yap (ham veride string/garip değer olabilir)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _int(x):
    v = _num(x)
    return None if v is None else int(v)


def convert_day(json_path: Path, out_dir: Path):
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    date = d.get("date") or json_path.stem.replace("ais_", "")

    ves = {name: [] for name in VESSEL_SCHEMA.names}
    pos = {name: [] for name in POS_SCHEMA.names}

    for v in d.get("vessels", []):
        tid = _int(v.get("track_id"))
        plist = v.get("positions") or []
        ves["date"].append(date)
        ves["track_id"].append(tid)
        ves["ship_type"].append(_int(v.get("ship_type")))
        ac = v.get("ais_class")
        ves["ais_class"].append(None if ac is None else str(ac))
        for k in ["a", "b", "c", "d", "length_m", "beam_m", "draft_m"]:
            ves[k].append(_num(v.get(k)))
        ves["n_positions"].append(len(plist))

        for p in plist:
            pos["track_id"].append(tid)
            pos["ts"].append(_int(p.get("ts")))
            for k in ["lat", "lon", "sog", "cog", "heading", "rot_raw", "rot_deg_min"]:
                pos[k].append(_num(p.get(k)))

    vt = pa.table(ves, schema=VESSEL_SCHEMA)
    pt = pa.table(pos, schema=POS_SCHEMA)
    # zaman + gemi sırasına diz: sonraki adımlar (iz kesme, interpolasyon) için şart
    pt = pt.sort_by([("track_id", "ascending"), ("ts", "ascending")])
    pq.write_table(pt, out_dir / "positions" / f"ais_{date}.parquet",
                   compression="zstd")
    return date, vt, pt.num_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    files = sorted(src.glob("ais_*.json"))
    if not files:
        sys.exit(f"{src} içinde ais_*.json bulunamadı")
    (dst / "positions").mkdir(parents=True, exist_ok=True)

    vessel_tables, total = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert_day, f, dst) for f in files]
        for i, fu in enumerate(futs, 1):
            date, vt, n = fu.result()
            vessel_tables.append(vt)
            total += n
            print(f"[{i:2d}/{len(files)}] {date}: {vt.num_rows} gemi, {n} konum", flush=True)

    pq.write_table(pa.concat_tables(vessel_tables), dst / "vessels.parquet",
                   compression="zstd")
    print(f"Bitti: {len(files)} gün, {total:,} konum kaydı -> {dst}")


if __name__ == "__main__":
    main()
