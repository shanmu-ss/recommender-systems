"""Idempotent DB seeding: items + dataset interactions from artifacts/serving.

Runs before uvicorn in the container entrypoint; skips itself if already loaded.
"""

import gzip
import os
import time

import psycopg

DSN = os.environ.get("DATABASE_URL", "postgresql://steamrec:steamrec@db:5432/steamrec")
ART = os.environ.get("ARTIFACTS_DIR", "/artifacts")


def wait_for_db(timeout=90):
    t0 = time.time()
    while True:
        try:
            with psycopg.connect(DSN, connect_timeout=3):
                return
        except Exception:
            if time.time() - t0 > timeout:
                raise
            time.sleep(2)


def main():
    wait_for_db()
    with psycopg.connect(DSN) as conn:
        done = conn.execute("SELECT v FROM meta_kv WHERE k = 'seeded'").fetchone()
        if done:
            print("[load_db] already seeded — skipping")
            return
        print("[load_db] seeding items ...")
        with conn.cursor() as cur, open(f"{ART}/serving/items.csv") as f:
            header = f.readline()  # iidx,item_id,name,genres,price_num,is_free,release_year,developer
            with cur.copy("COPY items (iidx, item_id, name, genres, price, is_free, release_year, developer) FROM STDIN WITH (FORMAT csv)") as cp:
                for line in f:
                    cp.write(line)
        print("[load_db] seeding interactions (1.95M rows) ...")
        with conn.cursor() as cur, gzip.open(f"{ART}/serving/interactions.csv.gz", "rt") as f:
            f.readline()  # uidx,iidx,date,period
            with cur.copy("COPY interactions (uidx, iidx, ts, period) FROM STDIN WITH (FORMAT csv)") as cp:
                for line in f:
                    cp.write(line)
        conn.execute("INSERT INTO meta_kv (k, v) VALUES ('seeded', now()::text)")
        conn.commit()
        n_i = conn.execute("SELECT count(*) FROM items").fetchone()[0]
        n_x = conn.execute("SELECT count(*) FROM interactions").fetchone()[0]
        print(f"[load_db] done: {n_i:,} items, {n_x:,} interactions")


if __name__ == "__main__":
    main()
