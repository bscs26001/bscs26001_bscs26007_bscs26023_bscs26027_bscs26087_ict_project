"""Quick smoke checks: run with `python verify_project.py` after pip install."""
import json
from pathlib import Path
from src.db import init_db, load_accidents_df
from src.ingest import seed_demo, ingest_file
from src.scoring import score_road_risk

ROOT=Path(__file__).resolve().parent
db_path=ROOT/'data'/'verify_traffic_risk.db'
rta_db_path=ROOT/'data'/'verify_rta_import.db'
try:
    conn=init_db(db_path)
    if conn.execute('SELECT COUNT(*) FROM accidents').fetchone()[0] == 0:
        seed_demo(conn)
    rows=load_accidents_df(conn)
    assert len(rows)>0, 'sample ingestion produced no accident rows'
    score=score_road_risk(road_class='arterial',hour_of_day=18,lighting='dark',weather_condition='rain')
    assert 0 <= score['risk_probability'] <= 1
    assert abs(sum(score['type_probabilities'].values())-1)<1e-8
    with (ROOT/'notebooks'/'01_eda_and_train.ipynb').open(encoding='utf-8') as f:
        nb=json.load(f)
    assert nb['nbformat']==4 and nb['cells']
    summary=f"OK: demo DB; {len(rows)} sample rows; scoring; notebook JSON ({len(nb['cells'])} cells)"
    rta_file=ROOT/'data'/'RTA.csv'
    if rta_file.exists():
        rta_conn=init_db(rta_db_path)
        added=ingest_file(rta_file,rta_conn)
        stored=rta_conn.execute("SELECT COUNT(*) FROM accidents WHERE source_dataset='rawalpindi_rescue1122'").fetchone()[0]
        assert stored==46187, f'expected 46187 source rows, found {stored}'
        assert ingest_file(rta_file,rta_conn)==0, 'reimport should not add duplicate source rows'
        summary+=f'; {added} RTA rows imported idempotently'
    print(summary)
finally:
    try: conn.close()
    except NameError: pass
    try: rta_conn.close()
    except NameError: pass
    for temp_db in (db_path,rta_db_path):
        if temp_db.exists(): temp_db.unlink()
        for suffix in ('-wal','-shm'):
            sidecar=Path(str(temp_db)+suffix)
            if sidecar.exists(): sidecar.unlink()
