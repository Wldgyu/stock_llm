"""Keep 30 days of analysis history and each stock's latest ML snapshot.
Run: python cleanup_history.py [--db PATH] [--yes]
"""
from contextlib import closing
import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path


def cleanup_history(db_path, days=30, apply=False, now=None):
    if days < 1:
        raise ValueError('days must be positive')
    path = Path(db_path).resolve()
    if not path.is_file():
        return {'ml': 0, 'personas': 0, 'missing_db': True}
    cutoff = ((now or datetime.now()) - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
    with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=30)) as conn:
        conn.execute('BEGIN IMMEDIATE' if apply else 'BEGIN')
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ml = list(conn.execute('SELECT id,name,timestamp FROM analysis_log')) if 'analysis_log' in tables else []
        latest = {}
        for id_,name,ts in ml:
            latest[name] = max(id_,latest.get(name,0))
        protected = set(latest.values())
        columns = {row[1] for row in conn.execute('PRAGMA table_info(analysis_log)')}
        if 'target_t1' in columns:
            # 종목별 최근 30개 고유 목표일(target_t1)의 최신 사전 예측 1건과
            # 아직 최종(T+7) 평가가 끝나지 않은 행만 보호해 30일 지난 중복/만료 로그는 정리되도록 합니다.
            rows_with_targets = list(conn.execute(
                'SELECT id, name, target_t1'
                + (', t7_actual_close' if 't7_actual_close' in columns else ', NULL')
                + ' FROM analysis_log WHERE target_t1 IS NOT NULL ORDER BY target_t1 DESC, id DESC'
            ))
            kept_targets = {}
            for row_id, name, target_t1, t7_actual in rows_with_targets:
                if t7_actual is None:
                    protected.add(row_id)
                per_stock = kept_targets.setdefault(name, {})
                if target_t1 not in per_stock and len(per_stock) < 30:
                    per_stock[target_t1] = row_id
                    protected.add(row_id)
        persons=[]
        linked=False
        if 'persona_discussion_log' in tables:
            linked = 'analysis_id' in {r[1] for r in conn.execute('PRAGMA table_info(persona_discussion_log)')}
            persons=list(conn.execute('SELECT id,timestamp,' + ('analysis_id' if linked else 'NULL') + ' FROM persona_discussion_log'))
        def old(ts):
            try:
                parsed=datetime.strptime(ts,'%Y-%m-%d %H:%M:%S')
                return parsed < datetime.strptime(cutoff,'%Y-%m-%d %H:%M:%S')
            except (ValueError,TypeError):
                return False  # Unknown timestamps are not guessed.
        # Keep ML referenced by a recent or undated persona, too.
        protected.update(aid for _,ts,aid in persons if aid is not None and not old(ts))
        ml_ids=[id_ for id_,_,ts in ml if old(ts) and id_ not in protected]
        persona_ids=[id_ for id_,ts,aid in persons if old(ts) and aid not in protected]
        result={'cutoff':cutoff,'ml':len(ml_ids),'personas':len(persona_ids),'applied':apply,'bytes_before':path.stat().st_size}
        if apply:
            conn.executemany('DELETE FROM persona_discussion_log WHERE id=?',[(id_,) for id_ in persona_ids]) if persona_ids else None
            conn.executemany('DELETE FROM analysis_log WHERE id=?',[(id_,) for id_ in ml_ids]) if ml_ids else None
            conn.commit()
            if ml_ids or persona_ids:
                try:
                    conn.execute('VACUUM')
                    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                except sqlite3.OperationalError as exc:
                    result['compaction_warning']=str(exc)
        else:
            conn.rollback()
        result['bytes_after']=path.stat().st_size
        return result


def maintain_history(db_path):
    """Run after analysis so retention does not interrupt model work."""
    try:
        result=cleanup_history(db_path,apply=True)
        if result['ml'] or result['personas']:
            print(f"30일 기록 정리: {result}")
    except (OSError,sqlite3.Error,ValueError) as exc:
        print(f"기록 정리 실패(분석 결과는 유지): {exc}")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db')
    parser.add_argument('--yes',action='store_true')
    args=parser.parse_args()
    if not args.db:
        from database import DB_PATH
        args.db=DB_PATH
    print(cleanup_history(args.db,apply=args.yes))
