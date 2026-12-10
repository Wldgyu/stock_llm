"""Exercise analysis migrations and persistence without downloading models."""
import ast
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


class AnalysisStorageTests(unittest.TestCase):
    def test_run_and_return_records_per_stock_failures(self):
        tree = ast.parse(Path(__file__).with_name('ml_stock.py').read_text(encoding='utf-8'))
        agent = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'StockAIAgentV3')
        method = next(node for node in agent.body if isinstance(node, ast.FunctionDef) and node.name == 'run_and_return')
        namespace = {'traceback': __import__('traceback')}
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'runner', 'exec'), namespace)
        class FakeAgent:
            tickers = {'good': 'GOOD', 'stale': 'OLD', 'empty': 'EMPTY'}
            run_and_return = namespace['run_and_return']
            def _analyze_stock(self, name, symbol):
                if name == 'stale':
                    raise ValueError('목표일 개장됨')
                return {'symbol': symbol} if name == 'good' else None
        agent = FakeAgent()
        self.assertEqual(agent.run_and_return(), {'good': {'symbol': 'GOOD'}})
        self.assertEqual(set(agent.analysis_failures), {'stale', 'empty'})

    def test_existing_table_migrates_and_saves_utc_and_sources(self):
        tree = ast.parse(Path(__file__).with_name('ml_stock.py').read_text(encoding='utf-8'))
        agent = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'StockAIAgentV3')
        functions = [node for node in agent.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('_init_analysis_db', '_save_analysis_result')]
        namespace = {'closing': closing, 'datetime': datetime, 'timezone': timezone, 'ZoneInfo': ZoneInfo,
                     'np': np, 'json': json, 'connect_db': lambda path: sqlite3.connect(path)}
        exec(compile(ast.Module(body=functions, type_ignores=[]), 'storage', 'exec'), namespace)
        storage = type('Storage', (), {name: namespace[name] for name in ('_init_analysis_db', '_save_analysis_result')})()
        with tempfile.TemporaryDirectory() as directory:
            storage.db_path = str(Path(directory) / 'history.db')
            storage._init_analysis_db()
            with closing(sqlite3.connect(storage.db_path)) as connection, connection:
                connection.execute('ALTER TABLE analysis_log DROP COLUMN timestamp_utc')
                connection.execute('ALTER TABLE analysis_log DROP COLUMN news_sources_json')
            storage._init_analysis_db()
            dates = pd.date_range('2026-01-01', periods=30)
            frame = pd.DataFrame({'RSI': 50., 'Close': np.arange(100, 130), 'Low': 90., 'High': 140.,
                                  'USD_KRW': 1300., 'SOX_Index': 5000.}, index=dates)
            result = {'df': frame, 'preds': [130., 131., 132.], 'symbol': 'NVDA',
                      'lstm_metrics': {}, 'data_date': '2026-01-30', 'target_t1': '2026-02-02',
                      'target_t4': '2026-02-05', 'target_t7': '2026-02-10',
                      'news_sources': [{'id': 'N1', 'url': 'https://example.com'}]}
            storage._save_analysis_result('TEST', result)
            with closing(sqlite3.connect(storage.db_path)) as connection:
                row = connection.execute('SELECT timestamp, timestamp_utc, news_sources_json FROM analysis_log').fetchone()
            self.assertIsNotNone(datetime.fromisoformat(row[1]).utcoffset())
            self.assertEqual(json.loads(row[2])[0]['id'], 'N1')
            self.assertEqual(result['analysis_id'], 1)

    def test_cleanup_history_prunes_old_duplicate_targets_but_keeps_recent_30(self):
        from cleanup_history import cleanup_history

        with tempfile.TemporaryDirectory() as directory:
            db_file = str(Path(directory) / 'cleanup.db')
            with closing(sqlite3.connect(db_file)) as conn, conn:
                conn.execute(
                    'CREATE TABLE analysis_log (id INTEGER PRIMARY KEY, name TEXT, timestamp TEXT, '
                    'target_t1 TEXT, t7_actual_close REAL)'
                )
                # 60일 전 동일 목표일에 대한 중복 실행 2건(id=1 구버전, id=2 최신) + 최근 1건(id=3)
                conn.executemany(
                    'INSERT INTO analysis_log VALUES (?, ?, ?, ?, ?)',
                    [
                        (1, '삼성전자', '2026-08-01 10:00:00', '2026-08-02', 70000.0),
                        (2, '삼성전자', '2026-08-01 11:00:00', '2026-08-02', 70000.0),
                        (3, '삼성전자', '2026-10-01 10:00:00', '2026-10-02', None),
                    ],
                )
            res = cleanup_history(db_file, days=30, apply=True, now=datetime(2026, 10, 5, 12, 0, 0))
            self.assertEqual(res['ml'], 1)
            with closing(sqlite3.connect(db_file)) as conn:
                remaining = [r[0] for r in conn.execute('SELECT id FROM analysis_log ORDER BY id').fetchall()]
            self.assertEqual(remaining, [2, 3])


if __name__ == '__main__':
    unittest.main()
