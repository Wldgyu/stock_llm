"""Paper trading engine and Flask API endpoint tests."""
import sqlite3
import unittest
from unittest.mock import patch

import app
import paper_trading


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        paper_trading.init_paper_tables(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_buy_sell_realized_pnl_and_fx_conversion(self):
        buy = paper_trading.execute_order(
            self.conn,
            symbol="NVDA",
            name="엔비디아",
            side="buy",
            quantity=10,
            price=100.0,
            currency="USD",
            usd_krw=1350.0,
        )
        self.assertAlmostEqual(buy["amount_krw"], 1_350_000.0)
        self.assertAlmostEqual(buy["fee_krw"], 1_350.0)

        summary = paper_trading.get_portfolio_summary(
            self.conn, live_prices={"NVDA": 110.0}, usd_krw=1350.0
        )
        self.assertEqual(len(summary["positions"]), 1)
        # 10주 * $110 * 1350 = 1,485,000원, 매수총원가 = 1,351,350원 -> 미실현손익 +133,650원
        self.assertAlmostEqual(summary["positions"][0]["unrealized_pnl"], 133_650.0)

        sell = paper_trading.execute_order(
            self.conn,
            symbol="NVDA",
            name="엔비디아",
            side="sell",
            quantity=5,
            price=120.0,
            currency="USD",
            usd_krw=1350.0,
        )
        self.assertIsNotNone(sell["realized_pnl"])
        self.assertGreater(sell["realized_pnl"], 0)

        after = paper_trading.get_portfolio_summary(
            self.conn, live_prices={"NVDA": 120.0}, usd_krw=1350.0
        )
        self.assertAlmostEqual(after["positions"][0]["quantity"], 5.0)
        self.assertAlmostEqual(after["realized_pnl"], round(sell["realized_pnl"]))

    def test_insufficient_cash_and_quantity_fail(self):
        with self.assertRaises(ValueError):
            paper_trading.execute_order(
                self.conn,
                symbol="005930.KS",
                name="삼성전자",
                side="buy",
                quantity=1000,
                price=100_000.0,
                currency="KRW",
            )
        with self.assertRaises(ValueError):
            paper_trading.execute_order(
                self.conn,
                symbol="005930.KS",
                name="삼성전자",
                side="sell",
                quantity=1,
                price=100_000.0,
                currency="KRW",
            )

    def test_reset_account_clears_positions_and_trades(self):
        paper_trading.execute_order(
            self.conn,
            symbol="005930.KS",
            name="삼성전자",
            side="buy",
            quantity=2,
            price=100_000.0,
            currency="KRW",
        )
        paper_trading.reset_account(self.conn, initial_cash=5_000_000.0)
        summary = paper_trading.get_portfolio_summary(self.conn)
        self.assertEqual(summary["initial_cash"], 5_000_000.0)
        self.assertEqual(summary["cash"], 5_000_000.0)
        self.assertEqual(summary["positions"], [])
        self.assertEqual(summary["trades"], [])

    def test_flask_paper_endpoints(self):
        client = app.app.test_client()

        class NonClosingConn:
            def __init__(self, inner):
                self._inner = inner
            def close(self):
                pass
            def __getattr__(self, item):
                return getattr(self._inner, item)

        wrapper = NonClosingConn(self.conn)
        with patch.object(app, "start_price_poller", lambda: None), \
             patch.object(app, "get_connection", return_value=wrapper), \
             patch.object(app, "_quote_for", return_value={"price": 70_000.0}), \
             patch.object(app, "_get_fx_rates_for", return_value={"KRW": 1.0, "USD": 1350.0}):
            res = client.post(
                "/api/paper/order",
                json={"symbol": "005930.KS", "name": "삼성전자", "side": "buy", "quantity": 5, "currency": "KRW"},
                environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(res.status_code, 201)
            self.assertEqual(res.json["trade"]["quantity"], 5.0)

            pf = client.get("/api/paper/portfolio")
            self.assertEqual(pf.status_code, 200)
            self.assertEqual(len(pf.json["positions"]), 1)

            remote = client.post(
                "/api/paper/order",
                json={"symbol": "005930.KS", "side": "buy", "quantity": 1},
                environ_overrides={"REMOTE_ADDR": "10.0.0.5"},
            )
            self.assertEqual(remote.status_code, 403)

    def test_multi_currency_jpy_and_disk_persistence_across_restarts(self):
        import tempfile
        from pathlib import Path
        import database

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "paper_persist.db")
            # 1차 세션: 일본 엔화 종목(6758.T, JPY) 매수 후 연결 종료 (서버 종료 시뮬레이션)
            conn1 = database.connect_db(db_file, row_factory=True)
            try:
                paper_trading.execute_order(
                    conn1,
                    symbol="6758.T",
                    name="Sony Group",
                    side="buy",
                    quantity=100,
                    price=3000.0,
                    currency="JPY",
                    fx_rates={"KRW": 1.0, "USD": 1350.0, "JPY": 9.2},
                )
            finally:
                conn1.close()

            # 2차 세션: 새 SQLite 연결로 재접속해 기록 유지 + 주가 상승(3000 -> 3300엔) 시 실시간 수익률 검증
            conn2 = database.connect_db(db_file, row_factory=True)
            try:
                summary = paper_trading.get_portfolio_summary(
                    conn2,
                    live_prices={"6758.T": 3300.0},
                    fx_rates={"KRW": 1.0, "USD": 1350.0, "JPY": 9.2},
                )
            finally:
                conn2.close()

            self.assertEqual(summary["initial_cash"], 30_000_000.0)
            self.assertEqual(len(summary["positions"]), 1)
            self.assertEqual(len(summary["trades"]), 1)
            pos = summary["positions"][0]
            self.assertEqual(pos["symbol"], "6758.T")
            self.assertEqual(pos["currency"], "JPY")
            self.assertAlmostEqual(pos["fx_rate"], 9.2)
            # 원가: 100 * 3000 * 9.2 * 1.001 = 2,762,760원 / 평가액: 100 * 3300 * 9.2 = 3,036,000원
            self.assertAlmostEqual(pos["market_value_krw"], 3_036_000.0)
            self.assertAlmostEqual(pos["unrealized_pnl"], 3_036_000.0 - 2_762_760.0)
            self.assertGreater(pos["return_pct"], 9.8)
            self.assertGreater(summary["total_equity"], 30_000_000.0)
            self.assertGreater(summary["total_return_pct"], 0.9)


if __name__ == "__main__":
    unittest.main()
