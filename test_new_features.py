# -*- coding: utf-8 -*-
"""Comprehensive tests for intraday/official mode split, sector macro & ensemble,
analysis queue deduplication, and upgraded paper trading features."""
import json
import sqlite3
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import app
import paper_trading
from forecast_tracking import forecast_history
from llm_stock import MarketAgentSimulator, StockAIAgentV4
from ml_stock import StockAIAgentV3
from trading_dates import market_session_status


class FakeThread:
    def __init__(self, target, args=(), **kwargs):
        self.target, self.args = target, args

    def start(self):
        pass


class NewFeaturesAuditTests(unittest.TestCase):
    def test_market_session_status_splits_open_vs_closed(self):
        # 2026-09-08 14:00 UTC = 10:00 EDT (NASDAQ open)
        open_st = market_session_status("NVDA", now="2026-09-08 14:00:00+00:00")
        self.assertEqual(open_st["state"], "open")
        self.assertFalse(open_st["official_allowed"])
        self.assertEqual(open_st["recommended_scope"], "intraday")

        # 2026-09-08 21:00 UTC = 17:00 EDT (NASDAQ closed)
        closed_st = market_session_status("NVDA", now="2026-09-08 21:00:00+00:00")
        self.assertEqual(closed_st["state"], "closed")
        self.assertTrue(closed_st["official_allowed"])
        self.assertEqual(closed_st["recommended_scope"], "official")

    def test_intraday_runs_excluded_from_official_forecast_tracking(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE analysis_log (
                id INTEGER PRIMARY KEY, timestamp TEXT, timestamp_utc TEXT, name TEXT, symbol TEXT,
                last_close REAL, lstm_t1 REAL, tabpfn_t1 REAL,
                data_date TEXT, target_t1 TEXT, t1_actual_close REAL, t1_evaluated_at TEXT,
                analysis_scope TEXT
            )
        """)
        conn.executemany(
            "INSERT INTO analysis_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                # 공식 분석 1건
                (1, "2026-09-01 08:00:00", "2026-08-31T23:00:00+00:00", "삼성전자", "005930.KS",
                 70000, 71000, 70800, "2026-08-31", "2026-09-01", 72000, "2026-09-01 16:00:00", "official"),
                # 같은 날 장중 참고 분석 1건 (사후 평가에서 반드시 제외되어야 함!)
                (2, "2026-09-01 11:00:00", "2026-09-01T02:00:00+00:00", "삼성전자", "005930.KS",
                 70000, 71900, 71950, "2026-08-31", "2026-09-01", 72000, "2026-09-01 16:00:00", "intraday"),
            ],
        )
        conn.commit()
        hist = forecast_history(conn, "삼성전자", horizon=1, unique_targets=False)
        conn.close()
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["analysis_id"], 1)

    def test_sector_benchmark_mapping_and_causal_ensemble(self):
        self.assertEqual(StockAIAgentV3._resolve_sector_benchmark("NVDA")[0], "^SOX")
        self.assertEqual(StockAIAgentV3._resolve_sector_benchmark("005930.KS")[0], "^SOX")
        self.assertEqual(StockAIAgentV3._resolve_sector_benchmark("AAPL", {"sector": "Technology"})[0], "QQQ")
        self.assertEqual(StockAIAgentV3._resolve_sector_benchmark("JPM", {"sector": "Financial Services"})[0], "XLF")
        self.assertEqual(StockAIAgentV3._resolve_sector_benchmark("KO", {"sector": "Consumer Defensive"})[0], "XLP")

        dates = pd.bdate_range("2026-01-02", periods=30)
        closes = np.linspace(100.0, 115.0, 30)
        df = pd.DataFrame({"Close": closes}, index=dates)
        oos_dates = [str(d.date()) for d in dates[10:25]]
        lstm_oos = {d: float(df.loc[d, "Close"]) + 1.0 for d in oos_dates}
        tab_oos = {d: float(df.loc[d, "Close"]) - 0.5 for d in oos_dates}

        lstm_m = {
            "test": {"by_horizon": {"T+1": {"mae": 2.0}, "T+4": {"mae": 3.0}, "T+7": {"mae": 4.0}}},
            "oos_t1_predictions": lstm_oos,
            "prediction_intervals": {
                "T+1": {"low": 113.0, "mid": 116.0, "high": 119.0},
                "T+4": {"low": 114.0, "mid": 118.0, "high": 122.0},
                "T+7": {"low": 115.0, "mid": 120.0, "high": 125.0},
            },
        }
        tab_m = {
            "test": {"by_horizon": {"T+1": {"mae": 1.0}, "T+4": {"mae": 1.5}, "T+7": {"mae": 2.0}}},
            "oos_t1_predictions": tab_oos,
            "prediction_intervals": {
                "T+1": {"low": 114.0, "mid": 115.5, "high": 117.0},
                "T+4": {"low": 115.0, "mid": 117.0, "high": 119.0},
                "T+7": {"low": 116.0, "mid": 119.0, "high": 122.0},
            },
        }
        ens_preds, ens_m = StockAIAgentV3._compute_ensemble(
            df, [116.0, 118.0, 120.0], lstm_m, [115.5, 117.0, 119.0], tab_m
        )
        self.assertEqual(len(ens_preds), 3)
        # TabPFN MAE가 더 작으므로 가중치가 더 높아야 함 (~0.667 vs ~0.333)
        self.assertGreater(ens_m["weights"]["T+1"]["tabpfn"], ens_m["weights"]["T+1"]["lstm"])
        self.assertEqual(len(ens_m["oos_t1_predictions"]), len(oos_dates))
        self.assertIn("T+1", ens_m["prediction_intervals"])

    def test_intraday_llm_context_and_prompt(self):
        dates = pd.bdate_range("2026-01-02", periods=30)
        df = pd.DataFrame({"Close": np.linspace(100, 110, 30), "RSI": [52.0] * 30}, index=dates)
        agent = StockAIAgentV4.__new__(StockAIAgentV4)
        data = {
            "df": df, "symbol": "NVDA", "analysis_scope": "intraday",
            "data_date": "2026-02-12", "target_t1": "2026-02-13", "target_t4": "2026-02-18", "target_t7": "2026-02-23",
            "preds": [111.0, 113.0, 115.0], "tabpfn_preds": [110.5, 112.0, 114.0], "ensemble_preds": [110.7, 112.4, 114.4],
            "intraday_snapshot": {
                "snapshot_time": "2026-02-13 10:30:00",
                "live_price": 112.5, "day_open": 111.0, "day_high": 113.0, "day_low": 110.2,
                "day_change_pct": 2.27, "gap_pct": 0.91, "vwap": 111.8, "vwap_gap_pct": 0.63,
                "volume_ratio_20d": 1.45, "intraday_pos_pct": 82.1,
                "vs_support_pct": 6.5, "vs_resistance_pct": -0.5,
                "tactical_cues": ["VWAP 상회·수급 우세", "20일 저항선 근접"],
                "anchored_forecast": {"T+1": {"live_anchored_price": 113.2, "expected_return_pct": 0.64}},
            },
        }
        current, pred_info = agent._stock_context(data)
        self.assertIn("실시간 장중 스냅샷", current)
        self.assertIn("VWAP", current)
        self.assertIn("앙상블(OOS 가중) 예측가", pred_info)

        sim = MarketAgentSimulator()
        sim.analysis_scope = "intraday"
        sim._send_request = Mock(return_value="ok")
        sim.run_stock_expert("엔비디아", current, pred_info)
        sys_prompt = sim._send_request.call_args.args[1][0]["content"]
        self.assertIn("장중 참고 분석", sys_prompt)

    def test_batch_queue_dedup_and_local_security(self):
        client = app.app.test_client()
        app._analysis_job = {"status": "idle", "name": None, "symbol": None, "mode": None, "scope": "official", "message": ""}
        app._analysis_queue.clear()
        app._analysis_recent.clear()
        app._analysis_worker_thread = None

        with patch.object(app, "start_price_poller", lambda: None), \
             patch.object(app.threading, "Thread", FakeThread):
            # 원격 요청 차단
            r_remote = client.post(
                "/api/analysis-job",
                json={"all_watchlist": True, "mode": "simple", "scope": "intraday"},
                environ_overrides={"REMOTE_ADDR": "203.0.113.5"},
            )
            self.assertEqual(r_remote.status_code, 403)

            # 다중 항목 일괄 등록 (중복 심볼 자동 제거 검증)
            r_batch = client.post(
                "/api/analysis-job",
                json={
                    "mode": "simple",
                    "scope": "intraday",
                    "items": [
                        {"name": "삼성전자", "symbol": "005930.KS"},
                        {"name": "엔비디아", "symbol": "NVDA"},
                        {"name": "엔비디아", "symbol": "NVDA"},
                    ],
                },
                environ_overrides={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_batch.status_code, 202)
            self.assertEqual(r_batch.json["enqueued"], 2)
            self.assertEqual(r_batch.json["skipped"], 1)
            self.assertEqual(r_batch.json["queue_length"], 1)

            # 원격 대기열 삭제 차단
            r_del_remote = client.delete("/api/analysis-job/queue", environ_overrides={"REMOTE_ADDR": "10.0.0.1"})
            self.assertEqual(r_del_remote.status_code, 403)

            # 특정 심볼만 삭제
            r_del_one = client.delete("/api/analysis-job/queue?symbol=NVDA", environ_overrides={"REMOTE_ADDR": "127.0.0.1"})
            self.assertEqual(r_del_one.status_code, 200)
            self.assertEqual(r_del_one.json["removed"], 1)
            self.assertEqual(r_del_one.json["queue_length"], 0)

    def test_paper_trading_pending_orders_no_double_fill_and_journal(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        paper_trading.init_paper_tables(conn)

        # 지정가 매수 등록 ($100 이하)
        order = paper_trading.create_pending_order(
            conn, symbol="NVDA", name="엔비디아", trigger_type="limit_buy",
            target_price=100.0, quantity=5, currency="USD", memo="지지선 지정가",
        )
        self.assertEqual(order["status"], "open")

        # $105에서는 미체결
        filled0 = paper_trading.evaluate_pending_orders(conn, {"NVDA": 105.0}, fx_rates={"KRW": 1.0, "USD": 1350.0})
        self.assertEqual(filled0, [])

        # $99에서 1회 체결
        filled1 = paper_trading.evaluate_pending_orders(
            conn, {"NVDA": 99.0}, fx_rates={"KRW": 1.0, "USD": 1350.0}, ai_score_map={"엔비디아": 0.45}
        )
        self.assertEqual(len(filled1), 1)
        self.assertEqual(filled1[0]["ai_score"], 0.45)
        self.assertEqual(filled1[0]["order_type"], "limit_buy")

        # 동일 조건 재평가 시 중복 체결 절대 없음!
        filled2 = paper_trading.evaluate_pending_orders(conn, {"NVDA": 98.0}, fx_rates={"KRW": 1.0, "USD": 1350.0})
        self.assertEqual(filled2, [])

        # 목표가 익절 등록 ($120 이상) 및 체결
        tp = paper_trading.create_pending_order(
            conn, symbol="NVDA", name="엔비디아", trigger_type="take_profit",
            target_price=120.0, quantity=5, currency="USD", memo="목표가 익절",
        )
        self.assertEqual(tp["side"], "sell")
        filled_tp = paper_trading.evaluate_pending_orders(
            conn, {"NVDA": 122.0}, fx_rates={"KRW": 1.0, "USD": 1350.0}, ai_score_map={"엔비디아": -0.25}
        )
        self.assertEqual(len(filled_tp), 1)
        self.assertGreater(filled_tp[0]["realized_pnl"], 0)

        summary = paper_trading.get_portfolio_summary(conn, live_prices={"NVDA": 122.0}, fx_rates={"KRW": 1.0, "USD": 1350.0})
        self.assertEqual(len(summary["positions"]), 0)
        self.assertEqual(len(summary["pending_orders"]), 0)
        self.assertGreaterEqual(len(summary["equity_history"]), 1)
        self.assertEqual(summary["trade_stats"]["win_rate_pct"], 100.0)
        self.assertEqual(summary["trade_stats"]["ai_aligned_count"], 2)
        conn.close()


if __name__ == "__main__":
    unittest.main()
