(function (global) {
  const oosCharts = [];
  const escapeHtml = (v) =>
    String(v ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const formatNumber = (v, n = 2) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(n));
  const formatPrice = (v, c) => {
    if (v == null || Number.isNaN(Number(v))) return "—";
    if (typeof global.formatPrice === "function" && global.formatPrice !== formatPrice) {
      return global.formatPrice(v, c);
    }
    return Number(v).toLocaleString("ko-KR", { maximumFractionDigits: 2 }) + " " + (c || "");
  };

  function clearOosCharts() {
    oosCharts.forEach((chart) => chart.destroy());
    oosCharts.length = 0;
  }

  function renderOosCharts(entries, models, currency, container) {
    clearOosCharts();
    if (!container) return;
    container.innerHTML = "";
    if (!entries.length) {
      container.innerHTML = '<div class="empty-state"><p>저장된 OOS 검증 결과가 없습니다. AI 분석을 먼저 실행하세요.</p></div>';
      return;
    }

    const sharedBt = models.lstm?.strategy_backtest || models.tabpfn?.strategy_backtest;

    // ── 1) OOS 전략별 누적 수익률 곡선(Equity Curve) & 낙폭(Drawdown) 비교 차트 ──
    if (sharedBt?.strategies && sharedBt?.dates && typeof Chart !== "undefined") {
      const stratMeta = [
        ["ensemble", "앙상블(OOS 가중)", "#00e5a0", false],
        ["lstm", "LSTM 전략", "#00d4ff", false],
        ["tabpfn", "TabPFN 전략", "#9d6fff", false],
        ["rsi", "RSI 전략", "#f5c518", true],
        ["buy_hold", "Buy & Hold", "#8f99ad", true],
      ].filter(([k]) => Array.isArray(sharedBt.strategies[k]?.equity) && sharedBt.strategies[k].equity.length > 1);

      if (stratMeta.length) {
        const eqLabels = ["시작", ...sharedBt.dates];
        const eqPanel = document.createElement("section");
        eqPanel.className = "validation-card oos-chart-card";
        eqPanel.innerHTML = `
          <div class="validation-card-header">
            <strong>📈 OOS 전략별 누적 수익률 곡선 (Equity Curve) &amp; 낙폭(Drawdown)</strong>
            <span>${escapeHtml(sharedBt.start)} ~ ${escapeHtml(sharedBt.end)} · 비용 차감</span>
          </div>
          <p class="oos-legend-note">동일 OOS 구간 기준 초기 자본 0% 대비 누적 수익률(%)과 고점 대비 최대 낙폭(MDD) 추이를 비교합니다.</p>
          <div class="oos-equity-grid">
            <div class="oos-canvas-wrap" style="height:260px"><canvas aria-label="전략별 누적 수익률 곡선"></canvas></div>
            <div class="oos-canvas-wrap" style="height:170px"><canvas aria-label="전략별 낙폭 추이"></canvas></div>
          </div>`;
        container.appendChild(eqPanel);
        const [eqCanvas, ddCanvas] = eqPanel.querySelectorAll("canvas");

        const eqDatasets = stratMeta.map(([k, label, color, dashed]) => ({
          label,
          data: sharedBt.strategies[k].equity.map((v) => Number(((v - 1) * 100).toFixed(2))),
          borderColor: color,
          borderWidth: dashed ? 1.4 : 2.1,
          borderDash: dashed ? [5, 4] : [],
          pointRadius: 0,
          tension: 0.15,
        }));

        const ddDatasets = stratMeta.map(([k, label, color, dashed]) => {
          let peak = -Infinity;
          const dd = sharedBt.strategies[k].equity.map((v) => {
            if (v > peak) peak = v;
            return peak > 0 ? Number((((v / peak) - 1) * 100).toFixed(2)) : 0;
          });
          return {
            label,
            data: dd,
            borderColor: color,
            backgroundColor: dashed ? "transparent" : `${color}22`,
            fill: !dashed,
            borderWidth: dashed ? 1.2 : 1.7,
            borderDash: dashed ? [5, 4] : [],
            pointRadius: 0,
            tension: 0.15,
          };
        });

        oosCharts.push(
          new Chart(eqCanvas, {
            type: "line",
            data: { labels: eqLabels, datasets: eqDatasets },
            options: {
              responsive: true,
              maintainAspectRatio: false,
              animation: false,
              interaction: { mode: "index", intersect: false },
              plugins: {
                legend: { labels: { color: "#8f99ad", boxWidth: 12, font: { size: 11 } } },
                tooltip: {
                  backgroundColor: "rgba(8,13,26,.96)",
                  callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y >= 0 ? "+" : ""}${ctx.parsed.y.toFixed(2)}%` },
                },
              },
              scales: {
                x: { grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#8f99ad", maxTicksLimit: 9, maxRotation: 0 } },
                y: {
                  position: "right",
                  grid: { color: (c) => (c.tick.value === 0 ? "rgba(255,255,255,.35)" : "rgba(255,255,255,.05)") },
                  ticks: { color: "#8f99ad", callback: (v) => `${v >= 0 ? "+" : ""}${v}%` },
                },
              },
            },
          })
        );

        oosCharts.push(
          new Chart(ddCanvas, {
            type: "line",
            data: { labels: eqLabels, datasets: ddDatasets },
            options: {
              responsive: true,
              maintainAspectRatio: false,
              animation: false,
              interaction: { mode: "index", intersect: false },
              plugins: {
                legend: { display: false },
                tooltip: {
                  backgroundColor: "rgba(8,13,26,.96)",
                  callbacks: { label: (ctx) => ` ${ctx.dataset.label} 낙폭: ${ctx.parsed.y.toFixed(2)}%` },
                },
              },
              scales: {
                x: { grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#8f99ad", maxTicksLimit: 9, maxRotation: 0 } },
                y: {
                  max: 0,
                  position: "right",
                  grid: { color: "rgba(255,255,255,.05)" },
                  ticks: { color: "#8f99ad", callback: (v) => `${v}%` },
                },
              },
            },
          })
        );
      }
    }

    entries.forEach(([key, label]) => {
      const metrics = models[key];
      const bt = metrics?.strategy_backtest || sharedBt;
      const panel = document.createElement("section");
      panel.className = "validation-card oos-chart-card";
      const t1 = metrics?.test?.by_horizon?.["T+1"];
      panel.innerHTML = `
        <div class="validation-card-header">
          <strong>${escapeHtml(label)} · T+1 OOS 예측가 & 가상 매매 타점</strong>
          <span>MAE ${formatPrice(t1?.mae, currency)} · 방향 정확도 ${formatNumber(t1?.direction_accuracy, 2)}%</span>
        </div>`;
      container.appendChild(panel);

      const savedStrategy = bt?.strategies?.[key];
      if (savedStrategy) {
        panel.insertAdjacentHTML(
          "beforeend",
          `<p class="oos-summary-line">수익률 <b>${savedStrategy.return_pct >= 0 ? "+" : ""}${formatNumber(savedStrategy.return_pct)}%</b> · Sharpe <b>${formatNumber(savedStrategy.sharpe)}</b> · MDD <b>${formatNumber(savedStrategy.mdd_pct)}%</b> · 주문 <b>${savedStrategy.orders}회</b></p>`
        );
        if (!bt?.close_prices) {
          panel.insertAdjacentHTML(
            "beforeend",
            `<details open><summary>저장된 매매 기록</summary><table><tr><th>날짜</th><th>거래</th><th>체결가</th></tr>${(savedStrategy.trades || []).map((t) => `<tr><td>${escapeHtml(t.date)}</td><td>${escapeHtml(t.side)}</td><td>${formatPrice(t.price, currency)}</td></tr>`).join("")}</table></details>`
          );
        }
      }
      if (!bt?.close_prices || !bt?.dates || !metrics.oos_t1_predictions || typeof Chart === "undefined") {
        panel.insertAdjacentHTML(
          "beforeend",
          '<p class="prediction-context">차트용 종가 데이터가 없습니다. AI 분석을 새로 실행하면 매매 차트가 표시됩니다.</p>'
        );
        return;
      }
      const strategy = bt.strategies[key];
      if (!strategy) return;

      const dates = bt.dates;
      const trades = strategy.trades || [];
      const common = new Set(bt.common_signal_dates || dates);
      let holding = false;
      const cash = dates.map((date) => {
        trades
          .filter((t) => t.date === date && t.side !== "sell_close")
          .forEach((t) => { holding = t.side === "buy"; });
        return !holding;
      });

      panel.insertAdjacentHTML(
        "beforeend",
        `<p class="oos-legend-note">${escapeHtml(bt.start)} ~ ${escapeHtml(bt.end)} · 회색 음영: 현금 보유 구간 · ▲ 매수 / ▼ 매도(비용 반영 체결가) · 점선: 전일 정보 기반 T+1 예측</p>`
      );

      const wrap = document.createElement("div");
      wrap.className = "oos-canvas-wrap";
      wrap.style.cssText = "height:320px;position:relative";
      const canvas = document.createElement("canvas");
      canvas.setAttribute("aria-label", `${label} T+1 실제 종가, 예측가 및 매매 시점`);
      wrap.appendChild(canvas);
      panel.appendChild(wrap);

      const markers = (side) =>
        trades
          .filter((t) => (side === "buy" ? t.side === "buy" : t.side !== "buy"))
          .map((t) => ({ x: t.date, y: t.price }));

      const shadeCash = {
        id: `cash_${key}`,
        beforeDatasetsDraw(chart) {
          const { ctx, chartArea, scales } = chart;
          if (!chartArea) return;
          ctx.save();
          ctx.fillStyle = "rgba(140,150,170,0.16)";
          const x = scales.x;
          cash.forEach((isCash, i) => {
            if (!isCash) return;
            const center = x.getPixelForValue(i);
            const left = i ? (center + x.getPixelForValue(i - 1)) / 2 : chartArea.left;
            const right = i + 1 < dates.length ? (center + x.getPixelForValue(i + 1)) / 2 : chartArea.right;
            ctx.fillRect(left, chartArea.top, right - left, chartArea.bottom - chartArea.top);
          });
          ctx.restore();
        },
      };

      oosCharts.push(
        new Chart(canvas, {
          type: "line",
          data: {
            labels: dates,
            datasets: [
              { label: "실제 종가", data: bt.close_prices, borderColor: "#61a8ff", borderWidth: 1.8, pointRadius: 0, tension: 0.15 },
              { label: "T+1 예측 종가", data: dates.map((d) => (common.has(d) ? (metrics.oos_t1_predictions[d] ?? null) : null)), borderColor: "#f5c518", borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0, spanGaps: false },
              { label: "매수", data: markers("buy"), showLine: false, pointStyle: "triangle", pointRadius: 7, backgroundColor: "#00e5a0", borderColor: "#00e5a0" },
              { label: "매도/청산", data: markers("sell"), showLine: false, pointStyle: "triangle", pointRotation: 180, pointRadius: 7, backgroundColor: "#ff4d6d", borderColor: "#ff4d6d" },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
              legend: { labels: { color: "#8f99ad", boxWidth: 12, font: { size: 11 } } },
              tooltip: {
                backgroundColor: "rgba(8,13,26,.96)",
                callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${formatPrice(ctx.parsed.y, currency)}` },
              },
            },
            scales: {
              x: { grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#8f99ad", maxTicksLimit: 9, maxRotation: 0 } },
              y: { position: "right", grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#8f99ad", callback: (v) => formatPrice(v, currency) } },
            },
          },
          plugins: [shadeCash],
        })
      );

      const details = document.createElement("details");
      details.className = "oos-trades-details";
      details.innerHTML = `<summary>가상 매매 기록 ${trades.length}건 보기</summary>
        <div class="t1-table-scroll" style="max-height:240px;overflow:auto"><table class="t1-history-table"><thead><tr><th>날짜</th><th>거래</th><th>체결가(슬리피지 반영)</th></tr></thead>
        <tbody>${trades.map((t) => `<tr><td>${escapeHtml(t.date)}</td><td class="${t.side === "buy" ? "up" : "down"}">${t.side === "buy" ? "매수" : t.side === "sell_close" ? "종료 종가 청산" : "매도"}</td><td>${formatPrice(t.price, currency)}</td></tr>`).join("")}</tbody></table></div>`;
      panel.appendChild(details);
    });
  }

  global.OosReportRenderer = { renderOosCharts, clearOosCharts };

  const reportDataEl = document.getElementById("report-data");
  const chartsEl = document.getElementById("charts");
  if (reportDataEl && chartsEl) {
    const payload = JSON.parse(reportDataEl.textContent);
    renderOosCharts(
      Object.entries(payload.models).map(([key]) => [key, key.toUpperCase()]),
      payload.models,
      payload.currency,
      chartsEl
    );
  }
})(window);
