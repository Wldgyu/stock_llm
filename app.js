const API = "";

const state = {
  stocks: [],
  displayedStocks: [],
  stockGridView: "watchlist",
  currentName: null,
  currentSymbol: null,
  currentExchange: "",
  currentPrice: null,
  currency: "USD",
  searchResults: [],
  interval: "1d",
  priceChart: null,
  rsiChart: null,
  macdChart: null,
  latestValidation: null,
  activePredictionTab: "overview",
  paperPortfolio: null,
  eventSource: null,
  candleTimer: null,
  requestId: 0,
  aiOpen: false,
  analysisTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatPrice(value, currency = state.currency) {
  const number = Number(value);
  if (value == null || Number.isNaN(number)) return "—";
  const cur = String(currency || "USD").toUpperCase();
  if (cur === "KRW" || cur.endsWith(".KS") || cur.endsWith(".KQ")) {
    return `${number.toLocaleString("ko-KR", { maximumFractionDigits: 0 })} ₩`;
  }
  if (cur === "JPY" || cur.endsWith(".T")) {
    return `¥${number.toLocaleString("ja-JP", { maximumFractionDigits: 0 })}`;
  }
  const symbolMap = { USD: "$", HKD: "HK$", GBP: "£", CAD: "CA$", EUR: "€" };
  const prefix = symbolMap[cur] || `${cur} `;
  return `${prefix}${number.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function getFxRate(currency) {
  const cur = String(currency || "KRW").toUpperCase();
  if (cur === "KRW") return 1;
  const rates = state.paperPortfolio?.fx_rates;
  if (rates && isNumber(rates[cur]) && Number(rates[cur]) > 0) return Number(rates[cur]);
  const fallback = { USD: Number(state.paperPortfolio?.usd_krw || 1350), JPY: 9, HKD: 173, GBP: 1750, CAD: 980, EUR: 1480 };
  return fallback[cur] || 1350;
}

function formatKrw(value) {
  const number = Number(value);
  if (value == null || Number.isNaN(number)) return "—";
  return `${Math.round(number).toLocaleString("ko-KR")}원`;
}

function formatSignedKrw(value) {
  const number = Number(value);
  if (value == null || Number.isNaN(number)) return "—";
  const sign = number > 0 ? "+" : "";
  return `${sign}${Math.round(number).toLocaleString("ko-KR")}원`;
}

function isNumber(value) {
  return value != null && value !== "" && Number.isFinite(Number(value));
}

function formatNumber(value, decimals = 2) {
  const number = Number(value);
  return value == null || Number.isNaN(number) ? "—" : number.toFixed(decimals);
}

function formatVolume(value) {
  const number = Number(value);
  if (!number) return "—";
  if (number >= 1e9) return `${(number / 1e9).toFixed(2)}B`;
  if (number >= 1e6) return `${(number / 1e6).toFixed(2)}M`;
  if (number >= 1e3) return `${(number / 1e3).toFixed(1)}K`;
  return number.toLocaleString();
}

function scoreColor(score) {
  const number = Number(score);
  if (score == null || Number.isNaN(number)) return "#8892a4";
  if (number > 0.1) return "#00e5a0";
  if (number < -0.1) return "#ff4d6d";
  return "#f5c518";
}

function scoreLabel(score) {
  const number = Number(score);
  if (score == null || Number.isNaN(number)) return "데이터 없음";
  if (number > 0.3) return "강력 매수";
  if (number > 0.1) return "매수 우세";
  if (number < -0.3) return "강력 매도";
  if (number < -0.1) return "매도 우세";
  return "중립";
}

function showPage(pageId) {
  document.querySelectorAll(".page").forEach((page) => page.classList.remove("active"));
  $(pageId)?.classList.add("active");
}

function showToast(message) {
  document.querySelector(".toast")?.remove();
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 3500);
}

async function fetchJson(url) {
  const response = await fetch(url);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

async function loadStatus() {
  try {
    const data = await fetchJson(`${API}/api/status`);
    $("status-dot").classList.remove("offline");
    const searchCount = data.search_live_count
      ? ` · 검색 ${data.search_live_count}개`
      : "";
    $("status-text").textContent =
      `분석 ${data.analysis_count}건 · AI ${data.persona_count}건 · 실시간 ${data.live_count}/${data.watchlist_count || 6}${searchCount}`;
    $("server-time").textContent = data.server_time?.slice(11) || "--:--:--";
  } catch {
    $("status-dot").classList.add("offline");
    $("status-text").textContent = "서버 연결 오류";
  }
}

function renderSkeletonCards(count = 6) {
  return Array.from({ length: count }, () => `
    <div class="stock-card skeleton-card">
      <div class="skeleton skeleton-title"></div>
      <div class="skeleton skeleton-price"></div>
      <div class="skeleton skeleton-metrics"></div>
    </div>
  `).join("");
}

function renderStockCard(stock, index) {
  const displayPrice = stock.price ?? stock.last_close;
  const isLive = stock.price != null;
  const change = Number(stock.pct);
  const changeClass = change > 0 ? "up" : change < 0 ? "down" : "flat";
  const changeText = stock.pct == null ? "시세 대기" : `${change >= 0 ? "+" : ""}${change.toFixed(2)}%`;
  const rsi = Number(stock.rsi);
  const rsiColor = stock.rsi == null ? "#8892a4" : rsi > 70 ? "#ff4d6d" : rsi < 30 ? "#00e5a0" : "#f5c518";
  const finalScore = stock.final_score == null ? "—" : `${Number(stock.final_score) >= 0 ? "+" : ""}${Number(stock.final_score).toFixed(2)}`;
  const holding = stock._holding;
  const displayChangeClass = holding
    ? (holding.unrealized_pnl > 0 ? "up" : holding.unrealized_pnl < 0 ? "down" : "flat")
    : changeClass;

  let metricsHtml;
  if (holding) {
    const retCls = displayChangeClass;
    metricsHtml = `
      <div class="card-metrics">
        <div class="metric-item">
          <span class="metric-label">보유 수량</span>
          <strong class="metric-value">${Number(holding.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</strong>
        </div>
        <div class="metric-item">
          <span class="metric-label">평가 금액</span>
          <strong class="metric-value">${formatKrw(holding.market_value_krw)}</strong>
        </div>
        <div class="metric-item">
          <span class="metric-label">수익률</span>
          <strong class="metric-value ${retCls}">${holding.return_pct > 0 ? "+" : ""}${formatNumber(holding.return_pct)}%</strong>
        </div>
      </div>`;
  } else {
    metricsHtml = `
      <div class="card-metrics">
        <div class="metric-item">
          <span class="metric-label">RSI</span>
          <strong class="metric-value" style="color:${rsiColor}">${formatNumber(stock.rsi, 1)}</strong>
        </div>
        <div class="metric-item">
          <span class="metric-label">AI 점수${stock.llm_status === "partial" ? " · 일부 분석 실패" : ""}</span>
          <strong class="metric-value" style="color:${scoreColor(stock.final_score)}">${finalScore}</strong>
        </div>
      </div>`;
  }

  return `
    <article class="stock-card" data-stock-index="${index}" tabindex="0" role="button">
      <div class="card-accent-line"></div>
      <div class="card-header">
        <div class="card-ticker-wrap">
          <span class="card-name">${escapeHtml(stock.name)}</span>
          <span class="card-symbol">${escapeHtml(stock.symbol)}</span>
        </div>
        <span class="card-trend-badge">${holding ? `💼 평단 ${formatPrice(holding.avg_price, holding.currency)}` : `${escapeHtml(stock.trend_emoji)} ${escapeHtml(stock.trend_label)}`}</span>
      </div>
      <div class="card-price-row">
        <div class="card-price" data-role="price">${formatPrice(displayPrice, stock.currency)}</div>
        <span class="price-source">${isLive ? "실시간" : "최근 분석 종가"}</span>
      </div>
      <div class="card-change ${displayChangeClass}" data-role="change">${holding ? `${formatSignedKrw(holding.unrealized_pnl)} (${holding.return_pct > 0 ? "+" : ""}${formatNumber(holding.return_pct)}%)` : changeText}</div>
      ${metricsHtml}
    </article>
  `;
}

function bindStockCards() {
  $("stocks-grid").querySelectorAll(".stock-card[data-stock-index]").forEach((card) => {
    const open = () => openDetail(state.displayedStocks[Number(card.dataset.stockIndex)]);
    card.addEventListener("click", open);
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open();
      }
    });
  });
}

function renderStocksGrid() {
  const grid = $("stocks-grid");
  if (!grid) return;
  const positions = state.paperPortfolio?.positions || [];
  if ($("watchlist-count")) $("watchlist-count").textContent = `${state.stocks.length}개 종목`;
  if ($("filter-watchlist-count")) $("filter-watchlist-count").textContent = String(state.stocks.length);
  if ($("filter-holdings-count")) $("filter-holdings-count").textContent = String(positions.length);

  if (state.stockGridView === "holdings") {
    if (!positions.length) {
      state.displayedStocks = [];
      grid.innerHTML = '<div class="empty-state"><h3>보유 중인 가상 주식이 없습니다.</h3><p>관심 종목이나 상단 검색창에서 원하는 기업을 열어 매수해 보세요.</p></div>';
      return;
    }
    state.displayedStocks = positions.map((pos) => {
      const matched = state.stocks.find((s) => s.symbol === pos.symbol) || {};
      return {
        ...matched,
        name: pos.name,
        symbol: pos.symbol,
        currency: pos.currency,
        price: pos.current_price,
        pct: matched.pct ?? pos.return_pct,
        tracked: true,
        _holding: pos,
      };
    });
  } else {
    state.displayedStocks = state.stocks;
    if (!state.displayedStocks.length) {
      grid.innerHTML = '<div class="empty-state"><h3>표시할 종목이 없습니다.</h3></div>';
      return;
    }
  }
  grid.innerHTML = state.displayedStocks.map(renderStockCard).join("");
  bindStockCards();
}

function setStockGridView(view) {
  state.stockGridView = view === "holdings" ? "holdings" : "watchlist";
  document.querySelectorAll("#stocks-filter-bar .stocks-filter-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === state.stockGridView);
  });
  renderStocksGrid();
}

async function loadStocks() {
  const grid = $("stocks-grid");
  grid.innerHTML = renderSkeletonCards();
  try {
    const data = await fetchJson(`${API}/api/stocks`);
    state.stocks = data.stocks || [];
    renderStocksGrid();
    const timestamp = state.stocks.find((stock) => stock.timestamp)?.timestamp;
    $("last-update").textContent = timestamp ? `최근 분석 ${timestamp.slice(0, 16)}` : "분석 데이터 대기 중";
  } catch (error) {
    grid.innerHTML = `
      <div class="empty-state">
        <h3>서버에서 종목을 불러오지 못했습니다.</h3>
        <p>${escapeHtml(error.message)}</p>
      </div>`;
  }
}

function clearSearchResults() {
  state.searchResults = [];
  $("stock-search-results").hidden = true;
  $("stock-search-results").innerHTML = "";
}

function renderSearchResults(results) {
  const container = $("stock-search-results");
  state.searchResults = results;
  if (!results.length) {
    container.hidden = true;
    container.innerHTML = "";
    return;
  }

  container.innerHTML = results.map((stock, index) => `
    <button class="stock-search-result" type="button" data-search-index="${index}">
      <span class="search-result-name">
        <strong>${escapeHtml(stock.name)}</strong>
        <span class="search-result-symbol">${escapeHtml(stock.symbol)}</span>
      </span>
      <span class="search-result-meta">
        ${stock.tracked ? '<span class="search-result-tracked">분석 종목</span>' : ""}
        <span>${escapeHtml(stock.exchange || stock.quote_type || "")}</span>
      </span>
    </button>
  `).join("");
  container.hidden = false;

  container.querySelectorAll("[data-search-index]").forEach((button) => {
    button.addEventListener("click", () => {
      const stock = state.searchResults[Number(button.dataset.searchIndex)];
      clearSearchResults();
      openDetail(stock);
    });
  });
}

async function searchStocks() {
  const query = $("stock-search-input").value.trim();
  if (!query) {
    $("stock-search-status").textContent = "";
    clearSearchResults();
    return;
  }

  $("stock-search-status").textContent = "종목 검색 중...";
  clearSearchResults();
  try {
    const data = await fetchJson(`${API}/api/search?q=${encodeURIComponent(query)}`);
    const results = data.results || [];
    renderSearchResults(results);
    $("stock-search-status").textContent = results.length
      ? `${results.length}개 종목을 찾았습니다.`
      : "검색 결과가 없습니다. 종목명 또는 티커를 확인하세요.";
  } catch (error) {
    $("stock-search-status").textContent = `검색 실패: ${error.message}`;
  }
}

function updateQuote(quote) {
  const stock = state.stocks.find((item) => item.symbol === quote.symbol);
  if (stock) Object.assign(stock, quote);

  document.querySelectorAll(".stock-card[data-stock-index]").forEach((card) => {
    const item = state.displayedStocks[Number(card.dataset.stockIndex)];
    if (item?.symbol !== quote.symbol || item._holding) return;
    const change = Number(quote.pct || 0);
    const changeElement = card.querySelector('[data-role="change"]');
    card.querySelector('[data-role="price"]').textContent = formatPrice(quote.price, quote.currency);
    changeElement.textContent = `${change >= 0 ? "+" : ""}${change.toFixed(2)}%`;
    changeElement.className = `card-change ${change > 0 ? "up" : change < 0 ? "down" : "flat"}`;
  });

  if (quote.symbol === state.currentSymbol) updateDetailQuote(quote);
}

function updateDetailQuote(quote) {
  const change = Number(quote.pct || 0);
  const priceElement = $("detail-price");
  const changeElement = $("detail-change");
  if (isNumber(quote.price)) state.currentPrice = Number(quote.price);
  priceElement.textContent = formatPrice(quote.price, quote.currency || state.currency);
  priceElement.className = `detail-price ${change > 0 ? "up" : change < 0 ? "down" : ""}`;
  changeElement.textContent =
    `${change >= 0 ? "+" : ""}${formatNumber(quote.change, 2)} ` +
    `(${change >= 0 ? "+" : ""}${change.toFixed(2)}%)`;
  changeElement.className = `detail-change ${change > 0 ? "up" : change < 0 ? "down" : "flat"}`;
  $("detail-timestamp").textContent = quote.ts ? `실시간 갱신 ${quote.ts}` : "실시간 갱신";
  updatePaperEstimate();
}

function connectLiveStream() {
  state.eventSource?.close();
  state.eventSource = new EventSource(`${API}/api/live/stream`);
  let portfolioSyncTimer = null;
  state.eventSource.onmessage = (event) => {
    try {
      const quotes = JSON.parse(event.data);
      quotes.forEach(updateQuote);
      if (
        state.paperPortfolio?.positions?.length &&
        quotes.some((q) => state.paperPortfolio.positions.some((p) => p.symbol === q.symbol))
      ) {
        // 손익 계산의 단일 진실 원천(paper_trading.py)을 유지하기 위해 서버에서 재계산 결과를 동기화합니다.
        if (!portfolioSyncTimer) {
          portfolioSyncTimer = setTimeout(() => {
            portfolioSyncTimer = null;
            loadPaperPortfolio();
          }, 300);
        }
      }
      $("status-dot").classList.remove("offline");
      $("server-time").textContent = new Date().toLocaleTimeString("ko-KR", { hour12: false });
    } catch (error) {
      console.error("SSE 데이터 처리 실패", error);
    }
  };
  state.eventSource.onerror = () => $("status-dot").classList.add("offline");
}

function analysisKpi(label, value, subtext, color = "var(--text-primary)") {
  return `
    <div class="kpi-card">
      <span class="kpi-label">${escapeHtml(label)}</span>
      <strong class="kpi-value" style="color:${color}">${escapeHtml(value)}</strong>
      <span class="kpi-sub">${escapeHtml(subtext)}</span>
    </div>`;
}

function renderAnalysis(data) {
  const latest = data.latest || {};
  const rsi = Number(latest.rsi);
  const risk = Number(latest.risk_score);
  const isPositive = (value) => isNumber(value) && Number(value) > 0;
  const cards = [];

  if (isNumber(latest.rsi)) {
    cards.push(analysisKpi("RSI", formatNumber(latest.rsi, 1), data.trend_label || "추세", rsi > 70 ? "#ff4d6d" : rsi < 30 ? "#00e5a0" : "#f5c518"));
  }
  if (isPositive(latest.support)) {
    cards.push(analysisKpi("지지선", formatPrice(latest.support, data.currency), "최근 20일 저가", "#00e5a0"));
  }
  if (isPositive(latest.resistance)) {
    cards.push(analysisKpi("저항선", formatPrice(latest.resistance, data.currency), "최근 20일 고가", "#ff4d6d"));
  }
  if (isPositive(latest.usd_krw)) {
    cards.push(analysisKpi("USD/KRW", formatNumber(latest.usd_krw, 1), "환율", "#00d4ff"));
  }
  if (isPositive(latest.sox)) {
    cards.push(analysisKpi("SOX", formatNumber(latest.sox, 1), "반도체 지수", "#9b6fff"));
  }
  if (isNumber(latest.risk_score) && risk >= 1) {
    cards.push(analysisKpi("리스크", `${risk} / 10`, "변동성 기반", risk > 7 ? "#ff4d6d" : risk < 4 ? "#00e5a0" : "#f5c518"));
  }

  $("analysis-kpis").innerHTML = cards.join("");
  $("analysis-section").hidden = cards.length === 0;

  $("detail-trend").textContent = `${data.trend_emoji || "⚖️"} ${data.trend_label || "중립"}`;
  $("analysis-close").textContent = latest.last_close == null
    ? ""
    : `최근 분석 종가 ${formatPrice(latest.last_close, data.currency)} · ${latest.timestamp?.slice(0, 16) || ""}`;
  $("analysis-message").textContent = cards.length ? (data.message || "") : "";
  renderPredictions(latest, data.currency, data.model_validation);
}

function renderXaiContribution(validationPayload) {
  const box = $("xai-contribution-box");
  const fi = validationPayload?.models?.lstm?.feature_importance;
  if (!fi || !Object.keys(fi).length) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const labels = { Price: "종가 추세 (Price)", USD_KRW: "원/달러 환율 (USD/KRW)", "SOX Index": "필라델피아 반도체 (SOX)" };
  const bars = Object.entries(fi)
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .map(([key, val]) => {
      const pct = Math.max(0, Math.min(100, Number(val) * 100));
      return `
        <div class="xai-bar-row">
          <span class="xai-bar-label">${escapeHtml(labels[key] || key)}</span>
          <div class="xai-bar-track"><div class="xai-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <strong class="xai-bar-pct">${pct.toFixed(1)}%</strong>
        </div>`;
    }).join("");
  box.innerHTML = `
    <div class="xai-header">
      <strong>🧠 LSTM T+1 예측 피처 기여도 (Integrated Gradients)</strong>
      <span>최근 30거래일 시퀀스 기준 각 입력 변수의 상대적 영향력</span>
    </div>
    <div class="xai-bars">${bars}</div>`;
  box.hidden = false;
}

function destroyOosCharts() {
  window.OosReportRenderer?.clearOosCharts();
}

function renderEmbeddedOosCharts(validationPayload, currency) {
  const container = $("oos-embedded-charts");
  const models = validationPayload?.models || {};
  const entries = [
    ["lstm", "LSTM"],
    ["tabpfn", "TabPFN"],
  ].filter(([key]) => models[key]);

  if (window.OosReportRenderer) {
    window.OosReportRenderer.renderOosCharts(entries, models, currency, container);
  }
}

function setPredictionTab(tabName) {
  state.activePredictionTab = tabName;
  document.querySelectorAll("#prediction-tabs .detail-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  const map = { overview: "tab-overview", "oos-chart": "tab-oos-chart", realized: "tab-realized" };
  Object.entries(map).forEach(([key, id]) => {
    const el = $(id);
    if (!el) return;
    el.hidden = key !== tabName;
    el.classList.toggle("active", key === tabName);
  });
  if (tabName === "oos-chart" && state.latestValidation) {
    renderEmbeddedOosCharts(state.latestValidation, state.currency);
  }
}

function renderPredictions(latest, currency, validationPayload = {}) {
  state.latestValidation = validationPayload;
  const models = [
    ["LSTM", [latest.lstm_t1, latest.lstm_t4, latest.lstm_t7], "lstm-model-row"],
    ["TabPFN", [latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7], "tabpfn-model-row"],
  ];
  const hasPrices = models.some(([,values]) => values.some(isNumber));
  const hasValidation = Object.keys(validationPayload.models || {}).length > 0;
  $("prediction-section").hidden = !hasPrices && !hasValidation;
  const base = isNumber(latest.last_close) && Number(latest.last_close) > 0 ? Number(latest.last_close) : null;
  $("prediction-context").textContent = base == null
    ? "T+1 · T+4 · T+7은 마지막 확정 일봉 이후 거래일 기준입니다."
    : `분석 기준 종가 ${formatPrice(base, currency)} (${latest.data_date || "기준일 미기록"}) · 저장 시각 ${latest.timestamp || "—"} · 예상 등락률은 분석 기준 종가 대비입니다.`;
  $("model-prediction-details").innerHTML = hasPrices ? models.map(([label, values, className]) => `
    <div class="model-prediction-row ${className}">
      <strong class="model-prediction-name">${label}</strong>
      ${values.map((value, index) => {
        const change = isNumber(value) && base != null ? (Number(value) / base - 1) * 100 : null;
        return `<span class="model-prediction-item">
          <small>${["T+1", "T+4", "T+7"][index]} · ${escapeHtml(latest[["target_t1", "target_t4", "target_t7"][index]] || "목표일 미기록")}</small>
          <b>${isNumber(value) ? formatPrice(value, currency) : "분석 결과 없음"}</b>
          <small class="prediction-change" style="color:${change == null ? "#8892a4" : change > 0 ? "#00e5a0" : change < 0 ? "#ff4d6d" : "#8892a4"}">${change == null ? "" : `${change > 0 ? "+" : ""}${change.toFixed(2)}%`}</small>
        </span>`;
      }).join("")}
    </div>`).join("") : "<p>저장된 모델 예측가가 없습니다.</p>";
  renderXaiContribution(validationPayload);
  renderModelValidation(validationPayload, currency);
  if (state.activePredictionTab === "oos-chart") {
    renderEmbeddedOosCharts(validationPayload, currency);
  }
}

function renderModelValidation(payload, currency) {
  const models = payload?.models || {};
  const container = $("model-validation-results");
  const modelEntries = [
    ["lstm", "LSTM"],
    ["tabpfn", "TabPFN"],
  ].filter(([key]) => models[key]);

  if (!modelEntries.length) {
    container.innerHTML = "";
    return;
  }

  const formatPercent = (value) =>
    isNumber(value) ? `${formatNumber(value, 2)}%` : "—";
  const formatSignedPercent = (value) => {
    if (!isNumber(value)) return "—";
    const number = Number(value);
    return `${number >= 0 ? "+" : ""}${number.toFixed(2)}%`;
  };
  const foldValue = (summary, metric, isPercent = false) => {
    const value = summary?.[metric];
    if (!value) return "—";
    const mean = isPercent
      ? formatNumber(value.mean, 2)
      : formatPrice(value.mean, currency);
    const std = isPercent
      ? formatNumber(value.std, 2)
      : formatPrice(value.std, currency);
    return `${mean} ± ${std}${isPercent ? "%" : ""}`;
  };

  container.innerHTML = `
    <h4 class="validation-title">모델 검증 결과</h4>
    <div class="validation-grid">
      ${modelEntries.map(([key, label]) => {
        const metrics = models[key] || {};
        const test = metrics.test || {};
        const naive = metrics.naive_baseline || {};
        const comparison = metrics.comparison || {};
        const fold = metrics.fold_summary?.model || {};
        const warning = metrics.baseline_warning;
        return `
          <article class="validation-card ${warning ? "warning" : "passed"}">
            <div class="validation-card-header">
              <strong>${label}</strong>
              <span>${warning ? "전체·fold 기준 미달" : "전체·fold 기준 통과"}</span>
            </div>
            ${warning ? `<p class="validation-warning">⚠️ ${escapeHtml(warning)}</p>` : ""}
            <p>전체 기간 평균 · 기간별 검증 ${metrics.test_samples ?? ((metrics.folds || []).reduce((sum, item) => sum + (item.samples?.test || 0), 0) || "—")}건</p>
            <div class="validation-metrics">
              <span><small>MAE</small><b>${formatPrice(test.mae, currency)}</b></span>
              <span><small>RMSE</small><b>${formatPrice(test.rmse, currency)}</b></span>
              <span><small>MAPE</small><b>${formatPercent(test.mape)}</b></span>
              <span><small>방향 정확도</small><b>${formatPercent(test.direction_accuracy)}</b></span>
              <span><small>naive 대비 MAE</small><b>${formatSignedPercent(comparison.mae_improvement_pct)}</b></span>
              <span><small>naive MAE</small><b>${formatPrice(naive.mae, currency)}</b></span>
            </div>
            <div class="fold-summary">
              <strong>예측 기간별 성능</strong>
              ${["T+1", "T+4", "T+7"].map((horizon) => {
                const result = test.by_horizon?.[horizon] || {};
                const base = naive.by_horizon?.[horizon] || {};
                const verdict = isNumber(result.mae) && isNumber(base.mae) ? (Number(result.mae) < Number(base.mae) ? "기준 대비 개선" : "기준 미달 또는 동일") : "비교 불가";
                return `<span>${horizon}: MAE ${formatPrice(result.mae, currency)} · naive ${formatPrice(base.mae, currency)} · MAPE ${formatPercent(result.mape)} · 기준 대비 개선율 ${formatSignedPercent(comparison.by_horizon?.[horizon]?.mae_improvement_pct)} · 방향 ${formatPercent(result.direction_accuracy)} · 표본 ${metrics.test_samples ?? '—'}건 · ${verdict}</span>`;
              }).join("")}
            </div>
            <div class="fold-summary">
              <strong>3-fold 평균 ± 표준편차</strong>
              <span>MAE ${foldValue(fold, "mae")}</span>
              <span>RMSE ${foldValue(fold, "rmse")}</span>
              <span>MAPE ${foldValue(fold, "mape", true)}</span>
              <span>방향 ${foldValue(fold, "direction_accuracy", true)}</span>
            </div>
          </article>`;
      }).join("")}
    </div>
    ${(() => {
      const bt = models.lstm?.strategy_backtest || models.tabpfn?.strategy_backtest;
      if (!bt || !bt.strategies) return "";
      return `
        <div class="validation-card shared-backtest-card">
          <div class="validation-card-header">
            <strong>동일 기간 OOS 전략 백테스트 비교 · 비용 차감</strong>
            <span>${escapeHtml(bt.start)} ~ ${escapeHtml(bt.end)}</span>
          </div>
          <p class="prediction-context">T+1 예측 기반 포지션 유지 · 다음 시가 체결 · 매수/현금 · 편도 수수료 ${formatNumber(bt.fee_bps_per_side, 0)}bp + 슬리피지 ${formatNumber(bt.slippage_bps_per_side, 0)}bp · 세금 제외 (매매 타점 차트는 상단 'OOS 매매 차트' 탭에서 확인)</p>
          <div class="fold-summary">
            ${Object.entries(bt.strategies).map(([name, result]) => `<span><b>${escapeHtml(name)}</b>: 수익률 ${formatSignedPercent(result.return_pct)} · Sharpe ${formatNumber(result.sharpe, 2)} · MDD ${formatPercent(result.mdd_pct)} · 주문 ${result.orders}회 · 비용 2배 ${formatSignedPercent(result.double_cost_return_pct)} · 평균 시가 갭 ${formatSignedPercent(result.mean_entry_gap_pct)}</span>`).join("")}
          </div>
        </div>`;
    })()}`;
}

function resetDetail() {
  $("analysis-section").hidden = false;
  $("prediction-section").hidden = false;
  $("analysis-kpis").innerHTML = Array.from({ length: 7 }, () =>
    '<div class="kpi-card"><div class="skeleton kpi-skeleton"></div></div>'
  ).join("");
  $("live-kpis").innerHTML = "";
  $("prediction-context").textContent = "분석 결과 불러오는 중…";
  $("t1-realized-results").innerHTML = "";
  $("model-prediction-details").innerHTML = "";
  $("model-validation-results").innerHTML = "";
  $("xai-contribution-box").hidden = true;
  $("xai-contribution-box").innerHTML = "";
  $("oos-embedded-charts").innerHTML = "";
  $("analysis-message").textContent = "";
  $("analysis-close").textContent = "";
  $("paper-order-status").textContent = "";
  state.latestValidation = null;
  setPredictionTab("overview");
  setChartLoading(true);
  destroyCharts();
  destroyOosCharts();
  closeAiPanel();
}

async function refreshDetailAnalysis(name, requestId) {
  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}`);
    if (requestId !== state.requestId) return;
    state.currentSymbol = data.symbol || state.currentSymbol;
    state.currency = data.currency || state.currency;
    renderAnalysis(data);
    loadT1History(name, requestId, data.currency);
  } catch {
    if (requestId !== state.requestId) return;
    $("analysis-section").hidden = true;
    $("prediction-section").hidden = true;
    $("detail-trend").textContent = "🔎 온디맨드 분석 가능";
    $("analysis-close").textContent = "아직 저장된 ML·LLM 분석 없음 · 상단 [AI 분석 보기]에서 바로 실행 가능";
  }
}

async function openDetail(stock) {
  if (!stock) return;
  state.currentName = stock.name;
  state.currentSymbol = stock.symbol;
  state.currentExchange = stock.exchange || "";
  state.currentPrice = isNumber(stock.price) ? Number(stock.price) : isNumber(stock.last_close) ? Number(stock.last_close) : null;
  state.currency = stock.currency || (stock.symbol?.endsWith(".KS") || stock.symbol?.endsWith(".KQ") ? "KRW" : "USD");
  state.interval = "1d";
  state.requestId += 1;
  const requestId = state.requestId;

  showPage("detail-page");
  resetDetail();
  document.querySelectorAll(".interval-btn").forEach((button) => {
    button.classList.toggle("active", button.dataset.interval === "1d");
  });
  $("detail-name").textContent = stock.name;
  $("detail-symbol").textContent = stock.symbol || "—";
  updateDetailQuote(stock);

  $("ai-button").hidden = false;
  loadCandles(requestId);
  refreshDetailAnalysis(stock.name, requestId);
  loadPaperPortfolio();

  clearInterval(state.candleTimer);
  state.candleTimer = setInterval(() => {
    if ($("detail-page").classList.contains("active")) loadCandles(state.requestId, false);
  }, 30000);
}

function setChartLoading(visible) {
  $("chart-loading").style.display = visible ? "flex" : "none";
}

function renderLiveKpis(last, meta) {
  const items = [
    ["MA5", formatPrice(last.ma5, state.currency)],
    ["MA20", formatPrice(last.ma20, state.currency)],
    ["MA60", formatPrice(last.ma60, state.currency)],
    ["BB 상단", formatPrice(last.bb_up, state.currency)],
    ["BB 하단", formatPrice(last.bb_low, state.currency)],
    ["RSI(14)", formatNumber(last.rsi, 1)],
    ["거래량", formatVolume(meta.volume || last.v)],
  ];
  $("live-kpis").innerHTML = items.map(([label, value]) => `
    <div class="live-kpi">
      <span>${label}</span>
      <strong>${value}</strong>
    </div>
  `).join("");
}

async function loadCandles(requestId = state.requestId, showLoading = true) {
  if (!state.currentSymbol) return;
  if (showLoading) setChartLoading(true);
  try {
    const params = new URLSearchParams({
      interval: state.interval,
      name: state.currentName || state.currentSymbol,
      currency: state.currency,
      exchange: state.currentExchange,
    });
    const data = await fetchJson(
      `${API}/api/live/candles/${encodeURIComponent(state.currentSymbol)}?${params}`
    );
    if (requestId !== state.requestId) return;
    const candles = data.candles || [];
    if (!candles.length) throw new Error("해당 구간의 가격 데이터가 없습니다.");
    const last = candles.at(-1);
    renderLiveKpis(last, data.meta || {});
    if (data.meta?.price != null) updateDetailQuote(data.meta);
    renderLiveCharts(candles);
  } catch (error) {
    if (requestId === state.requestId) showToast(`차트 로드 실패: ${error.message}`);
  } finally {
    if (requestId === state.requestId) setChartLoading(false);
  }
}

function destroyCharts() {
  state.priceChart?.destroy();
  state.rsiChart?.destroy();
  state.macdChart?.destroy();
  state.macdChart = null;
  state.priceChart = null;
  state.rsiChart = null;
}

const CHART_COLORS = {
  price: "#4f8ef7",
  ma5: "#f5c518",
  ma20: "#9d6fff",
  ma60: "#ff8c42",
  upper: "rgba(255,77,109,.55)",
  lower: "rgba(0,229,160,.55)",
  grid: "rgba(255,255,255,.05)",
  tick: "#5f6b82",
};

function renderLiveCharts(candles) {
  if (typeof Chart === "undefined") {
    showToast("Chart.js를 불러오지 못했습니다.");
    return;
  }
  destroyCharts();
  const labels = candles.map((candle) => candle.t);
  const values = (key) => candles.map((candle) => candle[key]);
  const priceContext = $("live-price-chart").getContext("2d");
  const gradient = priceContext.createLinearGradient(0, 0, 0, 360);
  gradient.addColorStop(0, "rgba(79,142,247,.22)");
  gradient.addColorStop(1, "rgba(79,142,247,0)");

  state.priceChart = new Chart(priceContext, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "BB 상단", data: values("bb_up"), borderColor: CHART_COLORS.upper, borderWidth: 1, pointRadius: 0, fill: "+1", backgroundColor: "rgba(157,111,255,.05)", tension: 0.25, spanGaps: true },
        { label: "BB 하단", data: values("bb_low"), borderColor: CHART_COLORS.lower, borderWidth: 1, pointRadius: 0, fill: false, tension: 0.25, spanGaps: true },
        { label: "MA60", data: values("ma60"), borderColor: CHART_COLORS.ma60, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true },
        { label: "MA20", data: values("ma20"), borderColor: CHART_COLORS.ma20, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true },
        { label: "MA5", data: values("ma5"), borderColor: CHART_COLORS.ma5, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true },
        { label: "종가", data: values("c"), borderColor: CHART_COLORS.price, backgroundColor: gradient, borderWidth: 2, pointRadius: 0, fill: true, tension: 0.25, spanGaps: true },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 250 },
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: CHART_COLORS.tick, boxWidth: 12, font: { size: 10 } } },
        tooltip: {
          backgroundColor: "rgba(8,13,26,.96)",
          callbacks: {
            label: (context) => ` ${context.dataset.label}: ${formatPrice(context.parsed.y)}`,
          },
        },
      },
      scales: {
        x: { grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick, maxTicksLimit: 9, maxRotation: 0 } },
        y: { position: "right", grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick, callback: (value) => formatPrice(value) } },
      },
    },
  });

  const rsiContext = $("live-rsi-chart").getContext("2d");
  state.rsiChart = new Chart(rsiContext, {
    type: "line",
    data: {
      labels,
      datasets: [{ label: "RSI", data: values("rsi"), borderColor: CHART_COLORS.ma5, borderWidth: 1.5, pointRadius: 0, tension: 0.25, spanGaps: true }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: {
        x: { display: false },
        y: {
          min: 0,
          max: 100,
          grid: { color: CHART_COLORS.grid },
          ticks: { color: CHART_COLORS.tick, callback: (value) => [30, 50, 70].includes(value) ? value : null },
        },
      },
    },
    plugins: [{
      id: "rsiZones",
      beforeDraw(chart) {
        const { ctx, chartArea, scales } = chart;
        if (!chartArea) return;
        const y70 = scales.y.getPixelForValue(70);
        const y30 = scales.y.getPixelForValue(30);
        ctx.save();
        ctx.fillStyle = "rgba(255,77,109,.10)";
        ctx.fillRect(chartArea.left, chartArea.top, chartArea.width, y70 - chartArea.top);
        ctx.fillStyle = "rgba(0,229,160,.10)";
        ctx.fillRect(chartArea.left, y30, chartArea.width, chartArea.bottom - y30);
        ctx.restore();
      },
    }],
  });
  state.macdChart = new Chart($("live-macd-chart").getContext("2d"), {
    type: "bar",
    data: { labels, datasets: [
      {label:"OSC (MACD − SIGNAL)", data:values("macd_osc"), backgroundColor:values("macd_osc").map(v => v == null ? "transparent" : v >= 0 ? "rgba(0,229,160,.65)" : "rgba(255,77,109,.65)"), order:2},
      {type:"line", label:"MACD (12, 26)", data:values("macd"), borderColor:"#4f8ef7", borderWidth:1.5, pointRadius:0, order:1},
      {type:"line", label:"SIGNAL (9)", data:values("macd_signal"), borderColor:"#f5c518", borderWidth:1.5, pointRadius:0, order:1}
    ]},
    options: {
      responsive:true, maintainAspectRatio:false, animation:false,
      interaction:{mode:"index",intersect:false},
      plugins:{legend:{labels:{color:CHART_COLORS.tick,boxWidth:12}},tooltip:{callbacks:{label:c=>`${c.dataset.label}: ${formatNumber(c.parsed.y,4)}`}}},
      scales:{x:{ticks:{color:CHART_COLORS.tick,maxTicksLimit:9,maxRotation:0},grid:{color:CHART_COLORS.grid}},y:{position:"right",ticks:{color:CHART_COLORS.tick},grid:{color:c=>c.tick.value===0 ? "rgba(255,255,255,.4)" : CHART_COLORS.grid}}}
    }
  });
}

function personaIcon(persona) {
  return { 주식전문가: "📊", 뉴스기업전문가: "📰", 최종결정자: "⚖️" }[persona] || "🤖";
}

async function updateAnalysisJob() {
  try {
    const job = await fetchJson(`${API}/api/analysis-job`);
    const running = job.status === "running";
    $("ai-run-button").disabled = running;
    $("ai-run-status").textContent = running
    ? `${job.name} ${job.mode === "professional" ? "전문" : "간단"} 분석 중 · ${job.message}`
    : job.status === "failed" ? `분석 실패 · ${job.message}`
    : job.status === "complete" ? `${job.name} 분석 완료`
    : job.status === "partial" ? `${job.name} 일부 분석 실패 · 결과 확인 필요`
    : "정규장 마감 이후(다음 거래일 개장 전) 실행해야 최신 확정 일봉 기준으로 분석됩니다.";
    if (running && !state.analysisTimer) {
      state.analysisTimer = setInterval(updateAnalysisJob, 3000);
    } else if (!running && state.analysisTimer) {
      clearInterval(state.analysisTimer);
      state.analysisTimer = null;
      if ((job.status === "complete" || job.status === "partial") && state.currentName === job.name) {
        await refreshDetailAnalysis(job.name, state.requestId);
        if (state.aiOpen) await openAiPanel();
        await loadStocks();
      }
    }
  } catch (error) {
    $("ai-run-status").textContent = `진행 상태 조회 실패: ${error.message}`;
  }
}

async function startAiAnalysis() {
  const name = state.currentName;
  const symbol = state.currentSymbol;
  if (!name || !symbol) return;
  const mode = $("ai-analysis-mode").value;
  $("ai-run-button").disabled = true;
  $("ai-run-status").textContent = `${name}(${symbol}) 분석 시작 요청 중...`;
  try {
    const response = await fetch(`${API}/api/analysis-job`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, symbol, mode }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    await updateAnalysisJob();
  } catch (error) {
    $("ai-run-status").textContent = `분석 시작 실패: ${error.message}`;
    $("ai-run-button").disabled = false;
  }
}

async function openAiPanel() {
  if (!state.currentName) return;
  state.aiOpen = true;
  const panel = $("ai-panel");
  panel.inert = false;
  panel.classList.add("open");
  panel.setAttribute("aria-hidden", "false");
  $("ai-button").classList.add("active");
  $("ai-stock-name").textContent = `${state.currentName} (${state.currentSymbol || ""})`;
  $("ai-run-controls").hidden = !state.currentSymbol;
  updateAnalysisJob();
  const content = $("ai-panel-content");
  content.innerHTML = '<div class="ai-loading"><span class="spinner"></span><span>AI 분석 로드 중...</span></div>';

  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(state.currentName)}/ai`);
    if (!state.aiOpen || data.name !== state.currentName) return;
    const order = ["주식전문가", "뉴스기업전문가", "최종결정자"];
    const personas = order.map((name) => data.personas.find((item) => item.persona === name)).filter(Boolean);
    const final = data.final;
    const statusLabel = { complete: "정상", partial: "일부 분석 실패 · 결과 해석 주의", failed: "최종 분석 실패" }[data.status] || "상태 확인 불가";
    const summary = final ? `
      <div class="final-decision-summary">
        <div class="final-summary-info">
          <strong>종합 근거와 위험</strong>
          <span>${statusLabel} · ${escapeHtml(scoreLabel(final.score))}</span>
        </div>
        <p class="final-summary-opinion">${escapeHtml(final.opinion || "")}</p>
      </div>` : "";

    const cards = personas.map((persona) => {
      return `
        <article class="persona-card">
          <div class="persona-header">
            <span class="persona-name"><span class="persona-icon">${personaIcon(persona.persona)}</span>${escapeHtml(persona.persona)}</span>
            <span class="persona-score-wrap" title="전문가 의견 점수이며 적중 확률이 아닙니다">
              <strong class="persona-score" style="color:${scoreColor(persona.score)}">${persona.score == null ? "—" : Number(persona.score).toFixed(2)}</strong>
              <span class="persona-signal" style="color:${scoreColor(persona.score)}">${escapeHtml(persona.signal)}</span>
            </span>
          </div>
          <p class="persona-opinion">${escapeHtml(persona.opinion || "의견 없음")}</p>
        </article>`;
    }).join("");
    const sources = (data.news_sources || []).map((source) => {
      let link = "";
      try {
        const url = new URL(source.url);
        if (["http:", "https:"].includes(url.protocol)) link = `<a href="${escapeHtml(url.href)}" target="_blank" rel="noopener noreferrer">원문</a>`;
      } catch { /* URL이 없는 제목 자료도 표시합니다. */ }
      return `<p>${escapeHtml(source.id)} · ${escapeHtml(source.source || "미확인")} · ${escapeHtml(source.published || "날짜 미확인")} · ${escapeHtml(source.title || "")} ${link}</p>`;
    }).join("");
    content.innerHTML = summary + `<div class="ai-personas-grid">${cards}</div>` + (sources ? `<div class="fold-summary"><strong>수집 기사 출처</strong>${sources}</div>` : "");
  } catch (error) {
    content.innerHTML = `<div class="empty-state"><h3>AI 분석 없음</h3><p>${escapeHtml(error.message)}</p></div>`;
  }
}

function closeAiPanel() {
  clearInterval(state.analysisTimer);
  state.analysisTimer = null;
  state.aiOpen = false;
  const panel = $("ai-panel");
  if (panel.contains(document.activeElement)) {
    document.activeElement.blur();
    if (!$("ai-button").hidden) $("ai-button").focus({ preventScroll: true });
  }
  panel.classList.remove("open");
  panel.setAttribute("aria-hidden", "true");
  panel.inert = true;
  $("ai-button").classList.remove("active");
}

function goHome() {
  state.requestId += 1;
  state.currentName = null;
  state.currentSymbol = null;
  state.currentExchange = "";
  state.currentPrice = null;
  clearInterval(state.candleTimer);
  destroyCharts();
  destroyOosCharts();
  closeAiPanel();
  showPage("main-page");
  loadPaperPortfolio();
}

// ---------------------------------------------------------------------------
// 가상 모의투자 (Paper Trading) UI
// ---------------------------------------------------------------------------
async function loadPaperPortfolio() {
  try {
    const data = await fetchJson(`${API}/api/paper/portfolio`);
    state.paperPortfolio = data;
    renderPaperDashboard(data);
    renderDetailPaperPanel(data);
    renderStocksGrid();
  } catch (error) {
    console.error("모의투자 계좌 로드 실패", error);
  }
}

function renderPaperDashboard(data) {
  const summaryGrid = $("paper-summary-grid");
  const posWrap = $("paper-positions-wrap");
  const tradesWrap = $("paper-trades-wrap");
  if (!summaryGrid || !data) return;

  $("paper-fx-note").textContent =
    `원화 기준 실시간 평가 · 적용 환율 1 USD = ${Number(data.usd_krw || 1350).toLocaleString("ko-KR")}원 · 편도 수수료 ${data.fee_rate_pct}%`;

  const pnlClass = data.total_pnl > 0 ? "up" : data.total_pnl < 0 ? "down" : "flat";
  const realizedClass = data.realized_pnl > 0 ? "up" : data.realized_pnl < 0 ? "down" : "flat";
  const cards = [
    ["총 평가자산", formatKrw(data.total_equity), `초기 시드 ${formatKrw(data.initial_cash)}`, ""],
    ["가상 현금", formatKrw(data.cash), `주식 평가액 ${formatKrw(data.market_value_krw)}`, ""],
    ["총 수익률 / 손익", `${data.total_return_pct > 0 ? "+" : ""}${formatNumber(data.total_return_pct)}%`, formatSignedKrw(data.total_pnl), pnlClass],
    ["실현 손익", formatSignedKrw(data.realized_pnl), `미실현 ${formatSignedKrw(data.unrealized_pnl)}`, realizedClass],
  ];
  summaryGrid.innerHTML = cards.map(([label, value, sub, cls]) => `
    <div class="paper-stat-card">
      <span class="kpi-label">${label}</span>
      <strong class="paper-stat-value ${cls}">${value}</strong>
      <span class="kpi-sub">${sub}</span>
    </div>`).join("");

  const positions = data.positions || [];
  if (!positions.length) {
    posWrap.innerHTML = '<p class="paper-empty-note">보유 중인 가상 종목이 없습니다. 아래 종목 카드나 검색으로 기업을 열어 [매수] 버튼을 눌러보세요!</p>';
  } else {
    posWrap.innerHTML = `
      <div class="t1-table-scroll">
        <table class="t1-history-table paper-table">
          <thead>
            <tr>
              <th>종목</th><th>보유 수량</th><th>평균 매수가</th><th>현재가</th><th>평가 금액(원)</th><th>평가 손익 / 수익률</th><th>바로가기</th>
            </tr>
          </thead>
          <tbody>
            ${positions.map((p, idx) => {
              const cls = p.unrealized_pnl > 0 ? "up" : p.unrealized_pnl < 0 ? "down" : "flat";
              return `
                <tr>
                  <td><strong>${escapeHtml(p.name)}</strong> <span class="card-symbol">${escapeHtml(p.symbol)}</span></td>
                  <td>${Number(p.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</td>
                  <td>${formatPrice(p.avg_price, p.currency)}</td>
                  <td>${formatPrice(p.current_price, p.currency)}</td>
                  <td>${formatKrw(p.market_value_krw)}</td>
                  <td class="${cls}"><b>${formatSignedKrw(p.unrealized_pnl)} (${p.return_pct > 0 ? "+" : ""}${formatNumber(p.return_pct)}%)</b></td>
                  <td><button class="paper-open-btn" type="button" data-pos-idx="${idx}">거래/분석</button></td>
                </tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>`;
    posWrap.querySelectorAll("[data-pos-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = positions[Number(btn.dataset.posIdx)];
        openDetail({ name: p.name, symbol: p.symbol, currency: p.currency, price: p.current_price, tracked: true });
      });
    });
  }

  const trades = data.trades || [];
  tradesWrap.innerHTML = trades.length
    ? `<h4 class="validation-title">최근 가상 매매 이력 (최대 50건)</h4>
       <div class="t1-table-scroll">
         <table class="t1-history-table paper-table">
           <thead><tr><th>시각</th><th>종목</th><th>구분</th><th>수량</th><th>체결가</th><th>체결 금액(원)</th><th>수수료</th><th>실현 손익</th></tr></thead>
           <tbody>
             ${trades.map((t) => {
               const pnlCls = t.realized_pnl == null ? "" : t.realized_pnl > 0 ? "up" : t.realized_pnl < 0 ? "down" : "flat";
               return `<tr>
                 <td>${escapeHtml(t.timestamp)}</td>
                 <td>${escapeHtml(t.name)} (${escapeHtml(t.symbol)})</td>
                 <td class="${t.side === "buy" ? "up" : "down"}"><b>${t.side === "buy" ? "매수" : "매도"}</b></td>
                 <td>${Number(t.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</td>
                 <td>${formatPrice(t.price, t.currency)}</td>
                 <td>${formatKrw(t.amount_krw)}</td>
                 <td>${formatKrw(t.fee_krw)}</td>
                 <td class="${pnlCls}">${t.realized_pnl == null ? "—" : formatSignedKrw(t.realized_pnl)}</td>
               </tr>`;
             }).join("")}
           </tbody>
         </table>
       </div>`
    : '<p class="paper-empty-note">아직 체결된 모의투자 거래 내역이 없습니다.</p>';
}

function renderDetailPaperPanel(data) {
  if (!data || !state.currentSymbol) return;
  const pos = (data.positions || []).find((p) => p.symbol === state.currentSymbol);
  $("paper-trade-balance").textContent =
    `주문 가능 현금 ${formatKrw(data.cash)} · 총 자산 ${formatKrw(data.total_equity)}`;
  if (pos) {
    const cls = pos.unrealized_pnl > 0 ? "up" : pos.unrealized_pnl < 0 ? "down" : "flat";
    $("paper-trade-holding").innerHTML =
      `보유 <b>${Number(pos.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</b> · 평단 ${formatPrice(pos.avg_price, pos.currency)} · <span class="${cls}">${pos.return_pct > 0 ? "+" : ""}${formatNumber(pos.return_pct)}%</span>`;
  } else {
    $("paper-trade-holding").textContent = "보유 0주";
  }
  updatePaperEstimate();
}

function updatePaperEstimate() {
  const el = $("paper-order-estimate");
  if (!el) return;
  const qty = Number($("paper-order-qty")?.value);
  const price = state.currentPrice;
  const fx = getFxRate(state.currency);
  if (!isNumber(qty) || qty <= 0 || !isNumber(price) || price <= 0) {
    el.textContent = "예상 금액 —";
    return;
  }
  const grossKrw = qty * price * fx;
  el.textContent = `예상 체결액 약 ${formatKrw(grossKrw)} (수수료 별도)`;
}

function applyPaperQuickRatio(mode, pct) {
  const portfolio = state.paperPortfolio;
  if (!portfolio) return;
  if (mode === "sell") {
    const pos = (portfolio.positions || []).find((p) => p.symbol === state.currentSymbol);
    if (!pos || pos.quantity <= 0) {
      $("paper-order-status").textContent = "보유 중인 수량이 없어 매도 수량을 계산할 수 없습니다.";
      return;
    }
    const rawQty = pct >= 100 ? pos.quantity : Math.floor(pos.quantity * (pct / 100) * 10000) / 10000;
    $("paper-order-qty").value = String(rawQty > 0 ? rawQty : pos.quantity);
    updatePaperEstimate();
    return;
  }
  if (!isNumber(state.currentPrice) || state.currentPrice <= 0) return;
  if (portfolio.cash <= 0) {
    $("paper-order-status").textContent = "주문 가능한 가상 현금이 없습니다.";
    return;
  }
  const fx = getFxRate(state.currency);
  // 실시간 주문 시 소폭 가격 변동을 감안해 최대(100%) 매수에는 0.5% 안전 버퍼 적용
  const safetyBuffer = pct >= 100 ? 0.995 : 1.0;
  const budget = portfolio.cash * (pct / 100) * safetyBuffer;
  const unitKrw = state.currentPrice * fx * (1 + (portfolio.fee_rate_pct || 0.1) / 100);
  const maxBuyQty = Math.floor(budget / unitKrw);
  if (maxBuyQty >= 1) {
    $("paper-order-qty").value = String(maxBuyQty);
  } else {
    const fractional = Math.floor((budget / unitKrw) * 100) / 100;
    if (fractional <= 0) {
      $("paper-order-status").textContent = "보유 현금으로 최소 주문 수량(0.01주)을 매수할 수 없습니다.";
      return;
    }
    $("paper-order-qty").value = String(fractional);
  }
  updatePaperEstimate();
}

async function submitPaperOrder(side) {
  if (!state.currentSymbol) return;
  const qty = Number($("paper-order-qty").value);
  if (!Number.isFinite(qty) || qty <= 0) {
    $("paper-order-status").textContent = "주문 수량은 0보다 큰 숫자로 입력하세요.";
    return;
  }
  $("paper-buy-btn").disabled = true;
  $("paper-sell-btn").disabled = true;
  $("paper-order-status").textContent = `${side === "buy" ? "매수" : "매도"} 주문 체결 중...`;
  try {
    const response = await fetch(`${API}/api/paper/order`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol: state.currentSymbol,
        name: state.currentName || state.currentSymbol,
        side,
        quantity: qty,
        price: state.currentPrice,
        currency: state.currency,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    state.paperPortfolio = result.portfolio;
    renderPaperDashboard(result.portfolio);
    renderDetailPaperPanel(result.portfolio);
    renderStocksGrid();
    const t = result.trade;
    const pnlMsg = t.realized_pnl != null ? ` · 실현손익 ${formatSignedKrw(t.realized_pnl)}` : "";
    $("paper-order-status").textContent =
      `✅ ${t.name} ${t.quantity}주 ${t.side === "buy" ? "매수" : "매도"} 체결 완료 (${formatPrice(t.price, t.currency)} · 수수료 ${formatKrw(t.fee_krw)}${pnlMsg})`;
  } catch (error) {
    $("paper-order-status").textContent = `❌ 주문 실패: ${error.message}`;
  } finally {
    $("paper-buy-btn").disabled = false;
    $("paper-sell-btn").disabled = false;
  }
}

async function resetPaperAccount() {
  const input = window.prompt("모의투자 계좌를 초기화합니다. 초기 가상 시드머니(원)를 입력하세요:", "30000000");
  if (input === null) return;
  const initialCash = Number(input.replaceAll(",", "").trim());
  if (!Number.isFinite(initialCash) || initialCash < 100000) {
    showToast("10만원 이상의 올바른 숫자를 입력하세요.");
    return;
  }
  try {
    const response = await fetch(`${API}/api/paper/reset`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ initial_cash: initialCash }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    state.paperPortfolio = result;
    renderPaperDashboard(result);
    renderDetailPaperPanel(result);
    renderStocksGrid();
    showToast(`모의투자 계좌가 ${formatKrw(initialCash)}으로 초기화되었습니다.`);
  } catch (error) {
    showToast(`계좌 초기화 실패: ${error.message}`);
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  $("home-button").addEventListener("click", goHome);
  $("back-button").addEventListener("click", goHome);
  $("open-portfolio-button").addEventListener("click", () => {
    goHome();
    $("paper-dashboard-section")?.scrollIntoView({ behavior: "smooth" });
  });
  $("ai-button").addEventListener("click", () => state.aiOpen ? closeAiPanel() : openAiPanel());
  $("ai-close-button").addEventListener("click", closeAiPanel);
  $("ai-run-button").addEventListener("click", startAiAnalysis);
  $("prediction-tabs").addEventListener("click", (event) => {
    const button = event.target.closest(".detail-tab");
    if (!button) return;
    setPredictionTab(button.dataset.tab);
  });
  $("paper-buy-btn").addEventListener("click", () => submitPaperOrder("buy"));
  $("paper-sell-btn").addEventListener("click", () => submitPaperOrder("sell"));
  $("paper-order-qty").addEventListener("input", updatePaperEstimate);
  document.querySelectorAll(".paper-quick-btn").forEach((btn) => {
    btn.addEventListener("click", () =>
      applyPaperQuickRatio(btn.dataset.quickMode || "buy", Number(btn.dataset.pct))
    );
  });
  $("paper-reset-btn").addEventListener("click", resetPaperAccount);
  $("stocks-filter-bar").addEventListener("click", (event) => {
    const btn = event.target.closest(".stocks-filter-btn");
    if (!btn) return;
    setStockGridView(btn.dataset.view);
  });
  $("paper-toggle-history-btn").addEventListener("click", () => {
    const wrap = $("paper-trades-wrap");
    wrap.hidden = !wrap.hidden;
    $("paper-toggle-history-btn").textContent = wrap.hidden ? "거래 내역 보기" : "거래 내역 접기";
  });
  $("stock-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    searchStocks();
  });
  $("stock-search-input").addEventListener("input", (event) => {
    if (!event.target.value.trim()) {
      $("stock-search-status").textContent = "";
      clearSearchResults();
    }
  });
  $("interval-bar").addEventListener("click", (event) => {
    const button = event.target.closest(".interval-btn");
    if (!button || button.dataset.interval === state.interval) return;
    state.interval = button.dataset.interval;
    document.querySelectorAll(".interval-btn").forEach((item) => item.classList.toggle("active", item === button));
    loadCandles(state.requestId);
  });

  await Promise.all([loadStatus(), loadStocks(), loadPaperPortfolio()]);
  connectLiveStream();
  setInterval(loadStatus, 60000);
});

window.addEventListener("beforeunload", () => {
  state.eventSource?.close();
  clearInterval(state.candleTimer);
});


async function loadT1History(name, requestId, currency) {
  const container = $("t1-realized-results");
  const selector = $("forecast-horizon");
  const horizon = selector.value;
  selector.onchange = () => loadT1History(name, requestId, currency);
  container.textContent = `T+${horizon} 실제 종가 확인 중…`;
  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}/t1-history?horizon=${horizon}`);
    if (requestId !== state.requestId || selector.value !== horizon) return;
    const labels = {complete:"평가 완료",pending:"장 마감 대기",awaiting_data:"종가 제공 대기",fetch_failed:"종가 조회 실패 · 다시 열어 재시도",late:"개장 이후 저장 · 평가 제외",untracked:"과거 기록 · 목표일 없음",invalid_date:"목표일 확인 필요"};
    const rows = data.history || [];
    container.innerHTML = `<h4>T+${horizon} 예측과 이후 실제 종가</h4><p>최근 목표일 30개 · T+1 개장 전에 저장한 예측만 평가합니다. 오차는 예측가 − 실제 종가입니다. 실제 종가는 예측 당시 조정 가격 기준으로 환산합니다.</p>
      <div class="t1-table-scroll"><table class="t1-history-table"><thead><tr><th>저장 시각</th><th>목표일</th><th>모델</th><th>예측가</th><th>실제 종가</th><th>오차 / 오차율</th><th>방향</th><th>상태</th></tr></thead><tbody>${rows.map(row => Object.entries(row.models).map(([key,m])=>`<tr>
      <td>${escapeHtml(row.saved_at)}</td><td>${escapeHtml(row.target_date || "—")}</td><td>${key === "lstm" ? "LSTM" : "TabPFN"}</td>
      <td>${formatPrice(m.prediction,currency)}</td><td>${formatPrice(row.actual,currency)}</td><td>${m.error == null ? "—" : `${formatPrice(m.error,currency)} / ${formatNumber(m.error_pct)}%`}</td>
      <td>${m.direction_correct == null ? "—" : m.direction_correct ? "적중" : "불일치"}</td><td>${m.prediction == null ? "예측 없음" : escapeHtml(labels[row.status] || row.status)}</td></tr>`).join("")).join("")}</tbody></table></div>${rows.length ? "" : "<p>저장된 예측 기록이 없습니다.</p>"}`;
  } catch (error) {
    if (requestId === state.requestId && selector.value === horizon) container.textContent = `T+${horizon} 비교 조회 실패: ${error.message}`;
  }
}
