const API = "";

const state = {
  stocks: [],
  displayedStocks: [],
  stockGridView: "watchlist",
  stockSort: "default",
  colorMode: localStorage.getItem("stock_ai_color_mode") === "kr" ? "kr" : "us",
  watchlistSymbols: new Set(),
  currentName: null,
  currentSymbol: null,
  currentExchange: "",
  currentPrice: null,
  currency: "USD",
  searchResults: [],
  interval: "1d",
  chartType: "candle",
  overlays: { ma: true, bb: false, sr: true, avg: true, pred: true },
  showOscillators: false,
  activeDetailTab: "report",
  paperExpanded: false,
  latestCandles: [],
  latestAnalysis: null,
  latestAiData: null,
  latestFundamentals: null,
  latestValidation: null,
  latestMarketSession: null,
  lwChart: null,
  lwResizeObserver: null,
  priceChart: null,
  volumeChart: null,
  rsiChart: null,
  macdChart: null,
  paperEquityChart: null,
  paperPortfolio: null,
  latestJob: null,
  lastCompletedSignature: "",
  initialJobSynced: false,
  eventSource: null,
  candleTimer: null,
  requestId: 0,
  analysisTimer: null,
  llmModeInitialized: false,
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

function getThemeColors() {
  const isKr = state.colorMode === "kr";
  return {
    up: isKr ? "#ff5467" : "#00e5a0",
    upAlpha: isKr ? "rgba(255, 84, 103, 0.45)" : "rgba(0, 229, 160, 0.45)",
    down: isKr ? "#3b82f6" : "#ff4d6d",
    downAlpha: isKr ? "rgba(59, 130, 246, 0.45)" : "rgba(255, 77, 109, 0.45)",
    neutral: "#f5c518",
    muted: "#8f99ad",
  };
}

function applyColorMode(mode) {
  state.colorMode = mode === "kr" ? "kr" : "us";
  document.body.dataset.colorMode = state.colorMode;
  localStorage.setItem("stock_ai_color_mode", state.colorMode);
  const btn = $("color-mode-btn");
  if (btn) btn.textContent = state.colorMode === "kr" ? "🇰🇷 적/청" : "🇺🇸 녹/적";
  renderStocksGrid();
  if (state.latestCandles.length && state.activeDetailTab === "chart") {
    renderLiveCharts(state.latestCandles);
  }
  if (state.latestAiData) renderHeroVerdict(state.latestAiData);
}

function formatPrice(value, currency = state.currency) {
  const number = Number(value);
  if (value == null || Number.isNaN(number)) return "—";
  const cur = String(currency || "USD").toUpperCase();
  if (cur === "KRW" || cur.endsWith(".KS") || cur.endsWith(".KQ")) {
    return `${number.toLocaleString("ko-KR", { maximumFractionDigits: 0 })}원`;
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
window.formatPrice = formatPrice;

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
  return `${number > 0 ? "+" : ""}${Math.round(number).toLocaleString("ko-KR")}원`;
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
  const c = getThemeColors();
  const number = Number(score);
  if (score == null || Number.isNaN(number)) return c.muted;
  if (number > 0.1) return c.up;
  if (number < -0.1) return c.down;
  return c.neutral;
}

function scoreLabel(score) {
  const number = Number(score);
  if (score == null || Number.isNaN(number)) return "미분석";
  if (number > 0.3) return "강력 매수";
  if (number > 0.1) return "매수 우세";
  if (number < -0.3) return "강력 매도";
  if (number < -0.1) return "매도 우세";
  return "중립";
}

function renderSignalGaugeHtml(score, labelText = "") {
  const hasVal = isNumber(score);
  const clamped = hasVal ? Math.max(-1, Math.min(1, Number(score))) : 0;
  const color = scoreColor(score);
  const leftPct = clamped >= 0 ? 50 : 50 + clamped * 50;
  const widthPct = Math.abs(clamped) * 50;
  const scoreTxt = hasVal ? `${clamped >= 0 ? "+" : ""}${clamped.toFixed(2)}` : "—";
  return `
    <div class="signal-gauge">
      <div class="signal-gauge-head">
        <span style="color:${color};font-weight:700">${escapeHtml(labelText || scoreLabel(score))}</span>
        <span class="mono" style="color:${color};font-weight:700">${scoreTxt}</span>
      </div>
      <div class="signal-gauge-track">
        <span class="signal-gauge-center"></span>
        ${hasVal ? `<span class="signal-gauge-fill" style="left:${leftPct.toFixed(1)}%;width:${Math.max(2, widthPct).toFixed(1)}%;background:${color}"></span>` : ""}
      </div>
    </div>`;
}

function renderSparklineSvg(values) {
  if (!Array.isArray(values) || values.length < 2) {
    return '<div class="card-sparkline"></div>';
  }
  const nums = values.map(Number).filter(Number.isFinite);
  if (nums.length < 2) return '<div class="card-sparkline"></div>';
  const min = Math.min(...nums);
  const max = Math.max(...nums);
  const span = max - min || 1;
  const w = 92;
  const h = 34;
  const pts = nums.map((v, i) => {
    const x = (i / (nums.length - 1)) * w;
    const y = h - 3 - ((v - min) / span) * (h - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const c = getThemeColors();
  const isUp = nums.at(-1) >= nums[0];
  const stroke = isUp ? c.up : c.down;
  const fill = isUp ? c.upAlpha : c.downAlpha;
  const areaPts = `0,${h} ${pts.join(" ")} ${w},${h}`;
  return `
    <div class="card-sparkline" title="최근 ${nums.length}거래일 종가 추이">
      <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
        <polygon points="${areaPts}" fill="${fill}" opacity="0.24"></polygon>
        <polyline points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"></polyline>
      </svg>
    </div>`;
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

async function fetchJson(url, options = undefined) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

// ---------------------------------------------------------------------------
// 서버 상태 · 거시지표 · 예약 스케줄
// ---------------------------------------------------------------------------
async function loadStatus() {
  try {
    const data = await fetchJson(`${API}/api/status`);
    $("status-dot").classList.remove("offline");
    $("status-text").textContent = `실시간 ${data.live_count}/${data.watchlist_count || 6}`;
    $("server-time").textContent = data.server_time?.slice(11) || "--:--:--";
    if (!state.llmModeInitialized && (data.default_llm_mode === "simple" || data.default_llm_mode === "professional")) {
      state.llmModeInitialized = true;
      if ($("ai-analysis-mode")) $("ai-analysis-mode").value = data.default_llm_mode;
      if ($("batch-mode-select")) $("batch-mode-select").value = data.default_llm_mode;
    }
  } catch {
    $("status-dot").classList.add("offline");
    $("status-text").textContent = "오프라인";
  }
}

async function loadMarketOverview(force = false) {
  const wrap = $("macro-ticker-items");
  if (!wrap) return;
  try {
    const data = await fetchJson(`${API}/api/market-overview${force ? "?refresh=1" : ""}`);
    const items = data.items || [];
    if (!items.length) {
      wrap.innerHTML = '<span class="macro-loading">시장 지표 대기 중</span>';
      return;
    }
    wrap.innerHTML = items.map((item) => {
      const cls = item.pct > 0 ? "up" : item.pct < 0 ? "down" : "flat";
      const priceText = item.key === "USDKRW"
        ? `${Number(item.price).toLocaleString("ko-KR", { maximumFractionDigits: 1 })}원`
        : Number(item.price).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      const sign = item.pct > 0 ? "+" : "";
      return `
        <div class="macro-ticker-pill" title="${escapeHtml(item.symbol)}">
          <span class="macro-label">${escapeHtml(item.label)}</span>
          <strong class="macro-price">${priceText}</strong>
          <span class="macro-pct ${cls}">${sign}${Number(item.pct).toFixed(2)}%</span>
        </div>`;
    }).join("");
    if ($("macro-updated-at")) $("macro-updated-at").textContent = data.updated_at || "";
  } catch {
    wrap.innerHTML = '<span class="macro-loading">거시지표 조회 실패</span>';
  }
}

async function loadSchedule() {
  try {
    const data = await fetchJson(`${API}/api/schedule`);
    if ($("schedule-enabled")) $("schedule-enabled").checked = Boolean(data.enabled);
    if ($("schedule-time") && data.run_time) $("schedule-time").value = data.run_time;
    if ($("schedule-mode") && data.mode) $("schedule-mode").value = data.mode;
    if ($("schedule-status")) {
      $("schedule-status").textContent = data.last_run_date
        ? `최근 ${data.last_run_date} (${data.last_status})`
        : `상태: ${data.last_status || "대기"}`;
    }
    $("open-schedule-button")?.classList.toggle("active", Boolean(data.enabled));
  } catch { /* ignore */ }
}

async function saveSchedule() {
  const enabled = Boolean($("schedule-enabled")?.checked);
  const run_time = $("schedule-time")?.value || "16:10";
  const mode = $("schedule-mode")?.value || "simple";
  try {
    const data = await fetchJson(`${API}/api/schedule`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, run_time, mode }),
    });
    $("open-schedule-button")?.classList.toggle("active", Boolean(data.enabled));
    $("schedule-status").textContent = data.enabled
      ? `✅ 평일 ${data.run_time} (${data.mode === "professional" ? "전문" : "간단"}) 예약됨`
      : "⏸ 자동 실행 꺼짐";
    showToast("예약 분석 설정이 저장되었습니다.");
  } catch (error) {
    showToast(`예약 설정 저장 실패: ${error.message}`);
  }
}

// ---------------------------------------------------------------------------
// 메인 화면 종목 그리드 (스파크라인 + AI 게이지)
// ---------------------------------------------------------------------------
function renderSkeletonCards(count = 6) {
  return Array.from({ length: count }, () => `
    <div class="stock-card">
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
  const rsiColor = stock.rsi == null ? "#8f99ad" : rsi > 70 ? "#f59e0b" : rsi < 30 ? "#00d4ff" : "#a8b3c7";

  const bestT1 = isNumber(stock.ensemble_t1)
    ? Number(stock.ensemble_t1)
    : isNumber(stock.tabpfn_t1)
    ? Number(stock.tabpfn_t1)
    : isNumber(stock.lstm_t1)
    ? Number(stock.lstm_t1)
    : null;
  const t1Base = isNumber(stock.last_close) && Number(stock.last_close) > 0 ? Number(stock.last_close) : null;
  const t1Pct = bestT1 != null && t1Base != null ? (bestT1 / t1Base - 1) * 100 : null;
  const t1Cls = t1Pct == null ? "flat" : t1Pct > 0 ? "up" : t1Pct < 0 ? "down" : "flat";

  const holding = stock._holding;
  const displayChangeClass = holding
    ? (holding.unrealized_pnl > 0 ? "up" : holding.unrealized_pnl < 0 ? "down" : "flat")
    : changeClass;
  const scopePrefix = stock.analysis_scope === "intraday" ? "⚡장중 · " : "";
  const gaugeLabel = stock.final_score == null
    ? (stock.llm_status === "failed" ? "AI 분석 실패" : "AI 미분석")
    : `${scopePrefix}${scoreLabel(stock.final_score)}`;

  const footerHtml = holding
    ? `<div class="card-metrics">
         <div class="metric-item"><span class="metric-label">보유 수량</span><strong class="metric-value">${Number(holding.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</strong></div>
         <div class="metric-item"><span class="metric-label">평가 금액</span><strong class="metric-value">${formatKrw(holding.market_value_krw)}</strong></div>
         <div class="metric-item"><span class="metric-label">수익률</span><strong class="metric-value ${displayChangeClass}">${holding.return_pct > 0 ? "+" : ""}${formatNumber(holding.return_pct)}%</strong></div>
       </div>`
    : `<div class="card-metrics">
         <div class="metric-item"><span class="metric-label">T+1 예측</span><strong class="metric-value ${t1Cls}">${t1Pct == null ? "—" : `${t1Pct >= 0 ? "+" : ""}${t1Pct.toFixed(2)}%`}</strong></div>
         <div class="metric-item"><span class="metric-label">RSI(14)</span><strong class="metric-value" style="color:${rsiColor}">${formatNumber(stock.rsi, 1)}</strong></div>
         <div class="metric-item"><span class="metric-label">리스크</span><strong class="metric-value">${isNumber(stock.risk_score) ? `${stock.risk_score}/10` : "—"}</strong></div>
       </div>`;

  return `
    <article class="stock-card" data-stock-index="${index}" tabindex="0" role="button">
      <div class="card-header">
        <div class="card-ticker-wrap">
          <span class="card-name">${escapeHtml(stock.name)}</span>
          <span class="card-symbol">${escapeHtml(stock.symbol)}</span>
        </div>
        <span class="card-trend-badge">${holding ? `💼 평단 ${formatPrice(holding.avg_price, holding.currency)}` : `${escapeHtml(stock.trend_emoji)} ${escapeHtml(stock.trend_label)}`}</span>
      </div>
      <div class="card-mid-row">
        <div>
          <div class="card-price-row">
            <div class="card-price" data-role="price">${formatPrice(displayPrice, stock.currency)}</div>
            <span class="price-source">${isLive ? "실시간" : "종가"}</span>
          </div>
          <div class="card-change ${displayChangeClass}" data-role="change">${holding ? `${formatSignedKrw(holding.unrealized_pnl)} (${holding.return_pct > 0 ? "+" : ""}${formatNumber(holding.return_pct)}%)` : changeText}</div>
        </div>
        ${renderSparklineSvg(stock.sparkline)}
      </div>
      ${renderSignalGaugeHtml(stock.final_score, gaugeLabel)}
      ${footerHtml}
    </article>`;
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

function sortStockList(list) {
  const mode = state.stockSort || "default";
  if (mode === "default") return list;
  const copy = [...list];
  const numVal = (v, fallback) => (isNumber(v) ? Number(v) : fallback);
  if (mode === "pct_desc") copy.sort((a, b) => numVal(b.pct, -1e9) - numVal(a.pct, -1e9));
  else if (mode === "pct_asc") copy.sort((a, b) => numVal(a.pct, 1e9) - numVal(b.pct, 1e9));
  else if (mode === "score_desc") copy.sort((a, b) => numVal(b.final_score, -1e9) - numVal(a.final_score, -1e9));
  else if (mode === "rsi_asc") copy.sort((a, b) => numVal(a.rsi, 1e9) - numVal(b.rsi, 1e9));
  return copy;
}

function renderStocksGrid() {
  const grid = $("stocks-grid");
  if (!grid) return;
  const positions = state.paperPortfolio?.positions || [];
  if ($("filter-watchlist-count")) $("filter-watchlist-count").textContent = String(state.stocks.length);
  if ($("filter-holdings-count")) $("filter-holdings-count").textContent = String(positions.length);

  if (state.stockGridView === "holdings") {
    if (!positions.length) {
      state.displayedStocks = [];
      grid.innerHTML = '<div class="empty-state"><h3>보유 중인 모의투자 주식이 없습니다.</h3><p>종목을 열고 우측 상단 [💼 빠른 주문]에서 매수해 보세요.</p></div>';
      return;
    }
    state.displayedStocks = sortStockList(positions.map((pos) => {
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
    }));
  } else {
    state.displayedStocks = sortStockList(state.stocks);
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
  if (!state.stocks.length) grid.innerHTML = renderSkeletonCards();
  try {
    const data = await fetchJson(`${API}/api/stocks`);
    state.stocks = data.stocks || [];
    state.watchlistSymbols = new Set(state.stocks.filter((s) => s.in_watchlist).map((s) => s.symbol));
    updateDetailWatchlistButton();
    renderStocksGrid();
    const timestamp = state.stocks.find((stock) => stock.timestamp)?.timestamp;
    $("last-update").textContent = timestamp ? `최근 분석 ${timestamp.slice(5, 16)}` : "";
  } catch (error) {
    grid.innerHTML = `<div class="empty-state"><h3>종목 로드 실패</h3><p>${escapeHtml(error.message)}</p></div>`;
  }
}

// ---------------------------------------------------------------------------
// 관심종목 · 검색
// ---------------------------------------------------------------------------
function updateDetailWatchlistButton() {
  const btn = $("detail-watchlist-btn");
  if (!btn || !state.currentSymbol) return;
  const saved = state.watchlistSymbols.has(state.currentSymbol);
  btn.classList.toggle("active", saved);
  btn.textContent = saved ? "★ 관심종목" : "☆ 관심추가";
}

async function toggleWatchlist(stockObj) {
  const sym = (stockObj?.symbol || state.currentSymbol || "").toUpperCase();
  const name = stockObj?.name || state.currentName || sym;
  if (!sym) return;
  const isSaved = state.watchlistSymbols.has(sym);
  try {
    const data = isSaved
      ? await fetchJson(`${API}/api/watchlist/${encodeURIComponent(sym)}`, { method: "DELETE" })
      : await fetchJson(`${API}/api/watchlist`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            symbol: sym,
            name,
            currency: stockObj?.currency || state.currency || "USD",
            exchange: stockObj?.exchange || state.currentExchange || "",
          }),
        });
    state.watchlistSymbols = new Set((data.items || []).map((it) => it.symbol));
    updateDetailWatchlistButton();
    showToast(isSaved ? `${name} 관심종목 해제` : `${name} 관심종목 추가`);
    await loadStocks();
  } catch (error) {
    showToast(`관심종목 변경 실패: ${error.message}`);
  }
}

function clearSearchResults() {
  state.searchResults = [];
  if ($("stock-search-results")) {
    $("stock-search-results").hidden = true;
    $("stock-search-results").innerHTML = "";
  }
}

function renderSearchResults(results) {
  const container = $("stock-search-results");
  state.searchResults = results;
  if (!results.length) {
    clearSearchResults();
    return;
  }
  container.innerHTML = results.map((stock, index) => {
    const starred = state.watchlistSymbols.has(stock.symbol) || stock.in_watchlist;
    return `
      <div class="stock-search-result-row">
        <button class="stock-search-result" type="button" data-search-index="${index}">
          <span class="search-result-name">
            <strong>${escapeHtml(stock.name)}</strong>
            <span class="search-result-symbol">${escapeHtml(stock.symbol)}</span>
          </span>
          <span class="search-result-meta">
            ${stock.tracked ? '<span class="search-result-tracked">분석됨</span>' : ""}
            <span>${escapeHtml(stock.exchange || stock.quote_type || "")}</span>
          </span>
        </button>
        <button class="search-star-btn ${starred ? "active" : ""}" type="button" data-star-index="${index}" title="${starred ? "관심종목 해제" : "관심종목 추가"}">${starred ? "★" : "☆"}</button>
      </div>`;
  }).join("");
  container.hidden = false;

  container.querySelectorAll("[data-search-index]").forEach((button) => {
    button.addEventListener("click", () => {
      const stock = state.searchResults[Number(button.dataset.searchIndex)];
      clearSearchResults();
      $("stock-search-status").textContent = "";
      openDetail(stock);
    });
  });
  container.querySelectorAll("[data-star-index]").forEach((button) => {
    button.addEventListener("click", async (event) => {
      event.stopPropagation();
      const stock = state.searchResults[Number(button.dataset.starIndex)];
      await toggleWatchlist(stock);
      const isNow = state.watchlistSymbols.has(stock.symbol);
      button.classList.toggle("active", isNow);
      button.textContent = isNow ? "★" : "☆";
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
  $("stock-search-status").textContent = "검색 중...";
  clearSearchResults();
  try {
    const data = await fetchJson(`${API}/api/search?q=${encodeURIComponent(query)}`);
    const results = data.results || [];
    renderSearchResults(results);
    $("stock-search-status").textContent = results.length ? "" : "검색 결과가 없습니다.";
  } catch (error) {
    $("stock-search-status").textContent = `검색 실패: ${error.message}`;
  }
}

// ---------------------------------------------------------------------------
// 실시간 시세 SSE
// ---------------------------------------------------------------------------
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
  if (isNumber(quote.price)) state.currentPrice = Number(quote.price);
  const priceEl = $("detail-price");
  const changeEl = $("detail-change");
  priceEl.textContent = formatPrice(quote.price, quote.currency || state.currency);
  priceEl.className = `detail-price ${change > 0 ? "up" : change < 0 ? "down" : ""}`;
  changeEl.textContent = `${change >= 0 ? "+" : ""}${formatNumber(quote.change, 2)} (${change >= 0 ? "+" : ""}${change.toFixed(2)}%)`;
  changeEl.className = `detail-change ${change > 0 ? "up" : change < 0 ? "down" : "flat"}`;
  $("detail-timestamp").textContent = quote.ts ? `실시간 ${quote.ts.slice(11)}` : "시세 대기";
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
      const hasHeldOrPending =
        (state.paperPortfolio?.positions?.length || state.paperPortfolio?.pending_orders?.length) &&
        quotes.some((q) =>
          (state.paperPortfolio.positions || []).some((p) => p.symbol === q.symbol) ||
          (state.paperPortfolio.pending_orders || []).some((o) => o.symbol === q.symbol)
        );
      if (hasHeldOrPending && !portfolioSyncTimer) {
        portfolioSyncTimer = setTimeout(() => {
          portfolioSyncTimer = null;
          loadPaperPortfolio();
        }, 400);
      }
      $("status-dot").classList.remove("offline");
      $("server-time").textContent = new Date().toLocaleTimeString("ko-KR", { hour12: false });
    } catch (error) {
      console.error("SSE 처리 오류", error);
    }
  };
  state.eventSource.onerror = () => $("status-dot").classList.add("offline");
}

// ---------------------------------------------------------------------------
// 글로벌 분석 큐 · 진행 배지 · 일괄 분석
// ---------------------------------------------------------------------------
function renderGlobalJobBadge(job) {
  const wrap = $("global-job-wrap");
  const textEl = $("global-job-text");
  const bodyEl = $("queue-popover-body");
  if (!wrap || !textEl || !bodyEl) return;

  const running = job?.status === "running";
  const queue = Array.isArray(job?.queue) ? job.queue : [];
  const recent = Array.isArray(job?.recent_completed) ? job.recent_completed : [];
  const showBadge = running || queue.length > 0;
  wrap.hidden = !showBadge;
  if (!showBadge) {
    if ($("queue-popover")) $("queue-popover").hidden = true;
    return;
  }

  const scopeIcon = job.scope === "intraday" ? "⚡" : "🌙";
  const qSuffix = queue.length ? ` · 대기 ${queue.length}` : "";
  textEl.textContent = running
    ? `${scopeIcon} ${job.name} (${job.step_index || 0}/${job.total_steps || 7})${qSuffix}`
    : `대기 ${queue.length}건`;

  const currentHtml = running
    ? `<div class="queue-item-row" style="border:1px solid rgba(0,212,255,.35)">
         <div>
           <strong>${escapeHtml(job.name)}</strong> <span class="queue-item-meta">${escapeHtml(job.scope === "intraday" ? "장중 참고" : "공식")} · ${job.mode === "professional" ? "전문" : "간단"}</span>
           <div class="queue-item-meta">${escapeHtml(job.step_label || job.message || "진행 중...")}</div>
         </div>
         <strong style="color:var(--cyan)">${job.step_index || 0}/${job.total_steps || 7}</strong>
       </div>`
    : "";

  const queueHtml = queue.length
    ? `<div style="display:flex;justify-content:space-between;align-items:center">
         <span class="queue-item-meta">대기열 (${queue.length}건)</span>
         <button class="paper-action-btn danger" id="clear-all-queue-btn" type="button" style="padding:3px 8px;font-size:11px">전체 취소</button>
       </div>` +
      queue.map((it) => `
        <div class="queue-item-row">
          <div>
            <strong>${escapeHtml(it.name)}</strong> <span class="queue-item-meta">${escapeHtml(it.symbol)} · ${it.scope === "intraday" ? "장중" : "공식"}</span>
          </div>
          <button class="queue-remove-btn" type="button" data-remove-sym="${escapeHtml(it.symbol)}" title="대기열에서 제거">✕</button>
        </div>`).join("")
    : '<span class="queue-item-meta">추가 대기 종목 없음</span>';

  const recentHtml = recent.length
    ? `<div class="queue-item-meta" style="margin-top:4px">최근 완료</div>` +
      recent.slice(-3).reverse().map((r) => `
        <div class="queue-item-row">
          <span>${r.status === "complete" ? "✅" : r.status === "partial" ? "⚠️" : "❌"} ${escapeHtml(r.name)}</span>
          <span class="queue-item-meta">${escapeHtml(r.finished_at || "")}</span>
        </div>`).join("")
    : "";

  bodyEl.innerHTML = currentHtml + queueHtml + recentHtml;

  bodyEl.querySelector("#clear-all-queue-btn")?.addEventListener("click", async () => {
    try {
      await fetchJson(`${API}/api/analysis-job/queue`, { method: "DELETE" });
      showToast("대기 중인 분석 작업을 모두 취소했습니다.");
      updateAnalysisJob();
    } catch (e) { showToast(`취소 실패: ${e.message}`); }
  });
  bodyEl.querySelectorAll("[data-remove-sym]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await fetchJson(`${API}/api/analysis-job/queue?symbol=${encodeURIComponent(btn.dataset.removeSym)}`, { method: "DELETE" });
        updateAnalysisJob();
      } catch (e) { showToast(`제거 실패: ${e.message}`); }
    });
  });
}

function renderDetailAnalysisProgress(job) {
  const banner = $("ai-progress-banner");
  const wrap = $("ai-progress-wrap");
  const fill = $("ai-progress-bar-fill");
  const stepsEl = $("ai-progress-steps");
  if (!banner || !wrap || !fill || !stepsEl) return;

  const running = job.status === "running";
  const isCurrent = job.name && job.name === state.currentName;
  const isQueued = (job.queue || []).some((q) => q.symbol === state.currentSymbol);
  const relevant = (running && isCurrent) || isQueued || (isCurrent && job.status !== "idle");
  banner.hidden = !relevant;
  if (!relevant) return;

  if (isQueued && !isCurrent) {
    wrap.hidden = true;
    $("ai-run-status").textContent = `⏳ ${state.currentName} 분석 대기열 등록됨 (현재 ${job.name} 진행 중)`;
    return;
  }

  const steps = Array.isArray(job.steps) && job.steps.length
    ? job.steps
    : ["주가·거시", "뉴스·펀더멘털", "LSTM·XAI", "TabPFN·XAI", "주식전문가", "뉴스전문가", "최종결정자"];
  const total = job.total_steps || steps.length;
  const idx = Number(job.step_index || 0);
  const scopeLabel = job.scope === "intraday" ? "장중 참고" : "공식";

  $("ai-run-status").textContent = running
    ? `⏳ [${scopeLabel}] ${job.name} ${job.mode === "professional" ? "전문" : "간단"} 분석 중 (${idx}/${total}) · ${job.step_label || job.message}`
    : job.status === "failed" ? `❌ 분석 실패 · ${job.message}`
    : job.status === "complete" ? `✅ [${scopeLabel}] ${job.name} 분석 완료`
    : job.status === "partial" ? `⚠️ ${job.name} 일부 전문가 실패`
    : "";

  const showBar = running || ((job.status === "complete" || job.status === "partial") && idx > 0);
  wrap.hidden = !showBar;
  if (!showBar) return;

  const pct = running ? Math.min(96, Math.max(6, Math.round((idx / total) * 100))) : 100;
  fill.style.width = `${pct}%`;
  stepsEl.innerHTML = steps.map((label, i) => {
    const stepNum = i + 1;
    const cls = (!running || stepNum < idx) ? "done" : stepNum === idx ? "active" : "pending";
    return `<span class="ai-step-pill ${cls}">${stepNum}. ${escapeHtml(label)}</span>`;
  }).join("");
}

async function updateAnalysisJob() {
  try {
    const job = await fetchJson(`${API}/api/analysis-job`);
    state.latestJob = job;
    const running = job.status === "running";
    const queueLen = Number(job.queue_length || 0);

    renderGlobalJobBadge(job);
    renderDetailAnalysisProgress(job);

    // 같은 종목이 이미 실행/대기 중일 때만 버튼 비활성화 (다른 종목은 큐에 추가 가능!)
    const curBusy =
      (running && job.symbol === state.currentSymbol) ||
      (job.queue || []).some((q) => q.symbol === state.currentSymbol);
    if ($("ai-run-button")) {
      $("ai-run-button").disabled = curBusy;
      $("ai-run-button").textContent = curBusy
        ? "⏳ 분석/대기 중"
        : running ? "+ 대기열 추가" : "⚡ AI 분석";
    }

    // 새 완료 건이 감지되면 화면 갱신 (최초 로드 시 기존 이력에는 토스트 생략, 이후 첫 분석 완료부터 즉시 갱신!)
    const lastDone = (job.recent_completed || []).at(-1);
    const sig = lastDone ? `${lastDone.symbol}:${lastDone.finished_at}:${lastDone.status}` : "";
    if (!state.initialJobSynced) {
      state.initialJobSynced = true;
      state.lastCompletedSignature = sig;
    } else if (sig && sig !== state.lastCompletedSignature) {
      state.lastCompletedSignature = sig;
      loadStocks();
      if (state.currentSymbol === lastDone.symbol) {
        refreshDetailAnalysis(state.currentName, state.requestId);
        loadAiReport(state.currentName, state.requestId);
      }
      if (lastDone.status === "complete") {
        showToast(`✅ ${lastDone.name} AI 분석 완료!`);
      } else if (lastDone.status === "partial") {
        showToast(`⚠️ ${lastDone.name} 일부 전문가 실패 · 결과 확인 필요`);
      }
    }

    if ((running || queueLen > 0) && !state.analysisTimer) {
      state.analysisTimer = setInterval(updateAnalysisJob, 2500);
    } else if (!running && queueLen === 0 && state.analysisTimer) {
      clearInterval(state.analysisTimer);
      state.analysisTimer = null;
    }
  } catch { /* ignore transient poll errors */ }
}

async function startAiAnalysis() {
  const name = state.currentName;
  const symbol = state.currentSymbol;
  if (!name || !symbol) return;
  const mode = $("ai-analysis-mode").value;
  const scope = $("ai-analysis-scope")?.value || "auto";
  $("ai-run-button").disabled = true;
  try {
    const result = await fetchJson(`${API}/api/analysis-job`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, symbol, mode, scope }),
    });
    showToast(result.queued ? `${name}을(를) 분석 대기열에 추가했습니다.` : `${name} AI 분석을 시작했습니다.`);
    await updateAnalysisJob();
  } catch (error) {
    showToast(`분석 요청 실패: ${error.message}`);
    $("ai-run-button").disabled = false;
  }
}

async function startBatchWatchlistAnalysis() {
  const mode = $("batch-mode-select")?.value || "simple";
  const scope = $("batch-scope-select")?.value || "auto";
  $("batch-popover").hidden = true;
  try {
    const result = await fetchJson(`${API}/api/analysis-job`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ all_watchlist: true, mode, scope }),
    });
    const skippedTxt = result.skipped ? ` (중복 ${result.skipped}개 제외)` : "";
    showToast(`⚡ 관심종목 ${result.enqueued}개 분석 대기열 등록${skippedTxt}`);
    await updateAnalysisJob();
  } catch (error) {
    showToast(`일괄 분석 실패: ${error.message}`);
  }
}

// ---------------------------------------------------------------------------
// 상세 화면: 펀더멘털 · 지표 · 장중 브리핑 · 예측 · XAI · 검증
// ---------------------------------------------------------------------------
function analysisKpi(label, value, subtext, color = "var(--text-primary)") {
  return `
    <div class="kpi-card">
      <span class="kpi-label">${escapeHtml(label)}</span>
      <strong class="kpi-value" style="color:${color}">${escapeHtml(value)}</strong>
      <span class="kpi-sub">${escapeHtml(subtext)}</span>
    </div>`;
}

function formatMarketCap(val, currency) {
  const num = Number(val);
  if (!isNumber(val) || num <= 0) return "—";
  const cur = String(currency || "USD").toUpperCase();
  if (cur === "KRW") {
    if (num >= 1e12) return `${(num / 1e12).toFixed(1)}조원`;
    if (num >= 1e8) return `${Math.round(num / 1e8).toLocaleString("ko-KR")}억원`;
    return `${Math.round(num).toLocaleString("ko-KR")}원`;
  }
  if (num >= 1e12) return `$${(num / 1e12).toFixed(2)}T`;
  if (num >= 1e9) return `$${(num / 1e9).toFixed(1)}B`;
  if (num >= 1e6) return `$${(num / 1e6).toFixed(1)}M`;
  return `$${Math.round(num).toLocaleString("en-US")}`;
}

function renderFundamentals(fund, currency = state.currency) {
  const sec = $("fundamentals-section");
  const strip = $("fundamentals-strip");
  if (!sec || !strip) return;
  state.latestFundamentals = fund || null;
  if (!fund || typeof fund !== "object") {
    sec.hidden = true;
    strip.innerHTML = "";
    return;
  }
  const items = [];
  if (fund.market_cap) items.push(`<div class="fund-pill"><span>시가총액</span><strong>${escapeHtml(formatMarketCap(fund.market_cap, currency))}</strong></div>`);
  if (isNumber(fund.trailing_pe) || isNumber(fund.forward_pe)) {
    items.push(`<div class="fund-pill"><span>PER / Fwd PER</span><strong>${isNumber(fund.trailing_pe) ? Number(fund.trailing_pe).toFixed(1) : "—"} / ${isNumber(fund.forward_pe) ? Number(fund.forward_pe).toFixed(1) : "—"}</strong></div>`);
  }
  if (isNumber(fund.price_to_book)) items.push(`<div class="fund-pill"><span>PBR</span><strong>${Number(fund.price_to_book).toFixed(2)}x</strong></div>`);
  if (isNumber(fund.dividend_yield_pct)) items.push(`<div class="fund-pill"><span>배당수익률</span><strong>${Number(fund.dividend_yield_pct).toFixed(2)}%</strong></div>`);
  if (isNumber(fund.analyst_target_mean)) items.push(`<div class="fund-pill"><span>목표가 컨센서스</span><strong>${formatPrice(fund.analyst_target_mean, currency)}</strong></div>`);
  if (isNumber(fund.fifty_two_week_low) && isNumber(fund.fifty_two_week_high)) {
    const pos = isNumber(fund.fifty_two_week_pos_pct) ? Math.max(0, Math.min(100, Number(fund.fifty_two_week_pos_pct))) : 50;
    items.push(`
      <div class="fund-pill fund-range-pill">
        <span>52주 위치 (${pos.toFixed(0)}%)</span>
        <div class="range-bar-wrap">
          <small>${formatPrice(fund.fifty_two_week_low, currency)}</small>
          <div class="range-bar-track"><div class="range-bar-dot" style="left:${pos.toFixed(1)}%"></div></div>
          <small>${formatPrice(fund.fifty_two_week_high, currency)}</small>
        </div>
      </div>`);
  }
  if (fund.next_earnings_date) {
    const d = fund.earnings_d_day;
    const isSoon = Number.isInteger(d) && d >= -1 && d <= 7;
    const dText = Number.isInteger(d) ? (d > 0 ? `D-${d}` : d === 0 ? "D-Day" : `D+${Math.abs(d)}`) : "";
    items.push(`
      <div class="fund-pill ${isSoon ? "fund-earnings-warn" : ""}">
        <span>📅 실적발표 예정</span>
        <strong>${escapeHtml(fund.next_earnings_date)} ${escapeHtml(dText)}${isSoon ? " ⚠️" : ""}</strong>
      </div>`);
  }
  sec.hidden = !items.length;
  strip.innerHTML = items.join("");
}

async function loadFundamentals(name, symbol, requestId, currency) {
  if (!symbol) return;
  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}/fundamentals?symbol=${encodeURIComponent(symbol)}`);
    if (requestId !== state.requestId) return;
    renderFundamentals(data.fundamentals, currency);
  } catch { /* optional */ }
}

function renderMarketSessionBadge(session) {
  const badge = $("detail-session-badge");
  const scopeSelect = $("ai-analysis-scope");
  state.latestMarketSession = session || null;
  if (!badge) return;
  if (!session) {
    badge.hidden = true;
    return;
  }
  badge.hidden = false;
  badge.className = `session-badge ${session.state || "closed"}`;
  badge.textContent = session.state === "open" ? `⚡ ${session.label} (장중 참고 권장)` : `🌙 ${session.label} · 공식 가능`;
  badge.title = session.reason || "";
  if (scopeSelect && scopeSelect.value === "auto") {
    scopeSelect.title = session.reason || "";
  }
}

function renderIntradayBriefBanner(analysisScope, snap, currency) {
  const banner = $("intraday-brief-banner");
  const scopeTag = $("detail-scope-tag");
  if (scopeTag) {
    if (analysisScope === "intraday") {
      scopeTag.hidden = false;
      scopeTag.className = "scope-tag intraday";
      scopeTag.textContent = "⚡ 장중 참고 분석";
    } else if (state.latestAnalysis?.timestamp) {
      scopeTag.hidden = false;
      scopeTag.className = "scope-tag official";
      scopeTag.textContent = "🌙 장마감 공식";
    } else {
      scopeTag.hidden = true;
    }
  }
  if (!banner) return;
  if (analysisScope !== "intraday" || !snap || typeof snap !== "object") {
    banner.hidden = true;
    banner.innerHTML = "";
    return;
  }
  const metrics = [];
  if (isNumber(snap.live_price)) {
    const chg = Number(snap.day_change_pct || 0);
    metrics.push(`<div class="intraday-chip"><span>분석 시점 현재가</span><strong class="${chg > 0 ? "up" : chg < 0 ? "down" : ""}">${formatPrice(snap.live_price, currency)} (${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%)</strong></div>`);
  }
  if (isNumber(snap.vwap)) {
    const vg = Number(snap.vwap_gap_pct || 0);
    metrics.push(`<div class="intraday-chip"><span>VWAP</span><strong>${formatPrice(snap.vwap, currency)} (${vg >= 0 ? "+" : ""}${vg.toFixed(2)}%)</strong></div>`);
  }
  if (isNumber(snap.volume_ratio_20d)) {
    metrics.push(`<div class="intraday-chip"><span>거래량 강도</span><strong>20일 평균의 ${Number(snap.volume_ratio_20d).toFixed(2)}배</strong></div>`);
  }
  if (isNumber(snap.intraday_pos_pct)) {
    metrics.push(`<div class="intraday-chip"><span>일중 가격 위치</span><strong>저가 대비 ${Number(snap.intraday_pos_pct).toFixed(0)}%</strong></div>`);
  }
  const cues = Array.isArray(snap.tactical_cues) ? snap.tactical_cues : [];
  banner.innerHTML = `
    <div class="intraday-brief-head">
      <strong>⚡ 장중 참고 분석 스냅샷 (${escapeHtml(snap.snapshot_time || "")})</strong>
      <span class="paper-sub-note">전일 확정 ML 모델 + 실시간 수급·뉴스 결합 · 사후 적중률 집계 제외</span>
    </div>
    <div class="intraday-brief-metrics">${metrics.join("")}</div>
    ${cues.length ? `<div class="intraday-cues">${cues.map((c) => `<span class="intraday-cue-pill">${escapeHtml(c)}</span>`).join("")}</div>` : ""}`;
  banner.hidden = false;
}

function renderAnalysis(data) {
  const latest = data.latest || {};
  state.latestAnalysis = latest;
  renderMarketSessionBadge(data.market_session);
  renderIntradayBriefBanner(data.analysis_scope, data.intraday_snapshot, data.currency);

  const rsi = Number(latest.rsi);
  const risk = Number(latest.risk_score);
  const isPositive = (v) => isNumber(v) && Number(v) > 0;
  const cards = [];

  if (isNumber(latest.rsi)) {
    cards.push(analysisKpi("RSI (14)", formatNumber(latest.rsi, 1), data.trend_label || "추세", rsi > 70 ? "#f59e0b" : rsi < 30 ? "#00d4ff" : "var(--text-primary)"));
  }
  if (isPositive(latest.support)) cards.push(analysisKpi("20일 지지선", formatPrice(latest.support, data.currency), "최근 20일 저가", "var(--up)"));
  if (isPositive(latest.resistance)) cards.push(analysisKpi("20일 저항선", formatPrice(latest.resistance, data.currency), "최근 20일 고가", "var(--down)"));
  if (isPositive(latest.usd_krw)) cards.push(analysisKpi("USD/KRW", formatNumber(latest.usd_krw, 1), "원/달러 환율", "var(--cyan)"));
  const secBench = data.sector_benchmark;
  if (secBench && isPositive(secBench.value)) {
    cards.push(analysisKpi(secBench.label || "섹터 지수", formatNumber(secBench.value, 1), secBench.symbol || "섹터 벤치마크", "#a78bfa"));
  } else if (isPositive(latest.sox)) {
    cards.push(analysisKpi("SOX 반도체", formatNumber(latest.sox, 1), "반도체 지수", "#a78bfa"));
  }
  if (isNumber(latest.risk_score) && risk >= 1) {
    cards.push(analysisKpi("변동성 리스크", `${risk} / 10`, "연환산 변동성", risk > 7 ? "#ff4d6d" : risk < 4 ? "#00e5a0" : "#f59e0b"));
  }

  $("analysis-kpis").innerHTML = cards.join("");
  $("analysis-section").hidden = cards.length === 0;
  $("detail-trend").textContent = `${data.trend_emoji || "⚖️"} ${data.trend_label || "중립"}`;
  $("analysis-close").textContent = latest.last_close == null
    ? ""
    : `기준 종가 ${formatPrice(latest.last_close, data.currency)} (${latest.data_date || latest.timestamp?.slice(0, 10) || ""})`;
  $("analysis-message").textContent = cards.length ? (data.message || "") : "";

  if (data.fundamentals) renderFundamentals(data.fundamentals, data.currency);
  renderPredictions(latest, data.currency, data.model_validation);
  if (state.latestCandles.length && state.activeDetailTab === "chart") {
    renderLiveCharts(state.latestCandles);
  }
}

function renderPredictions(latest, currency, validationPayload = {}) {
  state.latestValidation = validationPayload;
  const rowsDef = [];
  if (isNumber(latest.ensemble_t1)) {
    rowsDef.push(["앙상블", "ensemble", [latest.ensemble_t1, latest.ensemble_t4, latest.ensemble_t7], "ensemble-model-row"]);
  }
  rowsDef.push(["LSTM", "lstm", [latest.lstm_t1, latest.lstm_t4, latest.lstm_t7], "lstm-model-row"]);
  rowsDef.push(["TabPFN", "tabpfn", [latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7], "tabpfn-model-row"]);

  const hasPrices = rowsDef.some(([, , values]) => values.some(isNumber));
  const hasValidation = Object.keys(validationPayload.models || {}).length > 0;
  $("prediction-section").hidden = !hasPrices && !hasValidation;

  const base = isNumber(latest.last_close) && Number(latest.last_close) > 0 ? Number(latest.last_close) : null;
  $("prediction-context").textContent = base == null
    ? "확정 일봉 기준"
    : `기준 종가 ${formatPrice(base, currency)} (${latest.data_date || "—"})`;

  $("model-prediction-details").innerHTML = hasPrices ? rowsDef.map(([label, modelKey, values, className]) => {
    const m = validationPayload?.models?.[modelKey] || {};
    const intervals = m.prediction_intervals || {};
    const hasWarn = Boolean(m.baseline_warning);
    const badge = modelKey === "ensemble"
      ? '<span class="model-verdict-chip ens">OOS 가중 통합</span>'
      : Object.keys(m).length
      ? `<span class="model-verdict-chip ${hasWarn ? "warn" : "ok"}">${hasWarn ? "기준 주의" : "기준 통과"}</span>`
      : "";
    return `
      <div class="model-prediction-row ${className}">
        <div class="model-prediction-head">
          <strong class="model-prediction-name">${label}</strong>
          ${badge}
        </div>
        ${values.map((value, index) => {
          const hKey = ["T+1", "T+4", "T+7"][index];
          const iv = intervals[hKey];
          const bandText = iv && isNumber(iv.low) && isNumber(iv.high)
            ? `${formatPrice(iv.low, currency)} ~ ${formatPrice(iv.high, currency)}`
            : "";
          const change = isNumber(value) && base != null ? (Number(value) / base - 1) * 100 : null;
          const cls = change == null ? "flat" : change > 0 ? "up" : change < 0 ? "down" : "flat";
          return `
            <span class="model-prediction-item">
              <small class="pred-horizon-lbl">${hKey} <span class="pred-date-sub">${escapeHtml((latest[["target_t1", "target_t4", "target_t7"][index]] || "").slice(5))}</span></small>
              <b class="pred-price-val">${isNumber(value) ? formatPrice(value, currency) : "—"}</b>
              <span class="prediction-change ${cls}">${change == null ? "—" : `${change > 0 ? "+" : ""}${change.toFixed(2)}%`}</span>
              ${bandText ? `<small class="prediction-band" title="10~90% 신뢰구간">${escapeHtml(bandText)}</small>` : ""}
            </span>`;
        }).join("")}
      </div>`;
  }).join("") : '<p class="hero-empty-note">아직 저장된 모델 예측이 없습니다. 우측 상단 [⚡ AI 분석]을 실행하세요.</p>';

  renderXaiContribution(validationPayload);
  renderModelValidation(validationPayload, currency);
  if (state.activeDetailTab === "backtest") {
    renderEmbeddedOosCharts(validationPayload, currency);
  }
}

function renderXaiContribution(validationPayload) {
  const box = $("xai-contribution-box");
  const lstm = validationPayload?.models?.lstm || {};
  const tabpfn = validationPayload?.models?.tabpfn || {};
  const lstmFi = lstm.feature_importance;
  const lstmTi = lstm.temporal_importance;
  const lstmTopLags = lstm.top_lags || [];
  const tabpfnFi = tabpfn.feature_importance;

  if ((!lstmFi || !Object.keys(lstmFi).length) && (!tabpfnFi || !Object.keys(tabpfnFi).length)) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const labels = {
    Price: "종가 추세",
    USD_KRW: "원/달러 환율",
    "SOX Index": "반도체 지수(SOX)",
    KOSPI: "코스피",
    "S&P500": "S&P 500",
    VIX: "공포지수(VIX)",
    Volume: "거래량",
    RSI: "RSI",
    "Volatility(ATR)": "변동성(ATR)",
    MACD: "MACD",
  };
  const renderBars = (entries, fillClass = "") => entries.map(([key, val]) => {
    const pct = Math.max(0, Math.min(100, Number(val) * 100));
    return `
      <div class="xai-bar-row">
        <span class="xai-bar-label">${escapeHtml(labels[key] || key)}</span>
        <div class="xai-bar-track"><div class="xai-bar-fill ${fillClass}" style="width:${pct.toFixed(1)}%"></div></div>
        <strong class="xai-bar-pct">${pct.toFixed(1)}%</strong>
      </div>`;
  }).join("");

  const blocks = [];
  if (lstmFi && Object.keys(lstmFi).length) {
    const sorted = Object.entries(lstmFi).sort((a, b) => Number(b[1]) - Number(a[1]));
    blocks.push(`<div class="xai-block"><div class="xai-header"><strong>🧠 LSTM 피처 기여도</strong><span>Integrated Gradients 상위 변수</span></div><div class="xai-bars">${renderBars(sorted)}</div></div>`);
  }
  if (Array.isArray(lstmTi) && lstmTi.length) {
    const lagNote = lstmTopLags.length ? `핵심 시점: ${lstmTopLags.slice(0, 3).map((l) => `${l.lag}`).join(" · ")}` : "구간별 영향력";
    blocks.push(`<div class="xai-block"><div class="xai-header"><strong>⏱️ LSTM 시점별 기여도</strong><span>${escapeHtml(lagNote)}</span></div><div class="xai-bars">${renderBars(lstmTi.map((t) => [t.bucket, t.share]), "xai-fill-time")}</div></div>`);
  }
  if (tabpfnFi && Object.keys(tabpfnFi).length) {
    const sortedTp = Object.entries(tabpfnFi).sort((a, b) => Number(b[1]) - Number(a[1]));
    blocks.push(`<div class="xai-block"><div class="xai-header"><strong>🧩 TabPFN 피처 그룹 기여도</strong><span>OOS Permutation 민감도</span></div><div class="xai-bars">${renderBars(sortedTp, "xai-fill-tabpfn")}</div></div>`);
  }
  box.innerHTML = `<div class="xai-grid">${blocks.join("")}</div>`;
  box.hidden = false;
}

function renderModelValidation(payload, currency) {
  const models = payload?.models || {};
  const container = $("model-validation-results");
  const modelEntries = [["lstm", "LSTM"], ["tabpfn", "TabPFN"]].filter(([key]) => models[key]);
  if (!modelEntries.length) {
    container.innerHTML = "";
    return;
  }
  const formatPercent = (v) => (isNumber(v) ? `${formatNumber(v, 1)}%` : "—");
  const formatSignedPercent = (v) => (isNumber(v) ? `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(1)}%` : "—");

  const ens = models.ensemble;
  const ensCard = ens?.test ? `
    <article class="validation-card" style="border-color:rgba(0,212,255,.35)">
      <div class="validation-card-header">
        <strong>앙상블 (OOS 역-MAE 가중) <small style="color:var(--text-muted)">(${ens.test_samples || "—"}건)</small></strong>
        <span class="val-status-pill ${ens.baseline_warning ? "warn" : "ok"}">${ens.baseline_warning ? "주의" : "기준 통과"}</span>
      </div>
      <div class="validation-metrics">
        <span><small>T+1 MAE</small><b>${formatPrice(ens.test.mae, currency)}</b></span>
        <span><small>naive 대비</small><b class="${(ens.comparison?.mae_improvement_pct || 0) > 0 ? "up" : "down"}">${formatSignedPercent(ens.comparison?.mae_improvement_pct)}</b></span>
        <span><small>방향 정확도</small><b>${formatPercent(ens.test.direction_accuracy)}</b></span>
      </div>
      <div class="fold-summary">
        ${Object.entries(ens.weights || {}).map(([h, w]) => `<span>${h}: LSTM ${Math.round(w.lstm * 100)}% / TabPFN ${Math.round(w.tabpfn * 100)}%</span>`).join("")}
      </div>
    </article>` : "";

  container.innerHTML = `
    <h4 class="validation-title">📏 모델 검증 성적 (3-fold Walk-Forward)</h4>
    <div class="validation-grid">
      ${ensCard}
      ${modelEntries.map(([key, label]) => {
        const metrics = models[key] || {};
        const test = metrics.test || {};
        const naive = metrics.naive_baseline || {};
        const comparison = metrics.comparison || {};
        const warning = metrics.baseline_warning;
        const samples = metrics.test_samples ?? "—";
        return `
          <article class="validation-card">
            <div class="validation-card-header">
              <strong>${label} <small style="color:var(--text-muted)">(${samples}건)</small></strong>
              <span class="val-status-pill ${warning ? "warn" : "ok"}">${warning ? "기준 주의" : "기준 통과"}</span>
            </div>
            <div class="validation-metrics">
              <span><small>평균 MAE</small><b>${formatPrice(test.mae, currency)}</b></span>
              <span><small>naive 대비</small><b class="${(comparison.mae_improvement_pct || 0) > 0 ? "up" : "down"}">${formatSignedPercent(comparison.mae_improvement_pct)}</b></span>
              <span><small>방향 정확도</small><b>${formatPercent(test.direction_accuracy)}</b></span>
            </div>
            <table class="val-horizon-table">
              <thead><tr><th>기간</th><th>MAE</th><th>naive</th><th>방향</th><th>판정</th></tr></thead>
              <tbody>
                ${["T+1", "T+4", "T+7"].map((h) => {
                  const res = test.by_horizon?.[h] || {};
                  const base = naive.by_horizon?.[h] || {};
                  const ok = isNumber(res.mae) && isNumber(base.mae) && Number(res.mae) < Number(base.mae);
                  return `<tr><td><b>${h}</b></td><td>${formatPrice(res.mae, currency)}</td><td>${formatPrice(base.mae, currency)}</td><td>${formatPercent(res.direction_accuracy)}</td><td class="${ok ? "up" : "down"}">${ok ? "개선" : "미달"}</td></tr>`;
                }).join("")}
              </tbody>
            </table>
          </article>`;
      }).join("")}
    </div>`;
}

// ---------------------------------------------------------------------------
// AI 리포트 (히어로 ↔ 탭 1 중복 제거!)
// ---------------------------------------------------------------------------
function personaIcon(persona) {
  return { 주식전문가: "📊", 뉴스기업전문가: "📰", 최종결정자: "⚖️" }[persona] || "🤖";
}

function parseOpinionSections(text) {
  const raw = String(text || "").trim();
  if (!raw) return [];
  const tagMap = { 요약: "summary", 근거: "evidence", "위험·한계": "risks", 판단: "judgment", "판단 구분": "action", "근거 기사": "sources" };
  const sections = [];
  raw.split("\n").forEach((line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const match = trimmed.match(/^\[([^\]]+)\]\s*(.*)$/);
    if (match && tagMap[match[1]]) {
      sections.push({ label: match[1], kind: tagMap[match[1]], body: match[2].trim() });
    } else if (sections.length) {
      sections[sections.length - 1].body += ` ${trimmed}`;
    } else {
      sections.push({ label: "의견", kind: "summary", body: trimmed });
    }
  });
  return sections;
}

function renderStructuredOpinionHtml(text, skipKinds = []) {
  const sections = parseOpinionSections(text).filter((s) => s.kind !== "action" && !skipKinds.includes(s.kind));
  if (!sections.length) return `<p class="opinion-plain">${escapeHtml(text || "의견 없음")}</p>`;
  return `<div class="opinion-sections">${sections.map((s) => `
    <div class="opinion-sec opinion-sec-${s.kind}">
      <span class="opinion-tag">${escapeHtml(s.label)}</span>
      <p>${escapeHtml(s.body)}</p>
    </div>`).join("")}</div>`;
}

function renderHeroVerdict(data) {
  const body = $("hero-verdict-body");
  const meta = $("hero-verdict-meta");
  if (!body) return;
  const final = data?.final;
  if (!final) {
    if (meta) meta.textContent = "";
    body.innerHTML = '<p class="hero-empty-note">저장된 AI 분석이 없습니다. 우측 상단 <b>[⚡ AI 분석]</b>을 눌러 시작하세요.</p>';
    updateDrawerAiBadge(null);
    return;
  }

  const sections = parseOpinionSections(final.opinion);
  const summarySec = sections.find((s) => s.kind === "summary");
  const riskSec = sections.find((s) => s.kind === "risks");
  const color = scoreColor(final.score);
  const scoreText = final.score == null ? "—" : `${Number(final.score) >= 0 ? "+" : ""}${Number(final.score).toFixed(2)}`;
  const statusText = data.status === "partial"
    ? '<span class="hero-status-warn">⚠️ 일부 실패</span>'
    : data.status === "failed"
    ? '<span class="hero-status-warn">❌ 실패</span>'
    : '<span class="hero-status-ok">정상 종합</span>';
  if (meta) meta.textContent = (final.timestamp || "").slice(0, 16);

  const personas = data.personas || [];
  const miniOrder = ["주식전문가", "뉴스기업전문가", "최종결정자"];
  const miniBars = miniOrder.map((role) => {
    const p = personas.find((x) => x.persona === role);
    const sc = p?.score;
    const scTxt = sc == null ? "—" : `${Number(sc) >= 0 ? "+" : ""}${Number(sc).toFixed(2)}`;
    return `<div class="persona-mini-chip"><span>${personaIcon(role)} ${role.replace("기업", "")}</span><strong style="color:${scoreColor(sc)}">${scTxt} (${escapeHtml(p?.signal || "—")})</strong></div>`;
  }).join("");

  body.innerHTML = `
    <div class="hero-verdict-top">
      <div class="hero-signal-pill" style="border-color:${color};color:${color}">
        <span class="hero-signal-label">${escapeHtml(scoreLabel(final.score))}</span>
        <strong class="hero-signal-score">${scoreText}</strong>
      </div>
      ${statusText}
    </div>
    ${renderSignalGaugeHtml(final.score, "방향성 강도 (-1 매도 ↔ +1 매수)")}
    <p class="hero-summary-text">${escapeHtml(summarySec?.body || final.opinion || "요약 없음")}</p>
    ${riskSec ? `<p class="hero-sub-line"><b>핵심 리스크</b> ${escapeHtml(riskSec.body)}</p>` : ""}
    <div class="persona-mini-scores">${miniBars}</div>`;

  updateDrawerAiBadge(final);
}

function updateDrawerAiBadge(final) {
  const el = $("drawer-ai-badge");
  if (!el) return;
  if (!final || final.score == null) {
    el.textContent = "AI 미분석";
    el.style.color = "var(--text-muted)";
    return;
  }
  el.textContent = `AI ${scoreLabel(final.score)} (${Number(final.score) >= 0 ? "+" : ""}${Number(final.score).toFixed(2)})`;
  el.style.color = scoreColor(final.score);
}

async function loadAiReport(name, requestId = state.requestId) {
  const content = $("ai-panel-content");
  if (!name || !content) return;
  content.innerHTML = '<div class="ai-loading"><span class="spinner"></span><span>AI 전문가 리포트 불러오는 중...</span></div>';

  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}/ai`);
    if (requestId !== state.requestId || name !== state.currentName) return;
    state.latestAiData = data;
    renderHeroVerdict(data);
    renderIntradayBriefBanner(data.analysis_scope, data.intraday_snapshot, state.currency);

    // 탭 1에서는 히어로 요약 중복을 제거: 전문가 2단 대비 + 최종결정자 상세 근거·반론
    const experts = ["주식전문가", "뉴스기업전문가"]
      .map((role) => data.personas.find((item) => item.persona === role))
      .filter(Boolean);
    const finalPersona = data.personas.find((item) => item.persona === "최종결정자");

    const buildCard = (persona, isFinal = false) => {
      const scoreVal = persona.score == null ? "—" : `${Number(persona.score) >= 0 ? "+" : ""}${Number(persona.score).toFixed(2)}`;
      return `
        <article class="persona-card ${isFinal ? "persona-card-final" : ""}">
          <div class="persona-header">
            <span class="persona-name">${personaIcon(persona.persona)} ${escapeHtml(isFinal ? "최종결정자 · 상세 근거 및 반론" : persona.persona)}</span>
            <span class="persona-score-wrap">
              <strong class="persona-score" style="color:${scoreColor(persona.score)}">${scoreVal}</strong>
              <span class="persona-signal" style="color:${scoreColor(persona.score)}">${escapeHtml(persona.signal)}</span>
            </span>
          </div>
          ${renderStructuredOpinionHtml(persona.opinion, isFinal ? ["summary"] : [])}
        </article>`;
    };

    const cardsHtml = experts.map((p) => buildCard(p, false)).join("") + (finalPersona ? buildCard(finalPersona, true) : "");

    const sources = (data.news_sources || []).map((source) => {
      let link = "";
      try {
        const url = new URL(source.url);
        if (["http:", "https:"].includes(url.protocol)) {
          link = `<a class="source-link" href="${escapeHtml(url.href)}" target="_blank" rel="noopener noreferrer">원문 ↗</a>`;
        }
      } catch { /* ignore */ }
      return `
        <div class="source-item">
          <span class="source-id-chip">${escapeHtml(source.id)}</span>
          <span class="source-body">
            <strong>${escapeHtml(source.title || "")}</strong>
            <small>${escapeHtml(source.source || "미확인")} · ${escapeHtml(source.published || "날짜 미확인")}</small>
          </span>
          ${link}
        </div>`;
    }).join("");

    content.innerHTML =
      `<div class="ai-personas-grid">${cardsHtml}</div>` +
      (sources ? `<section class="sources-card"><h4>📰 참고 뉴스 출처 (${data.news_sources.length}건)</h4><div class="sources-list">${sources}</div></section>` : "");
    if ($("ai-qa-section")) $("ai-qa-section").hidden = false;
  } catch (error) {
    if (requestId !== state.requestId) return;
    state.latestAiData = null;
    renderHeroVerdict(null);
    content.innerHTML = `<div class="empty-state card-surface"><h3>저장된 AI 리포트가 없습니다</h3><p>${escapeHtml(error.message)}</p></div>`;
    if ($("ai-qa-section")) $("ai-qa-section").hidden = true;
  }
}

async function submitAiQuestion(questionText) {
  const q = String(questionText || $("ai-qa-input")?.value || "").trim();
  if (!q || !state.currentName) return;
  const messages = $("ai-qa-messages");
  const input = $("ai-qa-input");
  const submitBtn = $("ai-qa-submit");
  const mode = $("ai-analysis-mode")?.value || "simple";
  if (input) input.value = "";
  if (submitBtn) submitBtn.disabled = true;

  const userBubble = document.createElement("div");
  userBubble.className = "ai-qa-msg user";
  userBubble.innerHTML = `<b>질문</b><p>${escapeHtml(q)}</p>`;
  messages.appendChild(userBubble);

  const pendingBubble = document.createElement("div");
  pendingBubble.className = "ai-qa-msg assistant";
  pendingBubble.innerHTML = `<b>AI 답변 (${mode === "professional" ? "전문" : "간단"})</b><p>분석 스냅샷을 검토 중...</p>`;
  messages.appendChild(pendingBubble);
  messages.scrollTop = messages.scrollHeight;

  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(state.currentName)}/ai/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, mode }),
    });
    pendingBubble.innerHTML = `<b>AI 답변 · ${escapeHtml(data.model || mode)} (${escapeHtml(data.timestamp || "")})</b><p>${escapeHtml(data.answer).replaceAll("\n", "<br>")}</p>`;
  } catch (error) {
    pendingBubble.classList.add("error");
    pendingBubble.innerHTML = `<b>응답 실패</b><p>${escapeHtml(error.message)}</p>`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
    messages.scrollTop = messages.scrollHeight;
  }
}

// ---------------------------------------------------------------------------
// 차트 (TradingView Lightweight Charts 우선 + Chart.js 폴백 + RSI/MACD)
// ---------------------------------------------------------------------------
function destroyCharts() {
  if (state.lwResizeObserver) {
    state.lwResizeObserver.disconnect();
    state.lwResizeObserver = null;
  }
  if (state.lwChart) {
    state.lwChart.remove();
    state.lwChart = null;
  }
  state.priceChart?.destroy();
  state.volumeChart?.destroy();
  state.rsiChart?.destroy();
  state.macdChart?.destroy();
  state.priceChart = null;
  state.volumeChart = null;
  state.rsiChart = null;
  state.macdChart = null;
}

function setChartLoading(visible) {
  if ($("chart-loading")) $("chart-loading").style.display = visible ? "flex" : "none";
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
  $("live-kpis").innerHTML = items.map(([label, value]) => `<div class="live-kpi"><span>${label}</span><strong>${value}</strong></div>`).join("");
}

function parseChartTime(label, isIntraday) {
  if (!isIntraday && /^\d{4}-\d{2}-\d{2}$/.test(label)) return label;
  const iso = label.includes(" ") ? label.replace(" ", "T") : `${label}T00:00:00`;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

function addCalendarDays(dateStr, days) {
  const d = new Date(`${dateStr}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return null;
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

function renderLightweightPriceChart(candles) {
  const host = $("lw-price-chart");
  const fallbackCanvas = $("live-price-chart");
  const fallbackVol = $("fallback-volume-panel");
  if (!host || typeof LightweightCharts === "undefined") return false;

  host.hidden = false;
  if (fallbackCanvas) fallbackCanvas.hidden = true;
  if (fallbackVol) fallbackVol.hidden = true;
  host.innerHTML = "";

  const colors = getThemeColors();
  const isCandle = state.chartType === "candle";
  const ov = state.overlays;
  const latest = state.latestAnalysis || {};
  const isIntraday = !["1d", "1wk"].includes(state.interval);

  const chart = LightweightCharts.createChart(host, {
    width: host.clientWidth || 720,
    height: host.clientHeight || 400,
    layout: {
      background: { type: "solid", color: "#0d1424" },
      textColor: "#8f99ad",
      fontFamily: "JetBrains Mono, Pretendard Variable, sans-serif",
      fontSize: 11,
    },
    grid: {
      vertLines: { color: "rgba(255,255,255,0.04)" },
      horzLines: { color: "rgba(255,255,255,0.05)" },
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "rgba(255,255,255,0.1)" },
    timeScale: { borderColor: "rgba(255,255,255,0.1)", timeVisible: isIntraday, secondsVisible: false },
  });
  state.lwChart = chart;

  // 시계열 중복 타임스탬프 제거 및 오름차순 정렬 보장
  const parsed = [];
  const seenTime = new Set();
  for (const c of candles) {
    const t = parseChartTime(c.t, isIntraday);
    if (t == null || seenTime.has(t) || !isNumber(c.c)) continue;
    seenTime.add(t);
    parsed.push({ ...c, _time: t });
  }
  if (!parsed.length) return false;

  let mainSeries;
  if (isCandle) {
    mainSeries = chart.addCandlestickSeries({
      upColor: colors.up,
      downColor: colors.down,
      borderVisible: false,
      wickUpColor: colors.up,
      wickDownColor: colors.down,
    });
    mainSeries.setData(
      parsed.filter((c) => isNumber(c.o) && isNumber(c.h) && isNumber(c.l)).map((c) => ({
        time: c._time,
        open: Number(c.o),
        high: Number(c.h),
        low: Number(c.l),
        close: Number(c.c),
      }))
    );
  } else {
    mainSeries = chart.addAreaSeries({
      lineColor: "#4f8ef7",
      topColor: "rgba(79, 142, 247, 0.28)",
      bottomColor: "rgba(79, 142, 247, 0.0)",
      lineWidth: 2,
    });
    mainSeries.setData(parsed.map((c) => ({ time: c._time, value: Number(c.c) })));
  }

  // 거래량 히스토그램 (하단 20% 영역)
  const volSeries = chart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
  });
  volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  volSeries.setData(
    parsed.filter((c) => isNumber(c.v)).map((c) => ({
      time: c._time,
      value: Number(c.v),
      color: isNumber(c.o) && Number(c.c) >= Number(c.o) ? colors.upAlpha : colors.downAlpha,
    }))
  );

  // 이동평균선
  if (ov.ma) {
    [
      ["ma5", "#f5c518"],
      ["ma20", "#9d6fff"],
      ["ma60", "#ff8c42"],
    ].forEach(([key, color]) => {
      const pts = parsed.filter((c) => isNumber(c[key])).map((c) => ({ time: c._time, value: Number(c[key]) }));
      if (pts.length) {
        const s = chart.addLineSeries({ color, lineWidth: 1.3, priceLineVisible: false, lastValueVisible: false });
        s.setData(pts);
      }
    });
  }

  // 볼린저 밴드
  if (ov.bb) {
    [
      ["bb_up", "rgba(255,77,109,0.55)"],
      ["bb_low", "rgba(0,229,160,0.55)"],
    ].forEach(([key, color]) => {
      const pts = parsed.filter((c) => isNumber(c[key])).map((c) => ({ time: c._time, value: Number(c[key]) }));
      if (pts.length) {
        const s = chart.addLineSeries({ color, lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false });
        s.setData(pts);
      }
    });
  }

  // 지지 / 저항 / 내 평단가 수평선
  if (ov.sr) {
    if (isNumber(latest.resistance) && Number(latest.resistance) > 0) {
      mainSeries.createPriceLine({ price: Number(latest.resistance), color: "#ff4d6d", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "저항" });
    }
    if (isNumber(latest.support) && Number(latest.support) > 0) {
      mainSeries.createPriceLine({ price: Number(latest.support), color: "#00e5a0", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "지지" });
    }
  }
  if (ov.avg && state.paperPortfolio?.positions?.length) {
    const pos = state.paperPortfolio.positions.find((p) => p.symbol === state.currentSymbol);
    if (pos && isNumber(pos.avg_price) && Number(pos.avg_price) > 0) {
      mainSeries.createPriceLine({ price: Number(pos.avg_price), color: "#f5c518", lineWidth: 1.5, lineStyle: 0, axisLabelVisible: true, title: "내 평단" });
    }
  }

  // 모의투자 매수/매도 체결 마커 (1일봉)
  if (state.interval === "1d" && state.paperPortfolio?.trades?.length) {
    const dateSet = new Set(parsed.map((c) => c._time));
    const markers = state.paperPortfolio.trades
      .filter((t) => t.symbol === state.currentSymbol && dateSet.has(String(t.timestamp || "").slice(0, 10)))
      .map((t) => ({
        time: String(t.timestamp).slice(0, 10),
        position: t.side === "buy" ? "belowBar" : "aboveBar",
        color: t.side === "buy" ? colors.up : colors.down,
        shape: t.side === "buy" ? "arrowUp" : "arrowDown",
        text: `${t.side === "buy" ? "매수" : "매도"} ${t.quantity}주`,
      }))
      .sort((a, b) => (a.time > b.time ? 1 : -1));
    if (markers.length) mainSeries.setMarkers(markers);
  }

  // AI 미래 예측선 오버레이 (1일봉)
  const hasPred = Boolean(ov.pred && state.interval === "1d" && (isNumber(latest.ensemble_t1) || isNumber(latest.lstm_t1) || isNumber(latest.tabpfn_t1)));
  if (hasPred) {
    const lastBar = parsed.at(-1);
    const t1 = latest.target_t1 && latest.target_t1 > lastBar._time ? latest.target_t1 : addCalendarDays(lastBar._time, 1);
    const t4 = latest.target_t4 && latest.target_t4 > t1 ? latest.target_t4 : addCalendarDays(lastBar._time, 5);
    const t7 = latest.target_t7 && latest.target_t7 > t4 ? latest.target_t7 : addCalendarDays(lastBar._time, 9);
    const addPredLine = (vals, color, title) => {
      if (!t1 || !t4 || !t7 || !vals.some(isNumber)) return;
      const pts = [{ time: lastBar._time, value: Number(lastBar.c) }];
      [[t1, vals[0]], [t4, vals[1]], [t7, vals[2]]].forEach(([tm, v]) => {
        if (tm && isNumber(v)) pts.push({ time: tm, value: Number(v) });
      });
      if (pts.length >= 2) {
        const s = chart.addLineSeries({ color, lineWidth: 2, lineStyle: 2, title });
        s.setData(pts);
      }
    };
    if (isNumber(latest.ensemble_t1)) {
      addPredLine([latest.ensemble_t1, latest.ensemble_t4, latest.ensemble_t7], "#00e5a0", "앙상블");
    }
    if (isNumber(latest.lstm_t1)) {
      addPredLine([latest.lstm_t1, latest.lstm_t4, latest.lstm_t7], "#00d4ff", "LSTM");
    }
    if (isNumber(latest.tabpfn_t1)) {
      addPredLine([latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7], "#c084fc", "TabPFN");
    }
  }

  chart.timeScale().fitContent();
  if (typeof ResizeObserver !== "undefined") {
    state.lwResizeObserver = new ResizeObserver(() => {
      if (state.lwChart && host.clientWidth > 0) {
        state.lwChart.applyOptions({ width: host.clientWidth, height: host.clientHeight });
      }
    });
    state.lwResizeObserver.observe(host);
  }
  if ($("price-panel-label")) {
    $("price-panel-label").textContent = `${isCandle ? "CANDLE" : "LINE"}${ov.ma ? " · MA" : ""}${ov.bb ? " · BB" : ""}${ov.sr ? " · 지지/저항" : ""}${hasPred ? " · AI 예측" : ""}`;
  }
  return true;
}

function renderLiveCharts(candles) {
  destroyCharts();
  const renderedLw = renderLightweightPriceChart(candles);
  if (!renderedLw && typeof Chart !== "undefined") {
    // 오프라인 폴백: 간단한 Chart.js 종가 라인 차트
    $("lw-price-chart").hidden = true;
    $("live-price-chart").hidden = false;
    state.priceChart = new Chart($("live-price-chart").getContext("2d"), {
      type: "line",
      data: {
        labels: candles.map((c) => c.t),
        datasets: [{ label: "종가", data: candles.map((c) => c.c), borderColor: "#4f8ef7", borderWidth: 2, pointRadius: 0 }],
      },
      options: { responsive: true, maintainAspectRatio: false, animation: false },
    });
  }

  // 오실레이터(RSI · MACD)가 펼쳐져 있을 때만 렌더링 (불필요한 렌더 방지!)
  if (state.showOscillators && typeof Chart !== "undefined") {
    const labels = candles.map((c) => c.t);
    const values = (k) => candles.map((c) => c[k]);
    const colors = getThemeColors();
    state.rsiChart = new Chart($("live-rsi-chart").getContext("2d"), {
      type: "line",
      data: { labels, datasets: [{ label: "RSI", data: values("rsi"), borderColor: "#f5c518", borderWidth: 1.5, pointRadius: 0, spanGaps: true }] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { display: false } },
        scales: { x: { display: false }, y: { min: 0, max: 100, position: "right", grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#707d94" } } },
      },
    });
    state.macdChart = new Chart($("live-macd-chart").getContext("2d"), {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "OSC", data: values("macd_osc"), backgroundColor: values("macd_osc").map((v) => v == null ? "transparent" : v >= 0 ? colors.upAlpha : colors.downAlpha), order: 2 },
          { type: "line", label: "MACD", data: values("macd"), borderColor: "#4f8ef7", borderWidth: 1.4, pointRadius: 0, order: 1 },
          { type: "line", label: "SIGNAL", data: values("macd_signal"), borderColor: "#f5c518", borderWidth: 1.4, pointRadius: 0, order: 1 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { labels: { color: "#707d94", boxWidth: 10, font: { size: 10 } } } },
        scales: { x: { ticks: { color: "#707d94", maxTicksLimit: 8 }, grid: { color: "rgba(255,255,255,.04)" } }, y: { position: "right", ticks: { color: "#707d94" }, grid: { color: "rgba(255,255,255,.05)" } } },
      },
    });
  }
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
    const data = await fetchJson(`${API}/api/live/candles/${encodeURIComponent(state.currentSymbol)}?${params}`);
    if (requestId !== state.requestId) return;
    const candles = data.candles || [];
    if (!candles.length) throw new Error("가격 데이터가 없습니다.");
    state.latestCandles = candles;
    renderLiveKpis(candles.at(-1), data.meta || {});
    if (data.meta?.price != null) updateDetailQuote(data.meta);
    if (state.activeDetailTab === "chart") renderLiveCharts(candles);
  } catch (error) {
    if (requestId === state.requestId) showToast(`차트 로드 실패: ${error.message}`);
  } finally {
    if (requestId === state.requestId) setChartLoading(false);
  }
}

// ---------------------------------------------------------------------------
// 상세 화면 진입 / 탭 전환 / 뒤로가기
// ---------------------------------------------------------------------------
function destroyOosCharts() {
  window.OosReportRenderer?.clearOosCharts();
}

function renderEmbeddedOosCharts(validationPayload, currency) {
  const container = $("oos-embedded-charts");
  const models = validationPayload?.models || {};
  const entries = [["lstm", "LSTM"], ["tabpfn", "TabPFN"]].filter(([key]) => models[key]);
  window.OosReportRenderer?.renderOosCharts(entries, models, currency, container);
}

function setDetailTab(tabName) {
  state.activeDetailTab = tabName;
  document.querySelectorAll("#detail-main-tabs .detail-main-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === tabName);
  });
  const map = { report: "pane-report", chart: "pane-chart", backtest: "pane-backtest" };
  Object.entries(map).forEach(([key, id]) => {
    const el = $(id);
    if (!el) return;
    el.hidden = key !== tabName;
    el.classList.toggle("active", key === tabName);
  });
  if (tabName === "chart" && state.latestCandles.length) {
    requestAnimationFrame(() => renderLiveCharts(state.latestCandles));
  }
  if (tabName === "backtest" && state.latestValidation) {
    renderEmbeddedOosCharts(state.latestValidation, state.currency);
  }
}

function resetDetail() {
  $("analysis-section").hidden = false;
  $("prediction-section").hidden = false;
  $("fundamentals-section").hidden = true;
  $("fundamentals-strip").innerHTML = "";
  $("intraday-brief-banner").hidden = true;
  $("detail-scope-tag").hidden = true;
  $("detail-session-badge").hidden = true;
  $("analysis-kpis").innerHTML = Array.from({ length: 4 }, () => '<div class="kpi-card"><div class="skeleton kpi-skeleton"></div></div>').join("");
  $("live-kpis").innerHTML = "";
  $("prediction-context").textContent = "불러오는 중…";
  $("hero-verdict-body").innerHTML = '<p class="hero-empty-note">AI 분석 결과를 불러오는 중...</p>';
  $("ai-panel-content").innerHTML = '<div class="ai-loading"><span class="spinner"></span><span>AI 리포트 불러오는 중...</span></div>';
  $("ai-qa-section").hidden = true;
  $("t1-realized-results").innerHTML = "";
  $("model-prediction-details").innerHTML = "";
  $("model-validation-results").innerHTML = "";
  $("xai-contribution-box").hidden = true;
  $("oos-embedded-charts").innerHTML = "";
  $("analysis-message").textContent = "";
  $("analysis-close").textContent = "";
  $("paper-order-status").textContent = "";
  $("ai-qa-messages").innerHTML = "";
  state.latestValidation = null;
  state.latestAnalysis = null;
  state.latestAiData = null;
  state.latestFundamentals = null;
  state.latestCandles = [];
  setDetailTab("report");
  setChartLoading(true);
  destroyCharts();
  destroyOosCharts();
}

async function refreshDetailAnalysis(name, requestId) {
  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}`);
    if (requestId !== state.requestId) return;
    state.currentSymbol = data.symbol || state.currentSymbol;
    state.currency = data.currency || state.currency;
    updateDetailWatchlistButton();
    renderAnalysis(data);
    if (!data.fundamentals) loadFundamentals(name, state.currentSymbol, requestId, state.currency);
    loadT1History(name, requestId, data.currency);
  } catch {
    if (requestId !== state.requestId) return;
    $("analysis-section").hidden = true;
    $("prediction-section").hidden = true;
    $("detail-trend").textContent = "🔎 분석 가능";
    $("analysis-close").textContent = "저장된 분석 없음 · [⚡ AI 분석]으로 시작";
    $("prediction-context").textContent = "";
    $("model-prediction-details").innerHTML = '<p class="hero-empty-note">아직 예측 데이터가 없습니다. 우측 상단에서 [⚡ AI 분석]을 눌러주세요.</p>';
    loadFundamentals(name, state.currentSymbol, requestId, state.currency);
    if (state.currentSymbol) {
      fetchJson(`${API}/api/market-session/${encodeURIComponent(state.currentSymbol)}`)
        .then((s) => { if (requestId === state.requestId) renderMarketSessionBadge(s); })
        .catch(() => {});
    }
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

  closeQuickTradeDrawer();
  showPage("detail-page");
  resetDetail();
  document.querySelectorAll(".interval-btn").forEach((b) => b.classList.toggle("active", b.dataset.interval === "1d"));
  $("detail-name").textContent = stock.name;
  $("detail-symbol").textContent = stock.symbol || "—";
  $("drawer-stock-title").textContent = `💼 ${stock.name} (${stock.symbol})`;
  $("ai-run-controls").hidden = !state.currentSymbol;
  updateDetailWatchlistButton();
  updateDetailQuote(stock);

  updateAnalysisJob();
  loadCandles(requestId);
  refreshDetailAnalysis(stock.name, requestId);
  loadAiReport(stock.name, requestId);
  renderDetailPaperPanel(state.paperPortfolio);

  clearInterval(state.candleTimer);
  state.candleTimer = setInterval(() => {
    if ($("detail-page").classList.contains("active")) loadCandles(state.requestId, false);
  }, 30000);
}

function goHome() {
  state.requestId += 1;
  state.currentName = null;
  state.currentSymbol = null;
  state.currentExchange = "";
  state.currentPrice = null;
  closeQuickTradeDrawer();
  clearInterval(state.candleTimer);
  destroyCharts();
  destroyOosCharts();
  showPage("main-page");
  loadPaperPortfolio();
}

// ---------------------------------------------------------------------------
// 모의투자 대시보드 (자산 곡선 · AI 복기 · 대기 주문 · 빠른 주문 드로어 · 인앱 모달)
// ---------------------------------------------------------------------------
function togglePaperExpanded(forceOpen = null) {
  state.paperExpanded = forceOpen === null ? !state.paperExpanded : Boolean(forceOpen);
  const sec = $("paper-dashboard-section");
  if (sec) sec.hidden = !state.paperExpanded;
  $("open-portfolio-button")?.classList.toggle("active", state.paperExpanded);
  if (state.paperExpanded && state.paperPortfolio) {
    renderPaperEquityChart(state.paperPortfolio);
  }
}

function openQuickTradeDrawer() {
  if (!state.currentSymbol) return;
  $("trade-drawer-backdrop").hidden = false;
  $("quick-trade-drawer").hidden = false;
  if ($("pending-target-price") && !Number($("pending-target-price").value) && isNumber(state.currentPrice)) {
    $("pending-target-price").value = String(state.currentPrice);
  }
  renderDetailPaperPanel(state.paperPortfolio);
}

function closeQuickTradeDrawer() {
  if ($("trade-drawer-backdrop")) $("trade-drawer-backdrop").hidden = true;
  if ($("quick-trade-drawer")) $("quick-trade-drawer").hidden = true;
}

function openResetModal() {
  $("reset-modal-backdrop").hidden = false;
}
function closeResetModal() {
  $("reset-modal-backdrop").hidden = true;
}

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

function renderPaperEquityChart(data) {
  const wrap = $("paper-equity-chart-wrap");
  const canvas = $("paper-equity-chart");
  if (!wrap || !canvas || typeof Chart === "undefined") return;
  const hist = data?.equity_history || [];
  if (!hist.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const stats = data.trade_stats || {};
  const reviewParts = [];
  if (stats.win_rate_pct != null) reviewParts.push(`청산 승률 ${stats.win_rate_pct}% (${stats.win_count}/${stats.closed_trades})`);
  if (stats.ai_aligned_count || stats.ai_contrary_count) {
    reviewParts.push(`AI 일치 매매 ${stats.ai_aligned_count}건 · 반대 ${stats.ai_contrary_count}건`);
  }
  if ($("paper-review-note")) $("paper-review-note").textContent = reviewParts.join(" · ") || "매일 자산 스냅샷 자동 기록";

  state.paperEquityChart?.destroy();
  const c = getThemeColors();
  const lastRet = Number(hist.at(-1)?.total_return_pct || 0);
  const lineColor = lastRet >= 0 ? c.up : c.down;
  state.paperEquityChart = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels: hist.map((h) => h.date),
      datasets: [
        {
          label: "총 평가자산(원)",
          data: hist.map((h) => h.total_equity),
          borderColor: lineColor,
          backgroundColor: lastRet >= 0 ? c.upAlpha : c.downAlpha,
          fill: true,
          borderWidth: 2,
          pointRadius: hist.length <= 10 ? 3 : 0,
          tension: 0.2,
        },
        {
          label: "초기 시드",
          data: hist.map(() => data.initial_cash),
          borderColor: "rgba(255,255,255,0.28)",
          borderDash: [4, 4],
          borderWidth: 1.2,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: { labels: { color: "#8f99ad", boxWidth: 10, font: { size: 11 } } },
        tooltip: { callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${formatKrw(ctx.parsed.y)}` } },
      },
      scales: {
        x: { grid: { color: "rgba(255,255,255,.04)" }, ticks: { color: "#707d94", maxTicksLimit: 8 } },
        y: { position: "right", grid: { color: "rgba(255,255,255,.05)" }, ticks: { color: "#707d94", callback: (v) => `${Math.round(v / 10000).toLocaleString()}만` } },
      },
    },
  });
}

function renderPaperDashboard(data) {
  if (!data) return;
  const pnlClass = data.total_pnl > 0 ? "up" : data.total_pnl < 0 ? "down" : "flat";
  const navBtnText = $("nav-paper-summary");
  if (navBtnText) {
    navBtnText.innerHTML = `💼 ${Math.round(data.total_equity / 10000).toLocaleString()}만 <b class="${pnlClass}">${data.total_return_pct >= 0 ? "+" : ""}${formatNumber(data.total_return_pct, 1)}%</b>`;
  }

  const summaryGrid = $("paper-summary-grid");
  const posWrap = $("paper-positions-wrap");
  const pendingWrap = $("paper-pending-wrap");
  const tradesWrap = $("paper-trades-wrap");
  if (!summaryGrid) return;

  $("paper-fx-note").textContent = `1 USD = ${Number(data.usd_krw || 1350).toLocaleString("ko-KR")}원 · 편도 수수료 ${data.fee_rate_pct}%`;

  const stats = data.trade_stats || {};
  const cards = [
    ["총 평가자산", formatKrw(data.total_equity), `초기 시드 ${formatKrw(data.initial_cash)}`, ""],
    ["가상 현금", formatKrw(data.cash), `주식 평가액 ${formatKrw(data.market_value_krw)}`, ""],
    ["총 수익률 / 손익", `${data.total_return_pct > 0 ? "+" : ""}${formatNumber(data.total_return_pct)}%`, formatSignedKrw(data.total_pnl), pnlClass],
    ["실현 손익 · 승률", formatSignedKrw(data.realized_pnl), stats.win_rate_pct != null ? `승률 ${stats.win_rate_pct}% · 수수료 ${formatKrw(stats.total_fees_krw)}` : `미실현 ${formatSignedKrw(data.unrealized_pnl)}`, data.realized_pnl > 0 ? "up" : data.realized_pnl < 0 ? "down" : "flat"],
  ];
  summaryGrid.innerHTML = cards.map(([label, value, sub, cls]) => `
    <div class="paper-stat-card">
      <span class="kpi-label">${label}</span>
      <strong class="paper-stat-value ${cls}">${value}</strong>
      <span class="kpi-sub">${sub}</span>
    </div>`).join("");

  if (state.paperExpanded) renderPaperEquityChart(data);

  const positions = data.positions || [];
  if (!positions.length) {
    posWrap.innerHTML = '<p class="paper-empty-note">보유 종목이 없습니다. 종목을 열어 [💼 빠른 주문]으로 매수해 보세요.</p>';
  } else {
    posWrap.innerHTML = `
      <div class="t1-table-scroll">
        <table class="t1-history-table">
          <thead><tr><th>종목</th><th>수량</th><th>평균 매수가</th><th>현재가</th><th>평가액(원)</th><th>평가손익</th><th></th></tr></thead>
          <tbody>
            ${positions.map((p, idx) => {
              const cls = p.unrealized_pnl > 0 ? "up" : p.unrealized_pnl < 0 ? "down" : "flat";
              return `<tr>
                <td><strong>${escapeHtml(p.name)}</strong> <span class="card-symbol">${escapeHtml(p.symbol)}</span></td>
                <td>${Number(p.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</td>
                <td>${formatPrice(p.avg_price, p.currency)}</td>
                <td>${formatPrice(p.current_price, p.currency)}</td>
                <td>${formatKrw(p.market_value_krw)}</td>
                <td class="${cls}"><b>${formatSignedKrw(p.unrealized_pnl)} (${p.return_pct > 0 ? "+" : ""}${formatNumber(p.return_pct)}%)</b></td>
                <td><button class="paper-open-btn" type="button" data-pos-idx="${idx}">열기</button></td>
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

  // 대기 중인 지정가/익절/손절 예약 주문
  const pending = data.pending_orders || [];
  const triggerLabel = { limit_buy: "지정가 매수", take_profit: "목표 익절", stop_loss: "손절 매도" };
  if (pendingWrap) {
    pendingWrap.hidden = !pending.length;
    if (pending.length) {
      pendingWrap.innerHTML = `
        <h4 class="validation-title">⏱️ 대기 중인 예약 주문 (${pending.length}건)</h4>
        <div class="t1-table-scroll">
          <table class="t1-history-table">
            <thead><tr><th>종목</th><th>유형</th><th>목표가</th><th>수량</th><th>메모</th><th></th></tr></thead>
            <tbody>
              ${pending.map((o) => `<tr>
                <td><strong>${escapeHtml(o.name)}</strong> (${escapeHtml(o.symbol)})</td>
                <td class="${o.side === "buy" ? "up" : "down"}"><b>${triggerLabel[o.trigger_type] || o.trigger_type}</b></td>
                <td>${formatPrice(o.target_price, o.currency)}</td>
                <td>${Number(o.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</td>
                <td>${escapeHtml(o.memo || "—")}</td>
                <td><button class="paper-action-btn danger" type="button" data-cancel-order="${o.id}" style="padding:3px 8px;font-size:11px">취소</button></td>
              </tr>`).join("")}
            </tbody>
          </table>
        </div>`;
      pendingWrap.querySelectorAll("[data-cancel-order]").forEach((btn) => {
        btn.addEventListener("click", () => cancelPendingOrder(Number(btn.dataset.cancelOrder)));
      });
    }
  }

  const trades = data.trades || [];
  const orderTypeLabel = { market: "시장가", limit_buy: "지정가", take_profit: "익절", stop_loss: "손절" };
  tradesWrap.innerHTML = trades.length
    ? `<h4 class="validation-title">최근 매매 일지 (최대 50건)</h4>
       <div class="t1-table-scroll">
         <table class="t1-history-table">
           <thead><tr><th>시각</th><th>종목</th><th>구분</th><th>수량</th><th>체결가</th><th>실현손익</th><th>당시 AI</th><th>메모</th></tr></thead>
           <tbody>
             ${trades.map((t) => {
               const pnlCls = t.realized_pnl == null ? "" : t.realized_pnl > 0 ? "up" : t.realized_pnl < 0 ? "down" : "flat";
               const aiTxt = t.ai_score != null ? `${t.ai_signal || ""} (${Number(t.ai_score) >= 0 ? "+" : ""}${Number(t.ai_score).toFixed(2)})` : "—";
               return `<tr>
                 <td>${escapeHtml(String(t.timestamp || "").slice(5, 16))}</td>
                 <td>${escapeHtml(t.name)}</td>
                 <td class="${t.side === "buy" ? "up" : "down"}"><b>${t.side === "buy" ? "매수" : "매도"}</b> <small>${orderTypeLabel[t.order_type] || ""}</small></td>
                 <td>${Number(t.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}</td>
                 <td>${formatPrice(t.price, t.currency)}</td>
                 <td class="${pnlCls}">${t.realized_pnl == null ? "—" : formatSignedKrw(t.realized_pnl)}</td>
                 <td style="color:${scoreColor(t.ai_score)}">${escapeHtml(aiTxt)}</td>
                 <td>${escapeHtml(t.memo || "—")}</td>
               </tr>`;
             }).join("")}
           </tbody>
         </table>
       </div>`
    : '<p class="paper-empty-note">아직 거래 내역이 없습니다.</p>';
}

function renderDetailPaperPanel(data) {
  if (!data || !state.currentSymbol) return;
  const pos = (data.positions || []).find((p) => p.symbol === state.currentSymbol);
  $("paper-trade-balance").textContent = `주문 가능 현금 ${formatKrw(data.cash)}`;
  if (pos) {
    const cls = pos.unrealized_pnl > 0 ? "up" : pos.unrealized_pnl < 0 ? "down" : "flat";
    $("paper-trade-holding").innerHTML = `보유 <b>${Number(pos.quantity).toLocaleString("ko-KR", { maximumFractionDigits: 4 })}주</b> · 평단 ${formatPrice(pos.avg_price, pos.currency)} <span class="${cls}">(${pos.return_pct > 0 ? "+" : ""}${formatNumber(pos.return_pct)}%)</span>`;
  } else {
    $("paper-trade-holding").textContent = "보유 0주";
  }

  // 이 종목의 대기 중인 예약 주문 목록
  const listEl = $("drawer-pending-list");
  if (listEl) {
    const mine = (data.pending_orders || []).filter((o) => o.symbol === state.currentSymbol);
    const lbl = { limit_buy: "지정가 매수", take_profit: "익절 매도", stop_loss: "손절 매도" };
    listEl.innerHTML = mine.length
      ? `<span class="kpi-label">이 종목 대기 예약 주문 (${mine.length}건)</span>` +
        mine.map((o) => `
          <div class="queue-item-row">
            <div>
              <strong class="${o.side === "buy" ? "up" : "down"}">${lbl[o.trigger_type] || o.trigger_type}</strong>
              <span class="queue-item-meta">${formatPrice(o.target_price, o.currency)} · ${o.quantity}주</span>
            </div>
            <button class="queue-remove-btn" type="button" data-cancel-order="${o.id}" title="취소">✕</button>
          </div>`).join("")
      : '<span class="paper-sub-note">이 종목의 대기 예약 주문 없음</span>';
    listEl.querySelectorAll("[data-cancel-order]").forEach((btn) => {
      btn.addEventListener("click", () => cancelPendingOrder(Number(btn.dataset.cancelOrder)));
    });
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
  el.textContent = `예상 체결액 약 ${formatKrw(qty * price * fx)} (수수료 0.1% 별도)`;
}

function applyPaperQuickRatio(mode, pct) {
  const portfolio = state.paperPortfolio;
  if (!portfolio) return;
  if (mode === "sell") {
    const pos = (portfolio.positions || []).find((p) => p.symbol === state.currentSymbol);
    if (!pos || pos.quantity <= 0) {
      $("paper-order-status").textContent = "보유 수량이 없습니다.";
      return;
    }
    const rawQty = pct >= 100 ? pos.quantity : Math.floor(pos.quantity * (pct / 100) * 10000) / 10000;
    $("paper-order-qty").value = String(rawQty > 0 ? rawQty : pos.quantity);
    updatePaperEstimate();
    return;
  }
  if (!isNumber(state.currentPrice) || state.currentPrice <= 0 || portfolio.cash <= 0) return;
  const fx = getFxRate(state.currency);
  const safetyBuffer = pct >= 100 ? 0.995 : 1.0;
  const budget = portfolio.cash * (pct / 100) * safetyBuffer;
  const unitKrw = state.currentPrice * fx * (1 + (portfolio.fee_rate_pct || 0.1) / 100);
  const maxBuyQty = Math.floor(budget / unitKrw);
  const qty = maxBuyQty >= 1 ? maxBuyQty : Math.floor((budget / unitKrw) * 100) / 100;
  if (qty <= 0) {
    $("paper-order-status").textContent = "현금으로 최소 수량을 매수할 수 없습니다.";
    return;
  }
  $("paper-order-qty").value = String(qty);
  updatePaperEstimate();
}

async function submitPaperOrder(side) {
  if (!state.currentSymbol) return;
  const qty = Number($("paper-order-qty").value);
  const memo = ($("paper-order-memo")?.value || "").trim();
  if (!Number.isFinite(qty) || qty <= 0) {
    $("paper-order-status").textContent = "수량은 0보다 커야 합니다.";
    return;
  }
  $("paper-buy-btn").disabled = true;
  $("paper-sell-btn").disabled = true;
  $("paper-order-status").textContent = `${side === "buy" ? "매수" : "매도"} 체결 중...`;
  try {
    const result = await fetchJson(`${API}/api/paper/order`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol: state.currentSymbol,
        name: state.currentName || state.currentSymbol,
        side,
        quantity: qty,
        price: state.currentPrice,
        currency: state.currency,
        memo,
      }),
    });
    if ($("paper-order-memo")) $("paper-order-memo").value = "";
    state.paperPortfolio = result.portfolio;
    renderPaperDashboard(result.portfolio);
    renderDetailPaperPanel(result.portfolio);
    renderStocksGrid();
    if (state.latestCandles.length && state.activeDetailTab === "chart") renderLiveCharts(state.latestCandles);
    const t = result.trade;
    const pnlMsg = t.realized_pnl != null ? ` · 실현손익 ${formatSignedKrw(t.realized_pnl)}` : "";
    $("paper-order-status").textContent = `✅ ${t.quantity}주 ${t.side === "buy" ? "매수" : "매도"} 체결 (${formatPrice(t.price, t.currency)}${pnlMsg})`;
    showToast(`✅ ${t.name} ${t.quantity}주 ${t.side === "buy" ? "매수" : "매도"} 체결 완료`);
  } catch (error) {
    $("paper-order-status").textContent = `❌ ${error.message}`;
  } finally {
    $("paper-buy-btn").disabled = false;
    $("paper-sell-btn").disabled = false;
  }
}

async function submitPendingOrder() {
  if (!state.currentSymbol) return;
  const trigger_type = $("pending-trigger-type").value;
  const target_price = Number($("pending-target-price").value);
  const quantity = Number($("pending-order-qty").value);
  const memo = ($("pending-order-memo")?.value || "").trim();
  if (!Number.isFinite(target_price) || target_price <= 0 || !Number.isFinite(quantity) || quantity <= 0) {
    $("paper-order-status").textContent = "유효한 목표가와 수량을 입력하세요.";
    return;
  }
  $("pending-submit-btn").disabled = true;
  try {
    const result = await fetchJson(`${API}/api/paper/pending-order`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symbol: state.currentSymbol,
        name: state.currentName || state.currentSymbol,
        trigger_type,
        target_price,
        quantity,
        currency: state.currency,
        memo,
      }),
    });
    if ($("pending-order-memo")) $("pending-order-memo").value = "";
    state.paperPortfolio = result.portfolio;
    renderPaperDashboard(result.portfolio);
    renderDetailPaperPanel(result.portfolio);
    $("paper-order-status").textContent = `✅ 예약 주문 등록 완료 (목표가 ${formatPrice(target_price, state.currency)})`;
    showToast("예약 주문이 등록되었습니다.");
  } catch (error) {
    $("paper-order-status").textContent = `❌ ${error.message}`;
  } finally {
    $("pending-submit-btn").disabled = false;
  }
}

async function cancelPendingOrder(orderId) {
  try {
    const result = await fetchJson(`${API}/api/paper/pending-order/${orderId}`, { method: "DELETE" });
    state.paperPortfolio = result.portfolio;
    renderPaperDashboard(result.portfolio);
    renderDetailPaperPanel(result.portfolio);
    showToast("예약 주문을 취소했습니다.");
  } catch (error) {
    showToast(`예약 취소 실패: ${error.message}`);
  }
}

async function confirmResetPaperAccount() {
  const initialCash = Number($("reset-initial-cash").value);
  if (!Number.isFinite(initialCash) || initialCash < 100000) {
    showToast("10만원 이상의 숫자를 입력하세요.");
    return;
  }
  try {
    const result = await fetchJson(`${API}/api/paper/reset`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ initial_cash: initialCash }),
    });
    state.paperPortfolio = result;
    closeResetModal();
    renderPaperDashboard(result);
    renderDetailPaperPanel(result);
    renderStocksGrid();
    showToast(`계좌가 ${formatKrw(initialCash)}으로 초기화되었습니다.`);
  } catch (error) {
    showToast(`계좌 초기화 실패: ${error.message}`);
  }
}

// ---------------------------------------------------------------------------
// 사후 실제 종가 적중률 (T+1 / T+4 / T+7)
// ---------------------------------------------------------------------------
async function loadT1History(name, requestId, currency) {
  const container = $("t1-realized-results");
  const selector = $("forecast-horizon");
  const horizon = selector.value;
  selector.onchange = () => loadT1History(name, requestId, currency);
  container.textContent = `T+${horizon} 실제 종가 확인 중…`;
  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}/t1-history?horizon=${horizon}`);
    if (requestId !== state.requestId || selector.value !== horizon) return;
    const labels = {
      complete: "평가 완료",
      pending: "장 마감 대기",
      awaiting_data: "종가 대기",
      fetch_failed: "조회 실패",
      late: "개장 후 저장(제외)",
      untracked: "목표일 없음",
      invalid_date: "날짜 오류",
    };
    const rows = data.history || [];
    const llmSum = data.llm_summary || null;
    const llmRows = data.llm_history || [];
    const actionLabel = { buy: "매수", sell: "매도", hold: "관망" };

    const llmHtml = llmSum ? `
      <div class="llm-accuracy-card">
        <div class="llm-accuracy-header">
          <strong>🤖 LLM 최종결정자 T+${horizon} 사후 적중률</strong>
          <span>평가 ${llmSum.total_evaluated}건 · 방향성(매수 ${llmSum.buy_count} / 매도 ${llmSum.sell_count}) · 관망 ${llmSum.hold_count}건</span>
        </div>
        <div class="llm-accuracy-kpis">
          <span><small>방향 적중률</small><b>${llmSum.hit_rate_pct == null ? "평가 대기" : `${llmSum.hit_rate_pct.toFixed(1)}% (${llmSum.hits}/${llmSum.directional_count})`}</b></span>
          <span><small>방향 평균 수익률</small><b class="${(llmSum.avg_directional_return_pct || 0) > 0 ? "up" : (llmSum.avg_directional_return_pct || 0) < 0 ? "down" : ""}">${llmSum.avg_directional_return_pct == null ? "—" : `${llmSum.avg_directional_return_pct >= 0 ? "+" : ""}${llmSum.avg_directional_return_pct.toFixed(2)}%`}</b></span>
        </div>
        ${llmRows.length ? `
          <div class="t1-table-scroll">
            <table class="t1-history-table">
              <thead><tr><th>저장 시각</th><th>목표일</th><th>LLM 판단</th><th>기준 종가</th><th>실제 종가</th><th>등락률</th><th>결과</th></tr></thead>
              <tbody>
                ${llmRows.map((r) => `<tr>
                  <td>${escapeHtml(String(r.saved_at || "").slice(5, 16))}</td>
                  <td>${escapeHtml(r.target_date || "—")}</td>
                  <td style="color:${scoreColor(r.score)}"><b>${actionLabel[r.action] || r.action} (${r.score >= 0 ? "+" : ""}${Number(r.score).toFixed(2)})</b></td>
                  <td>${formatPrice(r.reference_close, currency)}</td>
                  <td>${formatPrice(r.actual, currency)}</td>
                  <td class="${(r.actual_return_pct || 0) > 0 ? "up" : (r.actual_return_pct || 0) < 0 ? "down" : ""}">${r.actual_return_pct == null ? "—" : `${r.actual_return_pct >= 0 ? "+" : ""}${r.actual_return_pct.toFixed(2)}%`}</td>
                  <td>${r.decision_correct == null ? (r.action === "hold" && r.status === "complete" ? "관망" : escapeHtml(labels[r.status] || "대기")) : r.decision_correct ? "✅ 적중" : "❌ 불일치"}</td>
                </tr>`).join("")}
              </tbody>
            </table>
          </div>` : '<p class="paper-empty-note">저장된 공식 LLM 판단 이력이 없습니다.</p>'}
      </div>` : "";

    const mlRowsHtml = rows.length
      ? `<div class="t1-table-scroll">
           <table class="t1-history-table">
             <thead><tr><th>기준일</th><th>목표일</th><th>기준 종가</th><th>실제 종가</th><th>LSTM 예측(오차)</th><th>TabPFN 예측(오차)</th><th>상태</th></tr></thead>
             <tbody>
               ${rows.map((r) => {
                 const fmtM = (m) => {
                   if (!m || !isNumber(m.prediction)) return "—";
                   const err = isNumber(m.error_pct) ? ` (${m.error_pct >= 0 ? "+" : ""}${m.error_pct.toFixed(1)}%)` : "";
                   const hit = m.direction_correct === true ? " ✅" : m.direction_correct === false ? " ❌" : "";
                   return `${formatPrice(m.prediction, currency)}${err}${hit}`;
                 };
                 return `<tr>
                   <td>${escapeHtml(r.data_date || "—")}</td>
                   <td>${escapeHtml(r.target_date || "—")}</td>
                   <td>${formatPrice(r.reference_close, currency)}</td>
                   <td>${formatPrice(r.actual, currency)}</td>
                   <td>${fmtM(r.models?.lstm)}</td>
                   <td>${fmtM(r.models?.tabpfn)}</td>
                   <td>${escapeHtml(labels[r.status] || r.status)}</td>
                 </tr>`;
               }).join("")}
             </tbody>
           </table>
         </div>`
      : '<p class="paper-empty-note">평가 가능한 공식 예측 이력이 아직 없습니다.</p>';

    container.innerHTML = `${llmHtml}<div class="llm-accuracy-card"><h4 class="validation-title" style="margin-top:0">ML 모델 T+${horizon} 실제 종가 비교</h4>${mlRowsHtml}</div>`;
  } catch (error) {
    container.textContent = `적중률 조회 실패: ${error.message}`;
  }
}

// ---------------------------------------------------------------------------
// 이벤트 바인딩 & 초기화 (Esc / 바깥 클릭 닫기 포함)
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
  applyColorMode(state.colorMode);

  $("home-button").addEventListener("click", goHome);
  $("back-button").addEventListener("click", goHome);
  $("color-mode-btn")?.addEventListener("click", () => applyColorMode(state.colorMode === "us" ? "kr" : "us"));

  // 모의투자 포트폴리오 토글
  $("open-portfolio-button").addEventListener("click", () => {
    const onDetail = $("detail-page").classList.contains("active");
    if (onDetail) goHome();
    togglePaperExpanded(onDetail ? true : null);
    if (state.paperExpanded) $("paper-dashboard-section")?.scrollIntoView({ behavior: "smooth" });
  });
  $("paper-close-btn")?.addEventListener("click", () => togglePaperExpanded(false));
  $("paper-toggle-history-btn")?.addEventListener("click", () => {
    const wrap = $("paper-trades-wrap");
    wrap.hidden = !wrap.hidden;
    $("paper-toggle-history-btn").textContent = wrap.hidden ? "거래 내역" : "거래 내역 접기";
  });

  // 인앱 초기화 모달
  $("paper-reset-btn")?.addEventListener("click", openResetModal);
  $("reset-modal-close")?.addEventListener("click", closeResetModal);
  $("reset-modal-cancel")?.addEventListener("click", closeResetModal);
  $("reset-modal-confirm")?.addEventListener("click", confirmResetPaperAccount);
  $("reset-modal-backdrop")?.addEventListener("click", (e) => {
    if (e.target === $("reset-modal-backdrop")) closeResetModal();
  });
  document.querySelectorAll("[data-seed]").forEach((btn) => {
    btn.addEventListener("click", () => { $("reset-initial-cash").value = btn.dataset.seed; });
  });

  // 글로벌 분석 큐 팝오버 & 일괄 분석 팝오버 & 예약 드로어
  $("global-job-badge")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("queue-popover").hidden = !$("queue-popover").hidden;
  });
  $("close-queue-popover")?.addEventListener("click", () => { $("queue-popover").hidden = true; });
  $("batch-run-toggle")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("batch-popover").hidden = !$("batch-popover").hidden;
  });
  $("batch-run-confirm")?.addEventListener("click", startBatchWatchlistAnalysis);
  $("open-schedule-button")?.addEventListener("click", () => {
    const drawer = $("schedule-drawer");
    drawer.hidden = !drawer.hidden;
    if (!drawer.hidden) loadSchedule();
  });
  $("schedule-save-btn")?.addEventListener("click", saveSchedule);
  $("macro-refresh-btn")?.addEventListener("click", () => loadMarketOverview(true));

  // 관심종목 & 정렬 & 검색
  $("detail-watchlist-btn")?.addEventListener("click", () => toggleWatchlist());
  $("stocks-sort-select")?.addEventListener("change", (e) => { state.stockSort = e.target.value; renderStocksGrid(); });
  $("stocks-filter-bar").addEventListener("click", (e) => {
    const btn = e.target.closest(".stocks-filter-btn");
    if (btn) setStockGridView(btn.dataset.view);
  });
  $("stock-search-form").addEventListener("submit", (e) => { e.preventDefault(); searchStocks(); });
  $("stock-search-input").addEventListener("input", (e) => {
    if (!e.target.value.trim()) {
      $("stock-search-status").textContent = "";
      clearSearchResults();
    }
  });

  // 상세 탭 · AI 실행 · Q&A · 차트 툴바
  $("ai-run-button").addEventListener("click", startAiAnalysis);
  $("detail-main-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".detail-main-tab");
    if (btn) setDetailTab(btn.dataset.section);
  });
  $("ai-qa-form")?.addEventListener("submit", (e) => { e.preventDefault(); submitAiQuestion(); });
  $("ai-qa-chips")?.addEventListener("click", (e) => {
    const chip = e.target.closest(".ai-qa-chip");
    if (chip?.dataset.q) submitAiQuestion(chip.dataset.q);
  });
  $("interval-bar").addEventListener("click", (e) => {
    const btn = e.target.closest(".interval-btn");
    if (!btn || btn.dataset.interval === state.interval) return;
    state.interval = btn.dataset.interval;
    document.querySelectorAll(".interval-btn").forEach((el) => el.classList.toggle("active", el === btn));
    loadCandles(state.requestId);
  });
  $("toggle-oscillators-btn")?.addEventListener("click", () => {
    state.showOscillators = !state.showOscillators;
    $("oscillators-wrap").hidden = !state.showOscillators;
    $("toggle-oscillators-btn").classList.toggle("active", state.showOscillators);
    if (state.latestCandles.length) renderLiveCharts(state.latestCandles);
  });
  $("chart-overlay-bar")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".overlay-chip");
    if (!btn || btn.id === "toggle-oscillators-btn") return;
    if (btn.dataset.chartType) {
      state.chartType = btn.dataset.chartType;
      document.querySelectorAll("#chart-overlay-bar [data-chart-type]").forEach((el) => {
        el.classList.toggle("active", el.dataset.chartType === state.chartType);
      });
    } else if (btn.dataset.overlay) {
      state.overlays[btn.dataset.overlay] = !state.overlays[btn.dataset.overlay];
      btn.classList.toggle("active", state.overlays[btn.dataset.overlay]);
    }
    if (state.latestCandles.length) renderLiveCharts(state.latestCandles);
  });

  // 빠른 주문 슬라이드오버 드로어
  $("open-quick-trade-btn")?.addEventListener("click", openQuickTradeDrawer);
  $("close-quick-trade-btn")?.addEventListener("click", closeQuickTradeDrawer);
  $("trade-drawer-backdrop")?.addEventListener("click", closeQuickTradeDrawer);
  $("drawer-mode-tabs")?.addEventListener("click", (e) => {
    const tab = e.target.closest(".drawer-mode-tab");
    if (!tab) return;
    const isMarket = tab.dataset.orderTab === "market";
    document.querySelectorAll(".drawer-mode-tab").forEach((el) => el.classList.toggle("active", el === tab));
    $("drawer-market-panel").hidden = !isMarket;
    $("drawer-pending-panel").hidden = isMarket;
  });
  $("paper-buy-btn").addEventListener("click", () => submitPaperOrder("buy"));
  $("paper-sell-btn").addEventListener("click", () => submitPaperOrder("sell"));
  $("pending-submit-btn").addEventListener("click", submitPendingOrder);
  $("paper-order-qty").addEventListener("input", updatePaperEstimate);
  document.querySelectorAll(".paper-quick-btn[data-pct]").forEach((btn) => {
    btn.addEventListener("click", () => applyPaperQuickRatio(btn.dataset.quickMode || "buy", Number(btn.dataset.pct)));
  });

  // 바깥 클릭 & Esc 키로 팝오버/드롭다운/드로어/모달 닫기
  document.addEventListener("click", (e) => {
    if (!$("stock-search-section")?.contains(e.target)) clearSearchResults();
    if (!$("batch-popover")?.hidden && !e.target.closest(".batch-run-wrap")) $("batch-popover").hidden = true;
    if (!$("queue-popover")?.hidden && !e.target.closest(".global-job-wrap")) $("queue-popover").hidden = true;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    clearSearchResults();
    if ($("batch-popover")) $("batch-popover").hidden = true;
    if ($("queue-popover")) $("queue-popover").hidden = true;
    if ($("schedule-drawer")) $("schedule-drawer").hidden = true;
    closeQuickTradeDrawer();
    closeResetModal();
  });

  await Promise.all([loadStatus(), loadStocks(), loadPaperPortfolio(), loadMarketOverview(), loadSchedule(), updateAnalysisJob()]);
  connectLiveStream();
  setInterval(loadStatus, 60000);
  setInterval(() => loadMarketOverview(false), 120000);
});

window.addEventListener("beforeunload", () => {
  state.eventSource?.close();
  clearInterval(state.candleTimer);
  clearInterval(state.analysisTimer);
});
