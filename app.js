const API = "";

const state = {
  stocks: [],
  displayedStocks: [],
  stockGridView: "watchlist",
  stockSort: "default",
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
  latestFundamentals: null,
  priceChart: null,
  volumeChart: null,
  rsiChart: null,
  macdChart: null,
  latestValidation: null,
  paperPortfolio: null,
  eventSource: null,
  candleTimer: null,
  requestId: 0,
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
    if (!state.llmModeInitialized && (data.default_llm_mode === "simple" || data.default_llm_mode === "professional")) {
      state.llmModeInitialized = true;
      if ($("ai-analysis-mode")) $("ai-analysis-mode").value = data.default_llm_mode;
    }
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
  const hasScore = stock.final_score != null;
  const finalScore = !hasScore ? "미분석" : `${Number(stock.final_score) >= 0 ? "+" : ""}${Number(stock.final_score).toFixed(2)}`;
  const aiVerdictText = !hasScore
    ? (stock.llm_status === "failed" ? "분석 실패" : "미분석")
    : `${scoreLabel(stock.final_score)} (${finalScore})`;
  const t1Pred = isNumber(stock.tabpfn_t1) ? Number(stock.tabpfn_t1) : isNumber(stock.lstm_t1) ? Number(stock.lstm_t1) : null;
  const t1Base = isNumber(stock.last_close) && Number(stock.last_close) > 0 ? Number(stock.last_close) : null;
  const t1Pct = t1Pred != null && t1Base != null ? (t1Pred / t1Base - 1) * 100 : null;
  const t1Cls = t1Pct == null ? "flat" : t1Pct > 0 ? "up" : t1Pct < 0 ? "down" : "flat";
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
      <div class="card-metrics card-metrics-3">
        <div class="metric-item">
          <span class="metric-label">AI 판단${stock.llm_status === "partial" ? " · 일부" : ""}</span>
          <strong class="metric-value" style="color:${scoreColor(stock.final_score)}">${escapeHtml(aiVerdictText)}</strong>
        </div>
        <div class="metric-item">
          <span class="metric-label">T+1 예측</span>
          <strong class="metric-value ${t1Cls}">${t1Pct == null ? "—" : `${t1Pct >= 0 ? "+" : ""}${t1Pct.toFixed(2)}%`}</strong>
        </div>
        <div class="metric-item">
          <span class="metric-label">RSI</span>
          <strong class="metric-value" style="color:${rsiColor}">${formatNumber(stock.rsi, 1)}</strong>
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
        <span class="price-source">${isLive ? "실시간" : "분석 종가"}</span>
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

function sortStockList(list) {
  const mode = state.stockSort || "default";
  if (mode === "default") return list;
  const copy = [...list];
  const numVal = (v, fallback) => (isNumber(v) ? Number(v) : fallback);
  if (mode === "pct_desc") {
    copy.sort((a, b) => numVal(b.pct, -1e9) - numVal(a.pct, -1e9));
  } else if (mode === "pct_asc") {
    copy.sort((a, b) => numVal(a.pct, 1e9) - numVal(b.pct, 1e9));
  } else if (mode === "score_desc") {
    copy.sort((a, b) => numVal(b.final_score, -1e9) - numVal(a.final_score, -1e9));
  } else if (mode === "rsi_asc") {
    copy.sort((a, b) => numVal(a.rsi, 1e9) - numVal(b.rsi, 1e9));
  }
  return copy;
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

function updateDetailWatchlistButton() {
  const btn = $("detail-watchlist-btn");
  if (!btn || !state.currentSymbol) return;
  const saved = state.watchlistSymbols.has(state.currentSymbol);
  btn.classList.toggle("active", saved);
  btn.textContent = saved ? "★ 관심종목 등록됨" : "☆ 관심종목 추가";
}

async function toggleWatchlist(stockObj) {
  const sym = (stockObj?.symbol || state.currentSymbol || "").toUpperCase();
  const name = stockObj?.name || state.currentName || sym;
  if (!sym) return;
  const isSaved = state.watchlistSymbols.has(sym);
  try {
    const response = isSaved
      ? await fetch(`${API}/api/watchlist/${encodeURIComponent(sym)}`, { method: "DELETE" })
      : await fetch(`${API}/api/watchlist`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            symbol: sym,
            name,
            currency: stockObj?.currency || state.currency || "USD",
            exchange: stockObj?.exchange || state.currentExchange || "",
          }),
        });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    state.watchlistSymbols = new Set((data.items || []).map((it) => it.symbol));
    updateDetailWatchlistButton();
    showToast(isSaved ? `${name}을(를) 관심종목에서 해제했습니다.` : `${name}을(를) 관심종목에 추가했습니다.`);
    await loadStocks();
  } catch (error) {
    showToast(`관심종목 변경 실패: ${error.message}`);
  }
}

async function loadMarketOverview(force = false) {
  const wrap = $("macro-ticker-items");
  if (!wrap) return;
  try {
    const data = await fetchJson(`${API}/api/market-overview${force ? "?refresh=1" : ""}`);
    const items = data.items || [];
    if (!items.length) {
      wrap.innerHTML = '<span class="macro-loading">시장 거시지표 대기 중</span>';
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
    if ($("macro-updated-at")) {
      $("macro-updated-at").textContent = data.updated_at ? `갱신 ${data.updated_at}` : "";
    }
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
      const last = data.last_run_date ? `최근 실행 ${data.last_run_date} (${data.last_status})` : `상태: ${data.last_status || "대기"}`;
      $("schedule-status").textContent = last;
    }
    $("open-schedule-button")?.classList.toggle("active", Boolean(data.enabled));
  } catch { /* ignore */ }
}

async function saveSchedule() {
  const enabled = Boolean($("schedule-enabled")?.checked);
  const run_time = $("schedule-time")?.value || "16:10";
  const mode = $("schedule-mode")?.value || "simple";
  try {
    const response = await fetch(`${API}/api/schedule`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled, run_time, mode }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    $("open-schedule-button")?.classList.toggle("active", Boolean(data.enabled));
    $("schedule-status").textContent = data.enabled
      ? `✅ 평일 ${data.run_time} (${data.mode === "professional" ? "전문" : "간단"}) 자동 실행 예약됨`
      : "⏸ 자동 실행 꺼짐";
    showToast("예약 자동 분석 설정이 저장되었습니다.");
  } catch (error) {
    showToast(`예약 설정 저장 실패: ${error.message}`);
  }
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
    state.watchlistSymbols = new Set(
      state.stocks.filter((s) => s.in_watchlist).map((s) => s.symbol)
    );
    updateDetailWatchlistButton();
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
          ${stock.tracked ? '<span class="search-result-tracked">분석 종목</span>' : ""}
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
  if (fund.market_cap) {
    items.push(`<div class="fund-pill"><span>시가총액</span><strong>${escapeHtml(formatMarketCap(fund.market_cap, currency))}</strong></div>`);
  }
  if (isNumber(fund.trailing_pe) || isNumber(fund.forward_pe)) {
    const peText = `${isNumber(fund.trailing_pe) ? Number(fund.trailing_pe).toFixed(1) : "—"} / ${isNumber(fund.forward_pe) ? Number(fund.forward_pe).toFixed(1) : "—"}`;
    items.push(`<div class="fund-pill"><span>PER / Fwd PER</span><strong>${peText}</strong></div>`);
  }
  if (isNumber(fund.price_to_book)) {
    items.push(`<div class="fund-pill"><span>PBR</span><strong>${Number(fund.price_to_book).toFixed(2)}x</strong></div>`);
  }
  if (isNumber(fund.dividend_yield_pct)) {
    items.push(`<div class="fund-pill"><span>배당수익률</span><strong>${Number(fund.dividend_yield_pct).toFixed(2)}%</strong></div>`);
  }
  if (isNumber(fund.analyst_target_mean)) {
    items.push(`<div class="fund-pill"><span>애널리스트 목표가</span><strong>${formatPrice(fund.analyst_target_mean, currency)}</strong></div>`);
  }
  if (isNumber(fund.fifty_two_week_low) && isNumber(fund.fifty_two_week_high)) {
    const pos = isNumber(fund.fifty_two_week_pos_pct)
      ? Math.max(0, Math.min(100, Number(fund.fifty_two_week_pos_pct)))
      : 50;
    items.push(`
      <div class="fund-pill fund-range-pill">
        <span>52주 범위 (${pos.toFixed(0)}%)</span>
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
        <span>📅 다음 실적발표</span>
        <strong>${escapeHtml(fund.next_earnings_date)} ${escapeHtml(dText)}${isSoon ? " ⚠️" : ""}</strong>
      </div>`);
  }
  if (!items.length) {
    sec.hidden = true;
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = items.join("");
  sec.hidden = false;
}

async function loadFundamentals(name, symbol, requestId, currency) {
  if (!symbol) return;
  try {
    const data = await fetchJson(
      `${API}/api/stock/${encodeURIComponent(name)}/fundamentals?symbol=${encodeURIComponent(symbol)}`
    );
    if (requestId !== state.requestId) return;
    renderFundamentals(data.fundamentals, currency);
  } catch { /* optional */ }
}

function renderAnalysis(data) {
  const latest = data.latest || {};
  state.latestAnalysis = latest;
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
  if (data.fundamentals) {
    renderFundamentals(data.fundamentals, data.currency);
  }
  renderPredictions(latest, data.currency, data.model_validation);
  if (state.latestCandles.length) {
    renderLiveCharts(state.latestCandles);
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
    Price: "종가 추세 (Price)",
    USD_KRW: "원/달러 환율 (USD/KRW)",
    "SOX Index": "필라델피아 반도체 (SOX)",
    KOSPI: "코스피 지수 (KOSPI)",
    "S&P500": "S&P 500 지수",
    VIX: "공포지수 (VIX)",
    Volume: "거래량 (Volume)",
    RSI: "상대강도지수 (RSI)",
    "Volatility(ATR)": "변동성 (ATR)",
    MACD: "MACD 오실레이터",
  };
  const renderBars = (entries, fillClass = "") => entries
    .map(([key, val]) => {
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
    blocks.push(`
      <div class="xai-block">
        <div class="xai-header">
          <strong>🧠 LSTM T+1 피처 기여도 (Integrated Gradients)</strong>
          <span>최근 30거래일 시퀀스 · ${sorted.length}개 입력 변수 영향력</span>
        </div>
        <div class="xai-bars">${renderBars(sorted)}</div>
      </div>`);
  }
  if (Array.isArray(lstmTi) && lstmTi.length) {
    const lagNote = lstmTopLags.length
      ? `핵심 시점: ${lstmTopLags.slice(0, 3).map((l) => `${l.lag} (${(Number(l.share) * 100).toFixed(1)}%)`).join(" · ")}`
      : "최근 구간 vs 과거 구간 영향력";
    blocks.push(`
      <div class="xai-block">
        <div class="xai-header">
          <strong>⏱️ LSTM T+1 시점별 기여도 (Temporal IG)</strong>
          <span>${escapeHtml(lagNote)}</span>
        </div>
        <div class="xai-bars">${renderBars(lstmTi.map((t) => [t.bucket, t.share]), "xai-fill-time")}</div>
      </div>`);
  }
  if (tabpfnFi && Object.keys(tabpfnFi).length) {
    const sortedTp = Object.entries(tabpfnFi).sort((a, b) => Number(b[1]) - Number(a[1]));
    blocks.push(`
      <div class="xai-block">
        <div class="xai-header">
          <strong>🧩 TabPFN T+1 피처 그룹 기여도 (Permutation Importance)</strong>
          <span>요약 테이블 ${tabpfn.feature_count || "다중"}개 피처 그룹별 OOS 민감도</span>
        </div>
        <div class="xai-bars">${renderBars(sortedTp, "xai-fill-tabpfn")}</div>
      </div>`);
  }

  box.innerHTML = `<div class="xai-grid">${blocks.join("")}</div>`;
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

function setDetailTab(tabName) {
  state.activeDetailTab = tabName;
  document.querySelectorAll("#detail-main-tabs .detail-main-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === tabName);
  });
  const map = { report: "pane-report", chart: "pane-chart", backtest: "pane-backtest", trade: "pane-trade" };
  Object.entries(map).forEach(([key, id]) => {
    const el = $(id);
    if (!el) return;
    el.hidden = key !== tabName;
    el.classList.toggle("active", key === tabName);
  });
  if (tabName === "chart" && state.latestCandles.length) {
    renderLiveCharts(state.latestCandles);
  }
  if (tabName === "backtest" && state.latestValidation) {
    renderEmbeddedOosCharts(state.latestValidation, state.currency);
  }
}

function renderPredictions(latest, currency, validationPayload = {}) {
  state.latestValidation = validationPayload;
  const models = [
    ["LSTM", "lstm", [latest.lstm_t1, latest.lstm_t4, latest.lstm_t7], "lstm-model-row"],
    ["TabPFN", "tabpfn", [latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7], "tabpfn-model-row"],
  ];
  const hasPrices = models.some(([, , values]) => values.some(isNumber));
  const hasValidation = Object.keys(validationPayload.models || {}).length > 0;
  $("prediction-section").hidden = !hasPrices && !hasValidation;
  const base = isNumber(latest.last_close) && Number(latest.last_close) > 0 ? Number(latest.last_close) : null;
  $("prediction-context").textContent = base == null
    ? "확정 일봉 기준 T+1·4·7 거래일 예측"
    : `기준 종가 ${formatPrice(base, currency)} (${latest.data_date || "—"})`;
  $("model-prediction-details").innerHTML = hasPrices ? models.map(([label, modelKey, values, className]) => {
    const m = validationPayload?.models?.[modelKey] || {};
    const intervals = m.prediction_intervals || {};
    const hasWarn = Boolean(m.baseline_warning);
    const badge = Object.keys(m).length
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
        return `<span class="model-prediction-item">
          <small class="pred-horizon-lbl">${hKey} <span class="pred-date-sub">${escapeHtml((latest[["target_t1", "target_t4", "target_t7"][index]] || "").slice(5))}</span></small>
          <b class="pred-price-val">${isNumber(value) ? formatPrice(value, currency) : "—"}</b>
          <span class="prediction-change" style="color:${change == null ? "#8892a4" : change > 0 ? "#00e5a0" : change < 0 ? "#ff4d6d" : "#8892a4"}">${change == null ? "—" : `${change > 0 ? "+" : ""}${change.toFixed(2)}%`}</span>
          ${bandText ? `<small class="prediction-band" title="10~90% 예측 신뢰구간">구간 ${escapeHtml(bandText)}</small>` : ""}
        </span>`;
      }).join("")}
    </div>`;
  }).join("") : '<p class="hero-empty-note">아직 저장된 모델 예측가가 없습니다. 우측 상단 [AI 분석 실행]을 눌러 예측을 시작하세요.</p>';
  renderXaiContribution(validationPayload);
  renderModelValidation(validationPayload, currency);
  if (state.activeDetailTab === "backtest") {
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
    isNumber(value) ? `${formatNumber(value, 1)}%` : "—";
  const formatSignedPercent = (value) => {
    if (!isNumber(value)) return "—";
    const number = Number(value);
    return `${number >= 0 ? "+" : ""}${number.toFixed(1)}%`;
  };
  const foldValue = (summary, metric, isPercent = false) => {
    const value = summary?.[metric];
    if (!value) return "—";
    const mean = isPercent ? formatNumber(value.mean, 1) : formatPrice(value.mean, currency);
    const std = isPercent ? formatNumber(value.std, 1) : formatPrice(value.std, currency);
    return `${mean} ± ${std}${isPercent ? "%" : ""}`;
  };

  container.innerHTML = `
    <h4 class="validation-title">📏 모델 검증 성적 (3-fold Walk-Forward)</h4>
    <div class="validation-grid">
      ${modelEntries.map(([key, label]) => {
        const metrics = models[key] || {};
        const test = metrics.test || {};
        const naive = metrics.naive_baseline || {};
        const comparison = metrics.comparison || {};
        const fold = metrics.fold_summary?.model || {};
        const warning = metrics.baseline_warning;
        const samples = metrics.test_samples ?? ((metrics.folds || []).reduce((sum, item) => sum + (item.samples?.test || 0), 0) || "—");
        return `
          <article class="validation-card ${warning ? "warning" : "passed"}">
            <div class="validation-card-header">
              <strong>${label} <small style="font-weight:500;color:var(--text-secondary)">(${samples}건 검증)</small></strong>
              <span class="val-status-pill ${warning ? "warn" : "ok"}">${warning ? "기준 미달 주의" : "기준 통과"}</span>
            </div>
            <div class="validation-metrics">
              <span><small>평균 MAE</small><b>${formatPrice(test.mae, currency)}</b></span>
              <span><small>naive 대비 개선</small><b class="${(comparison.mae_improvement_pct || 0) > 0 ? "up" : "down"}">${formatSignedPercent(comparison.mae_improvement_pct)}</b></span>
              <span><small>방향 정확도</small><b>${formatPercent(test.direction_accuracy)}</b></span>
            </div>
            <table class="val-horizon-table">
              <thead><tr><th>기간</th><th>MAE</th><th>naive MAE</th><th>방향 정확도</th><th>판정</th></tr></thead>
              <tbody>
                ${["T+1", "T+4", "T+7"].map((horizon) => {
                  const res = test.by_horizon?.[horizon] || {};
                  const base = naive.by_horizon?.[horizon] || {};
                  const ok = isNumber(res.mae) && isNumber(base.mae) && Number(res.mae) < Number(base.mae);
                  return `<tr>
                    <td><b>${horizon}</b></td>
                    <td>${formatPrice(res.mae, currency)}</td>
                    <td>${formatPrice(base.mae, currency)}</td>
                    <td>${formatPercent(res.direction_accuracy)}</td>
                    <td class="${ok ? "up" : "down"}">${ok ? "개선" : "미달"}</td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
            <details class="val-details-fold">
              <summary>상세 지표 (RMSE · MAPE · 3-fold 편차)</summary>
              <div class="fold-summary">
                <span>RMSE ${formatPrice(test.rmse, currency)}</span>
                <span>MAPE ${formatPercent(test.mape)}</span>
                <span>3-fold MAE ${foldValue(fold, "mae")}</span>
                <span>3-fold 방향 ${foldValue(fold, "direction_accuracy", true)}</span>
              </div>
            </details>
          </article>`;
      }).join("")}
    </div>
    ${(() => {
      const bt = models.lstm?.strategy_backtest || models.tabpfn?.strategy_backtest;
      if (!bt || !bt.strategies) return "";
      return `
        <details class="validation-card shared-backtest-card val-details-fold">
          <summary><strong>OOS 전략 백테스트 요약 (${escapeHtml(bt.start)} ~ ${escapeHtml(bt.end)} · 비용 차감)</strong> — 상세 차트는 '백테스트 · 적중률' 탭</summary>
          <div class="fold-summary" style="margin-top:10px">
            ${Object.entries(bt.strategies).map(([name, result]) => `<span><b>${escapeHtml(name)}</b>: 수익률 ${formatSignedPercent(result.return_pct)} · Sharpe ${formatNumber(result.sharpe, 2)} · MDD ${formatPercent(result.mdd_pct)} · 주문 ${result.orders}회</span>`).join("")}
          </div>
        </details>`;
    })()}`;
}

function resetDetail() {
  $("analysis-section").hidden = false;
  $("prediction-section").hidden = false;
  $("fundamentals-section").hidden = true;
  $("fundamentals-strip").innerHTML = "";
  $("analysis-kpis").innerHTML = Array.from({ length: 6 }, () =>
    '<div class="kpi-card"><div class="skeleton kpi-skeleton"></div></div>'
  ).join("");
  $("live-kpis").innerHTML = "";
  $("prediction-context").textContent = "불러오는 중…";
  $("hero-verdict-body").innerHTML = '<p class="hero-empty-note">저장된 AI 분석 결과를 불러오는 중...</p>';
  $("ai-panel-content").innerHTML = '<div class="ai-loading"><span class="spinner"></span><span>AI 분석 리포트 불러오는 중...</span></div>';
  $("ai-qa-section").hidden = true;
  $("t1-realized-results").innerHTML = "";
  $("model-prediction-details").innerHTML = "";
  $("model-validation-results").innerHTML = "";
  $("xai-contribution-box").hidden = true;
  $("xai-contribution-box").innerHTML = "";
  $("oos-embedded-charts").innerHTML = "";
  $("analysis-message").textContent = "";
  $("analysis-close").textContent = "";
  $("paper-order-status").textContent = "";
  $("ai-qa-messages").innerHTML = "";
  state.latestValidation = null;
  state.latestAnalysis = null;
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
    if (!data.fundamentals) {
      loadFundamentals(name, state.currentSymbol, requestId, state.currency);
    }
    loadT1History(name, requestId, data.currency);
  } catch {
    if (requestId !== state.requestId) return;
    $("analysis-section").hidden = true;
    $("prediction-section").hidden = true;
    $("detail-trend").textContent = "🔎 분석 가능";
    $("analysis-close").textContent = "저장된 분석 없음 · 우측 상단 [AI 분석 실행]으로 시작";
    $("prediction-context").textContent = "";
    $("model-prediction-details").innerHTML = '<p class="hero-empty-note">아직 예측 데이터가 없습니다. 우측 상단에서 [AI 분석 실행]을 눌러주세요.</p>';
    loadFundamentals(name, state.currentSymbol, requestId, state.currency);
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
  $("ai-run-controls").hidden = !state.currentSymbol;
  updateDetailWatchlistButton();
  updateDetailQuote(stock);

  updateAnalysisJob();
  loadCandles(requestId);
  refreshDetailAnalysis(stock.name, requestId);
  loadAiReport(stock.name, requestId);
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
    state.latestCandles = candles;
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
  state.volumeChart?.destroy();
  state.rsiChart?.destroy();
  state.macdChart?.destroy();
  state.macdChart = null;
  state.volumeChart = null;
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
  const isCandle = state.chartType === "candle";
  const ov = state.overlays;
  const latest = state.latestAnalysis || {};
  const valModels = state.latestValidation?.models || {};

  // 1일봉 + AI 예측 오버레이 활성화 시 X축 우측에 T+1/T+4/T+7 목표일을 연장합니다.
  const hasPredOverlay = Boolean(
    ov.pred && state.interval === "1d" &&
    (isNumber(latest.lstm_t1) || isNumber(latest.tabpfn_t1))
  );
  const futureLabels = hasPredOverlay
    ? [
        latest.target_t1 ? `T+1 (${latest.target_t1.slice(5)})` : "T+1",
        latest.target_t4 ? `T+4 (${latest.target_t4.slice(5)})` : "T+4",
        latest.target_t7 ? `T+7 (${latest.target_t7.slice(5)})` : "T+7",
      ]
    : [];
  const padFuture = (arr) => (futureLabels.length ? [...arr, ...futureLabels.map(() => null)] : arr);
  const labels = [...candles.map((c) => c.t), ...futureLabels];
  const values = (key) => padFuture(candles.map((c) => c[key]));
  const lastIdx = candles.length - 1;
  const anchorPrice = candles[lastIdx]?.c ?? latest.last_close;

  // 지지·저항·평단가 수평선 정보 수집
  const hLines = [];
  if (ov.sr) {
    if (isNumber(latest.resistance) && Number(latest.resistance) > 0) {
      hLines.push({ y: Number(latest.resistance), label: "저항", color: "rgba(255,77,109,.82)", dash: [4, 4] });
    }
    if (isNumber(latest.support) && Number(latest.support) > 0) {
      hLines.push({ y: Number(latest.support), label: "지지", color: "rgba(0,229,160,.82)", dash: [4, 4] });
    }
  }
  if (ov.avg && state.paperPortfolio?.positions?.length) {
    const pos = state.paperPortfolio.positions.find((p) => p.symbol === state.currentSymbol);
    if (pos && isNumber(pos.avg_price) && Number(pos.avg_price) > 0) {
      hLines.push({ y: Number(pos.avg_price), label: "내 평단", color: "#f5c518", dash: [6, 3] });
    }
  }

  const priceDatasets = [];
  if (ov.bb) {
    priceDatasets.push(
      { label: "BB 상단", data: values("bb_up"), borderColor: CHART_COLORS.upper, borderWidth: 1, pointRadius: 0, fill: "+1", backgroundColor: "rgba(157,111,255,.05)", tension: 0.25, spanGaps: true },
      { label: "BB 하단", data: values("bb_low"), borderColor: CHART_COLORS.lower, borderWidth: 1, pointRadius: 0, fill: false, tension: 0.25, spanGaps: true }
    );
  }
  if (ov.ma) {
    priceDatasets.push(
      { label: "MA60", data: values("ma60"), borderColor: CHART_COLORS.ma60, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true },
      { label: "MA20", data: values("ma20"), borderColor: CHART_COLORS.ma20, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true },
      { label: "MA5", data: values("ma5"), borderColor: CHART_COLORS.ma5, borderWidth: 1.2, pointRadius: 0, tension: 0.25, spanGaps: true }
    );
  }

  const priceContext = $("live-price-chart").getContext("2d");
  const gradient = priceContext.createLinearGradient(0, 0, 0, 360);
  gradient.addColorStop(0, "rgba(79,142,247,.22)");
  gradient.addColorStop(1, "rgba(79,142,247,0)");

  priceDatasets.push({
    label: isCandle ? "OHLC (종가)" : "종가",
    data: values("c"),
    borderColor: isCandle ? "rgba(79,142,247,0)" : CHART_COLORS.price,
    backgroundColor: isCandle ? "transparent" : gradient,
    borderWidth: isCandle ? 0 : 2,
    pointRadius: 0,
    fill: !isCandle,
    tension: 0.25,
    spanGaps: true,
  });

  // AI 예측(T+1/T+4/T+7) 및 10~90% 신뢰구간 밴드 오버레이
  if (hasPredOverlay && isNumber(anchorPrice)) {
    const buildPredSeries = (vals) => {
      const arr = Array(labels.length).fill(null);
      arr[lastIdx] = Number(anchorPrice);
      vals.forEach((v, idx) => {
        if (isNumber(v)) arr[lastIdx + 1 + idx] = Number(v);
      });
      return arr;
    };
    const tpIv = valModels.tabpfn?.prediction_intervals;
    const lstmIv = valModels.lstm?.prediction_intervals;
    const bandSource = tpIv || lstmIv;
    if (bandSource) {
      const highs = ["T+1", "T+4", "T+7"].map((k) => bandSource[k]?.high);
      const lows = ["T+1", "T+4", "T+7"].map((k) => bandSource[k]?.low);
      if (highs.some(isNumber) && lows.some(isNumber)) {
        priceDatasets.push(
          { label: "예측 90% 상단", data: buildPredSeries(highs), borderColor: "rgba(0,212,255,.35)", borderDash: [3, 3], borderWidth: 1, pointRadius: 0, fill: "+1", backgroundColor: "rgba(0,212,255,.12)", tension: 0.15 },
          { label: "예측 10% 하단", data: buildPredSeries(lows), borderColor: "rgba(0,212,255,.35)", borderDash: [3, 3], borderWidth: 1, pointRadius: 0, fill: false, tension: 0.15 }
        );
      }
    }
    if (isNumber(latest.lstm_t1)) {
      priceDatasets.push({
        label: "LSTM 예측",
        data: buildPredSeries([latest.lstm_t1, latest.lstm_t4, latest.lstm_t7]),
        borderColor: "#00d4ff",
        borderDash: [5, 3],
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: "#00d4ff",
        tension: 0.15,
      });
    }
    if (isNumber(latest.tabpfn_t1)) {
      priceDatasets.push({
        label: "TabPFN 예측",
        data: buildPredSeries([latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7]),
        borderColor: "#c084fc",
        borderDash: [4, 4],
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: "#c084fc",
        tension: 0.15,
      });
    }
  }

  // Y축 범위가 캔들 고/저가 + 수평선까지 여유 있게 포함되도록 계산
  let yMin = Infinity;
  let yMax = -Infinity;
  candles.forEach((c) => {
    if (isNumber(c.l)) yMin = Math.min(yMin, Number(c.l));
    if (isNumber(c.h)) yMax = Math.max(yMax, Number(c.h));
    if (ov.bb && isNumber(c.bb_low)) yMin = Math.min(yMin, Number(c.bb_low));
    if (ov.bb && isNumber(c.bb_up)) yMax = Math.max(yMax, Number(c.bb_up));
  });
  hLines.forEach((line) => {
    if (line.y >= yMin * 0.7 && line.y <= yMax * 1.3) {
      yMin = Math.min(yMin, line.y);
      yMax = Math.max(yMax, line.y);
    }
  });
  if (hasPredOverlay) {
    [latest.lstm_t1, latest.lstm_t4, latest.lstm_t7, latest.tabpfn_t1, latest.tabpfn_t4, latest.tabpfn_t7].forEach((v) => {
      if (isNumber(v)) {
        yMin = Math.min(yMin, Number(v));
        yMax = Math.max(yMax, Number(v));
      }
    });
  }
  const yPad = Number.isFinite(yMin) && Number.isFinite(yMax) && yMax > yMin ? (yMax - yMin) * 0.06 : 0;

  const candlestickPlugin = {
    id: "candlestickDrawer",
    afterDatasetsDraw(chart) {
      if (!isCandle) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea) return;
      const xScale = scales.x;
      const yScale = scales.y;
      const stepPx = candles.length > 1
        ? Math.abs(xScale.getPixelForValue(1) - xScale.getPixelForValue(0))
        : 10;
      const bodyW = Math.max(2, Math.min(12, stepPx * 0.66));
      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();
      candles.forEach((c, i) => {
        if (!isNumber(c.o) || !isNumber(c.h) || !isNumber(c.l) || !isNumber(c.c)) return;
        const x = xScale.getPixelForValue(i);
        const yO = yScale.getPixelForValue(c.o);
        const yC = yScale.getPixelForValue(c.c);
        const yH = yScale.getPixelForValue(c.h);
        const yL = yScale.getPixelForValue(c.l);
        const isUp = c.c >= c.o;
        const color = isUp ? "#00e5a0" : "#ff4d6d";
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(x, yH);
        ctx.lineTo(x, yL);
        ctx.stroke();
        const top = Math.min(yO, yC);
        const height = Math.max(1.5, Math.abs(yC - yO));
        ctx.fillRect(x - bodyW / 2, top, bodyW, height);
      });
      ctx.restore();
    },
  };

  const priceOverlayLinesPlugin = {
    id: "priceOverlayLines",
    afterDatasetsDraw(chart) {
      if (!hLines.length) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea) return;
      const yScale = scales.y;
      ctx.save();
      ctx.font = "600 10px Inter, sans-serif";
      hLines.forEach((line) => {
        const yPx = yScale.getPixelForValue(line.y);
        if (yPx < chartArea.top || yPx > chartArea.bottom) return;
        ctx.strokeStyle = line.color;
        ctx.lineWidth = 1.2;
        ctx.setLineDash(line.dash);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, yPx);
        ctx.lineTo(chartArea.right, yPx);
        ctx.stroke();
        ctx.setLineDash([]);
        const tag = `${line.label} ${formatPrice(line.y)}`;
        const w = ctx.measureText(tag).width + 10;
        const boxX = chartArea.left + 8;
        const boxY = Math.max(chartArea.top + 2, yPx - 16);
        ctx.fillStyle = "rgba(8,13,26,0.86)";
        ctx.fillRect(boxX, boxY, w, 15);
        ctx.fillStyle = line.color;
        ctx.fillText(tag, boxX + 5, boxY + 11);
      });
      ctx.restore();
    },
  };

  if ($("price-panel-label")) {
    $("price-panel-label").textContent = `${isCandle ? "CANDLE" : "LINE"}${ov.ma ? " · MA" : ""}${ov.bb ? " · BB" : ""}${ov.sr ? " · 지지/저항" : ""}${ov.pred && hasPredOverlay ? " · AI 예측·구간" : ""}`;
  }

  state.priceChart = new Chart(priceContext, {
    type: "line",
    data: { labels, datasets: priceDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 180 },
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { color: CHART_COLORS.tick, boxWidth: 11, font: { size: 10 } } },
        tooltip: {
          backgroundColor: "rgba(8,13,26,.96)",
          callbacks: {
            afterTitle: (items) => {
              const idx = items[0]?.dataIndex;
              if (idx == null || idx >= candles.length) return "";
              const c = candles[idx];
              return `시 ${formatPrice(c.o)} · 고 ${formatPrice(c.h)} · 저 ${formatPrice(c.l)} · 종 ${formatPrice(c.c)} · 거래량 ${formatVolume(c.v)}`;
            },
            label: (context) => {
              if (isCandle && context.dataset.label === "OHLC (종가)") return null;
              return ` ${context.dataset.label}: ${formatPrice(context.parsed.y)}`;
            },
          },
        },
      },
      scales: {
        x: { grid: { color: CHART_COLORS.grid }, ticks: { color: CHART_COLORS.tick, maxTicksLimit: 9, maxRotation: 0 } },
        y: {
          position: "right",
          suggestedMin: Number.isFinite(yMin) ? yMin - yPad : undefined,
          suggestedMax: Number.isFinite(yMax) ? yMax + yPad : undefined,
          grid: { color: CHART_COLORS.grid },
          ticks: { color: CHART_COLORS.tick, callback: (value) => formatPrice(value) },
        },
      },
    },
    plugins: [candlestickPlugin, priceOverlayLinesPlugin],
  });

  // 거래량(Volume) 서브패널
  const volCanvas = $("live-volume-chart");
  if (volCanvas) {
    const volColors = padFuture(candles.map((c) => (
      isNumber(c.o) && isNumber(c.c) && c.c >= c.o
        ? "rgba(0,229,160,.55)"
        : "rgba(255,77,109,.55)"
    )));
    state.volumeChart = new Chart(volCanvas.getContext("2d"), {
      type: "bar",
      data: {
        labels,
        datasets: [{ label: "거래량", data: values("v"), backgroundColor: volColors, borderWidth: 0 }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(8,13,26,.96)",
            callbacks: { label: (ctx) => ` 거래량: ${formatVolume(ctx.parsed.y)}` },
          },
        },
        scales: {
          x: { display: false },
          y: {
            position: "right",
            grid: { color: CHART_COLORS.grid },
            ticks: { color: CHART_COLORS.tick, maxTicksLimit: 3, callback: (v) => formatVolume(v) },
          },
        },
      },
    });
  }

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

function renderAnalysisProgress(job) {
  const banner = $("ai-progress-banner");
  const wrap = $("ai-progress-wrap");
  const fill = $("ai-progress-bar-fill");
  const stepsEl = $("ai-progress-steps");
  if (!wrap || !fill || !stepsEl) return;
  const steps = Array.isArray(job.steps) && job.steps.length
    ? job.steps
    : ["주가·거시 데이터", "뉴스·펀더멘털", "LSTM·XAI", "TabPFN·XAI", "주식전문가", "뉴스전문가", "최종결정자"];
  const total = job.total_steps || steps.length;
  const idx = Number(job.step_index || 0);
  const running = job.status === "running";
  const relevant = running || (job.name && job.name === state.currentName && job.status !== "idle");
  if (banner) banner.hidden = !relevant;
  const showBar = running || ((job.status === "complete" || job.status === "partial") && idx > 0 && relevant);
  wrap.hidden = !showBar;
  if (!showBar) return;
  const pct = running
    ? Math.min(96, Math.max(6, Math.round((idx / total) * 100)))
    : 100;
  fill.style.width = `${pct}%`;
  stepsEl.innerHTML = steps.map((label, i) => {
    const stepNum = i + 1;
    const cls = (!running || stepNum < idx)
      ? "done"
      : stepNum === idx ? "active" : "pending";
    return `<span class="ai-step-pill ${cls}">${stepNum}. ${escapeHtml(label)}</span>`;
  }).join("");
}

async function updateAnalysisJob() {
  try {
    const job = await fetchJson(`${API}/api/analysis-job`);
    const running = job.status === "running";
    $("ai-run-button").disabled = running;
    renderAnalysisProgress(job);
    $("ai-run-status").textContent = running
    ? `⏳ ${job.name} ${job.mode === "professional" ? "전문" : "간단"} 분석 중 (${job.step_index || 0}/${job.total_steps || 7}) · ${job.step_label || job.message}`
    : job.status === "failed" ? `❌ 분석 실패 · ${job.message}`
    : job.status === "complete" ? `✅ ${job.name} 분석 완료`
    : job.status === "partial" ? `⚠️ ${job.name} 일부 분석 실패 · 결과 확인 필요`
    : "";
    if (running && !state.analysisTimer) {
      state.analysisTimer = setInterval(updateAnalysisJob, 2500);
    } else if (!running && state.analysisTimer) {
      clearInterval(state.analysisTimer);
      state.analysisTimer = null;
      if ((job.status === "complete" || job.status === "partial") && state.currentName === job.name) {
        await Promise.all([
          refreshDetailAnalysis(job.name, state.requestId),
          loadAiReport(job.name, state.requestId),
          loadStocks(),
        ]);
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
  if ($("ai-progress-banner")) $("ai-progress-banner").hidden = false;
  $("ai-run-status").textContent = `⏳ ${name}(${symbol}) 분석 시작 요청 중...`;
  try {
    const response = await fetch(`${API}/api/analysis-job`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, symbol, mode }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    await updateAnalysisJob();
  } catch (error) {
    $("ai-run-status").textContent = `❌ 분석 시작 실패: ${error.message}`;
    $("ai-run-button").disabled = false;
  }
}

function parseOpinionSections(text) {
  const raw = String(text || "").trim();
  if (!raw) return [];
  const tagMap = {
    "요약": "summary",
    "근거": "evidence",
    "위험·한계": "risks",
    "판단": "judgment",
    "판단 구분": "action",
    "근거 기사": "sources",
  };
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

function renderStructuredOpinionHtml(text) {
  const sections = parseOpinionSections(text).filter((s) => s.kind !== "action");
  if (!sections.length) return `<p class="opinion-plain">${escapeHtml(text || "의견 없음")}</p>`;
  return `<div class="opinion-sections">${sections.map((s) => `
    <div class="opinion-sec opinion-sec-${s.kind}">
      <span class="opinion-tag">${escapeHtml(s.label)}</span>
      <p>${escapeHtml(s.body)}</p>
    </div>`).join("")}</div>`;
}

function renderHeroVerdict(data) {
  const body = $("hero-verdict-body");
  if (!body) return;
  const final = data?.final;
  if (!final) {
    body.innerHTML = '<p class="hero-empty-note">저장된 AI 분석 결과가 없습니다. 우측 상단 <b>[⚡ AI 분석 실행]</b> 버튼을 눌러 분석을 시작해 보세요.</p>';
    return;
  }
  const sections = parseOpinionSections(final.opinion);
  const summarySec = sections.find((s) => s.kind === "summary");
  const judgmentSec = sections.find((s) => s.kind === "judgment");
  const riskSec = sections.find((s) => s.kind === "risks");
  const color = scoreColor(final.score);
  const scoreText = final.score == null ? "—" : `${Number(final.score) >= 0 ? "+" : ""}${Number(final.score).toFixed(2)}`;
  const statusBadge = data.status === "partial"
    ? '<span class="hero-status-warn">⚠️ 일부 전문가 실패</span>'
    : data.status === "failed"
    ? '<span class="hero-status-warn">❌ 분석 실패</span>'
    : '<span class="hero-status-ok">정상 종합</span>';

  body.innerHTML = `
    <div class="hero-verdict-top">
      <div class="hero-signal-pill" style="border-color:${color};color:${color}">
        <span class="hero-signal-label">${escapeHtml(scoreLabel(final.score))}</span>
        <strong class="hero-signal-score">${scoreText}</strong>
      </div>
      <div class="hero-meta-right">
        ${statusBadge}
        <span class="hero-time">${escapeHtml((final.timestamp || "").slice(0, 16))}</span>
      </div>
    </div>
    <p class="hero-summary-text">${escapeHtml(summarySec?.body || final.opinion || "요약 없음")}</p>
    ${judgmentSec ? `<p class="hero-sub-line"><b>판단 이유</b> ${escapeHtml(judgmentSec.body)}</p>` : ""}
    ${riskSec ? `<p class="hero-sub-line hero-risk-line"><b>핵심 리스크</b> ${escapeHtml(riskSec.body)}</p>` : ""}`;
}

async function loadAiReport(name, requestId = state.requestId) {
  const content = $("ai-panel-content");
  if (!name || !content) return;
  content.innerHTML = '<div class="ai-loading"><span class="spinner"></span><span>AI 전문가 리포트 불러오는 중...</span></div>';

  try {
    const data = await fetchJson(`${API}/api/stock/${encodeURIComponent(name)}/ai`);
    if (requestId !== state.requestId || name !== state.currentName) return;
    renderHeroVerdict(data);

    const order = ["최종결정자", "주식전문가", "뉴스기업전문가"];
    const personas = order.map((role) => data.personas.find((item) => item.persona === role)).filter(Boolean);
    const cards = personas.map((persona) => {
      const isFinal = persona.persona === "최종결정자";
      const scoreVal = persona.score == null ? "—" : `${Number(persona.score) >= 0 ? "+" : ""}${Number(persona.score).toFixed(2)}`;
      return `
        <article class="persona-card ${isFinal ? "persona-card-final" : ""}">
          <div class="persona-header">
            <span class="persona-name"><span class="persona-icon">${personaIcon(persona.persona)}</span>${escapeHtml(persona.persona)}</span>
            <span class="persona-score-wrap" title="전문가 의견 점수 (-1 ~ +1)">
              <strong class="persona-score" style="color:${scoreColor(persona.score)}">${scoreVal}</strong>
              <span class="persona-signal" style="color:${scoreColor(persona.score)}">${escapeHtml(persona.signal)}</span>
            </span>
          </div>
          <div class="persona-opinion-structured">${renderStructuredOpinionHtml(persona.opinion)}</div>
        </article>`;
    }).join("");

    const sources = (data.news_sources || []).map((source) => {
      let link = "";
      try {
        const url = new URL(source.url);
        if (["http:", "https:"].includes(url.protocol)) {
          link = `<a class="source-link" href="${escapeHtml(url.href)}" target="_blank" rel="noopener noreferrer">원문 ↗</a>`;
        }
      } catch { /* ignore */ }
      return `<div class="source-item">
        <span class="source-id-chip">${escapeHtml(source.id)}</span>
        <span class="source-body">
          <strong>${escapeHtml(source.title || "")}</strong>
          <small>${escapeHtml(source.source || "미확인")} · ${escapeHtml(source.published || "날짜 미확인")}</small>
        </span>
        ${link}
      </div>`;
    }).join("");

    content.innerHTML =
      `<div class="ai-personas-grid">${cards}</div>` +
      (sources ? `<section class="sources-card"><h4>📰 참고 뉴스 출처 (${data.news_sources.length}건)</h4><div class="sources-list">${sources}</div></section>` : "");
    if ($("ai-qa-section")) $("ai-qa-section").hidden = false;
  } catch (error) {
    if (requestId !== state.requestId) return;
    renderHeroVerdict(null);
    content.innerHTML = `
      <div class="empty-state card-surface">
        <h3>아직 AI 분석 리포트가 없습니다</h3>
        <p>${escapeHtml(error.message)}</p>
      </div>`;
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
  pendingBubble.className = "ai-qa-msg assistant pending";
  pendingBubble.innerHTML = `<b>AI 답변 (${mode === "professional" ? "전문" : "간단"})</b><p>분석 스냅샷을 검토하는 중...</p>`;
  messages.appendChild(pendingBubble);
  messages.scrollTop = messages.scrollHeight;

  try {
    const response = await fetch(`${API}/api/stock/${encodeURIComponent(state.currentName)}/ai/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, mode }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    pendingBubble.classList.remove("pending");
    pendingBubble.innerHTML = `<b>AI 답변 · ${escapeHtml(data.model || mode)} (${escapeHtml(data.timestamp || "")})</b><p>${escapeHtml(data.answer).replaceAll("\n", "<br>")}</p>`;
  } catch (error) {
    pendingBubble.classList.remove("pending");
    pendingBubble.classList.add("error");
    pendingBubble.innerHTML = `<b>응답 실패</b><p>${escapeHtml(error.message)}</p>`;
  } finally {
    if (submitBtn) submitBtn.disabled = false;
    messages.scrollTop = messages.scrollHeight;
  }
}

function goHome() {
  state.requestId += 1;
  state.currentName = null;
  state.currentSymbol = null;
  state.currentExchange = "";
  state.currentPrice = null;
  clearInterval(state.candleTimer);
  clearInterval(state.analysisTimer);
  state.analysisTimer = null;
  destroyCharts();
  destroyOosCharts();
  showPage("main-page");
  loadPaperPortfolio();
}

function togglePaperExpanded(forceOpen = null) {
  state.paperExpanded = forceOpen === null ? !state.paperExpanded : Boolean(forceOpen);
  const sec = $("paper-dashboard-section");
  const btn = $("paper-expand-btn");
  if (sec) sec.hidden = !state.paperExpanded;
  if (btn) btn.textContent = state.paperExpanded ? "포트폴리오 접기 ▴" : "포트폴리오 펼치기 ▾";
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
  const compactEl = $("paper-compact-info");
  if (compactEl) {
    const posCount = (data.positions || []).length;
    compactEl.innerHTML = `
      <span>💼 <b>모의투자</b></span>
      <span>총자산 <b>${formatKrw(data.total_equity)}</b></span>
      <span class="${pnlClass}"><b>${data.total_return_pct > 0 ? "+" : ""}${formatNumber(data.total_return_pct)}%</b> (${formatSignedKrw(data.total_pnl)})</span>
      <span class="compact-muted">보유 ${posCount}종목 · 현금 ${formatKrw(data.cash)}</span>`;
  }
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
    if (state.latestCandles.length && state.overlays.avg) {
      renderLiveCharts(state.latestCandles);
    }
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
    togglePaperExpanded(true);
    $("paper-dashboard-section")?.scrollIntoView({ behavior: "smooth" });
  });
  $("paper-expand-btn")?.addEventListener("click", () => togglePaperExpanded());
  $("open-schedule-button")?.addEventListener("click", () => {
    const drawer = $("schedule-drawer");
    if (!drawer) return;
    drawer.hidden = !drawer.hidden;
    if (!drawer.hidden) loadSchedule();
  });
  $("schedule-save-btn")?.addEventListener("click", saveSchedule);
  $("macro-refresh-btn")?.addEventListener("click", () => loadMarketOverview(true));
  $("detail-watchlist-btn")?.addEventListener("click", () => toggleWatchlist());
  $("stocks-sort-select")?.addEventListener("change", (event) => {
    state.stockSort = event.target.value;
    renderStocksGrid();
  });
  $("toggle-oscillators-btn")?.addEventListener("click", () => {
    state.showOscillators = !state.showOscillators;
    const wrap = $("oscillators-wrap");
    const btn = $("toggle-oscillators-btn");
    if (wrap) wrap.hidden = !state.showOscillators;
    if (btn) {
      btn.classList.toggle("active", state.showOscillators);
      btn.textContent = state.showOscillators ? "RSI · MACD 접기" : "RSI · MACD 펼치기";
    }
    if (state.showOscillators && state.latestCandles.length) {
      renderLiveCharts(state.latestCandles);
    }
  });
  $("chart-overlay-bar")?.addEventListener("click", (event) => {
    const btn = event.target.closest(".overlay-chip");
    if (!btn || btn.id === "toggle-oscillators-btn") return;
    if (btn.dataset.chartType) {
      state.chartType = btn.dataset.chartType;
      document.querySelectorAll("#chart-overlay-bar [data-chart-type]").forEach((el) => {
        el.classList.toggle("active", el.dataset.chartType === state.chartType);
      });
    } else if (btn.dataset.overlay) {
      const key = btn.dataset.overlay;
      state.overlays[key] = !state.overlays[key];
      btn.classList.toggle("active", state.overlays[key]);
    }
    if (state.latestCandles.length) renderLiveCharts(state.latestCandles);
  });
  $("ai-qa-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    submitAiQuestion();
  });
  $("ai-qa-chips")?.addEventListener("click", (event) => {
    const chip = event.target.closest(".ai-qa-chip");
    if (chip?.dataset.q) submitAiQuestion(chip.dataset.q);
  });
  $("ai-run-button").addEventListener("click", startAiAnalysis);
  $("detail-main-tabs")?.addEventListener("click", (event) => {
    const button = event.target.closest(".detail-main-tab");
    if (!button) return;
    setDetailTab(button.dataset.section);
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

  await Promise.all([loadStatus(), loadStocks(), loadPaperPortfolio(), loadMarketOverview(), loadSchedule()]);
  connectLiveStream();
  setInterval(loadStatus, 60000);
  setInterval(() => loadMarketOverview(false), 120000);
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
    const llmSum = data.llm_summary || null;
    const llmRows = data.llm_history || [];
    const actionLabel = { buy: "매수", sell: "매도", hold: "관망" };
    const llmSectionHtml = llmSum ? `
      <div class="llm-accuracy-card">
        <div class="llm-accuracy-header">
          <strong>🤖 LLM 최종결정자 T+${horizon} 판단 사후 적중률</strong>
          <span>평가 완료 ${llmSum.total_evaluated}건 · 방향성(매수 ${llmSum.buy_count} / 매도 ${llmSum.sell_count}) ${llmSum.directional_count}건 · 관망 ${llmSum.hold_count}건</span>
        </div>
        <div class="llm-accuracy-kpis">
          <span><small>방향성 적중률</small><b>${llmSum.hit_rate_pct == null ? "평가 대기" : `${llmSum.hit_rate_pct.toFixed(1)}% (${llmSum.hits}/${llmSum.directional_count})`}</b></span>
          <span><small>방향 평균 수익률</small><b class="${(llmSum.avg_directional_return_pct || 0) > 0 ? "up" : (llmSum.avg_directional_return_pct || 0) < 0 ? "down" : ""}">${llmSum.avg_directional_return_pct == null ? "—" : `${llmSum.avg_directional_return_pct >= 0 ? "+" : ""}${llmSum.avg_directional_return_pct.toFixed(2)}%`}</b></span>
        </div>
        ${llmRows.length ? `
          <div class="t1-table-scroll">
            <table class="t1-history-table">
              <thead><tr><th>저장 시각</th><th>목표일</th><th>LLM 판단 (점수)</th><th>기준 종가</th><th>실제 종가</th><th>실제 등락률</th><th>적중 여부</th></tr></thead>
              <tbody>
                ${llmRows.map((r) => `
                  <tr>
                    <td>${escapeHtml(r.saved_at)}</td>
                    <td>${escapeHtml(r.target_date || "—")}</td>
                    <td style="color:${scoreColor(r.score)}"><b>${actionLabel[r.action] || r.action} (${r.score >= 0 ? "+" : ""}${Number(r.score).toFixed(2)})</b></td>
                    <td>${formatPrice(r.reference_close, currency)}</td>
                    <td>${formatPrice(r.actual, currency)}</td>
                    <td class="${(r.actual_return_pct || 0) > 0 ? "up" : (r.actual_return_pct || 0) < 0 ? "down" : ""}">${r.actual_return_pct == null ? "—" : `${r.actual_return_pct >= 0 ? "+" : ""}${r.actual_return_pct.toFixed(2)}%`}</td>
                    <td>${r.decision_correct == null ? (r.action === "hold" && r.status === "complete" ? "관망" : escapeHtml(labels[r.status] || "대기")) : r.decision_correct ? "✅ 적중" : "❌ 불일치"}</td>
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>` : '<p class="paper-empty-note">저장된 LLM 최종결정자 판단 이력이 없습니다.</p>'}
      </div>` : "";

    container.innerHTML = `${llmSectionHtml}
      <h4 style="margin-top:14px">ML 모델 T+${horizon} 예측과 이후 실제 종가</h4>
      <p>최근 목표일 30개 · T+1 개장 전에 저장한 예측만 평가합니다. 오차는 예측가 − 실제 종가입니다. 실제 종가는 예측 당시 조정 가격 기준으로 환산합니다.</p>
      <div class="t1-table-scroll"><table class="t1-history-table"><thead><tr><th>저장 시각</th><th>목표일</th><th>모델</th><th>예측가</th><th>실제 종가</th><th>오차 / 오차율</th><th>방향</th><th>상태</th></tr></thead><tbody>${rows.map(row => Object.entries(row.models).map(([key,m])=>`<tr>
      <td>${escapeHtml(row.saved_at)}</td><td>${escapeHtml(row.target_date || "—")}</td><td>${key === "lstm" ? "LSTM" : "TabPFN"}</td>
      <td>${formatPrice(m.prediction,currency)}</td><td>${formatPrice(row.actual,currency)}</td><td>${m.error == null ? "—" : `${formatPrice(m.error,currency)} / ${formatNumber(m.error_pct)}%`}</td>
      <td>${m.direction_correct == null ? "—" : m.direction_correct ? "적중" : "불일치"}</td><td>${m.prediction == null ? "예측 없음" : escapeHtml(labels[row.status] || row.status)}</td></tr>`).join("")).join("")}</tbody></table></div>${rows.length ? "" : "<p>저장된 예측 기록이 없습니다.</p>"}`;
  } catch (error) {
    if (requestId === state.requestId && selector.value === horizon) container.textContent = `T+${horizon} 비교 조회 실패: ${error.message}`;
  }
}
