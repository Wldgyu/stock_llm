"""Evaluate stored, pre-session T+1 forecasts against confirmed daily closes."""
from datetime import datetime
import pandas as pd
import yfinance as yf
from trading_dates import calendar_for, completed_bars, saved_before_open


def t1_history(connection, name, unique_targets=False):
    return forecast_history(connection, name, 1, unique_targets)


def evaluate_all_horizons(connection, name, unique_targets=True):
    """지원하는 모든 예측 기간(T+1, T+4, T+7)의 실제 종가를 평가·갱신하고 결과를 반환합니다."""
    return {
        horizon: forecast_history(connection, name, horizon, unique_targets=unique_targets)
        for horizon in (1, 4, 7)
    }


def forecast_history(connection, name, horizon, unique_targets=False):
    if horizon not in (1, 4, 7):
        raise ValueError('지원 기간은 1, 4, 7 거래일입니다.')
    prefix = f't{horizon}'
    actual_field = f'{prefix}_actual_close'
    evaluated_field = f'{prefix}_evaluated_at'
    columns={r[1] for r in connection.execute('PRAGMA table_info(analysis_log)')}
    if f'target_{prefix}' not in columns:
        return []
    for field,kind in [(actual_field,'REAL'),(evaluated_field,'TEXT')]:
        if field not in columns:
            connection.execute(f'ALTER TABLE analysis_log ADD COLUMN {field} {kind}')
    connection.commit()
    scope_filter = " AND (analysis_scope IS NULL OR analysis_scope != 'intraday')" if 'analysis_scope' in columns else ""
    rows=[dict(r) for r in connection.execute(f'SELECT * FROM analysis_log WHERE name=?{scope_filter} ORDER BY timestamp DESC, id DESC',(name,))]
    if not rows:return []
    symbol=rows[0]['symbol']
    calendar=calendar_for(symbol)
    now=pd.Timestamp.now(tz='UTC')
    pending=[]
    results=[]
    for row in rows:
        target=row.get(f'target_{prefix}'); base=row.get('data_date')
        status='untracked'
        if target and base:
            schedule=calendar.schedule(start_date=target,end_date=target)
            if schedule.empty:
                status='invalid_date'
            else:
                open_target = row.get('target_t1') or target
                open_time = schedule['market_open'].iloc[0] if open_target == target else None
                pre_open = saved_before_open(
                    row.get('timestamp'),
                    row.get('timestamp_utc'),
                    open_target,
                    symbol,
                    market_open=open_time,
                )
                if pre_open is None:
                    status='invalid_date'
                elif not pre_open:
                    status='late'
                elif row.get(actual_field) is not None:
                    status='complete'
                elif now<schedule['market_close'].iloc[0]:
                    status='pending'
                else:
                    status='awaiting_data';pending.append(row)
        row['_status']=status
        results.append(row)
    if unique_targets:
        selected = {}
        for row in results:
            if row['_status'] in ('late', 'untracked', 'invalid_date'):
                continue
            # Sorted newest first: never select retrospectively by prediction accuracy.
            selected.setdefault(row[f'target_{prefix}'], row)
        results = sorted(selected.values(), key=lambda r: r[f'target_{prefix}'], reverse=True)[:30]
    else:
        results = results[:30]
    selected_ids = {r['id'] for r in results}
    pending = [r for r in pending if r['id'] in selected_ids]
    if pending:
        try:
            start=min(r['data_date'] for r in pending)
            end=(pd.Timestamp(max(r[f'target_{prefix}'] for r in pending))+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            frame=yf.Ticker(symbol).history(start=start,end=end,auto_adjust=True)
            frame=completed_bars(frame,symbol)
            closes={str(i.date()):float(v) for i,v in frame['Close'].items() if pd.notna(v)}
            for row in pending:
                actual=closes.get(row[f'target_{prefix}']);base_close=closes.get(row['data_date'])
                if actual is None or not base_close or not row.get('last_close'):continue
                # Normalize later-adjusted history to the original forecast price basis.
                actual=actual/base_close*row['last_close']
                stamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                connection.execute(f'UPDATE analysis_log SET {actual_field}=?,{evaluated_field}=? WHERE id=? AND {actual_field} IS NULL',(actual,stamp,row['id']))
                row[actual_field]=actual;row[evaluated_field]=stamp;row['_status']='complete'
            connection.commit()
        except Exception:
            connection.rollback()
            for row in pending:
                row['_status']='fetch_failed'
    output=[]
    for row in results:
        actual=row.get(actual_field) if row['_status']=='complete' else None
        base = row.get('last_close')
        models = {
            model: _score_prediction(row.get(f'{model}_{prefix}'), actual, base)
            for model in ('lstm', 'tabpfn')
        }
        output.append({
            'analysis_id': row['id'], 'saved_at': row['timestamp'],
            'data_date': row.get('data_date'), 'target_date': row.get(f'target_{prefix}'),
            'status': row['_status'], 'actual': actual, 'evaluated_at': row.get(evaluated_field),
            'reference_close': base, 'models': models,
        })
    return output


def _score_prediction(prediction, actual, base):
    error = None if prediction is None or actual is None else prediction - actual
    correct = None
    if error is not None and base is not None:
        def sign(value):
            return (value > 0) - (value < 0)
        correct = sign(prediction - base) == sign(actual - base)
    return {
        'prediction': prediction, 'error': error,
        'error_pct': error / actual * 100 if error is not None and actual else None,
        'direction_correct': correct,
    }


def realized_summary(history, minimum_samples=20):
    """Model influence is a cautious evidence category, not a probability."""
    import math
    summary = {}
    for key in ('lstm', 'tabpfn'):
        samples = []
        for row in history:
            model = row['models'][key]
            values = [model.get('prediction'), row.get('actual'), row.get('reference_close')]
            if row['status'] != 'complete' or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                continue
            if row['actual'] <= 0:
                continue
            samples.append(row)
        count = len(samples)
        if not count:
            summary[key] = {'samples': 0, 'influence': '평가 불가: 보조 정보만 사용'}
            continue
        mae = sum(abs(r['models'][key]['error']) for r in samples) / count
        naive = sum(abs(r['reference_close'] - r['actual']) for r in samples) / count
        bias = sum(r['models'][key]['error_pct'] for r in samples) / count
        mape = sum(abs(r['models'][key]['error_pct']) for r in samples) / count
        direction = sum(r['models'][key]['direction_correct'] is True for r in samples) / count * 100
        improvement = (naive - mae) / naive * 100 if naive > 0 else None
        if count < minimum_samples:
            influence = '표본 부족: 비중 상향 금지'
        elif improvement is not None and improvement >= 10 and direction >= 50:
            influence = '제한적 상향 검토: 보조 근거로만 활용'
        elif mae > naive:
            influence = '비중 하향: naive보다 가격 오차 큼'
        else:
            influence = '낮은 비중 유지: 개선 근거 제한적'
        latest = max(samples, key=lambda r: r['target_date'])
        summary[key] = {'samples':count,'mae':mae,'naive_mae':naive,'mape_pct':mape,'bias_pct':bias,
            'direction_accuracy':direction,'improvement_pct':improvement,'influence':influence,
            'latest':{'target_date':latest['target_date'],'prediction':latest['models'][key]['prediction'],
                'actual':latest['actual'],'error_pct':latest['models'][key]['error_pct']}}
    return summary


def realized_summary_for_llm(connection, name, history=None):
    if history is None:
        history = t1_history(connection, name, unique_targets=True)
    summary = realized_summary(history)
    # User preference: ML versus news, not LSTM versus TabPFN.
    ml_weight, news_weight = 40, 60
    model_results = [summary[key] for key in ('lstm', 'tabpfn')]
    if all(result['samples'] >= 20 for result in model_results):
        if all(result['influence'].startswith('제한적 상향') for result in model_results):
            ml_weight, news_weight = 50, 50
        elif all(result['mae'] > result['naive_mae'] for result in model_results):
            ml_weight, news_weight = 30, 70
    pending_count = sum(r['status'] != 'complete' for r in history)
    failed_count = sum(r['status'] == 'fetch_failed' for r in history)
    evaluated = [r['evaluated_at'] for r in history if r.get('evaluated_at')]
    latest_eval = max(evaluated) if evaluated else '없음'
    dir_parts = []
    for label, key in (('LSTM', 'lstm'), ('TabPFN', 'tabpfn')):
        res = summary[key]
        if not res['samples']:
            dir_parts.append(f'{label} 평가 0건')
        else:
            dir_parts.append(f"{label} 방향 적중 {res['direction_accuracy'] / 100:.0%} ({res['samples']}건)")
    text = [
        '실제 사전 T+1 예측: ' + ', '.join(dir_parts)
        + f'. 미평가 {pending_count}건(조회 실패 {failed_count}건), 최근 평가 시각 {latest_eval}. 소표본은 참고용.',
        '실제 사전 예측 성과(T+1): 목표일 개장 전 저장된 최신 1건만 사용, 최대 최근 30개 목표일.',
        '중복 실행·개장 후 저장은 제외. 평가 대기는 틀린 예측으로 세지 않음.',
        '비중 기준은 운영용 휴리스틱이며 검증된 확률/자동 학습이 아님. 최소 20개 완료 목표일, naive 대비 MAE 10% 이상 개선 및 방향 50% 이상일 때만 제한적 상향 검토.',
        f'평가 대기/조회 미완료 목표일: {pending_count}개',
    ]
    for key, result in summary.items():
        if not result['samples']:
            text.append(f'{key}: 평가 완료 0건, 평가 불가. 예측 비중 상향 금지.')
            continue
        last = result['latest']
        text.append(f"{key}: {result['samples']}개 목표일, MAE {result['mae']:.4f}, naive MAE {result['naive_mae']:.4f}, MAPE {result['mape_pct']:.2f}%, 평균 편향 {result['bias_pct']:+.2f}%, 방향 {result['direction_accuracy']:.2f}%. {result['influence']}.")
        text.append(f"  가장 최근 완료 {last['target_date']}: 예측 {last['prediction']:.4f}, 실제 {last['actual']:.4f}, 오차율 {last['error_pct']:+.2f}%.")
    text.append(f"판단 근거 참고 비중: ML 예측 {ml_weight}% : 뉴스 {news_weight}%. 기본 40:60. 충분한 실제 성과로 두 모델 모두 개선된 경우만 50:50, 두 모델 모두 naive 미달이면 30:70. 표본 부족·성과 혼재·평가 불가는 기본 유지. 한 번에 최대 10%포인트 범위이고 실행마다 누적 조정하지 않음. LSTM:TabPFN 비율이 아니며 전문가 점수를 이 비율로 산술 합산하지 말 것. 뉴스도 제목만 있거나 확인되지 않았으면 높은 신뢰를 부여하지 말고 전체 판단을 보류할 수 있음. 비율은 참고 우선순위이며 확률·신뢰도·자동매매 비중이 아님.")
    text.append('한 번 맞았다고 신뢰도를 올리지 말 것. 비중 상향은 매수 점수 상승이 아니라 모델 방향성 근거의 상대적 비중 조절이며, 매수·매도 모두에 적용. T+1 성과를 T+4/T+7 신뢰도로 확대하지 말 것.')
    try:
        llm_perf = llm_decision_history(connection, name, horizon=1, unique_targets=True, preloaded_history=history)
        lsum = llm_perf.get('summary') or {}
        if lsum.get('directional_count', 0) > 0:
            text.append(
                f"참고용 LLM 최종결정자 과거 T+1 방향성 판단: 평가 {lsum['total_evaluated']}건 중 "
                f"방향성(매수/매도) {lsum['directional_count']}건 적중 {lsum['hits']}건"
                f"({lsum['hit_rate_pct']:.1f}%), 관망 {lsum['hold_count']}건, "
                f"방향 평균 수익률 {lsum['avg_directional_return_pct']:+.2f}%."
            )
    except Exception:
        pass
    return '\n'.join(text)


def llm_decision_history(connection, name, horizon=1, unique_targets=True, preloaded_history=None):
    """최종결정자(LLM)의 과거 매수/매도/관망 판단을 T+1/T+4/T+7 실제 종가와 대조해 사후 적중률을 집계합니다."""
    if horizon not in (1, 4, 7):
        raise ValueError('지원 기간은 1, 4, 7 거래일입니다.')
    has_persona = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='persona_discussion_log'"
    ).fetchone()
    if not has_persona:
        return {
            'history': [],
            'summary': {
                'total_evaluated': 0, 'directional_count': 0, 'hold_count': 0,
                'buy_count': 0, 'sell_count': 0, 'hits': 0,
                'hit_rate_pct': None, 'avg_directional_return_pct': None,
            },
        }
    p_cols = {r[1] for r in connection.execute('PRAGMA table_info(persona_discussion_log)')}
    if 'analysis_id' not in p_cols:
        return {
            'history': [],
            'summary': {
                'total_evaluated': 0, 'directional_count': 0, 'hold_count': 0,
                'buy_count': 0, 'sell_count': 0, 'hits': 0,
                'hit_rate_pct': None, 'avg_directional_return_pct': None,
            },
        }

    ml_history = preloaded_history if preloaded_history is not None else forecast_history(
        connection, name, horizon, unique_targets=unique_targets
    )
    if not ml_history:
        return {
            'history': [],
            'summary': {
                'total_evaluated': 0, 'directional_count': 0, 'hold_count': 0,
                'buy_count': 0, 'sell_count': 0, 'hits': 0,
                'hit_rate_pct': None, 'avg_directional_return_pct': None,
            },
        }

    analysis_ids = [row['analysis_id'] for row in ml_history if row.get('analysis_id') is not None]
    if not analysis_ids:
        return {
            'history': [],
            'summary': {
                'total_evaluated': 0, 'directional_count': 0, 'hold_count': 0,
                'buy_count': 0, 'sell_count': 0, 'hits': 0,
                'hit_rate_pct': None, 'avg_directional_return_pct': None,
            },
        }

    placeholders = ','.join('?' for _ in analysis_ids)
    status_col = 'analysis_status' if 'analysis_status' in p_cols else 'NULL AS analysis_status'
    p_rows = connection.execute(
        f"""
        SELECT id, analysis_id, score, opinion, timestamp, {status_col}
        FROM persona_discussion_log
        WHERE ticker_name = ? AND persona = '최종결정자' AND analysis_id IN ({placeholders})
        ORDER BY id DESC
        """,
        [name, *analysis_ids],
    ).fetchall()
    latest_by_aid = {}
    for row in p_rows:
        aid = row['analysis_id']
        if aid not in latest_by_aid:
            latest_by_aid[aid] = dict(row)

    records = []
    total_evaluated = 0
    directional_count = 0
    hold_count = 0
    buy_count = 0
    sell_count = 0
    hits = 0
    directional_returns = []

    for ml_row in ml_history:
        p = latest_by_aid.get(ml_row['analysis_id'])
        if not p or p.get('score') is None:
            continue
        score = float(p['score'])
        action = 'buy' if score > 0.1 else 'sell' if score < -0.1 else 'hold'
        base = ml_row.get('reference_close')
        actual = ml_row.get('actual')
        actual_return_pct = None
        directional_return_pct = None
        decision_correct = None

        if ml_row['status'] == 'complete' and base and actual and base > 0:
            actual_return_pct = (actual - base) / base * 100.0
            total_evaluated += 1
            if action == 'buy':
                buy_count += 1
                directional_count += 1
                decision_correct = actual > base
                directional_return_pct = actual_return_pct
            elif action == 'sell':
                sell_count += 1
                directional_count += 1
                decision_correct = actual < base
                directional_return_pct = -actual_return_pct
            else:
                hold_count += 1
            if decision_correct is True:
                hits += 1
            if directional_return_pct is not None:
                directional_returns.append(directional_return_pct)

        records.append({
            'analysis_id': ml_row['analysis_id'],
            'saved_at': ml_row['saved_at'],
            'target_date': ml_row['target_date'],
            'status': ml_row['status'],
            'analysis_status': p.get('analysis_status'),
            'score': round(score, 3),
            'action': action,
            'reference_close': base,
            'actual': actual,
            'actual_return_pct': round(actual_return_pct, 2) if actual_return_pct is not None else None,
            'directional_return_pct': round(directional_return_pct, 2) if directional_return_pct is not None else None,
            'decision_correct': decision_correct,
        })

    return {
        'history': records,
        'summary': {
            'total_evaluated': total_evaluated,
            'directional_count': directional_count,
            'hold_count': hold_count,
            'buy_count': buy_count,
            'sell_count': sell_count,
            'hits': hits,
            'hit_rate_pct': round(hits / directional_count * 100.0, 1) if directional_count > 0 else None,
            'avg_directional_return_pct': (
                round(sum(directional_returns) / len(directional_returns), 2)
                if directional_returns else None
            ),
        },
    }
