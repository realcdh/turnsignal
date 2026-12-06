import { Link, useNavigate } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend } from 'recharts'
import { api } from '../api/client'
import FilterPanel from '../components/FilterPanel'
import Heatmap from '../components/Heatmap'
import { Empty, ErrorState, Loading } from '../components/States'
import { useFetch } from '../hooks/useFetch'
import { useFilterParams } from '../hooks/useFilterParams'
import { fillDays, fillHours, labelRows, regionWeekdayMatrix } from '../lib/aggregate'
import { STATUS, TYPES } from '../lib/constants'
import { DONE_STATUSES, caseListHref } from '../lib/links'

export default function Statistics() {
  const [params, update] = useFilterParams()
  const query = new URLSearchParams(
    [...params].filter(([k]) => ['type', 'status', 'region', 'days'].includes(k)),
  ).toString()
  const { data: s, error, loading, reload } = useFetch(() => api.getStats(query), [query])
  const filtered = query !== ''

  return (
    <div className="list-layout">
      <FilterPanel params={params} update={update} showSearch={false} showSort={false} />
      <section className="stats">
        <div className="list-head">
          <h2>통계 {s && <small>{s.total.toLocaleString()}건</small>}</h2>
          {filtered && <button className="link-btn" onClick={() => update({ type: [], status: [], region: [], days: '' })}>전체 초기화</button>}
        </div>
        {loading && !s && <Loading rows={4} />}
        {error && <ErrorState error={error} onRetry={reload} />}
        {s && s.total === 0 && <Empty title="조건에 맞는 케이스가 없습니다" />}
        {s && s.total > 0 && <div className={loading ? 'dim' : ''}><Charts s={s} params={params} /></div>}
      </section>
    </div>
  )
}

// 시연 흐름: 통계 → (카드·막대·조각 클릭) → 같은 조건의 케이스 목록 → 상세 검토
function Charts({ s, params }) {
  const navigate = useNavigate()
  const go = (patch) => navigate(caseListHref(params, patch))
  const byType = labelRows(s.by_type, 'type', TYPES)
  const byStatus = labelRows(s.by_status, 'status', STATUS)

  return (
    <>
      {s.demo_count > 0 && (
        <p className="demo-note">이 집계에는 <b>시연 데이터 {s.demo_count.toLocaleString()}건</b>이 포함되어 있습니다. 실제 AI 분석 결과나 실제 발생 현황이 아닙니다.</p>
      )}
      <div className="kpis">
        <Link className="kpi go" to={caseListHref(params)}><span>전체 케이스</span><b>{s.total}</b><em>목록 보기 →</em></Link>
        <Link className="kpi go" to={caseListHref(params, { status: DONE_STATUSES })}><span>처리 완료</span><b>{s.processed}</b><em>처리한 건 보기 →</em></Link>
        <div className="kpi"><span>처리율</span><b>{Math.round(s.process_rate * 100)}%</b></div>
        <Link className={`kpi go${s.pending_over_7d ? ' warn' : ''}`} to={caseListHref(params, { status: ['pending'], sort: 'oldest' })}>
          <span>7일 넘게 대기</span><b>{s.pending_over_7d}</b><em>오래된 대기 건부터 보기 →</em>
        </Link>
      </div>
      <p className="muted small stats-hint">카드나 차트의 막대·조각을 누르면 같은 조건의 케이스 목록으로 이동합니다.</p>

      <div className="chart-grid">
        <div className="panel">
          <h3>위반 유형별 건수</h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={byType}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" /><YAxis allowDecimals={false} /><Tooltip />
              <Bar isAnimationActive={false} dataKey="n" name="건수" cursor="pointer"
                   onClick={(_, i) => go({ type: [s.by_type[i].type] })}>
                {byType.map((d) => <Cell key={d.name} fill={d.fill || '#64748b'} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel">
          <h3>처리 상태 분포</h3>
          <ResponsiveContainer width="100%" height={240}>
            <PieChart>
              <Pie isAnimationActive={false} data={byStatus} dataKey="n" nameKey="name" innerRadius={50} outerRadius={85} label
                   cursor="pointer" onClick={(_, i) => go({ status: [s.by_status[i].status] })}>
                {byStatus.map((d) => <Cell key={d.name} fill={d.fill} />)}
              </Pie>
              <Legend /><Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="panel wide">
          <h3>일자별 발생 추이</h3>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={fillDays(s.by_day)}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="day" tickFormatter={(d) => d.slice(5)} /><YAxis allowDecimals={false} /><Tooltip />
              <Line isAnimationActive={false} type="linear" dataKey="n" name="건수" stroke="#1d4ed8" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="panel wide">
          <h3>지역별 건수</h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={s.by_region}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="region" /><YAxis allowDecimals={false} /><Tooltip />
              <Bar isAnimationActive={false} dataKey="n" name="건수" fill="#0f766e" cursor="pointer"
                   onClick={(_, i) => go({ region: [s.by_region[i].region] })} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel wide">
          <h3>시간대별 분포</h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={fillHours(s.by_hour)}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="hour" interval="preserveStartEnd" minTickGap={8} tickFormatter={(h) => `${h}시`} /><YAxis allowDecimals={false} />
              <Tooltip labelFormatter={(h) => `${h}시`} />
              <Bar isAnimationActive={false} dataKey="n" name="건수" fill="#1d4ed8" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel wide">
          <h3>지역 × 요일</h3>
          <Heatmap matrix={regionWeekdayMatrix(s.by_region_weekday)} />
        </div>
      </div>
      <p className="muted small">업로드로 등록한 케이스의 발생 일시는 위반 시각이 아니라 <b>업로드(분석) 시각</b>이고, 지역은 업로드할 때 고른 값입니다.</p>
    </>
  )
}
