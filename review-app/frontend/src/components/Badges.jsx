import { STATUS, TYPES, confidenceLevel } from '../lib/constants'

export function TypeBadge({ type }) {
  const t = TYPES[type] || { label: type, color: '#334155', bg: '#e2e8f0' }
  return <span className="badge" style={{ color: t.color, background: t.bg }}>{t.label}</span>
}

export function StatusBadge({ status }) {
  const s = STATUS[status] || STATUS.pending
  return <span className="badge" style={{ color: s.color, background: s.bg }}>{s.label}</span>
}

export function DemoBadge() {
  return <span className="demo-badge" title="화면 확인용으로 만든 데이터입니다. 실제 AI 분석 결과가 아닙니다">시연</span>
}

export function ConfidenceBadge({ value }) {
  const lv = confidenceLevel(value)
  return (
    <span className={`conf conf-${lv.key}`} title="검증된 확률이 아닌 추정 점수입니다. 차선 이동량·점멸 횟수·통과 방식·적색 지속시간으로 계산합니다">
      {lv.label}{value != null && ` · ${Math.round(value * 100)}%`}
    </span>
  )
}
