// /api/stats 의 희소한 집계 행 → 차트가 바로 쓰는 모양으로 변환 (순수 함수, aggregate.test.js)

export const WEEKDAYS = ['월', '화', '수', '목', '금', '토', '일']

// 서버 weekday(0=일 … 6=토) → 화면 열 번호(0=월 … 6=일)
export const weekdayColumn = (w) => (w + 6) % 7

/** 0~23시 전부 채움 */
export function fillHours(rows = []) {
  const out = Array.from({ length: 24 }, (_, hour) => ({ hour, n: 0 }))
  for (const r of rows) if (out[r.hour]) out[r.hour].n += r.n
  return out
}

/** 지역×요일 표. 합계가 큰 지역부터 */
export function regionWeekdayMatrix(rows = []) {
  const by = new Map()
  for (const r of rows) {
    if (!r.region || r.weekday == null) continue
    if (!by.has(r.region)) by.set(r.region, Array(7).fill(0))
    by.get(r.region)[weekdayColumn(r.weekday)] += r.n
  }
  const list = [...by].map(([region, cells]) => ({ region, cells, total: cells.reduce((a, b) => a + b, 0) }))
  list.sort((a, b) => b.total - a.total || a.region.localeCompare(b.region, 'ko'))
  return { rows: list, max: Math.max(0, ...list.flatMap((r) => r.cells)) }
}

/** 값 → 색 단계 0(없음)~4 */
export function heatLevel(n, max) {
  if (!n || !max) return 0
  return Math.min(4, Math.ceil((n / max) * 4))
}

/** 날짜 사이의 0건인 날을 채워 추이선이 건너뛰지 않게 한다 */
export function fillDays(rows = []) {
  if (rows.length === 0) return []
  const counts = new Map(rows.map((r) => [r.day, r.n]))
  const out = []
  const end = new Date(`${rows[rows.length - 1].day}T00:00:00Z`)
  for (let d = new Date(`${rows[0].day}T00:00:00Z`); d <= end; d.setUTCDate(d.getUTCDate() + 1)) {
    const day = d.toISOString().slice(0, 10)
    out.push({ day, n: counts.get(day) || 0 })
  }
  return out
}

/** { type|status, n } → 차트용 { name, n, fill } */
export function labelRows(rows = [], key, table) {
  return rows.map((r) => ({ name: table[r[key]]?.label || r[key], n: r.n, fill: table[r[key]]?.color || '#64748b' }))
}
