import { WEEKDAYS, heatLevel } from '../lib/aggregate'

// 지역×요일 히트맵. 색만으로 읽지 않도록 칸에 건수를 같이 쓴다.
export default function Heatmap({ matrix }) {
  if (matrix.rows.length === 0) return <p className="muted">지역 정보가 있는 케이스가 없습니다.</p>
  return (
    <div className="heatmap-wrap">
      <table className="heatmap">
        <thead>
          <tr><th scope="col">지역</th>{WEEKDAYS.map((d) => <th key={d} scope="col">{d}</th>)}<th scope="col">합계</th></tr>
        </thead>
        <tbody>
          {matrix.rows.map((r) => (
            <tr key={r.region}>
              <th scope="row">{r.region}</th>
              {r.cells.map((n, i) => (
                <td key={WEEKDAYS[i]} className={`heat-${heatLevel(n, matrix.max)}`} title={`${r.region} ${WEEKDAYS[i]}요일 ${n}건`}>{n}</td>
              ))}
              <td className="heat-total">{r.total}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
