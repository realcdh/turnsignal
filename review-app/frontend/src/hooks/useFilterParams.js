import { useSearchParams } from 'react-router-dom'

// 필터·정렬·페이지는 전부 URL 쿼리에 저장 (목록·통계 공용)
export function useFilterParams() {
  const [params, setParams] = useSearchParams()
  const update = (patch) => {
    const next = new URLSearchParams(params)
    for (const [k, v] of Object.entries(patch)) {
      next.delete(k)
      if (Array.isArray(v)) v.forEach((x) => next.append(k, x))
      else if (v) next.set(k, v)
    }
    if (!('page' in patch)) next.delete('page') // 조건이 바뀌면 1페이지부터
    setParams(next, { replace: true })
  }
  return [params, update]
}
