// 통계 화면 → 케이스 목록 이동 주소 (순수 함수, links.test.js)
// 통계에 걸어 둔 필터(유형·상태·지역·기간)를 그대로 가져가고, 누른 항목의 조건으로 덮어쓴다.

const CARRY = ['type', 'status', 'region', 'days']

/**
 * @param {URLSearchParams} params 지금 통계 화면의 쿼리
 * @param {Record<string, string|string[]>} patch 덮어쓸 조건 (배열이면 여러 값)
 * @returns {string} 예: /cases?type=signal_violation&region=강남구
 */
export function caseListHref(params, patch = {}) {
  const q = new URLSearchParams()
  for (const [k, v] of params) if (CARRY.includes(k) && !(k in patch)) q.append(k, v)
  for (const [k, v] of Object.entries(patch)) {
    if (Array.isArray(v)) v.forEach((x) => q.append(k, x))
    else if (v) q.set(k, v)
  }
  const s = q.toString()
  return s ? `/cases?${s}` : '/cases'
}

// 처리 완료 = 대기가 아닌 상태 (서버 /api/stats 의 processed 와 같은 기준)
export const DONE_STATUSES = ['approved', 'rejected', 'held']
