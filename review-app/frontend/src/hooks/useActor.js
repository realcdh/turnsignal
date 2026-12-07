// 로그인이 없으므로 담당자 이름만 브라우저에 저장해 이력·메모에 남긴다 (인증이 아님)
const KEY = 'reviewer-name'

export function readActor() {
  try { return localStorage.getItem(KEY)?.trim() || '담당자' } catch { return '담당자' }
}

export function saveActor(name) {
  try { localStorage.setItem(KEY, name) } catch { /* 저장 불가 환경에서는 기본 이름 */ }
}
