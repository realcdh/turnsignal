import { useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { api } from '../api/client'
import { readActor, saveActor } from '../hooks/useActor'
import { useFetch } from '../hooks/useFetch'
import ErrorBoundary from './ErrorBoundary'

const NAV = [
  { to: '/cases', label: '케이스 목록' },
  { to: '/statistics', label: '통계' },
  { to: '/upload', label: '영상 업로드' },
]

export default function Layout() {
  const { pathname } = useLocation()
  const { data: meta, error: metaError } = useFetch(() => api.getMeta(), [pathname])
  const [actor, setActor] = useState(() => (readActor() === '담당자' ? '' : readActor()))
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">교통 위반 검토</div>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot" title={meta?.engine_reason || ''}>
          <span className={`dot ${meta?.engine_available ? 'on' : 'off'}`} />
          {metaError ? '서버 연결 실패' : meta ? (meta.engine_available ? 'AI 엔진 연결됨' : 'AI 엔진 없음') : '확인 중…'}
        </div>
      </aside>
      <div className="main">
        <header className="topbar">
          <span className="topbar-title">AI 분석 결과 검토 대시보드</span>
          <label className="topbar-user">담당자
            <input value={actor} placeholder="이름 입력" maxLength={20}
                   onChange={(e) => { setActor(e.target.value); saveActor(e.target.value) }} />
          </label>
        </header>
        <main className="content"><ErrorBoundary key={pathname}><Outlet /></ErrorBoundary></main>
      </div>
    </div>
  )
}
