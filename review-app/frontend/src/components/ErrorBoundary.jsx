import { Component } from 'react'

// 화면 하나가 렌더링 중 죽어도 메뉴는 남기고 안내한다
export default class ErrorBoundary extends Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div className="state-box error">
        <h3>화면을 표시하지 못했습니다</h3>
        <button className="btn" onClick={() => window.location.reload()}>새로고침</button>
      </div>
    )
  }
}
