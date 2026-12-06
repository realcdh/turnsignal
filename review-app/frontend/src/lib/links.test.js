import assert from 'node:assert/strict'
import { test } from 'node:test'
import { DONE_STATUSES, caseListHref } from './links.js'

test('caseListHref: 조건이 없으면 목록 기본 주소', () => {
  assert.equal(caseListHref(new URLSearchParams()), '/cases')
})

test('caseListHref: 통계 필터를 그대로 가져가고 검색·정렬·페이지 등은 버린다', () => {
  const p = new URLSearchParams('type=signal_violation&region=강남구&days=7&page=3&q=abc')
  const q = new URLSearchParams(caseListHref(p).split('?')[1])
  assert.deepEqual(q.getAll('type'), ['signal_violation'])
  assert.equal(q.get('region'), '강남구')
  assert.equal(q.get('days'), '7')
  assert.equal(q.get('page'), null)
  assert.equal(q.get('q'), null)
})

test('caseListHref: 누른 항목의 조건이 기존 같은 조건을 덮어쓴다', () => {
  const p = new URLSearchParams('type=signal_violation&type=lane_change_no_signal&region=강남구')
  const q = new URLSearchParams(caseListHref(p, { type: ['signal_violation'] }).split('?')[1])
  assert.deepEqual(q.getAll('type'), ['signal_violation'])
  assert.equal(q.get('region'), '강남구')
})

test('caseListHref: 처리 완료는 대기를 뺀 세 상태, 정렬도 넘길 수 있다', () => {
  const done = new URLSearchParams(caseListHref(new URLSearchParams('status=pending'), { status: DONE_STATUSES }).split('?')[1])
  assert.deepEqual(done.getAll('status'), ['approved', 'rejected', 'held'])
  const old = new URLSearchParams(caseListHref(new URLSearchParams(), { status: ['pending'], sort: 'oldest' }).split('?')[1])
  assert.equal(old.get('sort'), 'oldest')
})
