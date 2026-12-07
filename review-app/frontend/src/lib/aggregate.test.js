import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fillDays, fillHours, heatLevel, labelRows, regionWeekdayMatrix, weekdayColumn } from './aggregate.js'

test('fillHours: 빈 시간대를 0으로 채운다', () => {
  const h = fillHours([{ hour: 0, n: 2 }, { hour: 23, n: 1 }, { hour: 99, n: 5 }])
  assert.equal(h.length, 24)
  assert.deepEqual([h[0].n, h[1].n, h[23].n], [2, 0, 1])
})

test('weekdayColumn: 일요일은 마지막 열', () => {
  assert.deepEqual([0, 1, 6].map(weekdayColumn), [6, 0, 5])
})

test('regionWeekdayMatrix: 합계순 정렬과 최댓값', () => {
  const m = regionWeekdayMatrix([
    { region: '서초구', weekday: 1, n: 1 },
    { region: '강남구', weekday: 0, n: 3 },
    { region: '강남구', weekday: 1, n: 2 },
    { region: null, weekday: 1, n: 9 },
  ])
  assert.deepEqual(m.rows.map((r) => r.region), ['강남구', '서초구'])
  assert.deepEqual(m.rows[0].cells, [2, 0, 0, 0, 0, 0, 3])
  assert.equal(m.max, 3)
  assert.deepEqual(regionWeekdayMatrix([]), { rows: [], max: 0 })
})

test('heatLevel: 0~4', () => {
  assert.deepEqual([0, 1, 5, 10].map((n) => heatLevel(n, 10)), [0, 1, 2, 4])
  assert.equal(heatLevel(0, 0), 0)
})

test('fillDays: 월을 넘겨도 빈 날을 채운다', () => {
  assert.deepEqual(fillDays([{ day: '2026-01-31', n: 1 }, { day: '2026-02-02', n: 2 }]).map((d) => [d.day, d.n]),
    [['2026-01-31', 1], ['2026-02-01', 0], ['2026-02-02', 2]])
  assert.deepEqual(fillDays([]), [])
})

test('labelRows: 모르는 유형은 키를 그대로 쓴다', () => {
  assert.deepEqual(labelRows([{ type: 'x', n: 1 }], 'type', {}), [{ name: 'x', n: 1, fill: '#64748b' }])
})
