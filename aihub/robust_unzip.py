"""표준입력으로 흘러오는 zip 을 앞에서부터 읽어, 원하는 경로만 풀어냄. 손상된 항목을 만나면 다음 파일 머리(PK\\x03\\x04)를 찾아 계속.
bsdtar 는 데이터 서술자(크기를 뒤에 기록) 항목이 손상되면 경계를 잃고 나머지를 통째로 건너뛰어서 대신 씀.

  ... | python robust_unzip.py <출력 폴더> <경로 접두어> [이름 목록 파일]
  예) ... | python robust_unzip.py vs71555_sig 신호위반/ names_sig.txt
- 이미 있는 파일은 건너뜀. 지나간 모든 항목 이름을 목록 파일에 남김
"""
import os
import struct
import sys
import time
import unicodedata
import zlib

SIG, DESC = b'PK\x03\x04', b'PK\x07\x08'
src = sys.stdin.buffer
buf, pos, eof = bytearray(), 0, False
stats = dict(entries=0, written=0, exists=0, bad=0, resync=0)


def fill(n):
    """버퍼에 pos 이후 n 바이트 이상 확보 (버퍼 앞부분은 여기서 지우지 않음 — 위치 값이 바뀌지 않게)"""
    global buf, eof
    while len(buf) - pos < n and not eof:
        b = src.read(8 << 20)
        eof = not b
        buf += b
    return len(buf) - pos >= n


def compact():
    """이미 지나간 앞부분 버림. 항목 처리 시작 때만 호출"""
    global buf, pos
    if pos > (64 << 20):
        del buf[:pos]
        pos = 0


def resync(frm):
    """frm 이후 다음 파일 머리로 이동"""
    global pos
    stats['resync'] += 1
    while True:
        i = buf.find(SIG, frm + 1)
        if i >= 0:
            pos = i
            return True
        frm = max(frm, len(buf) - 4)
        pos = frm
        if not fill(len(buf) - pos + (1 << 20)):
            return False


def skip_descriptor():
    """데이터 뒤 서술자(서명 있음/없음, 32/64비트) 건너뜀: 바로 뒤가 다음 머리가 되는 길이를 고름"""
    global pos
    fill(32)
    for n in ((16, 24) if buf[pos:pos + 4] == DESC else (12, 20)):
        if buf[pos + n:pos + n + 4] == SIG:
            pos += n
            return
    pos += 16 if buf[pos:pos + 4] == DESC else 12


def name_of(raw, flag):
    try:
        s = raw.decode('utf-8') if flag & 0x800 else raw.decode('cp949')
    except UnicodeDecodeError:
        s = raw.decode('utf-8', 'replace')
    return unicodedata.normalize('NFC', s)


def entry(out_dir, prefix, log):
    """pos 의 항목 하나 처리. 반환: 계속할지"""
    global pos
    compact()
    if not fill(30):
        return False
    if buf[pos:pos + 4] != SIG:
        return resync(pos)
    _, flag, method, _, _, crc, csize, usize, nlen, xlen = struct.unpack('<HHHHHIIIHH', buf[pos + 4:pos + 30])
    if not fill(30 + nlen + xlen):
        return False
    head = pos
    name = name_of(bytes(buf[pos + 30:pos + 30 + nlen]), flag)
    extra = bytes(buf[pos + 30 + nlen:pos + 30 + nlen + xlen])
    k = 0
    while k + 4 <= len(extra):                     # zip64: 크기가 0xFFFFFFFF 면 여분 필드에
        hid, hl = struct.unpack('<HH', extra[k:k + 4])
        if hid == 1:
            vals = list(struct.unpack('<' + 'Q' * (hl // 8), extra[k + 4:k + 4 + hl - hl % 8]))
            if usize == 0xFFFFFFFF and vals:
                usize = vals.pop(0)
            if csize == 0xFFFFFFFF and vals:
                csize = vals.pop(0)
        k += 4 + hl
    start = pos + 30 + nlen + xlen
    stats['entries'] += 1
    if log:
        log.write(name + '\n')
    path = os.path.join(out_dir, name)
    want = name.startswith(prefix) and not name.endswith('/')
    if want and os.path.exists(path):
        want = False
        stats['exists'] += 1
    data = b''
    if not (flag & 8) or csize not in (0, 0xFFFFFFFF):          # 크기를 앎
        if not fill(start - pos + csize):
            return False
        if want:
            raw = bytes(buf[start:start + csize])
            try:
                data = zlib.decompress(raw, -15) if method == 8 else raw
                if not (flag & 8) and zlib.crc32(data) != crc:
                    data = None
            except zlib.error:
                data = None
        pos = start + csize
        if flag & 8:
            skip_descriptor()
    elif method == 8:                               # 크기 모름: 풀어 보면서 끝을 찾음
        d, parts, p = zlib.decompressobj(-15), [], start
        try:
            while not d.eof:
                if p >= len(buf) and not fill(p - pos + (1 << 20)):
                    return False
                chunk = bytes(buf[p:p + (4 << 20)])
                out = d.decompress(chunk)
                if want:
                    parts.append(out)
                p += len(chunk) - len(d.unused_data)
        except zlib.error:
            stats['bad'] += 1
            sys.stderr.write(f'손상: {name}\n')
            return resync(head)
        data = b''.join(parts)
        pos = p
        skip_descriptor()
    else:                                           # 크기 모르는 무압축: 다음 머리로
        return resync(head)
    if want:
        if data is None:
            stats['bad'] += 1
            sys.stderr.write(f'손상: {name}\n')
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'wb') as f:
                f.write(data)
            stats['written'] += 1
    if stats['entries'] % 20000 == 0:
        sys.stderr.write(f'{time.strftime("%T")} {stats} 마지막 {name}\n')
        sys.stderr.flush()
    return True


if __name__ == '__main__':
    out_dir, prefix = sys.argv[1], unicodedata.normalize('NFC', sys.argv[2])
    log = open(sys.argv[3], 'w') if len(sys.argv) > 3 else None
    t0 = time.time()
    while entry(out_dir, prefix, log):
        pass
    sys.stderr.write(f'끝 {stats} {time.time() - t0:.0f}초\n')
