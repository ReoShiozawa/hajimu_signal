"""Execute the actual Hajimu plugin. Python is only the driver and reference DFT."""
import cmath
import json
import math
import random
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
binary = Path(sys.argv[1]).resolve()
plugin = root / "hajimu_signal.hjp"


def invoke(src):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        script = Path(tmp) / "test.jp"
        script.write_text(f'取り込む "{plugin.as_posix()}" として S\n' + src, encoding="utf-8")
        p = subprocess.run([binary.as_posix(), script.as_posix()], cwd=tmp, capture_output=True, encoding="utf-8", timeout=45)
        assert p.returncode == 0 and not p.stderr, (p.returncode, p.stderr, p.stdout[-300:])
        return p.stdout.splitlines()


checks = []
program = []


def test(expr, condition):
    program.append(f"var v{len(checks)} = {expr}")
    var = f"v{len(checks)}"
    program.append("print(" + condition.replace("@", var) + ")")
    checks.append((expr, condition))


def close(index, value, tol=1e-8):
    return f"abs(@{index} - ({value:.15f})) < {tol:.12f}"


def both(names, args, condition):
    for name in names.split():
        for native in (True, False):
            values = []
            for x in args:
                val = json.dumps(x)
                values.append(f"vector({val})" if native and isinstance(x, list) else val)
            test(f'S["{name}"]({",".join(values)})', condition)


both("高速フーリエ変換 fft", [[0, 1, 0, -1]], close("[1][1]", -2))
both("複素FFT fft_complex", [[1, 0], [0, 1]], close("[1][1]", -1))
both("逆フーリエ変換 ifft", [[0, 0, 0, 0], [0, -2, 0, 2]], close("[3]", -1))
both("複素逆FFT ifft_complex", [[1, 1], [1, -1]], close("[1][1]", 1))
both("周波数軸 fftfreq", [4, 40], "@[0]==0 and @[1]==10 and @[2]==-20 and @[3]==-10")
both("片側周波数軸 rfftfreq", [5, 50], "len(@)==3 and @[2]==20")
both("振幅スペクトル amplitude", [[3, 1, 3, 1]], close("[0]", 2)+" and "+close("[2]", 1))
both("パワースペクトル密度 periodogram", [[0, 1, 0, -1], 8], close("[1]", 0.25))
both("窓関数 window", [[1, 1, 1], "hann"], close("[0]", 0)+" and "+close("[1]", 1))
both("移動平均 moving_average", [[1, 5, 3, 2], 3], "@[0]==3 and @[2]==10/3 and @[3]==2.5")
both("平滑化 savgol", [[1, 4, 9, 16, 25, 36, 49], 5, 2],
     " and ".join(close(f"[{j}]", (j+1)**2) for j in range(7)))
both("ベースライン baseline", [[0, 6, 0], 1, 0.5, 1], close("[0]", 12/7)+" and "+close("[1]", 18/7))
both("ベースライン補正 baseline_correct", [[2, 3, 4, 15, 6, 7, 8], 10000, 0.001, 10],
     "abs(@[0])<0.01 and abs(@[3]-10)<0.01")
both("傾向除去 detrend", [[1, 4, 7, 10]], close("[1]", 0))
both("微分 gradient", [[4, 2, 1], [16, 4, 1]], close("[1]", 4))
both("面積 area", [[3, 1, 0], [6, 2, 0]], "@==9")
both("区間面積 area_range", [[0, 1, 3], [0, 2, 6], 0.5, 2.5], "@==6")
both("ピーク検出 find_peaks", [[0, 3, 3, 0, 2, 1, 5, 0], 1, 1, 3],
     "len(@)==2 and @[0]==1 and @[1]==6")
both("ピーク解析 peak_table", [[8, 6, 4, 2, 0], [0, 2, 4, 2, 0], 1, 2, 1],
     " and ".join(close(f"[0][{i}]", v) for i, v in enumerate([2, 4, 4, 4, 4, 6, 2])))

both("平均スペクトル密度 welch", [[3,4,3,2]*4,8,8,4],
     "len(@)==5 and "+close("[2]",1/3)+" and "+close("[1]",1/12)+" and "+close("[3]",1/12))
expected_api_checks = len(checks)
test('S["moving_average"]([10000000000000000,1,1,1],3)', '@[2]==1 and @[3]==1')
test('S["welch"]([4,4,4,4,4],5,5,0)', '@[0]==0 and @[2]==0')
test('S["welch"]([1,-1,1,-1,1,-1,1,-1],8,8,0)', close("[4]",2/3))
for n in [1, 2, 3, 7, 16, 30, 64, 127]:
    samples = [complex((i * 5) % 13 - 6, i % 3 - 1) for i in range(n)]
    re, im = [int(z.real) for z in samples], [int(z.imag) for z in samples]
    program.append(f'var f{n}=S["fft_complex"](vector({re}),{im})')
    program.append(f'var r{n}=S["ifft_complex"](f{n}[0],f{n}[1])')
    for k in sorted({0, 1 % n, n//2, n-1}):
        dft = sum(z * cmath.exp(-2j*math.pi*k*i/n) for i, z in enumerate(samples))
        for symbol, target in [("f", dft), ("r", samples[k])]:
            test(f"{symbol}{n}", close(f"[0][{k}]", target.real)+" and "+close(f"[1][{k}]", target.imag))

# Compare the range-tree implementation with an independent linear walk.
rng = random.Random(20261230)
heights = [rng.randrange(10) for _ in range(192)]
coords = [i*i for i in range(len(heights))]
program.append(f'var table=S["peak_table"]({coords},vector({heights}),0,0,1)')
count = 0
for i in range(1, len(heights)-1):
    y = heights[i]
    if heights[i-1] >= y:
        continue
    end = i
    while end+1 < len(heights) and heights[end+1] == y:
        end += 1
    if end+1 == len(heights) or heights[end+1] > y:
        continue
    bases = []
    for step in [-1, 1]:
        j = i
        bottom = y
        while 0 <= j < len(heights) and heights[j] <= y:
            bottom = min(bottom, heights[j])
            j += step
        bases.append(bottom)
    prominence = y-max(bases)
    level = y-prominence/2
    sides = []
    for step in [-1, 1]:
        j = i
        while heights[j] > level:
            j += step
        t = (level-heights[j])/(heights[j-step]-heights[j])
        sides.append(coords[j]+t*(coords[j-step]-coords[j]))
    test(f"table[{count}]", close("[0]", (i+end)//2)+" and "+close("[3]", prominence)
         +" and "+close("[4]", sides[1]-sides[0]))
    count += 1
test("table", f"len(@)=={count}")
program.extend([
    'var longwave=S["fftfreq"](65537,65537)',
    'var longspec=S["fft"](longwave)',
    'var recovered=S["ifft"](longspec[0],longspec[1])',
])
test("recovered", close("[32768]", 32768, 1e-6)+" and "+close("[65536]", -1, 1e-6))
test('S["find_peaks"]([0,0,0],0,0,1)', "len(@)==0")
test('S["find_peaks"]([0,5,4,6,0],1,2,1)', "len(@)==1 and @[0]==3")
test('S["peak_table"]([0,1,2,3],[0,3,3,0],0,0,1)', close("[0][4]", 2))
test('S["area_range"]([0,1],[-1,-1],0,0)', "@==0")
test('S["savgol"]([2],1,0)', "@[0]==2")
test('S["rfftfreq"](4,40)', "@[2]==20")
for call in [
    '"welch"]([1,2,3,4],8,4,4)', '"welch"]([1,2,3,4],0,4,2)',
    '"welch"]([1,2,3,4],8,5,1)',
    '"fft"]([])', '"fft"]([1,"x"])', '"ifft"]([1],[0,1])', '"fftfreq"](0,1)',
    '"周波数軸"](4,0)', '"periodogram"]([1],-1)', '"window"]([1,2,3],"bogus")',
    '"moving_average"]([1,2],2)', '"平滑化"]([1,2,3],3,3)',
    '"baseline"]([1,2],1,0.1,2)', '"baseline"]([1,2,3],0,0.1,2)',
    '"baseline_correct"]([1,2,3],100,1,2)', '"baseline"]([1,2,3],1,0.1,0)',
    '"area"]([1,1],[1,2])', '"面積"]([1,3,2],[1,2,3])',
    '"area_range"]([1,3],[1,2],0,2)', '"gradient"]([1,2],[0])',
    '"ピーク検出"]([0,1,0],0,-1,1)', '"find_peaks"]([0,1,0],0,0,0)',
    '"peak_table"]([1,2],[0,1,0],0,1,1)',
]:
    test("S[" + call, 'is_null(@) and S["エラー"]()!="" and S["error_info"]()[0]=="hajimu_signal"')

actual = invoke("\n".join(program))
assert len(actual) == len(checks), (len(actual), len(checks), actual[-10:])
failures = [c for c, line in zip(checks, actual) if line != "真"]
assert not failures, failures[:5]
example = (root / "examples/quickstart.jp").read_text(encoding="utf-8")
lines = invoke(example.split("\n", 1)[1])
assert len(lines)==4 and lines[0]=="403" and abs(float(lines[1])-8)<0.01 and lines[2:]==["20","1"], lines
print(f"PASS signal: {len(checks)} checks including {expected_api_checks} bilingual API cases, plus quickstart")
