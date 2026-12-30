"""Execute the actual Hajimu plugin. Python is only the driver and reference DFT."""
import cmath
import json
import math
import random
import shutil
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
both("相互相関 cross_correlation", [[1, 2], [3, 4, 5], 2],
     "len(@[0])==4 and @[0][0]==-1 and @[0][3]==2 and " +
     " and ".join(close(f"[1][{i}]", v) for i, v in enumerate([6, 11, 14, 5])))
both("遅延推定 estimate_delay", [[1, -2, 1], [0, 0, -3, 6, -3], 3],
     "@[0]==2 and " + close("[1]", -3) + " and " + close("[2]", -1))
both("短時間フーリエ変換 stft", [[1, 0, 0, 0], 4, 4, 2],
     close("[0][0]", 0.375)+" and @[1][2]==2 and "+close("[2][0][1]", 0.08)+" and @[3][0][2]==0")
both("スペクトログラム spectrogram", [[1, 0, 0, 0], 4, 4, 2],
     close("[2][0][1]", 2*0.08**2/(4*2*(0.08**2+0.77**2))))
both("帯域パワー bandpower", [[1, 2, 3, 4, 5], 16, 8, 2, 6], close("", 18))
for name in ["逆短時間フーリエ変換", "istft"]:
    for row in ["[0.08,0.08,0.08]", "vector([0.08,0.08,0.08])"]:
        test(f'S["{name}"]([{row}],[[0,0,0]],4,2,4)', close("[0]", 1)+" and "+close("[3]", 0))
both("低域通過FIR fir_lowpass", [80, 10, 31], "len(@)==31 and @[0]==@[30] and @[15]>0")
both("高域通過FIR fir_highpass", [80, 20, 31], "len(@)==31 and @[1]==@[29] and @[14]<0")
both("帯域通過FIR fir_bandpass", [80, 10, 30, 31], "len(@)==31 and @[2]==@[28] and @[13]<0")
both("FIRフィルター fir_filter", [[1, 2, 4, 8], [2, -1, 3]], "@[0]==2 and @[1]==3 and @[2]==9 and @[3]==18")
both("FIR分割処理 fir_block", [[4], [2, -1, 3], [1, 2]], "@[0][0]==9 and @[1][0]==2 and @[1][1]==4")
both("FIR周波数応答 fir_response", [[1, 2], 8, [4, 2, 0]],
     close("[0][0]", -1)+" and "+close("[1][1]", -2)+" and "+close("[2][2]", 3))
expected_api_checks = len(checks)

# 理想通過域の積分から独立に係数を計算し、位相を含む応答も確認する。
for name, lo, hi, ref, args in [("lowpass", 0, 10, 0, "10"), ("highpass", 20, 40, 40, "20"),
                                ("bandpass", 10, 30, 20, "10,30")]:
    h = []
    for j in range(-31, 32):
        v = (math.sin(2*math.pi*hi*j/80)-math.sin(2*math.pi*lo*j/80))/(math.pi*j) if j else 2*(hi-lo)/80
        h.append(v*(0.54+0.46*math.cos(math.pi*j/31)))
    g = sum(v*math.cos(2*math.pi*ref*(i-31)/80) for i, v in enumerate(h))
    program.append(f'var kernel{name}=S["fir_{name}"](80,{args},63)')
    test(f"kernel{name}", " and ".join(close(f"[{i}]", h[i]/g) for i in [0, 27, 30, 31, 35, 62]))
    resp = sum(v/g*cmath.exp(-2j*math.pi*13.5*i/80) for i, v in enumerate(h))
    test(f'S["fir_response"](kernel{name},80,[{ref},13.5])',
         close("[2][0]", 1)+" and "+close("[0][1]", resp.real)+" and "+close("[1][1]", resp.imag))
program.extend(['var firB=vector([1,2,-3,4,5])',
                'var chunkOne=S["fir_block"]([3,1],firB,[])',
                'var chunkTwo=S["fir_block"]([4,1,5,9],firB,chunkOne[1])',
                'var singlePass=S["fir_filter"]([3,1,4,1,5,9],firB)'])
test('chunkTwo', ' and '.join(f'@[0][{i}]==singlePass[{i+2}]' for i in range(4)))
test('chunkOne', 'len(@[1])==4 and @[1][0]==0 and @[1][2]==3 and firB[0]==1')
test('S["fir_block"]([2,5],[3],[])', 'len(@[1])==0 and @[0][1]==15')
test('S["fir_filter"]([1,0,0,0],[1,-2,4])', '@[0]==1 and @[1]==-2 and @[2]==4 and @[3]==0')

# 直接 DFT、片側密度の積分、全点の復元を別々に確認する。
for n, hop in [(5, 2), (8, 8), (16, 5)]:
    wave = [i % 7 - 3 for i in range(23)]
    w = [0.54-0.46*math.cos(2*math.pi*i/(n-1)) for i in range(n)]
    energy = sum(v*v for v in w)
    count = 1+math.ceil((len(wave)-n)/hop)
    program.extend([f'var tf{n}=S["stft"](vector({wave}),80,{n},{hop})',
                    f'var ps{n}=S["spectrogram"]({wave},80,{n},{hop})',
                    f'var back{n}=S["istft"](tf{n}[2],tf{n}[3],{n},{hop},{len(wave)})'])
    test(f"back{n}", f"len(@)=={len(wave)}")
    for i, sample in enumerate(wave):
        test(f"back{n}", close(f"[{i}]", sample))
    for j in (0, count-1):
        z = [v*(wave[j*hop+i] if j*hop+i < len(wave) else 0) for i, v in enumerate(w)]
        test(f"tf{n}", f"len(@[2])=={count} and "+close(f"[0][{j}]", (j*hop+(n-1)/2)/80))
        for k in range(n//2+1):
            ref = sum(v*cmath.exp(-2j*math.pi*i*k/n) for i, v in enumerate(z))
            factor = 1 if k == 0 or k*2 == n else 2
            test(f"tf{n}", close(f"[2][{j}][{k}]", ref.real)+" and "+close(f"[3][{j}][{k}]", ref.imag))
            test(f"ps{n}", close(f"[2][{j}][{k}]", abs(ref)**2*factor/(80*energy)))
        test(f'S["bandpower"](ps{n}[2][{j}],80,{n},0,40)', close("", sum(v*v for v in z)/energy))
test('S["bandpower"](S["periodogram"]([1,2,3,4,5],10),10,5,0,5)', close("", 11))
test('S["bandpower"]([1,2,3],8,4,0.1,1.9)', '@==0')
test('S["bandpower"]([1,2,3],8,4,4,4)', '@==6')
test(f'S["bandpower"]({[1]*51},100,100,29,29)', '@==1')
test('S["estimate_delay"]([0,0,2,4],[1,2],3)', '@[0]==-2 and '+close("[1]", 0.5)+" and "+close("[2]", 1))
test('S["estimate_delay"]([0,1,0],[1,0,1],2)', '@[0]==-1 and '+close("[2]", 1/math.sqrt(2)))
test('S["estimate_delay"]([1,0,0],[1,-1,0],2)', '@[0]==0')
test('S["estimate_delay"]([1,0],[1,5],0)', '@[0]==0 and '+close("[2]", 1/math.sqrt(26)))
test('S["cross_correlation"]([1],[2],0)', 'len(@[1])==1 and @[1][0]==2')
test('S["cross_correlation"]([0,0,0],[2,1],1)', '@[1][0]==0 and @[1][2]==0')
program.append("var mag=10000000000")
program.append("var largeMag=mag*mag*mag*mag*mag")
program.append("var scaleMag=largeMag*largeMag*largeMag*largeMag")
program.append("var nearLimit=scaleMag*largeMag*largeMag*10000000")
program.append('var hugeTf=S["stft"]([nearLimit,0,0,0,0,0,0,0,0,0,0,0,0,0,0],80,15,5)')
test('S["istft"](hugeTf[2],hugeTf[3],15,5,15)[0]/nearLimit', close("", 1))
test('S["spectrogram"]([scaleMag,0,0,0],80,4,2)', 'is_null(@) and S["last_error"]()!=""')
test('S["estimate_delay"]([scaleMag,0],[0,scaleMag*2],1)', '@[0]==1 and '+close("[1]", 2))
test('S["estimate_delay"]([1/scaleMag],[2/scaleMag],0)', close("[1]", 2))

# FFT 経路を不等長の信号で直接和と照合する。
ref_rng = random.Random(194)
ref_x = [ref_rng.randint(-8, 8) for _ in range(257)]
ref_y = [ref_rng.randint(-8, 8) for _ in range(309)]
program.append(f"var refA=vector({ref_x})")
program.append(f"var refB=vector({ref_y})")
program.append('var corr=S["cross_correlation"](refA,refB,308)')
sums = {k: sum(v*ref_y[i+k] for i, v in enumerate(ref_x) if 0 <= i+k < len(ref_y))
        for k in range(1-len(ref_x), len(ref_y))}
best = max(sums, key=lambda k: abs(sums[k]))
for k in [-256, -142, -1, 0, 1, 62, best, 308]:
    test('corr', f'@[0][{k+256}]=={k} and '+close(f"[1][{k+256}]", sums[k]))
xx = sum(v*v for v in ref_x)
yy = sum(v*v for v in ref_y)
test('S["estimate_delay"](refA,refB,308)', f'@[0]=={best} and ' + close("[1]", sums[best]/xx)
     + " and " + close("[2]", sums[best]/math.sqrt(xx*yy)))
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
    '"低域通過FIR"](100,0,9)', '"fir_lowpass"](100,10,4)', '"fir_lowpass"](100,10,8193)',
    '"fir_highpass"](100,50,11)', '"高域通過FIR"](-1,0.2,3)',
    '"fir_bandpass"](80,10,10,5)', '"帯域通過FIR"](80,10,40,5)',
    '"fir_response"]([1],10,[-1])', '"FIR周波数応答"]([1],10,[6])',
    '"fir_block"]([1],[1,2,3],[1])', '"FIR分割処理"]([1],[1],["x"])',
    '"fir_filter"]([1],[])', '"FIRフィルター"]([scaleMag],[scaleMag])',
    '"fir_filter"](longwave,S["fir_lowpass"](100,10,4095))',
    '"stft"]([1,2,3,4],8,3,1)', '"短時間フーリエ変換"]([1,2,3,4],0,4,2)',
    '"stft"]([1,2,3,4],8,4,0)', '"stft"](longwave,8,4,1)',
    '"spectrogram"]([1,2,3,4],8,4,5)', '"スペクトログラム"]([1,2,3,4],8,5,1)',
    '"istft"]([[1,2]],[[0,0,0]],4,1,4)', '"istft"]([[1,2,3]],[[1,0,0]],4,2,4)',
    '"逆短時間フーリエ変換"]([[1,2,3]],[[0,0,1]],4,2,4)',
    '"istft"](tf5[2],tf5[3],5,2,6)', '"istft"]([],[],4,1,3)',
    '"bandpower"]([1,2],8,4,0,1)', '"帯域パワー"]([1,2,3],8,4,3,2)',
    '"bandpower"]([1,2,3],8,4,0,5)', '"bandpower"]([-1,2,3],8,4,1,3)',
    '"相互相関"]([],[1],0)', '"cross_correlation"]([1,2],[3,4],2)',
    '"cross_correlation"]([1,2],[3,4],0.5)', '"cross_correlation"]([scaleMag],[scaleMag],0)',
    '"遅延推定"]([0,0],[1],1)', '"estimate_delay"]([1],[0],0)',
    '"estimate_delay"]([1,0],[0,1],0)', '"estimate_delay"]([1],[1],-1)',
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

test('S["estimate_delay"]([1],[1],0)', '@[1]==1 and S["last_error"]()==""')
actual = invoke("\n".join(program))
assert len(actual) == len(checks), (len(actual), len(checks), actual[-10:])
failures = [c for c, line in zip(checks, actual) if line != "真"]
assert not failures, failures[:5]
example = (root / "examples/quickstart.jp").read_text(encoding="utf-8")
lines = invoke(example.split("\n", 1)[1])
assert len(lines)==4 and lines[0]=="403" and abs(float(lines[1])-8)<0.01 and lines[2:]==["20","1"], lines

def isolated_example(name):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        script = Path(tmp) / name
        shutil.copyfile(root / "examples" / name, script)
        shutil.copyfile(plugin, Path(tmp) / plugin.name)
        p = subprocess.run([binary.as_posix(), script.as_posix()], cwd=tmp, capture_output=True,
                           encoding="utf-8", timeout=30)
        assert p.returncode == 0 and not p.stderr, (p.stdout, p.stderr)
        return p.stdout.splitlines()


assert list(map(float, isolated_example("advanced.jp"))) == [40, 4, -2]
workflow = isolated_example("workflow.jp")
assert len(workflow) == 4 and workflow[1::2] == ["真", "真"], workflow
assert math.isclose(float(workflow[0]), 1) and math.isclose(float(workflow[2]), 20), workflow
print(f"PASS signal: {len(checks)} checks including {expected_api_checks} bilingual API cases, plus quickstart and isolated advanced/workflow")
