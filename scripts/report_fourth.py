"""HTML of the §44–45 report (Korean, A4), printed to PDF with Chromium (Playwright):

    python scripts/plot_fourth_report.py docs/report      # the figures; add cell600.png (scripts/plot_cell600.py)
    python scripts/report_fourth.py docs/report           # writes docs/report/report.html
    page.pdf(format="A4", margin 17/16 mm)                # → docs/report/dual_core_weakness_fourth_rotation.pdf

Fonts: NanumGothic (/tmp/v6doc/NanumGothic.ttf) for Hangul, DejaVu Sans for Greek letters and math signs."""
import os
import sys

D = os.path.abspath(sys.argv[1])
CSS = """
@font-face { font-family: 'Nanum'; src: url('file:///tmp/v6doc/NanumGothic.ttf'); }
@font-face { font-family: 'MathG'; src: url('file:///usr/share/fonts/truetype/dejavu/DejaVuSans.ttf');
  unicode-range: U+0370-03FF, U+2070-209F, U+2200-22FF, U+0304; }
@font-face { font-family: 'MathG'; font-weight: bold; src: url('file:///usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf');
  unicode-range: U+0370-03FF, U+2070-209F, U+2200-22FF, U+0304; }
@page { size: A4; }
html { font-family: 'MathG', 'Nanum', 'DejaVu Sans', sans-serif; font-size: 9.6pt; line-height: 1.6; color: #191919; }
body { margin: 0; }
h1 { font-size: 17pt; line-height: 1.3; margin: 0 0 4pt 0; }
.sub { color: #444; font-size: 10.5pt; margin-bottom: 2pt; }
.meta { color: #666; font-size: 8.4pt; margin-bottom: 12pt; }
h2 { font-size: 12.5pt; margin: 18pt 0 5pt 0; padding-bottom: 2pt; border-bottom: 1px solid #c2c2c2; break-after: avoid; }
h3 { font-size: 10.4pt; margin: 11pt 0 3pt 0; break-after: avoid; }
p { margin: 4pt 0 6pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 6pt 0; padding-left: 15pt; }
li { margin: 1.5pt 0; }
.box { border: 1px solid #c2c2c2; background: #f6f8fb; padding: 7pt 11pt; margin: 6pt 0 10pt 0; }
.box ol { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 9pt 0; font-size: 8.4pt; line-height: 1.4; break-inside: avoid; }
th, td { border-top: 1px solid #e0e0e0; border-bottom: 1px solid #e0e0e0; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f1f1f1; font-weight: bold; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
td:first-child { min-width: 22mm; }
table.left td.n { text-align: left; }
tr.dual td:first-child { border-left: 3px solid #257de0; }
tr.vert td:first-child { border-left: 3px solid #f47230; }
figure { margin: 6pt 0 10pt 0; break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 8.3pt; color: #444; margin-top: 2pt; line-height: 1.45; }
.eq { font-family: 'MathG', 'Nanum', 'DejaVu Sans', sans-serif; font-size: 9pt; background: #f6f6f6; padding: 5pt 9pt; margin: 5pt 0 7pt 0; line-height: 1.7; }
.note { color: #555; font-size: 8.6pt; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 7.9pt; background: #f3f3f3; padding: 0 2pt; }
.pb { break-before: page; }
.mine { border-left: 3px solid #c2c2c2; padding-left: 8pt; color: #333; }
"""
def fig(name, cap, width=100):
    return f'<figure><img src="file://{D}/{name}" style="width:{width}%"><figcaption>{cap}</figcaption></figure>'

H = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>엇갈린 두 이십면체 코어의 약점과 4차원 회전의 dω</title>
<style>{CSS}</style></head><body>
<h1>엇갈린 두 이십면체 코어의 약점과 4차원 회전의 dω</h1>
<div class="sub">꼭짓점 코어와 나란히 본 측정 정리 (N-core design.md §44–45)</div>
<div class="meta">2026-12-15 · 브랜치 <code>claude/project-thread-21pu2c</code> · 데이터 ERA5 5.625°, 2018년 · 메시 4단계(A 꼭짓점 2,562개)</div>

<div class="box"><b>요약</b>
<ol>
<li><b>연산자.</b> 두 코어 모두 메시를 세분해도 최대 오차가 줄지 않는 연산자가 있지만 자리가 다르다. 꼭짓점 코어는 라플라시안(최대 8–14 %)이고 그 오차는 오각형 12개 둘레의 34–42점에만 있다. 두 다양체 코어는 Coriolis 접선 재구성 W(최대 7–8 %)이고 변의 6–26 %에 퍼져 있다.</li>
<li><b>지형 위 정지 대기.</b> 바람이 0이어야 하는데 10일째 가장 큰 바람이 두 다양체 코어 18.6 m/s, 꼭짓점 코어 6.5 m/s다. 둘 다 티베트 둘레다.</li>
<li><b>균형 제트.</b> Jablonowski–Williamson 정상 상태가 두 다양체 코어에서 7일, 꼭짓점 코어에서 12일에 무너진다. 두 다양체 코어에서는 격자가 심는 씨앗이 1 m/s 바람 요동보다 크다. 12일째 가장 깊은 저기압이 요동이 있든 없든 955 hPa로 같다.</li>
<li><b>4차원 회전의 dω.</b> 극축과 600포체의 넷째 방향이 만드는 평면의 회전 Ω₄는 그 dω가 600포체의 껍질 안에서 정확히 0이고 껍질 사이 면에만 산다. 코어에 넣으면 남북 바람과 넷째 방향 속도 사이에서 에너지를 보존하며 오가는 전환이 된다.</li>
<li><b>그러나 고르지 못한다.</b> Ω₄ = Ω이면 균형 제트가 무너지는 날이 7일에서 15일로 늦어진다. 하지만 진짜 경압파도 함께 사라지고(12일째 최저 기압 955 → 999.6 hPa), 실제 예보 6개 날짜는 시험한 모든 세기에서 나빠진다(z500 첫날 177 → 205 / 634 / 975 m²/s²).</li>
<li><b>다음 단계.</b> 격자의 씨앗은 그 뿌리인 메시 기하에서 줄여야 한다. 첫 후보는 메시 최적화(SCVT, Heikes–Randall)다. 이것은 두 코어의 약점에 모두 닿는다.</li>
</ol></div>

<h2>1. 비교하는 두 코어</h2>
<p>두 코어는 같은 이분할 이십면체 메시(A: 삼각형의 꼭짓점, B: 삼각형의 외심, 마름모: A의 변과 그것을 가로지르는 B의 변)를 쓴다. 다른 점은 변수를 어디에 두느냐다.</p>
<table class="left">
<tr><th></th><th>꼭짓점 코어 (corer)</th><th>두 다양체 코어 (cored)</th></tr>
<tr><td>변수의 자리</td><td>모든 변수(ζ, δ, T, q, ln pₛ)를 A의 꼭짓점 2,562개에</td><td>스칼라(T, q, pₛ)는 A의 셀 2,562개, 바람은 마름모 7,680개의 법선 성분, 소용돌이도는 B의 꼭짓점 5,120개에</td></tr>
<tr><td>연산자</td><td>cot(Hodge 별) 라플라시안, Arakawa 야코비안 ⋆(da∧db), 약형 ∇·(a∇b)</td><td>TRiSK C-격자: DIV, GRAD, CURL, SKEW, W(Coriolis), KE</td></tr>
<tr><td>바람 입력</td><td>마름모 위 1-형식을 Stokes·Gauss로 A에 모음, 같은 꼭짓점 수송 보정 c = 1/(4√3)</td><td>마름모 위 1-형식을 그대로 변수로</td></tr>
<tr><td>바람 ∇⁴</td><td>기준</td><td>14배 약함 (B 변 규모)</td></tr>
<tr><td>48개 날짜 z500 RMSE, 1/5/10일 (m²/s², 순수 코어)</td><td class="n">171 / 643 / 875</td><td class="n">176 / 658 / 924</td></tr>
<tr><td>6개 날짜 × 10일 계산 시간</td><td class="n">86 s</td><td class="n">110 s</td></tr>
</table>
<p class="note">48개 날짜 수치는 design.md §38, 계산 시간은 이번 6개 날짜 실행(CPU 4코어)에서 쟀다. 두 다양체 코어는 작은 규모의 에너지를 더 오래 지니지만(§38), 10일 점수는 더 나쁘다. 아래 세 약점은 그 까닭의 후보다.</p>

<h2>2. 약점 1: 연산자의 일관성</h2>
<p><b>방법.</b> 해석적으로 아는 매끈한 장(조화 다항식, 유선함수 ψ는 l = 3–4, 속도 퍼텐셜 χ는 l = 2–3, 바람 규모 20 m/s)을 메시 2–6단계(꼭짓점 162–40,962개)에 놓고, 각 연산자의 값과 해석값의 상대 오차(L2와 최대)를 쟀다. 두 다양체 코어의 기준점은 A 변과 B 변의 교차점이다(Peixoto 2016, Thuburn 외 2009와 같은 방식).</p>
<table>
<tr><th>연산자</th><th class="n">4단계 L2 / 최대 (%)</th><th class="n">6단계 L2 / 최대 (%)</th><th class="n">5→6단계 차수 L2 / 최대</th></tr>
<tr class="dual"><td>두 다양체: GRAD</td><td class="n">0.20 / 0.24</td><td class="n">0.012 / 0.015</td><td class="n">2.0 / 2.0</td></tr>
<tr class="dual"><td>두 다양체: CURL</td><td class="n">1.9 / 2.9</td><td class="n">0.48 / 0.73</td><td class="n">1.0 / 1.0</td></tr>
<tr class="dual"><td>두 다양체: DIV</td><td class="n">0.74 / 3.7</td><td class="n">0.16 / 3.5</td><td class="n">1.1 / <b>0.0</b></td></tr>
<tr class="dual"><td>두 다양체: KE (운동 에너지)</td><td class="n">1.3 / 3.6</td><td class="n">0.19 / 4.4</td><td class="n">1.2 / <b>0.0</b></td></tr>
<tr class="dual"><td>두 다양체: Perot 셀 바람</td><td class="n">1.0 / 5.4</td><td class="n">0.21 / 5.8</td><td class="n">1.1 / <b>0.0</b></td></tr>
<tr class="dual"><td>두 다양체: W (Coriolis 접선 재구성)</td><td class="n">3.6 / 8.3</td><td class="n">1.8 / 7.4</td><td class="n">0.5 / <b>0.0</b></td></tr>
<tr class="vert"><td>꼭짓점: 라플라시안 Δχ</td><td class="n">1.7 / 13.9</td><td class="n">0.40 / 14.4</td><td class="n">1.0 / <b>0.0</b></td></tr>
<tr class="vert"><td>꼭짓점: ∇·(f∇χ)</td><td class="n">1.8 / 13.0</td><td class="n">0.41 / 13.6</td><td class="n">1.0 / <b>0.0</b></td></tr>
<tr class="vert"><td>꼭짓점: J(ψ, f) (Coriolis 항)</td><td class="n">1.4 / 2.0</td><td class="n">0.13 / 0.47</td><td class="n">1.7 / 1.0</td></tr>
<tr class="vert"><td>꼭짓점: 운동 에너지</td><td class="n">1.5 / 1.8</td><td class="n">0.11 / 0.32</td><td class="n">1.8 / 1.1</td></tr>
<tr class="vert"><td>꼭짓점: 바람 재구성</td><td class="n">1.1 / 1.7</td><td class="n">0.10 / 0.35</td><td class="n">1.7 / 1.1</td></tr>
<tr class="vert"><td>꼭짓점: 입력 바람의 (ζ, δ)</td><td class="n">1.5 / 2.2, 1.2 / 1.8</td><td class="n">0.14 / 0.49, 0.13 / 0.41</td><td class="n">1.7 / 1.0, 1.6 / 1.0</td></tr>
</table>
{fig("fig_ops.png", "그림 1. 연산자의 최대 상대 오차와 메시 단계. 실선은 세분해도 줄지 않는 연산자다. (a) 두 다양체 코어, (b) 꼭짓점 코어. 꼭짓점 코어의 수송 보정 J(ψ, f + cKf)는 J(ψ, f)와 0.1 % 안에서 같아 따로 그리지 않았다.")}
<p><b>오차가 어디에 있나.</b> 해석값 최대의 1 %를 넘는 오차를 가진 점의 비율을 세면 두 코어의 차이가 분명하다.</p>
<table>
<tr><th></th><th class="n">4단계</th><th class="n">6단계</th><th>자리</th></tr>
<tr class="vert"><td>꼭짓점: 라플라시안</td><td class="n">42점 (1.6 %)</td><td class="n">34점 (0.08 %)</td><td>오각형 12개와 그 이웃. 오각형에서 1.5변 안의 rms 오차가 나머지보다 약 100배 크다(6단계).</td></tr>
<tr class="dual"><td>두 다양체: W</td><td class="n">변의 26 %</td><td class="n">변의 6.2 %</td><td>기본 이십면체의 면 안쪽(rms 3–4 %), 이음선 위는 0.7 %. 오각형과는 상관없다.</td></tr>
<tr class="dual"><td>두 다양체: KE / DIV</td><td class="n">2.8 % / 1.1 %</td><td class="n">0.05 % / 0.06 %</td><td>DIV는 이음선 위(1.45 %, 나머지 0.4–0.5 %)</td></tr>
</table>
<p><b>읽기.</b> 꼭짓점 코어의 문제는 무게중심 질량을 쓰는 cot 라플라시안이 비정규 꼭짓점(오각형)에서 점별로 일관되지 않다는 알려진 성질이다(Xu 2004). 이 연산자는 ∇⁴, ζ → ψ 역변환, ∇·(f∇χ)에 쓰인다. 다만 오차가 12곳에 갇혀 있고, 수송(J)·운동 에너지·바람은 2차에 가깝게 수렴한다. 두 다양체 코어의 문제는 이분할 메시에서 A 변과 B 변의 교차점이 B 변의 가운데에서 벗어나는 것이다. 평균 1.1 %, 최대 9.7 %(dv 대비)이고, 이 최대는 세분해도 줄지 않는다. 그 위에서 에너지를 정확히 닫도록 만든 W와 KE가 면 안쪽 넓은 곳에서 0차 오차를 갖는다(Peixoto 2016이 보고한 TRiSK의 비최적화 메시 문제).</p>

<h2>3. 약점 2: 실제 지형 위의 정지 대기</h2>
<p><b>방법.</b> 미국 표준 대기의 기온 T(p)를 수평으로 고르게 두고 바람 0에서 실제 지형 위로 10일을 돌렸다. 참값은 영원히 바람 0이므로, 생기는 바람은 모두 σ 좌표의 기압경도력 오차와 σ면을 따르는 ∇⁴ 소산의 오차다.</p>
<table>
<tr><th>실행</th><th class="n">가장 낮은 층 rms 바람 (m/s), 1/2/5/10일</th><th class="n">가장 큰 바람 (m/s), 1/2/5/10일</th></tr>
<tr class="dual"><td>두 다양체 코어</td><td class="n">0.29 / 0.56 / 0.89 / 1.14</td><td class="n">6.1 / 10.7 / 14.7 / 18.6</td></tr>
<tr class="vert"><td>꼭짓점 코어</td><td class="n">0.23 / 0.34 / 0.46 / 0.53</td><td class="n">4.1 / 5.4 / 6.7 / 6.5</td></tr>
<tr class="dual"><td>두 다양체, ∇⁴ 끔</td><td class="n">0.05 / 0.09 / 0.87 / 2.01</td><td class="n">3.6 / 7.1 / 16.4 / 25.8</td></tr>
<tr class="vert"><td>꼭짓점, ∇⁴ 끔</td><td class="n">0.04 / 0.06 / 0.57 / 0.88</td><td class="n">1.8 / 2.1 / 11.6 / 15.9</td></tr>
</table>
<p>10일째 가장 낮은 층 rms 바람을 지형 높이(0.5 km 미만 / 0.5–1.5 / 1.5–3 / 3 km 이상)로 나누면 두 다양체 코어 0.88 / 1.49 / 3.38 / 4.76, 꼭짓점 코어 0.34 / 0.57 / 1.91 / 2.76 m/s다. 가장 큰 바람은 늘 티베트(32–35°N, 82–93°E, 지형 4.2–5.2 km) 위에 있다.</p>
{fig("fig_rest.png", "그림 2. (a) 정지 대기에서 생기는 가장 큰 바람(모든 층). (b)(c) 10일째 가장 낮은 층의 바람 세기, 점 하나가 A 꼭짓점 하나다. 회색 선은 지형 1.5 km와 3 km. 두 다양체 코어에서는 가짜 바람이 티베트 남서쪽으로 10°N까지 넓게 퍼진다.")}
<p><b>읽기.</b> 첫날 가짜 바람의 대부분은 σ면을 따르는 ∇⁴에서 온다(∇⁴를 끄면 첫날 rms가 0.29에서 0.05로 준다). ∇⁴를 끄면 기압경도력 오차가 막히지 않아 10일째에는 더 커진다. 두 코어가 같은 약점을 갖지만 두 다양체 코어가 2–3배 크다. 이것이 실제 예보 점수를 얼마나 깎는지는 재지 않았다.</p>

<h2>4. 약점 3: 균형 잡힌 정상 상태를 일찍 벗어난다</h2>
<p><b>방법.</b> Jablonowski–Williamson(2006)의 해석적 정상 상태(경압 불안정 제트, pₛ = 1000 hPa)를 두 코어에 넣었다. 이 상태는 불안정하므로 언젠가 무너지는 것이 맞다. 잰 것은 격자가 스스로 심는 씨앗의 크기다. 같은 제트에 JW06의 1 m/s 요동(20°E, 40°N)을 더한 실행도 돌려 물리적 파동과 견주었다.</p>
<table>
<tr><th style="width:24mm">코어</th><th class="n">pₛ 오차 L2 (hPa), 1/5/10/15/20일</th><th class="n">1 hPa 넘는 날</th><th class="n">10일째 격자 씨앗, 짝수 m = 2/4/6/8 (hPa)</th><th class="n">12일째 최저 pₛ, 요동 없음 / 1 m/s 요동 (hPa)</th></tr>
<tr class="dual"><td>두 다양체</td><td class="n">0.14 / 0.43 / 4.60 / 10.2 / 12.8</td><td class="n"><b>7일</b></td><td class="n">1.86 / 1.19 / 2.06 / 3.92</td><td class="n">955.2 / 955.2</td></tr>
<tr class="vert"><td>꼭짓점</td><td class="n">0.03 / 0.27 / 0.56 / 4.08 / 13.1</td><td class="n">12일</td><td class="n">0.06 / 0.78 / 0.49 / 0.07</td><td class="n">— / 977.9</td></tr>
<tr class="dual"><td>두 다양체, 바람 ∇⁴ 14배</td><td class="n">0.17 / 0.43 / 3.35 / 10.6 / —</td><td class="n">8일</td><td class="n"></td><td class="n"></td></tr>
</table>
{fig("fig_jw.png", "그림 3. (a) 요동 없는 균형 제트의 지면 기압 오차. (b)(c) 10일째 35–55°N의 동서 파수별 지면 기압 진폭. 색 막대는 요동 없는 실행(격자 씨앗), 회색 막대는 1 m/s 요동을 넣은 실행이다. 이 메시는 극을 지나는 축이 2회 대칭축이라 씨앗은 짝수 파수에만 선다.")}
<p><b>읽기.</b> 두 다양체 코어의 씨앗은 1 m/s 요동이 만드는 홀수 파수(m = 1/3/5에서 0.91 / 0.66 / 1.21 hPa)보다 크다. 12일째 가장 깊은 저기압은 요동이 있든 없든 955.2 hPa로 같다. 곧 이 코어에서 보이는 '경압파'는 대부분 격자에서 자란 것이다. 꼭짓점 코어의 씨앗(m = 4에서 0.78 hPa)은 요동(m = 4–7에서 1.1–1.7 hPa)보다 작다. 바람 ∇⁴를 14배로 올려도 두 다양체 코어는 하루만 늦어지므로, 원인은 약한 소산이 아니라 2절의 연산자 오차다. 이 해상도에서 경압파가 얼마나 빨리 깊어져야 맞는지는 고해상도 기준값과 견주지 않았다.</p>

<h2>5. 4차원 회전의 미분 형식 dω</h2>
<h3>5.1 제안과 나의 읽기</h3>
<p>감자의 제안: "추가 조건 대입 정상상태가 무너지는것은 당연합니다. 그럼 이걸 어떻게 전환하냐인데 … 이중 이십면체의 특성에 4차원의 가상의 축을 중심으로 회전 구조의 미분 형식 dw의 form을 추가하는 방향".</p>
<p class="mine"><b>나의 읽기(확인받지 않음).</b> R⁴의 회전은 서로 직교하는 두 평면에서 각속도 두 개를 갖는다. 지구 자전은 (x, y) 평면의 회전이다. 남은 평면 (z, w)는 극축과 600포체의 넷째 방향 w가 만드는 평면이다. w를 포함하는 평면 (w, x), (w, y), (w, z) 가운데 지구 자전과 교환하고 동서 대칭을 깨지 않는 것은 (w, z)뿐이어서 그것을 골랐다. 그 회전 Ω₄의 속도 1-형식 ω₄의 dω₄를 두 다양체 코어에 더했다.</p>

<h3>5.2 두 2-형식: 지구 자전은 껍질 안에, 넷째 회전은 껍질 사이에 산다</h3>
<p>600포체의 꼭짓점 120개는 한 꼭짓점에서 본 각도에 따라 아홉 껍질(1, 12, 20, 12, 30, 12, 20, 12, 1)로 나뉜다. 12개 껍질은 A, 20개는 B, 30개는 마름모다(§43). 회전 G의 속도 1-형식은 ω = ⟨Gx, dx⟩이고, dω는 상수 2-형식이다. 600포체의 변 720개와 삼각형 1,200개 위에서 두 형식을 정확히 계산했다.</p>
<table>
<tr><th></th><th>dω</th><th>껍질 안의 삼각형 60개</th><th>껍질 사이의 삼각형 1,140개</th><th>같은 꼭짓점을 잇는 변 36개의 흐름</th></tr>
<tr><td>지구 자전 Ω, 평면 (x, y)</td><td>2Ω dx∧dy</td><td>2Ω sin φ × 넓이 (오차 3e-17). 코어가 이미 가진 Coriolis 항</td><td>있음</td><td>0 (3e-14)</td></tr>
<tr><td>넷째 회전 Ω₄, 평면 (w, z)</td><td>2Ω₄ dw∧dz</td><td><b>정확히 0</b></td><td>rms 0.148, 최대 0.330</td><td>sin φ에 비례 (rms 0.363, 최대 0.534)</td></tr>
</table>
{fig("cell600.png", "그림 4. 600포체(§43). 왼쪽: 넷째 좌표 w ≥ 0인 반쪽을 3차원에 내린 모습. 오른쪽: 넷째 방향으로 본 껍질과 그 사이의 변. 넷째 회전의 dω는 오른쪽 그림에서 껍질과 껍질을 잇는 면에만 산다.", 96)}
<ul>
<li>두 형식 모두 Stokes 정리(변의 흐름의 합 = 면의 dω)가 1e-16으로 닫히고, 두 회전은 정확히 교환한다.</li>
<li>Ω₄ = ±Ω이면 등경사(isoclinic, Hopf) 회전이다. 사원수의 왼쪽·오른쪽 곱과 같고 G² = −I(복소 구조)이며, 5회 축 36°, 3회 축 60°, 2회 축 90°에서 600포체를 자기 자신으로 옮긴다.</li>
<li>그러므로 dω를 더하는 일은 껍질 안의 연산을 하나도 바꾸지 않고, 껍질 사이 면에만 사는 항을 더하는 일이다. 지금 코어에는 그 면에 사는 변수가 없으므로 넷째 방향의 속도 s를 A의 셀에 새로 두었다.</li>
</ul>

<h3>5.3 코어의 항</h3>
<p>넷째 회전의 Coriolis 힘은 남북 바람 v와 넷째 방향 속도 s를 서로 돌린다. 지구 자전의 f = 2Ω sin φ가 극에서 크고 (u, v)를 돌리는 것과 짝을 이룬다. N₄는 적도에서 크고 (v, s)를 돌린다.</p>
<div class="eq">∂v/∂t = −N₄ s,  ∂s/∂t = +N₄ v,  N₄ = 2Ω₄ cos φ,  동서 바람 u는 그대로<br>
이산 형식 (s는 A의 셀, u는 마름모, g = GRAD(2Ω₄ a sin φ)):<br>
∂u<sub>e</sub>/∂t = −s̄<sub>e</sub> g<sub>e</sub>,  ∂s<sub>i</sub>/∂t = (1 / (A<sub>i</sub> pₛ,<sub>i</sub>)) Σ<sub>e∈i</sub> A<sub>e</sub> pₛ,<sub>e</sub> u<sub>e</sub> g<sub>e</sub> − γ₄ s<sub>i</sub></div>
<ul>
<li>두 식은 질량 계량에서 서로 수반이어서, γ₄ = 0이면 Σ pₛΔσ A<sub>e</sub> u² + ½ Σ pₛΔσ A<sub>i</sub> s²가 보존된다. 곧 소산이 아니라 <b>전환</b>이다. 구현: <code>SigmaDualCore(fourth_rotation=Ω₄/Ω, fourth_gamma=γ₄)</code>, 매 걸음 뒤 RK4, 예보마다 s = 0에서 시작.</li>
<li>검사(3단계, 15분 걸음 24번): 넷째 방향이 처음 운동 에너지의 2 % 넘게 받고, 합은 1e-6으로 닫힌다. y축 강체 회전에서 ∂s/∂t가 2Ω cos φ · v와 rms 3 % 안에서 맞는다.</li>
<li>동서 바람의 누출(동서 강체 회전에서 생기는 ∂s/∂t): 3 / 4 / 5단계에서 rms 1.3 / 0.66 / 0.33 %, 최대 4.8 / 4.7 / 4.7 %. 평균은 줄지만 최대는 줄지 않는다. 2절의 운동 에너지와 같은 내적 오차다.</li>
<li>선형 효과는 남북 변위에 대한 탄성 복원력 −N₄² η다. 주기는 π / (Ω₄ cos φ)이다(Ω₄ = Ω이면 12시간 / cos φ).</li>
<li>이 항은 두 다양체 코어에만 넣었다. 꼭짓점 코어는 바람이 예단 변수가 아니어서(ζ, δ를 진화) 같은 형식을 바로 넣을 수 없다. 아래 그림에서 꼭짓점 코어는 비교 기준으로만 보인다.</li>
</ul>

<h3>5.4 균형 제트와 경압파</h3>
<table>
<tr><th class="n">Ω₄/Ω</th><th class="n">요동 없음: pₛ 오차 L2 (hPa), 1/5/10/15/20일</th><th class="n">1 hPa 넘는 날</th><th class="n">1 m/s 요동: pₛ 오차 L2, 5/7/9/10/12일</th><th class="n">12일째 최저 pₛ (hPa)</th></tr>
<tr class="dual"><td class="n">0 (대조)</td><td class="n">0.14 / 0.43 / 4.60 / 10.2 / 12.8</td><td class="n">7일</td><td class="n">0.43 / 1.05 / 2.84 / 4.50 / 7.43</td><td class="n">955.2</td></tr>
<tr class="dual"><td class="n">0.02</td><td class="n">0.14 / 0.43 / 4.58 / 10.3 / 13.1</td><td class="n">7일</td><td class="n">0.43 / 1.04 / 2.82 / 4.47 / 7.43</td><td class="n">955.1</td></tr>
<tr class="dual"><td class="n">0.1</td><td class="n">0.13 / 0.41 / 4.06 / 12.3 / 16.4</td><td class="n">8일</td><td class="n">0.41 / 0.91 / 2.48 / 3.96 / 7.53</td><td class="n">955.0</td></tr>
<tr class="dual"><td class="n">1</td><td class="n">0.20 / 0.13 / 0.20 / 1.11 / 4.92</td><td class="n"><b>15일</b></td><td class="n">0.13 / 0.15 / 0.20 / 0.20 / 0.23</td><td class="n"><b>999.6</b></td></tr>
<tr class="vert"><td>꼭짓점 코어 (기준)</td><td class="n">0.03 / 0.27 / 0.56 / 4.08 / 13.1</td><td class="n">12일</td><td class="n">0.28 / 0.37 / 0.70 / 1.05 / 2.39</td><td class="n">977.9</td></tr>
</table>
{fig("fig_fourth_jw.png", "그림 5. 넷째 회전을 더한 두 다양체 코어(파란 계열, 진할수록 Ω₄가 큼, 회색은 Ω₄ = 0)와 꼭짓점 코어(주황 점선). (a) 요동 없는 균형 제트, (b) 1 m/s 요동을 넣은 경압파의 북반구 최저 지면 기압.")}
<ul>
<li>Ω₄ = Ω이면 격자 씨앗으로 무너지는 날이 7일에서 15일로 늦어진다. 꼭짓점 코어의 12일보다도 늦다.</li>
<li>그러나 같은 설정에서 물리적 경압파도 자라지 못한다. 9일째 파수 1–8의 진폭이 모두 0.07 hPa 이하이고, 남북 바람 L2가 0.16 m/s에 머문다. 안정해진 것이 아니라 남북 운동이 묶인 것이다.</li>
<li>Ω₄ = Ω의 비용도 있다. 첫날 불균형이 커지고(pₛ 0.20 대 0.14 hPa, 5.3절의 동서 바람 누출), 요동 없는 실행에서 운동 에너지가 20일에 19 % 준다. 넷째 방향이 쥔 에너지는 운동 에너지의 5 % 이하다.</li>
<li>Ω₄/Ω = 0.02, 0.1은 거의 아무것도 바꾸지 않는다. 복원력의 주기(5일 / cos φ 이상)가 경압 불안정의 성장 시간(1–2일)보다 길기 때문으로 본다(추정).</li>
</ul>

<h3>5.5 실제 예보 6개 날짜</h3>
<p>2018년 1월 1일부터 12월 21일까지 고르게 고른 6개 날짜에서 10일 예보를 했다(순수 코어, 앙상블 없음).</p>
<table>
<tr><th>코어</th><th class="n">z500 RMSE (m²/s²), 1/3/5/7/10일</th><th class="n">500 hPa n 6–12 운동 에너지 / 분석장, 1/5/10일</th></tr>
<tr class="dual"><td>두 다양체, Ω₄/Ω = 0 (대조)</td><td class="n">177 / 457 / 673 / 828 / 974</td><td class="n">0.96 / 0.74 / 0.52</td></tr>
<tr class="dual"><td>두 다양체, Ω₄/Ω = 0.1</td><td class="n">205 / 738 / 1078 / 1183 / 1095</td><td class="n">0.76 / 0.60 / 0.60</td></tr>
<tr class="dual"><td>두 다양체, Ω₄/Ω = 0.3</td><td class="n">634 / 1043 / 1011 / 1093 / 1013</td><td class="n">0.49 / 0.42 / 0.31</td></tr>
<tr class="dual"><td>두 다양체, Ω₄/Ω = 1</td><td class="n">975 / 957 / 905 / 979 / 934</td><td class="n">0.42 / 0.22 / 0.12</td></tr>
<tr class="vert"><td>꼭짓점 코어 (기준)</td><td class="n">174 / 460 / 652 / 798 / 898</td><td class="n">0.90 / 0.55 / 0.32</td></tr>
</table>
{fig("fig_fourth_fc.png", "그림 6. 실제 예보 6개 날짜. (a) z500 RMSE, (b) 500 hPa 종관 규모(구면조화 차수 6–12)의 운동 에너지를 분석장으로 나눈 값.")}
<ul>
<li>넷째 회전이 클수록 나빠진다. 1–5일의 차이는 세 값 모두 6개 날짜의 짝 차이 95 % 구간이 0을 포함하지 않는다(예: Ω₄/Ω = 0.1의 5일째 제곱 오차 차이 +405 [+312, +489] ×10³). Ω₄ = Ω이면 첫날에 이미 10일째 수준의 오차이고, 종관 규모 에너지가 하루 만에 0.42로 준다.</li>
<li>10일째 Ω₄ = Ω의 934가 대조의 974보다 낮지만 유의하지 않다(−40 [−101, +33] ×10³). 파동이 눌린 매끈한 장이 큰 오차를 피해서 생기는 값으로 본다(추정). 기술이 아니다.</li>
<li>같은 6개 날짜에서 꼭짓점 코어는 첫날 174로 두 다양체 코어(177)와 비슷하고, 5일 이후에는 더 낫다(10일 898 대 974). 48개 날짜 결과(1절 표)와 같은 방향이다.</li>
</ul>

<h2>6. 읽기와 다음 단계</h2>
<ul>
<li><b>뿌리는 메시 기하다.</b> 꼭짓점 코어의 약점은 오각형 12개에 갇힌 라플라시안의 점별 비일관성이다. 두 다양체 코어의 약점은 A 변과 B 변의 교차점이 B 변 가운데에서 벗어나는 것이고, 이것이 면 안쪽 넓은 곳에 퍼져 있다. 두 다양체 배치가 준 것(정확한 에너지, 14배 약한 ∇⁴, 작은 규모 유지)과 맞바꾼 값이다.</li>
<li><b>그 결과</b> 두 다양체 코어는 지형 위 정지 대기에서 가짜 바람이 2–3배 크고, 균형 제트에 심는 씨앗이 1 m/s 요동보다 크다. 꼭짓점 코어의 씨앗은 요동보다 작다.</li>
<li><b>넷째 회전의 dω는 구조로는 정확히 선다.</b> 600포체의 껍질 사이에만 살고, 에너지를 보존하는 전환이며, 동서 제트를 건드리지 않는다. §43의 넷째 방향이 처음으로 방정식의 항이 되었다. 그러나 균일한 회전은 모든 남북 운동에 같은 복원력을 주므로 격자의 씨앗과 날씨를 구별하지 못한다. 씨앗을 누를 만큼 키우면 날씨도 함께 눌린다. 실제 대기의 방정식에 없는 힘이기 때문이다.</li>
<li><b>처방 후보(실행하지 않음):</b> (1) 메시 최적화(SCVT, Heikes–Randall). 교차점을 B 변 가운데에 맞추고 오각형 둘레를 고르게 해서 두 코어의 약점에 모두 닿는다. (2) 기준 상태를 뺀 기압경도력과 기압면을 따르는 소산. 2절의 정지 대기 문제에만 닿는다. (3) 일관된 접선 재구성. W에만 닿고 에너지 보존과 맞바꾼다.</li>
<li><b>재지 않은 것:</b> 세 약점이 실제 예보 점수를 얼마나 깎는지. 이 해상도에서 경압파의 고해상도 기준값. 넷째 방향에 소산을 둔 경우(γ₄ &gt; 0). 격자 절단 오차의 무늬에만 넷째 방향을 묶는 선택적 결합. 지구 자전과 교환하지 않는 평면 (w, x), (w, y).</li>
</ul>

<h2>부록: 방법과 파일</h2>
<table>
<tr><th>측정</th><th>명령</th><th>결과</th></tr>
<tr><td>연산자 (두 다양체)</td><td><code>scripts/dual_consistency.py operators</code></td><td><code>docs/results/weak/operators.json</code></td></tr>
<tr><td>연산자 (꼭짓점)</td><td><code>scripts/dual_consistency.py vertex-operators</code></td><td><code>docs/results/weak/operators_vertex.json</code></td></tr>
<tr><td>정지 대기</td><td><code>scripts/dual_consistency.py rest [--nu-off]</code></td><td><code>docs/results/weak/rest.json</code>, <code>rest_nu0.json</code></td></tr>
<tr><td>균형 제트</td><td><code>scripts/dual_consistency.py jw</code></td><td><code>docs/results/weak/jw_steady*.json</code></td></tr>
<tr><td>600포체의 두 형식</td><td><code>scripts/fourth_rotation.py forms</code></td><td><code>docs/results/fourth/forms.json</code></td></tr>
<tr><td>넷째 회전, 균형 제트·경압파</td><td><code>scripts/fourth_rotation.py jw</code></td><td><code>docs/results/fourth/jw.json</code>, <code>jw_wave_corer.json</code></td></tr>
<tr><td>실제 예보 6개 날짜</td><td><code>scripts/ito_exchange.py --n-ics 6 --members 1</code></td><td><code>docs/results/fourth/forecast6*.json</code></td></tr>
<tr><td>그림</td><td><code>scripts/plot_fourth_report.py</code></td><td><code>docs/report/</code></td></tr>
</table>
<p class="note">공통 설정: 메시 4단계, σ 13층, 하루 16걸음(90분), SIL3 IMEX, 바람 ∇⁴ 1/(τλ²). 두 다양체 코어는 순수 코어 <code>core_d()</code>, 꼭짓점 코어는 <code>core_r()</code>(연직 열 물리는 뉴턴 이완만). 정지 대기와 균형 제트 실험은 대기 성분이 해석적으로 주어지므로 ERA5를 쓰지 않는다. 참고문헌: Jablonowski &amp; Williamson (2006, QJRMS 132), Thuburn 외 (2009, JCP 228), Peixoto (2016, JCP 310), Xu (2004, Math. Comp. 73), Heikes &amp; Randall (1995, MWR 123).</p>
</body></html>"""
open(os.path.join(D, "report.html"), "w").write(H)
