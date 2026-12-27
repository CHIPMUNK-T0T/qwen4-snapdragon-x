# 1トークンあたりのDRAM読み出し量モデル (単位 M params → GB)。GGUFヘッダーの実数を使用
dense = dict(gdn=754.97+251.66+3.93, qsa=10.49+83.89+167.77+10.49, idx=(2.88+11.53)*10/11,
             hc=85.20*2+83.89*2, router=21.50*40/41, shexp=41.94*3, ple=16.78+4.19, out=508.56+4.2)
D = sum(dense.values()); E = (2048*512*3)*8*40/1e6
print({k: round(v) for k, v in dense.items()}, "dense", round(D), "expert/token", round(E), "total", round(D+E))
xl_dense = (802.2+267.4+4.2+4.9 + 289.6 + 28.9*10/11 + 90.5*2+89.1*2 + 84 + 133.8 + 42 + 417.2+4.4)/1e3
xl_exp = (3623.9*2+3137.3*2+3137.3+5284.8)/1e3*(40/41)*8/256
q4 = 4.5/8/1e3
i4_dense = (D-dense['idx']-dense['router']-dense['ple'])*q4 + (dense['idx']+dense['ple'])*2/1e3 + dense['router']/1e3
mid = i4_dense + (dense['hc']+dense['shexp']+dense['qsa'])*(8.5-4.5)/8/1e3   # HC/QSA/共有ExpertはQ8のまま
i4_exp = E*q4
gdn_rw = 30*32*128*128*4*2/1e9
print("GDN state R+W GB/token (F32)", round(gdn_rw,3), " state MB", 30*32*128*128*4/1e6)
mtp_body = (27.3+3.1+8.4+2.1*4+4.2+E/40)*8.5/8/1e3; head = 508.56*q4
df = 0.229
for name, d, e in (("UD-Q4_K_XL", xl_dense, xl_exp), ("自作 INT4+Q8混成", mid, i4_exp), ("自作 ほぼ全INT4", i4_dense, i4_exp)):
    base = d+e+gdn_rw
    print(f"\n{name}: dense {d:.2f} + expert {e:.2f} + state {gdn_rw:.2f} = {base:.2f} GB/token")
    ov = 0.85  # 複数トークンのExpert和集合 (仮定)
    def spec(k, al, extra): return (d + e*(1 if k==1 else k*ov) + gdn_rw + extra)/al
    r = {"投機なし": base, "MTP n=2 (AL 2.4)": spec(3, 1+.85*1+.85*.68, 2*(mtp_body+head)),
         "MTP n=3 (AL 3.07)": spec(4, 3.07, 3*(mtp_body+head)),
         "DFlash2 k=8 coding 3.91": spec(8, 3.91, df+head), "DFlash2 k=8 chat 2.79": spec(8, 2.79, df+head)}
    for n, g in r.items(): print(f"  {n:26s} {g:5.2f} GB/tok  | 110GB/s {110/g:5.1f}  75GB/s {75/g:5.1f}  50GB/s {50/g:5.1f} tok/s")
