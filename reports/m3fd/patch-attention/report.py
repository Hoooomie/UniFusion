import json
from pathlib import Path

root=Path(__file__).parent
data=json.loads((root/'results.json').read_text())
assert set(data['scenes'])=={'00725','00000'}
protocol=data['protocol']
header="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>UniFusion 空间信息路径实验</title><style>
body{max-width:1120px;margin:24px auto;padding:0 20px;color:#182230;background:#f7f9fb;font:16px/1.6 system-ui,sans-serif}section{background:white;padding:18px;margin:20px 0;border:1px solid #dde3e9;border-radius:8px}img{display:block;width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #ddd}th:first-child,td:first-child{text-align:left}code{overflow-wrap:anywhere}
</style><h1>UniFusion 空间信息路径实验</h1>
<p>原版 4:1、ViT-S/16、四块重建、10,000 步最终 G。使用两张 M3FD 官方测试图，00725 是行人占比较大的主图，00000 是较小行人的复核图。使用原始输入分辨率、模型自带的反射填充和 FP32 推理。</p>
<h2>层与可视化方法</h2>
<ul>
<li><strong>DINOv3</strong>取第 3、6、9、12 层，对应代码索引 2、5、8、11。沿用 <a href="https://github.com/facebookresearch/dino#self-attention-visualization">DINO 的 CLS 注意力展示</a>，用本地 DINOv3 施加 RoPE 后的 Q/K 计算 softmax，展示头平均的 CLS、行人 patch、邻近背景 patch 对空间 patch 的权重。softmax 包含全部键，绘图只展示空间 patch。行人和背景查询都遮去查询 patch 自身，并用绿色方框标记其位置；对应 ROI 比例也从分子和分母排除查询自身。注意力每幅图独立按第 99 百分位缩放。另用同层归一化 patch token 计算余弦相似度，固定色域 −1 至 1，参照 <a href="https://github.com/facebookresearch/dinov3#overview">DINOv3 的 patch 相似度展示</a>。</li>
<li><strong>Adapter</strong>分别取红外与可见光分支最后一层卷积输出。响应图为逐位置通道 RMS。将有效图域分为 6×8 块，逐块把单路 Adapter 特征替换成周围 8 像素环的逐通道均值，重跑融合，记录行人框内融合 RGB 相对未扰动结果的绝对误差均值。每次只替换一块。</li>
<li><strong>融合层</strong>取 Cross-Transformer 的 A0–A3、B0–B3，A 从红外分支开始，B 从可见光分支开始，两路交替更新。每行展示同一块的 8 个头，每头为 8×8 的通道 attention 矩阵，横轴为键通道，纵轴为查询通道，固定色域 0–1。空间归因以融合输出行人框内的平均亮度为目标，在每个 Cross-Transformer 块输出上计算梯度乘激活、取绝对值并沿通道求和。每块再选归因均值最高和最低的等面积块，采用同一环均值替换并记录 ROI MAE。</li>
</ul>
<p>Adapter 响应和融合归因的颜色按单图第 99 百分位缩放，强度比较使用表里的数值。ROI MAE 基于裁回原尺寸的模型连续输出，单位与 0–1 输入相同。它衡量指定替换下输出变化的大小。梯度图描述局部敏感性，遮挡表则记录有限扰动的实测响应。单图解释的结论限定于这里的两个场景和所选 ROI。</p>
"""
parts=[header,f'<p>权重文件 <code>{protocol["checkpoint"]}</code><br>SHA-256 <code>{protocol["sha256"]}</code></p>']
parts.append('<h2>主要发现</h2><ul>')
for key,scene in data['scenes'].items():
    scores=scene['patch_token_mass_within_roi']
    peaks=[max(((k.split('/')[1],v[1]) for k,v in scores.items() if k.startswith(f'{i}/')),key=lambda x:x[1]) for i in range(2)]
    ir,vi=(scene['adapter'][name] for name in ('IR','VIS'))
    consistency=sum(v['high']['roi_delta']>v['low']['roi_delta'] for v in scene['fusion'].values())
    parts.append(f'<li><strong>{key}</strong> 行人查询落在 ROI 的比例在红外第 {peaks[0][0]} 层最高（{peaks[0][1]:.1%}），可见光在第 {peaks[1][0]} 层最高（{peaks[1][1]:.1%}）。Adapter 响应与扰动的 Spearman ρ 分别为 {ir["rho"]:.2f} 和 {vi["rho"]:.2f}。红外和可见光单块最大 ROI MAE 分别为 {ir["max_roi_delta"]:.5f} 和 {vi["max_roi_delta"]:.5f}。高归因块在 {consistency}/8 个融合块上产生较大的实测扰动。</li>')
parts.append('</ul>')
for key,s in data['scenes'].items():
 parts.append(f'<section><h2>{key} · {s["size"][0]} × {s["size"][1]}</h2><p>行人 ROI {s["roi"]}。红色查询 patch {s["person_patch"]}，青色背景查询 patch {s["background_patch"]}。Patch 坐标为零基行、列，DINO 网格为 {s["grid"]}。</p>')
 for kind,title in [('dino','逐层注意力与特征相似度'),('adapter','Adapter 响应与扰动'),('channel','八个融合块的逐头通道注意力'),('spatial','融合块的空间归因')]:
  img=f'{key}-{kind}.jpg'
  assert (root/img).stat().st_size>1000
  parts.append(f'<h3>{title}</h3><a href="{img}"><img loading="lazy" src="{img}" alt="{title}"></a>')
  if kind=='dino':
   parts.append('<p>下表为落在行人框内的注意力占全部空间 patch 注意力的比例，按 patch 中心判定。</p><table><tr><th>模态 / 层</th><th>CLS</th><th>行人查询</th><th>背景查询</th></tr>')
   for k,vals in s['patch_token_mass_within_roi'].items():
    side,layer=k.split('/')
    parts.append('<tr><td>'+('红外' if side=='0' else '可见光')+' / '+layer+'</td>'+''.join(f'<td>{v:.2%}</td>' for v in vals)+'</tr>')
   parts.append('</table>')
 parts.append('<h3>Adapter 响应和输出扰动的关系</h3><table><tr><th>分支</th><th>Spearman ρ</th><th>最大 ROI MAE</th><th>中位数</th><th>最高扰动块（零基行、列）</th></tr>')
 for branch,a in s['adapter'].items():
  parts.append(f'<tr><td>{branch}</td><td>{a["rho"]:.3f}</td><td>{a["max_roi_delta"]:.6f}</td><td>{a["median_roi_delta"]:.6f}</td><td>{divmod(a["top_tile"],8)}</td></tr>')
 parts.append('</table><h3>融合层高、低归因等面积扰动</h3><table><tr><th>块</th><th>高归因块 ROI MAE</th><th>低归因块 ROI MAE</th></tr>')
 wins=0
 for block,a in s['fusion'].items():
  high,low=a['high']['roi_delta'],a['low']['roi_delta']
  wins+=high>low
  parts.append(f'<tr><td>{block}</td><td>{high:.6f}</td><td>{low:.6f}</td></tr>')
 parts.append(f'</table><p>{wins}/8 个块中，高归因块的实测扰动大于低归因块。</p></section>')
parts.append('<p><a href="results.json">逐场景数值与参数</a> · <a href="visualize.py">可视化脚本</a></p></html>')
(root/'report.html').write_text('\n'.join(parts))
