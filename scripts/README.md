# scripts

都从仓库根目录运行，输出写到 `figures/` 或 `html/`。

| 目录 | 内容 | 运行 |
|---|---|---|
| `pgreading/` | `mooncake_pg_reading.md` 的图，写到 `figures/pgreading/`。`mooncake_pg_reading_figs.py` 里的 `Fig` 类是其他画图脚本共用的 | `python3 scripts/pgreading/<脚本>.py` |
| `moriplan/` | `MORI_PLAN.md` 的图，写到 `figures/moriplan/` | `python3 scripts/moriplan/mori_plan_figs.py` |
| `survey/` | 把 EP 调研的 Markdown 转成单页 HTML，写到 `html/`；需要 `markdown` 包 | `python3 scripts/survey/build_html.py` |
| `demos/` | 两个可以实跑的 Mooncake PG 实验，各有 README | 见各自的 README |
